// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pools from imported EndpointSlices: the Global Discovery Service's MCS
//! backend.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use crate::pool_discovery::{
    Directory, DiscoveryError, PoolListing, Snapshot, WatchEvent, WatchStream,
};
use async_trait::async_trait;
use dynamo_global_common::{PoolKey, PoolLocation, address_identity};
use futures::StreamExt;
use k8s_openapi::api::discovery::v1::EndpointSlice;
use kube::{Api, Client};
use tokio_util::sync::CancellationToken;
use url::Url;

use super::cache::{Change, SliceDirectory, SliceIndex, SliceKey, ready_endpoints, tcp_port};
use super::mcs::{self, McsImplementation};
use super::regions::ClusterRegions;

/// One pool per (source cluster, namespace, DGD name) from imported
/// EndpointSlices, which MCS merges across clusters. One watch, started on
/// first use, feeds a cache that serves `list` and every watcher; a pool that
/// leaves stays listed for a minute. [`ClusterRegions`] places each pool as it
/// is read, so a watcher sees a new region with the pool's next event.
#[derive(Debug)]
pub struct McsPoolDirectory {
    slices: SliceDirectory<PoolIndex>,
    regions: Arc<ClusterRegions>,
    /// Set by the first watch. A watch can start before the clusters' regions
    /// are first read, placing pools without them, so watchers get a `Resync`
    /// once they are read.
    regions_resync: OnceLock<()>,
}

/// The Service in front of a pool's frontends, named `<DGD name><suffix>`
/// and exported like the PoolRelay Service. Its Ready endpoints on the named
/// TCP port become the pool's `frontends`, in one address family, IPv4 on a
/// dual-stack cluster: addresses that other clusters can reach, kept current
/// as frontend pods come and go.
#[derive(Clone, Debug)]
pub struct FrontendService {
    pub suffix: String,
    pub port_name: String,
}

impl FrontendService {
    /// A Service name must not match both suffixes, so neither may end with
    /// the other.
    pub fn check(&self, pool_service_suffix: &str) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.suffix.is_empty()
                && !pool_service_suffix.is_empty()
                && !self.suffix.ends_with(pool_service_suffix)
                && !pool_service_suffix.ends_with(self.suffix.as_str()),
            "the frontend Service suffix {:?} and the PoolRelay Service suffix {:?} must differ, \
             and neither may end with the other",
            self.suffix,
            pool_service_suffix,
        );
        Ok(())
    }
}

impl McsPoolDirectory {
    /// `imports` reaches the imported slices: the hub with standard MCS; with
    /// Karmada, its control plane, or a member cluster with a `ServiceImport`
    /// per pool. Each PoolRelay Service is `<DGD name><pool_service_suffix>`.
    /// The client's connect and read timeouts should add up to under 90 s, so
    /// a server that stops answering shows up as failures.
    pub fn new(
        imports: Client,
        mcs: McsImplementation,
        pool_service_suffix: String,
        frontends: FrontendService,
        regions: ClusterRegions,
    ) -> anyhow::Result<Self> {
        frontends.check(&pool_service_suffix)?;
        Ok(Self {
            slices: SliceDirectory::new(
                Api::all(imports),
                mcs::imported_selector(mcs),
                PoolNaming {
                    mcs,
                    pool_service_suffix,
                    frontends,
                    portless: Mutex::default(),
                    frontendless: Mutex::default(),
                },
            ),
            regions: Arc::new(regions),
            regions_resync: OnceLock::new(),
        })
    }

    /// `read`, once the regions have been read for the first time. Both run
    /// at once, so a caller that gives up early has still started the region
    /// watch, and later callers do not wait for it again.
    async fn with_regions<T>(
        &self,
        read: impl Future<Output = Result<T, DiscoveryError>>,
    ) -> Result<T, DiscoveryError> {
        let first_read = async {
            self.regions.first_read().await;
            Ok(())
        };
        let (value, ()) = tokio::try_join!(read, first_read)?;
        Ok(value)
    }
}

#[async_trait]
impl Directory<PoolListing, PoolKey> for McsPoolDirectory {
    async fn list(&self) -> Result<Snapshot<PoolListing>, DiscoveryError> {
        let mut snapshot = self.with_regions(self.slices.list()).await?;
        self.regions.locate(&mut snapshot.items);
        Ok(snapshot)
    }

    async fn list_and_watch(
        &self,
        cancel_token: Option<CancellationToken>,
    ) -> Result<WatchStream<PoolListing, PoolKey>, DiscoveryError> {
        let events = self
            .with_regions(self.slices.list_and_watch(cancel_token))
            .await?;
        self.regions_resync.get_or_init(|| {
            if let Some(read) = self.regions.pending_read() {
                self.slices.resync_after(read);
            }
        });
        let regions = Arc::clone(&self.regions);
        Ok(Box::pin(events.map(move |event| {
            event.map(|event| match event {
                WatchEvent::Upserted(mut listing) => {
                    regions.locate(std::slice::from_mut(&mut listing));
                    WatchEvent::Upserted(listing)
                }
                WatchEvent::Resync(mut snapshot) => {
                    regions.locate(&mut snapshot.items);
                    WatchEvent::Resync(snapshot)
                }
                removed @ WatchEvent::Removed(_) => removed,
            })
        })))
    }
}

/// Turns imported slices into pool listings.
struct PoolNaming {
    mcs: McsImplementation,
    pool_service_suffix: String,
    frontends: FrontendService,
    /// Frontend slices without the named port, so each is warned about once.
    portless: Mutex<HashSet<String>>,
    /// Live pools without a frontend, so each is warned about once until it
    /// has a frontend again or stops being live. Kept here rather than in
    /// the index, since each read before the first sync builds a new index.
    frontendless: Mutex<HashSet<PoolKey>>,
}

impl PoolNaming {
    /// True when the live pool `key` has no frontend and was not already
    /// warned about.
    fn newly_frontendless(&self, key: &PoolKey, frontends: &[Url]) -> bool {
        let mut warned = self
            .frontendless
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !frontends.is_empty() {
            warned.remove(key);
            return false;
        }
        !warned.contains(key) && warned.insert(key.clone())
    }

    /// The pool `key` stopped being live.
    fn forget_frontendless(&self, key: &PoolKey) {
        self.frontendless
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(key);
    }

    /// Source cluster from [`mcs::source_cluster`]; DGD name from the
    /// Service name without `suffix`. `None` for imports of other Services,
    /// and for a slice from an unknown cluster, which is logged.
    fn pool_key(&self, slice: &EndpointSlice, suffix: &str) -> Option<PoolKey> {
        let service = mcs::service_name(self.mcs, slice)?;
        let dgd_name = service
            .strip_suffix(suffix)
            .filter(|name| !name.is_empty())?;
        let Some(cluster) = mcs::source_cluster(self.mcs, slice) else {
            mcs::warn_unknown_cluster(slice, service);
            return None;
        };
        let namespace = slice.metadata.namespace.as_deref()?;
        PoolKey::new(cluster, namespace, dgd_name).ok()
    }

    /// A PoolRelay slice, or a frontend slice with the named port.
    fn slice(&self, slice: &EndpointSlice) -> Option<SliceEntry> {
        if let Some(pool) = self.pool_key(slice, &self.pool_service_suffix) {
            return Some(SliceEntry {
                pool,
                ready: ready_addresses(slice),
                frontend_port: None,
                ipv4: slice.address_type == "IPv4",
                region: mcs::source_region(slice).and_then(PoolLocation::in_region),
            });
        }
        let pool = self.pool_key(slice, &self.frontends.suffix)?;
        let Some(port) = tcp_port(slice, &self.frontends.port_name) else {
            // The port name is misconfigured, or another Service's name ends
            // with the suffix. Every slice event would repeat the warning.
            let name = slice.metadata.name.clone().unwrap_or_default();
            let mut portless = self.portless.lock().unwrap_or_else(PoisonError::into_inner);
            if portless.insert(name.clone()) {
                tracing::warn!(
                    slice = name,
                    port_name = %self.frontends.port_name,
                    "frontend EndpointSlice has no TCP port of that name; its frontends are not listed"
                );
            }
            return None;
        };
        Some(SliceEntry {
            pool,
            ready: ready_addresses(slice),
            frontend_port: Some(port),
            ipv4: slice.address_type == "IPv4",
            region: mcs::source_region(slice).and_then(PoolLocation::in_region),
        })
    }
}

/// A location with an empty region, which only marks a pool whose slices name
/// no region until [`ClusterRegions`] places its cluster.
fn unplaced() -> PoolLocation {
    PoolLocation {
        region: String::new(),
        availability_zone: None,
        datacenter: None,
    }
}

/// Each Ready address in a slice. A dual-stack pod is in two slices, one per
/// address family.
fn ready_addresses(slice: &EndpointSlice) -> Vec<IpAddr> {
    ready_endpoints(slice)
        .flat_map(|endpoint| &endpoint.addresses)
        .filter_map(|address| address.parse().ok())
        .collect()
}

/// Formatted through `SocketAddr`, so IPv6 gets brackets.
fn frontend_url(address: SocketAddr) -> Option<Url> {
    Url::parse(&format!("http://{address}/")).ok()
}

struct SliceEntry {
    pool: PoolKey,
    /// Ready addresses.
    ready: Vec<IpAddr>,
    /// `Some` for a frontend slice: the port its endpoints serve HTTP on.
    frontend_port: Option<u16>,
    /// The slice holds IPv4 addresses.
    ipv4: bool,
    /// The source cluster's region, when the slice names a valid one.
    region: Option<PoolLocation>,
}

#[derive(Default)]
struct PoolState {
    slices: HashSet<SliceKey>,
    /// `Some` while the pool is live.
    listing: Option<PoolListing>,
}

#[derive(Default)]
struct PoolIndex {
    slices: HashMap<SliceKey, SliceEntry>,
    pools: HashMap<PoolKey, PoolState>,
    /// How many pools are live.
    live: usize,
}

impl SliceIndex for PoolIndex {
    type Item = PoolListing;
    type Key = PoolKey;
    type Rules = PoolNaming;
    type Entry = SliceEntry;

    fn entry(naming: &PoolNaming, slice: &EndpointSlice) -> Option<SliceEntry> {
        naming.slice(slice)
    }

    fn key(listing: &PoolListing) -> &PoolKey {
        &listing.key
    }

    /// One slice changed or went away. Touches only that slice's pool.
    fn upsert(
        &mut self,
        naming: &PoolNaming,
        key: SliceKey,
        entry: Option<SliceEntry>,
    ) -> Vec<Change<PoolListing>> {
        let old_pool = self.slices.remove(&key).map(|old| old.pool);
        let new_pool = entry.as_ref().map(|entry| entry.pool.clone());
        if let Some(entry) = entry {
            self.slices.insert(key.clone(), entry);
        }
        let mut changes = Vec::new();
        if let Some(pool) = old_pool.filter(|pool| new_pool.as_ref() != Some(pool)) {
            if let Some(state) = self.pools.get_mut(&pool) {
                state.slices.remove(&key);
            }
            changes.extend(self.rebuild(naming, &pool));
        }
        if let Some(pool) = new_pool {
            self.pools
                .entry(pool.clone())
                .or_default()
                .slices
                .insert(key);
            changes.extend(self.rebuild(naming, &pool));
        }
        changes
    }

    /// A relist: every slice at once. Rebuilds every pool; the cache
    /// publishes one `Resync` instead of per-pool events.
    fn replace(
        &mut self,
        naming: &PoolNaming,
        slices: HashMap<SliceKey, SliceEntry>,
    ) -> Vec<PoolListing> {
        self.slices = slices;
        for pool in self.pools.values_mut() {
            pool.slices.clear();
        }
        for (key, entry) in &self.slices {
            self.pools
                .entry(entry.pool.clone())
                .or_default()
                .slices
                .insert(key.clone());
        }
        let pools: Vec<PoolKey> = self.pools.keys().cloned().collect();
        pools
            .iter()
            .filter_map(|pool| match self.rebuild(naming, pool) {
                Some(Change::Removed(listing)) => Some(listing),
                _ => None,
            })
            .collect()
    }

    fn items(&self) -> Vec<PoolListing> {
        self.pools
            .values()
            .filter_map(|pool| pool.listing.clone())
            .collect()
    }

    fn contains(&self, key: &PoolKey) -> bool {
        self.pools
            .get(key)
            .is_some_and(|pool| pool.listing.is_some())
    }

    fn is_empty(&self) -> bool {
        self.live == 0
    }
}

impl PoolIndex {
    /// Recomputes one pool from its slices. Returns what changed, if the
    /// listing did.
    fn rebuild(&mut self, naming: &PoolNaming, key: &PoolKey) -> Option<Change<PoolListing>> {
        let state = self.pools.get(key)?;
        // Every Ready PoolRelay pod streams the pool's state: the operator runs
        // active-active replicas, each reports to every router, and routers
        // dedupe the overlapping reports. So the listing names every Ready
        // PoolRelay address. They are sorted, so every service instance lists
        // the same identities, and a rolling update lists the old and the new
        // pods while both are Ready. An IPv4-mapped IPv6 address counts as its
        // IPv4 address, as `address_identity` writes it. A dual-stack pod is
        // in two slices, one per address family.
        let mut relays: BTreeSet<IpAddr> = BTreeSet::new();
        let mut frontends: BTreeSet<SocketAddr> = BTreeSet::new();
        for entry in state
            .slices
            .iter()
            .filter_map(|slice| self.slices.get(slice))
        {
            for address in &entry.ready {
                if let Some(port) = entry.frontend_port {
                    frontends.insert(SocketAddr::new(*address, port));
                } else {
                    relays.insert(address.to_canonical());
                }
            }
        }
        // One address family, so a dual-stack frontend is listed once: IPv4
        // when the pool has an IPv4 frontend slice, Ready endpoints or not, so
        // that the family does not follow which slice was imported or became
        // Ready first. Slices need not name their pods, so a pod's two
        // addresses cannot always be matched.
        let ipv4 = state
            .slices
            .iter()
            .filter_map(|slice| self.slices.get(slice))
            .any(|entry| entry.frontend_port.is_some() && entry.ipv4);
        let mut frontends: Vec<Url> = frontends
            .into_iter()
            .filter(|address| address.is_ipv4() == ipv4)
            .filter_map(frontend_url)
            .collect();
        frontends.sort_unstable();

        // A pool is live while a PoolRelay endpoint is Ready. Ready can be
        // stale when a cluster loses contact with the MCS implementation, so
        // the runtime also drops a pool whose Relay connection is gone.
        let state = self.pools.get_mut(key)?;
        if relays.is_empty() {
            naming.forget_frontendless(key);
            let listing = state.listing.take();
            if state.slices.is_empty() {
                self.pools.remove(key);
            }
            let listing = listing?;
            self.live -= 1;
            return Some(Change::Removed(listing));
        }
        // A region that a slice names comes first, from the first such slice in
        // key order, so every service instance lists the same one.
        let location = state
            .slices
            .iter()
            .filter_map(|slice| Some((slice, self.slices.get(slice)?.region.as_ref()?)))
            .min_by_key(|(slice, _)| *slice)
            .map_or_else(unplaced, |(_, region)| region.clone());
        let relay_identities = relays.into_iter().map(address_identity).collect();
        let listing = PoolListing {
            key: key.clone(),
            location,
            frontends,
            relay_identities,
        };
        if state.listing.as_ref() == Some(&listing) {
            return None;
        }
        if naming.newly_frontendless(key, &listing.frontends) {
            // Routers have nowhere to send the pool's requests. Usually its
            // frontend Service is not exported, or its frontends are not
            // Ready yet.
            let with_port = state
                .slices
                .iter()
                .filter_map(|slice| self.slices.get(slice))
                .any(|entry| entry.frontend_port.is_some());
            tracing::warn!(
                pool = ?key,
                frontend_service = %format!("{}{}", key.dgd_name(), naming.frontends.suffix),
                port_name = %naming.frontends.port_name,
                frontend_slices_with_port = with_port,
                "this pool is live but has no Ready frontend, so it is listed without frontends; \
                 check that its frontend Service is exported and its frontends are Ready"
            );
        }
        let before = state.listing.replace(listing.clone());
        if before.is_none() {
            self.live += 1;
        }
        Some(Change::Upserted {
            before,
            after: listing,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use futures::{FutureExt, StreamExt};
    use std::time::Duration;

    use k8s_openapi::api::core::v1::ObjectReference;
    use k8s_openapi::api::discovery::v1::{Endpoint, EndpointConditions, EndpointPort};
    use k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta;
    use kube::runtime::watcher;

    use super::super::cache::{
        RECOVERED_AFTER, REMOVAL_HOLD, STALE_AFTER, SliceCache, follow, slice_key,
    };
    use super::super::regions::FIRST_READ_WAIT;
    use super::mcs::{
        KARMADA_SLICE_MANAGER, KUBERNETES_SERVICE_NAME_LABEL, MANAGED_BY_LABEL, REGION_LABEL,
        SERVICE_NAME_LABEL, SOURCE_CLUSTER_LABEL,
    };
    use super::*;
    use crate::pool_discovery::Completeness;

    const SUFFIX: &str = "-pool-relay";

    /// How the fake API answers lists of Karmada's `Cluster`s.
    #[derive(Clone)]
    enum Clusters {
        /// These clusters, once `ready` is set; until then 503.
        Listed {
            items: serde_json::Value,
            ready: Arc<std::sync::atomic::AtomicBool>,
        },
        /// This status. A 404 has the plain-text body an API server gives
        /// for a resource it does not serve.
        Status(u16),
        /// Never.
        Hang,
    }

    impl Clusters {
        fn listed(items: serde_json::Value) -> Self {
            Self::Listed {
                items,
                ready: Arc::new(std::sync::atomic::AtomicBool::new(true)),
            }
        }
    }

    /// A Kubernetes API that lists `slices`, or never answers for them
    /// without, answers lists of Karmada's clusters as `clusters` says, and
    /// holds every watch open. Also returns how many lists of clusters it has
    /// been asked for.
    async fn fake_api(
        slices: Option<&[EndpointSlice]>,
        clusters: Clusters,
    ) -> (Client, Arc<std::sync::atomic::AtomicUsize>) {
        use axum::response::IntoResponse;
        use std::sync::atomic::Ordering::SeqCst;

        let cluster_lists = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = Arc::clone(&cluster_lists);
        let slices = slices.map(|slices| {
            serde_json::json!({
                "apiVersion": "discovery.k8s.io/v1", "kind": "EndpointSliceList",
                "metadata": {"resourceVersion": "1"}, "items": slices,
            })
        });
        let app = axum::Router::new().fallback(move |request: axum::extract::Request| {
            let (slices, clusters) = (slices.clone(), clusters.clone());
            let counted = Arc::clone(&counted);
            async move {
                let query = request.uri().query().unwrap_or_default();
                if query.contains("watch=true") {
                    std::future::pending::<()>().await;
                }
                let karmada = request
                    .uri()
                    .path()
                    .starts_with("/apis/cluster.karmada.io/");
                if !karmada {
                    let Some(slices) = slices else {
                        return std::future::pending().await;
                    };
                    return axum::Json(slices).into_response();
                }
                counted.fetch_add(1, SeqCst);
                let code = match clusters {
                    Clusters::Listed { items, ready } if ready.load(SeqCst) => {
                        let list = serde_json::json!({
                            "apiVersion": "cluster.karmada.io/v1alpha1", "kind": "ClusterList",
                            "metadata": {"resourceVersion": "1"}, "items": items,
                        });
                        return axum::Json(list).into_response();
                    }
                    Clusters::Listed { .. } => 503,
                    Clusters::Status(code) => code,
                    Clusters::Hang => return std::future::pending().await,
                };
                let status = axum::http::StatusCode::from_u16(code).unwrap();
                if code == 404 {
                    return (status, "404 page not found\n").into_response();
                }
                let body = serde_json::json!({
                    "kind": "Status", "apiVersion": "v1", "status": "Failure", "code": code,
                });
                (status, axum::Json(body)).into_response()
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await });
        let client = Client::try_from(kube::Config::new(url.parse().unwrap())).unwrap();
        (client, cluster_lists)
    }

    /// A directory of the pools `client` lists, placed by `regions`.
    fn directory(client: Client, regions: ClusterRegions) -> McsPoolDirectory {
        McsPoolDirectory::new(
            client,
            McsImplementation::Karmada,
            SUFFIX.to_owned(),
            naming().frontends,
            regions,
        )
        .unwrap()
    }

    /// Each pool's cluster and region, as listed.
    fn regions_of(listed: Snapshot<PoolListing>) -> HashMap<String, String> {
        listed
            .items
            .into_iter()
            .map(|pool| (pool.key.cluster_id().to_owned(), pool.location.region))
            .collect()
    }

    /// Pools from clusters `east`, `west` and `north`.
    fn three_clusters() -> [EndpointSlice; 3] {
        ["east", "west", "north"]
            .map(|cluster| slice(cluster, "mocker", "a1b2c", &[("10.43.0.1", true)]))
    }

    /// `--cluster-region` for `east` and `west`.
    fn configured_regions() -> HashMap<String, PoolLocation> {
        HashMap::from(
            [("east", "eu-west-9"), ("west", "us-west-2")].map(|(cluster, region)| {
                (cluster.to_owned(), PoolLocation::in_region(region).unwrap())
            }),
        )
    }

    /// Lists pools from [`three_clusters`] through `clusters`, with
    /// [`configured_regions`], and returns each cluster's listed region.
    async fn listed_regions(clusters: Clusters) -> HashMap<String, String> {
        let (client, _) = fake_api(Some(&three_clusters()), clusters).await;
        let regions = ClusterRegions::new(configured_regions(), Some(client.clone()));
        let pools = directory(client, regions);
        let listed = tokio::time::timeout(Duration::from_secs(2), pools.list())
            .await
            .expect("a list waited for regions that cannot be read")
            .unwrap();
        regions_of(listed)
    }

    fn karmada_cluster(name: &str, region: &str) -> serde_json::Value {
        serde_json::json!({"metadata": {"name": name}, "spec": {"region": region}})
    }

    #[tokio::test]
    async fn a_listed_pool_takes_its_clusters_region() {
        let karmada = serde_json::json!([karmada_cluster("east", "us-east-2")]);
        let regions = listed_regions(Clusters::listed(karmada)).await;
        // Karmada wins over the flag, which places the clusters Karmada
        // leaves out; a cluster neither places is named after itself.
        assert_eq!(regions["east"], "us-east-2");
        assert_eq!(regions["west"], "us-west-2");
        assert_eq!(regions["north"], "north");

        // A member cluster serves no Cluster objects: the flag places what it
        // can, and the list does not wait.
        let regions = listed_regions(Clusters::Status(404)).await;
        assert_eq!(regions["east"], "eu-west-9");
        assert_eq!(regions["west"], "us-west-2");
        assert_eq!(regions["north"], "north");
    }

    #[tokio::test]
    async fn regions_read_late_reach_later_lists() {
        // Karmada's clusters cannot be read at first, as while its API
        // server starts, so the first list waits only `FIRST_READ_WAIT`.
        let ready = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let clusters = Clusters::Listed {
            items: serde_json::json!([karmada_cluster("east", "us-east-2")]),
            ready: Arc::clone(&ready),
        };
        let (client, _) = fake_api(Some(&three_clusters()), clusters).await;
        let regions = ClusterRegions::new(configured_regions(), Some(client.clone()));
        let pools = directory(client, regions);
        let first = regions_of(pools.list().await.unwrap());
        assert_eq!(first["east"], "eu-west-9");

        // Once the watch reads them, the next list places the pool there.
        ready.store(true, std::sync::atomic::Ordering::SeqCst);
        let placed = async {
            loop {
                let regions = regions_of(pools.list().await.unwrap());
                if regions["east"] == "us-east-2" {
                    return regions;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        };
        let regions = tokio::time::timeout(Duration::from_secs(30), placed)
            .await
            .expect("a list never took the region read late");
        assert_eq!(regions["west"], "us-west-2");
    }

    #[tokio::test]
    async fn regions_read_late_reach_watchers() {
        // As above, for a watch that starts before Karmada's clusters are
        // read: no pool changes, so only a `Resync` can bring their regions.
        let ready = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let clusters = Clusters::Listed {
            items: serde_json::json!([karmada_cluster("east", "us-east-2")]),
            ready: Arc::clone(&ready),
        };
        let (client, _) = fake_api(Some(&three_clusters()), clusters).await;
        let regions = ClusterRegions::new(configured_regions(), Some(client.clone()));
        let pools = directory(client, regions);
        let mut watch = pools.list_and_watch(None).await.unwrap();
        // One `Upserted` per pool, then a `Resync` with them all.
        let first = loop {
            match watch.next().await {
                Some(Ok(WatchEvent::Upserted(_))) => {}
                Some(Ok(WatchEvent::Resync(snapshot))) => break regions_of(snapshot),
                other => panic!("expected the pools, got {other:?}"),
            }
        };
        assert_eq!(first["east"], "eu-west-9");

        ready.store(true, std::sync::atomic::Ordering::SeqCst);
        let resync = tokio::time::timeout(Duration::from_secs(30), watch.next())
            .await
            .expect("the watch never took the region read late");
        let Some(Ok(WatchEvent::Resync(snapshot))) = resync else {
            panic!("expected Resync, got {resync:?}");
        };
        let regions = regions_of(snapshot);
        assert_eq!(regions["east"], "us-east-2");
        assert_eq!(regions["west"], "us-west-2");
    }

    #[tokio::test]
    async fn the_region_watch_rarely_asks_where_no_cluster_objects_are_served() {
        let (client, cluster_lists) = fake_api(Some(&[]), Clusters::Status(404)).await;
        let regions = ClusterRegions::new(HashMap::new(), Some(client));
        regions.first_read().await;
        // kube's backoff would list again within about a second.
        tokio::time::sleep(Duration::from_millis(1_500)).await;
        assert_eq!(cluster_lists.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn the_region_watch_retries_other_errors_soon() {
        // A missing permission or an API server that is not ready yet is not
        // an API server without Karmada's clusters.
        for code in [403, 503] {
            let (client, cluster_lists) = fake_api(Some(&[]), Clusters::Status(code)).await;
            let regions = ClusterRegions::new(HashMap::new(), Some(client));
            // Polled once, so the watch starts.
            assert!(regions.first_read().now_or_never().is_none());
            let retried = async {
                while cluster_lists.load(std::sync::atomic::Ordering::SeqCst) < 2 {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            };
            tokio::time::timeout(Duration::from_secs(10), retried)
                .await
                .unwrap_or_else(|_| panic!("{code}: the watch did not list again"));
        }
    }

    #[tokio::test]
    async fn a_cluster_list_that_hangs_holds_lists_back_once() {
        let slices = [slice("east", "mocker", "a1b2c", &[("10.43.0.1", true)])];
        let (client, cluster_lists) = fake_api(Some(&slices), Clusters::Hang).await;
        let regions = ClusterRegions::new(HashMap::new(), Some(client.clone()));
        let pools = directory(client, regions);
        // A caller that gives up once the cluster list hangs, as a readiness
        // probe does, does not keep later lists waiting.
        let asked = async {
            while cluster_lists.load(std::sync::atomic::Ordering::SeqCst) == 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        tokio::select! {
            _ = pools.list() => panic!("a list did not wait for regions"),
            () = asked => {}
        }
        tokio::time::sleep(FIRST_READ_WAIT).await;
        let listed = tokio::time::timeout(FIRST_READ_WAIT / 2, pools.list())
            .await
            .expect("a list still waited for regions")
            .unwrap();
        assert_eq!(listed.items[0].location.region, "east");
    }

    #[tokio::test]
    async fn a_list_starts_the_region_watch_before_its_slices_arrive() {
        // The slice list never answers, so a caller gives up before it does.
        let (client, cluster_lists) = fake_api(None, Clusters::Hang).await;
        let regions = ClusterRegions::new(HashMap::new(), Some(client.clone()));
        let pools = directory(client, regions);
        let asked = async {
            while cluster_lists.load(std::sync::atomic::Ordering::SeqCst) == 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        };
        let listing = async {
            tokio::select! {
                _ = pools.list() => panic!("a list answered without slices"),
                () = asked => {}
            }
        };
        tokio::time::timeout(Duration::from_secs(5), listing)
            .await
            .expect("the region watch waited for the slices");
    }

    fn naming() -> PoolNaming {
        PoolNaming {
            mcs: McsImplementation::Karmada,
            pool_service_suffix: SUFFIX.to_owned(),
            frontends: FrontendService {
                suffix: "-frontend".to_owned(),
                port_name: "http".to_owned(),
            },
            portless: Mutex::default(),
            frontendless: Mutex::default(),
        }
    }

    /// A Karmada-imported slice of `<dgd>-frontend` from `cluster`, serving
    /// HTTP on the port named `http`.
    fn frontend_slice(cluster: &str, dgd: &str, endpoints: &[(&str, bool)]) -> EndpointSlice {
        let service = format!("{dgd}-frontend");
        let mut slice = slice(cluster, dgd, "f1", endpoints);
        slice.metadata.name = Some(format!("imported-{cluster}-{service}-f1"));
        slice.metadata.labels.as_mut().unwrap().insert(
            KUBERNETES_SERVICE_NAME_LABEL.to_owned(),
            format!("derived-{service}"),
        );
        slice.ports = Some(vec![EndpointPort {
            name: Some("http".to_owned()),
            port: Some(8000),
            protocol: Some("TCP".to_owned()),
            ..Default::default()
        }]);
        slice
    }

    /// A Karmada-imported slice of `<dgd>-pool-relay` from `cluster`.
    fn slice(cluster: &str, dgd: &str, suffix: &str, endpoints: &[(&str, bool)]) -> EndpointSlice {
        let service = format!("{dgd}{SUFFIX}");
        EndpointSlice {
            address_type: "IPv4".to_owned(),
            metadata: ObjectMeta {
                name: Some(format!("imported-{cluster}-{service}-{suffix}")),
                namespace: Some("dynamo".to_owned()),
                labels: Some(BTreeMap::from([
                    (
                        MANAGED_BY_LABEL.to_owned(),
                        KARMADA_SLICE_MANAGER.to_owned(),
                    ),
                    (
                        KUBERNETES_SERVICE_NAME_LABEL.to_owned(),
                        format!("derived-{service}"),
                    ),
                ])),
                ..Default::default()
            },
            endpoints: endpoints
                .iter()
                .map(|(address, ready)| Endpoint {
                    addresses: vec![(*address).to_owned()],
                    conditions: Some(EndpointConditions {
                        ready: Some(*ready),
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .collect(),
            ports: None,
        }
    }

    /// Like [`slice`], with each endpoint's pod named.
    fn pod_slice(
        cluster: &str,
        suffix: &str,
        address_type: &str,
        endpoints: &[(&str, &str)],
    ) -> EndpointSlice {
        let mut slice = slice(cluster, "mocker", suffix, &[]);
        slice.address_type = address_type.to_owned();
        slice.endpoints = endpoints
            .iter()
            .map(|(pod, address)| Endpoint {
                addresses: vec![(*address).to_owned()],
                target_ref: Some(ObjectReference {
                    kind: Some("Pod".to_owned()),
                    name: Some((*pod).to_owned()),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .collect();
        slice
    }

    /// Like [`pod_slice`], for `mocker-frontend`.
    fn frontend_pod_slice(
        suffix: &str,
        address_type: &str,
        endpoints: &[(&str, &str)],
    ) -> EndpointSlice {
        let mut slice = frontend_slice("west", "mocker", &[]);
        slice.metadata.name = Some(format!("imported-west-mocker-frontend-{suffix}"));
        slice.address_type = address_type.to_owned();
        slice.endpoints = pod_slice("west", suffix, address_type, endpoints).endpoints;
        slice
    }

    /// A slice of `mocker-pool-relay` from `cluster` as standard MCS imports
    /// it, with one Ready endpoint, and with `region` as its region label if
    /// given.
    fn standard_slice(
        cluster: &str,
        suffix: &str,
        region: Option<&str>,
        address: &str,
    ) -> EndpointSlice {
        let service = format!("mocker{SUFFIX}");
        let mut slice = slice(cluster, "mocker", suffix, &[(address, true)]);
        slice.metadata.name = Some(format!("{service}-{suffix}"));
        let mut labels = BTreeMap::from([
            (SOURCE_CLUSTER_LABEL.to_owned(), cluster.to_owned()),
            (SERVICE_NAME_LABEL.to_owned(), service),
        ]);
        if let Some(region) = region {
            labels.insert(REGION_LABEL.to_owned(), region.to_owned());
        }
        slice.metadata.labels = Some(labels);
        slice
    }

    fn key(cluster: &str, dgd: &str) -> PoolKey {
        PoolKey::new(cluster, "dynamo", dgd).unwrap()
    }

    fn cache() -> Arc<SliceCache<PoolIndex>> {
        Arc::new(SliceCache::new(naming()))
    }

    /// A cache of [`standard_slice`]s.
    fn standard_cache() -> Arc<SliceCache<PoolIndex>> {
        let standard = PoolNaming {
            mcs: McsImplementation::Standard,
            ..naming()
        };
        Arc::new(SliceCache::new(standard))
    }

    fn sync(cache: &SliceCache<PoolIndex>, slices: Vec<EndpointSlice>) {
        cache.apply(watcher::Event::Init);
        for slice in slices {
            cache.apply(watcher::Event::InitApply(slice));
        }
        cache.apply(watcher::Event::InitDone);
    }

    fn completeness(cache: &SliceCache<PoolIndex>) -> Completeness {
        cache.snapshot().unwrap().completeness
    }

    #[tokio::test(start_paused = true)]
    async fn a_watch_that_keeps_failing_marks_its_last_list_incomplete() {
        let cache = cache();
        let ready = || slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)]);
        sync(&cache, vec![ready()]);
        // The first sync is partial for a while.
        tokio::time::advance(REMOVAL_HOLD).await;
        // A relist that keeps failing. kube sends `Init` before each attempt;
        // the watch drops it (see `retried`), and the cache does not count it
        // as a working watch either.
        for _ in 0..3 {
            cache.apply(watcher::Event::Init);
            cache.failed();
            tokio::time::advance(STALE_AFTER / 3).await;
        }
        assert_eq!(completeness(&cache), Completeness::Exact);
        cache.apply(watcher::Event::Init);
        assert_eq!(cache.failed(), STALE_AFTER);
        let stale = cache.snapshot().unwrap();
        assert_eq!(stale.items.len(), 1);
        assert_eq!(stale.completeness, Completeness::Estimated);

        // A relist that completes means the watch works again. Until then the
        // old view stays `Estimated`.
        cache.apply(watcher::Event::InitApply(ready()));
        assert_eq!(completeness(&cache), Completeness::Estimated);
        cache.apply(watcher::Event::InitDone);
        assert_eq!(completeness(&cache), Completeness::Exact);
    }

    #[tokio::test(start_paused = true)]
    async fn one_error_then_silence_is_a_resumed_watch() {
        let cache = cache();
        sync(
            &cache,
            vec![slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)])],
        );
        // kube resumes the watch without an event.
        cache.failed();
        tokio::time::advance(STALE_AFTER + Duration::from_secs(1)).await;
        assert_eq!(completeness(&cache), Completeness::Exact);
    }

    #[tokio::test(start_paused = true)]
    async fn a_failing_watch_that_falls_silent_counts_as_recovered() {
        let cache = cache();
        sync(
            &cache,
            vec![slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)])],
        );
        for _ in 0..3 {
            cache.failed();
            tokio::time::advance(STALE_AFTER / 2).await;
        }
        assert_eq!(completeness(&cache), Completeness::Estimated);
        tokio::time::advance(RECOVERED_AFTER).await;
        assert_eq!(completeness(&cache), Completeness::Exact);
        // A later error starts a new run.
        assert_eq!(cache.failed(), Duration::ZERO);
        assert_eq!(completeness(&cache), Completeness::Exact);
    }

    fn listing(cache: &SliceCache<PoolIndex>, key: &PoolKey) -> Option<PoolListing> {
        cache
            .read()
            .index
            .pools
            .get(key)
            .and_then(|pool| pool.listing.clone())
    }

    #[test]
    fn pool_listing_from_imported_slice() {
        let cache = cache();
        sync(
            &cache,
            vec![slice("west", "mocker", "a1b2c", &[("10.43.66.175", true)])],
        );
        let listing = listing(&cache, &key("west", "mocker")).expect("live pool");
        // The slice names no region, so ClusterRegions places the pool.
        assert_eq!(listing.location.region, "");
        assert_eq!(listing.relay_identities, ["ip:10.43.66.175"]);
    }

    #[test]
    fn the_region_label_names_the_pool_region() {
        let cache = standard_cache();
        sync(
            &cache,
            vec![
                standard_slice("aws-west", "a1b2c", Some("us-west-2"), "10.43.0.1"),
                standard_slice("aws-ohio", "d3e4f", None, "10.42.0.1"),
                standard_slice("aws-texas", "g5h6i", Some(""), "10.41.0.1"),
            ],
        );
        let region = |cluster: &str| {
            listing(&cache, &key(cluster, "mocker"))
                .expect("live pool")
                .location
                .region
        };
        assert_eq!(region("aws-west"), "us-west-2");
        // Without the label, or with an empty one, the pool waits for
        // ClusterRegions to place it.
        assert_eq!(region("aws-ohio"), "");
        assert_eq!(region("aws-texas"), "");
    }

    #[test]
    fn every_instance_picks_the_same_region_when_slices_disagree() {
        let pool = key("west", "mocker");
        let unlabelled = || standard_slice("west", "a1b2c", None, "10.43.0.1");
        let first_labelled = || standard_slice("west", "d3e4f", Some("us-west-1"), "10.43.0.2");
        let last_labelled = || standard_slice("west", "g5h6i", Some("us-west-2"), "10.43.0.3");
        // One instance saw the last slice alone first.
        let first = standard_cache();
        sync(&first, vec![last_labelled()]);
        first.apply(watcher::Event::Apply(unlabelled()));
        first.apply(watcher::Event::Apply(first_labelled()));
        // Another started later.
        let second = standard_cache();
        sync(
            &second,
            vec![unlabelled(), first_labelled(), last_labelled()],
        );
        let region = |cache: &SliceCache<PoolIndex>| listing(cache, &pool).unwrap().location.region;
        // The first slice by name that has the label wins.
        assert_eq!(region(&first), "us-west-1");
        assert_eq!(region(&second), "us-west-1");

        // Once that slice loses its label, the next labelled one wins. The
        // PoolRelays are unchanged, so the new region alone publishes the
        // pool again.
        let mut events = first.events.subscribe();
        first.apply(watcher::Event::Apply(standard_slice(
            "west",
            "d3e4f",
            None,
            "10.43.0.2",
        )));
        let WatchEvent::Upserted(upserted) = events.try_recv().unwrap() else {
            panic!("expected Upserted");
        };
        assert_eq!(upserted.location.region, "us-west-2");
        assert_eq!(
            upserted.relay_identities,
            ["ip:10.43.0.1", "ip:10.43.0.2", "ip:10.43.0.3"]
        );
    }

    #[test]
    fn every_ready_relay_pod_is_listed_by_each_address() {
        let cache = cache();
        sync(
            &cache,
            vec![
                pod_slice(
                    "west",
                    "a1b2c",
                    "IPv4",
                    &[("relay-a", "10.43.0.7"), ("relay-b", "10.43.0.9")],
                ),
                pod_slice(
                    "west",
                    "d3e4f",
                    "IPv6",
                    &[("relay-a", "fd00::7"), ("relay-b", "fd00::1")],
                ),
            ],
        );
        let listing = listing(&cache, &key("west", "mocker")).expect("live pool");
        assert_eq!(
            listing.relay_identities,
            ["ip:10.43.0.7", "ip:10.43.0.9", "ip:fd00::1", "ip:fd00::7"]
        );
    }

    #[test]
    fn a_mapped_relay_address_is_listed_once() {
        let cache = cache();
        sync(
            &cache,
            vec![
                pod_slice("west", "a1b2c", "IPv4", &[("relay-a", "10.43.0.7")]),
                pod_slice("west", "d3e4f", "IPv6", &[("relay-a", "::ffff:10.43.0.7")]),
            ],
        );
        let listing = listing(&cache, &key("west", "mocker")).expect("live pool");
        assert_eq!(listing.relay_identities, ["ip:10.43.0.7"]);
    }

    #[test]
    fn a_relay_that_stops_being_ready_leaves_the_listing() {
        let cache = cache();
        let relays = |second_ready| {
            slice(
                "west",
                "mocker",
                "a1b2c",
                &[("10.43.0.2", true), ("10.43.0.9", second_ready)],
            )
        };
        sync(&cache, vec![relays(true)]);
        let mut events = cache.events.subscribe();

        cache.apply(watcher::Event::Apply(relays(false)));
        let Ok(WatchEvent::Upserted(listing)) = events.try_recv() else {
            panic!("the pool stays live with one Ready relay");
        };
        assert_eq!(listing.relay_identities, ["ip:10.43.0.2"]);
    }

    #[test]
    fn a_dual_stack_frontend_is_listed_once_at_its_ipv4_address() {
        let cache = cache();
        sync(
            &cache,
            vec![
                slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)]),
                frontend_pod_slice(
                    "f1",
                    "IPv4",
                    &[("frontend-a", "10.43.0.7"), ("frontend-b", "10.43.0.2")],
                ),
                frontend_pod_slice(
                    "f2",
                    "IPv6",
                    &[("frontend-a", "fd00::7"), ("frontend-b", "fd00::2")],
                ),
            ],
        );
        let ipv4 = [
            Url::parse("http://10.43.0.2:8000/").unwrap(),
            Url::parse("http://10.43.0.7:8000/").unwrap(),
        ];
        let frontends = |cache: &SliceCache<PoolIndex>| {
            listing(cache, &key("west", "mocker"))
                .expect("live pool")
                .frontends
        };
        assert_eq!(frontends(&cache), ipv4);

        // The same when the slices do not name their pods, so a pod's two
        // addresses cannot be matched.
        let unnamed = |suffix: &str, address_type: &str, addresses: [&str; 2]| {
            let mut slice = frontend_pod_slice(suffix, address_type, &[]);
            slice.endpoints = addresses
                .iter()
                .map(|address| Endpoint {
                    addresses: vec![(*address).to_owned()],
                    ..Default::default()
                })
                .collect();
            slice
        };
        sync(
            &cache,
            vec![
                slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)]),
                unnamed("f1", "IPv4", ["10.43.0.7", "10.43.0.2"]),
                unnamed("f2", "IPv6", ["fd00::7", "fd00::2"]),
            ],
        );
        assert_eq!(frontends(&cache), ipv4);
    }

    #[test]
    fn the_frontend_address_family_follows_the_slices_not_readiness() {
        // On a dual-stack cluster the IPv4 slice is imported, but none of its
        // endpoints is Ready yet, while the IPv6 slice's are: the pool keeps
        // the IPv4 family instead of listing IPv6 frontends.
        let cache = cache();
        let mut ipv4 = frontend_pod_slice("f1", "IPv4", &[("frontend-a", "10.43.0.7")]);
        for endpoint in &mut ipv4.endpoints {
            endpoint.conditions = Some(EndpointConditions {
                ready: Some(false),
                ..Default::default()
            });
        }
        sync(
            &cache,
            vec![
                slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)]),
                ipv4,
                frontend_pod_slice("f2", "IPv6", &[("frontend-a", "fd00::7")]),
            ],
        );
        let listing = listing(&cache, &key("west", "mocker")).expect("live pool");
        assert!(listing.frontends.is_empty(), "{:?}", listing.frontends);
    }

    #[test]
    fn frontends_come_from_the_frontend_service() {
        // A Service name must not match both suffixes.
        for (frontend, relay) in [
            ("-frontend", "-frontend"),
            ("-relay", "-pool-relay"),
            ("-pool-relay", "-relay"),
            ("", SUFFIX),
        ] {
            let service = FrontendService {
                suffix: frontend.to_owned(),
                port_name: "http".to_owned(),
            };
            assert!(service.check(relay).is_err(), "{frontend:?} {relay:?}");
        }
        assert!(naming().frontends.check(SUFFIX).is_ok());

        let cache = cache();
        let pool = key("west", "mocker");
        // Frontends alone do not make a pool live.
        sync(
            &cache,
            vec![frontend_slice(
                "west",
                "mocker",
                &[("10.43.0.2", true), ("10.43.0.3", false)],
            )],
        );
        assert!(listing(&cache, &pool).is_none());

        cache.apply(watcher::Event::Apply(slice(
            "west",
            "mocker",
            "a1b2c",
            &[("10.43.0.1", true)],
        )));
        let first = listing(&cache, &pool).expect("live pool");
        assert_eq!(
            first.frontends,
            [Url::parse("http://10.43.0.2:8000/").unwrap()]
        );
        // Frontend addresses are not PoolRelay identities.
        assert_eq!(first.relay_identities, ["ip:10.43.0.1"]);

        // A replaced frontend changes the listing. IPv6 gets brackets.
        let mut ipv6 = frontend_slice("west", "mocker", &[("fd00::2", true)]);
        ipv6.address_type = "IPv6".to_owned();
        cache.apply(watcher::Event::Apply(ipv6));
        let second = listing(&cache, &pool).unwrap();
        assert_ne!(second, first);
        assert_eq!(
            second.frontends,
            [Url::parse("http://[fd00::2]:8000/").unwrap()]
        );

        // Only the named TCP port counts, and not port 0.
        for (name, protocol, port) in [
            ("grpc", "TCP", 8000),
            ("http", "UDP", 8000),
            ("http", "TCP", 0),
        ] {
            let mut other = frontend_slice("west", "mocker", &[("10.43.0.4", true)]);
            let named = &mut other.ports.as_mut().unwrap()[0];
            named.name = Some(name.to_owned());
            named.protocol = Some(protocol.to_owned());
            named.port = Some(port);
            cache.apply(watcher::Event::Apply(other));
            assert!(
                listing(&cache, &pool).unwrap().frontends.is_empty(),
                "{name} {protocol} {port}"
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_pool_that_loses_its_frontend_slice_is_listed_without_frontends() {
        let cache = cache();
        let frontend = frontend_slice("west", "mocker", &[("10.43.0.2", true)]);
        sync(
            &cache,
            vec![
                slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)]),
                frontend.clone(),
            ],
        );
        let before = listing(&cache, &key("west", "mocker")).expect("live pool");
        let mut next_event = cache.item_events();

        // The frontend Service's export was removed. Its Ready PoolRelay
        // keeps the pool live.
        cache.apply(watcher::Event::Delete(frontend));
        let Some(WatchEvent::Upserted(after)) = next_event() else {
            panic!("expected the pool without frontends");
        };
        assert!(after.frontends.is_empty());
        assert_eq!(after.relay_identities, before.relay_identities);

        // The list drops them at once too. The deletion pinned the pool as it
        // was before, but a pin is used only if the pool leaves within the
        // hold, so the frontends do not come back while the pool is live.
        let live = std::slice::from_ref(&after);
        assert_eq!(cache.snapshot().unwrap().items, live);
        tokio::time::advance(REMOVAL_HOLD / 2).await;
        cache.recheck();
        assert_eq!(cache.snapshot().unwrap().items, live);
        tokio::time::advance(REMOVAL_HOLD / 2).await;
        cache.recheck();
        assert_eq!(cache.snapshot().unwrap().items, live);
        assert!(next_event().is_none());
    }

    #[test]
    fn a_live_pool_without_frontends_is_warned_about_once() {
        let naming = naming();
        let pool = key("west", "mocker");
        let relay = slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)]);
        let frontend = frontend_slice("west", "mocker", &[("10.43.0.2", true)]);
        let entries = |slices: &[&EndpointSlice]| {
            slices
                .iter()
                .map(|slice| (slice_key(slice), naming.slice(slice).unwrap()))
                .collect::<HashMap<_, _>>()
        };
        let warned = || naming.frontendless.lock().unwrap().contains(&pool);

        // Each read before the first sync builds a new index from the same
        // rules, as `SliceDirectory::list` does. The first read records the
        // pool, so later ones do not warn again.
        for _ in 0..2 {
            PoolIndex::default().replace(&naming, entries(&[&relay]));
        }
        assert!(warned());
        assert!(!naming.newly_frontendless(&pool, &[]));

        // A frontend clears the record, so losing it warns again, and so does
        // the pool no longer being live.
        let mut index = PoolIndex::default();
        index.replace(&naming, entries(&[&relay, &frontend]));
        assert!(!warned());
        let _ = index.upsert(&naming, slice_key(&frontend), None);
        assert!(warned());
        let _ = index.upsert(&naming, slice_key(&relay), None);
        assert!(!warned());
    }

    #[test]
    fn skips_imports_that_are_not_pools() {
        let mut other = slice("west", "mocker", "a1b2c", &[("10.43.0.9", true)]);
        other.metadata.labels.as_mut().unwrap().insert(
            KUBERNETES_SERVICE_NAME_LABEL.to_owned(),
            "derived-echo".to_owned(),
        );
        let cache = cache();
        sync(&cache, vec![other]);
        assert!(cache.snapshot().unwrap().items.is_empty());
    }

    #[test]
    fn same_export_from_two_clusters_is_two_pools() {
        let cache = cache();
        sync(
            &cache,
            vec![
                slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)]),
                slice("ohio", "mocker", "d3e4f", &[("10.42.0.1", true)]),
            ],
        );
        assert!(listing(&cache, &key("west", "mocker")).is_some());
        assert!(listing(&cache, &key("ohio", "mocker")).is_some());
    }

    #[test]
    fn pool_without_ready_relay_is_not_live() {
        let cache = cache();
        sync(
            &cache,
            vec![slice("west", "mocker", "a1b2c", &[("10.43.0.1", false)])],
        );
        assert!(cache.snapshot().unwrap().items.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn changes_publish_added_and_removed() {
        let cache = cache();
        sync(&cache, Vec::new());
        let mut next_event = cache.item_events();

        let live = slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)]);
        let unready = slice("west", "mocker", "a1b2c", &[("10.43.0.1", false)]);
        cache.apply(watcher::Event::Apply(live.clone()));
        assert!(matches!(next_event().unwrap(), WatchEvent::Upserted(_)));
        cache.apply(watcher::Event::Apply(live.clone()));
        assert!(next_event().is_none());
        // The Relay stops being Ready, and is Ready again within the hold:
        // watchers hear only that it is back.
        cache.apply(watcher::Event::Apply(unready.clone()));
        assert!(next_event().is_none());
        cache.apply(watcher::Event::Apply(live.clone()));
        assert!(matches!(next_event().unwrap(), WatchEvent::Upserted(_)));
        tokio::time::advance(REMOVAL_HOLD).await;
        cache.recheck();
        assert!(next_event().is_none());

        // Not Ready for good: watchers learn the pool left once its hold runs
        // out.
        cache.apply(watcher::Event::Apply(unready));
        tokio::time::advance(REMOVAL_HOLD / 2).await;
        cache.recheck();
        assert!(next_event().is_none());
        tokio::time::advance(REMOVAL_HOLD / 2).await;
        cache.recheck();
        assert!(
            matches!(next_event().unwrap(), WatchEvent::Removed(k) if k == key("west", "mocker"))
        );
        assert!(next_event().is_none());

        // So does a deleted slice.
        cache.apply(watcher::Event::Apply(live.clone()));
        assert!(matches!(next_event().unwrap(), WatchEvent::Upserted(_)));
        cache.apply(watcher::Event::Delete(live));
        tokio::time::advance(REMOVAL_HOLD).await;
        cache.recheck();
        assert!(matches!(next_event().unwrap(), WatchEvent::Removed(_)));
        assert!(cache.read().index.pools.is_empty());
    }

    #[test]
    fn pool_spans_several_slices() {
        let cache = cache();
        sync(
            &cache,
            vec![
                slice("west", "mocker", "a1b2c", &[("10.43.0.1", false)]),
                slice("west", "mocker", "d3e4f", &[("10.43.0.2", true)]),
            ],
        );
        assert!(listing(&cache, &key("west", "mocker")).is_some());
        // Losing the slice with the Ready Relay ends the pool.
        cache.apply(watcher::Event::Delete(slice(
            "west",
            "mocker",
            "d3e4f",
            &[],
        )));
        assert!(listing(&cache, &key("west", "mocker")).is_none());
    }

    #[test]
    fn every_instance_lists_the_same_relays() {
        let pool = key("west", "mocker");
        let both = || {
            slice(
                "west",
                "mocker",
                "a1b2c",
                &[("10.43.0.9", true), ("10.43.0.2", true)],
            )
        };
        // One instance saw one PoolRelay alone first.
        let first = cache();
        sync(
            &first,
            vec![slice("west", "mocker", "a1b2c", &[("10.43.0.9", true)])],
        );
        first.apply(watcher::Event::Apply(both()));
        // Another started later.
        let second = cache();
        sync(&second, vec![both()]);
        let listed =
            |cache: &SliceCache<PoolIndex>| listing(cache, &pool).unwrap().relay_identities;
        assert_eq!(listed(&first), listed(&second));
        assert_eq!(listed(&first), ["ip:10.43.0.2", "ip:10.43.0.9"]);
    }

    #[tokio::test(start_paused = true)]
    async fn watchers_learn_when_the_view_turns_stale_and_back() {
        let cache = cache();
        let ready = || slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)]);
        sync(&cache, vec![ready()]);
        tokio::time::advance(REMOVAL_HOLD).await;
        cache.recheck();
        let mut events = cache.events.subscribe();
        let mut next_resync = || match events.try_recv() {
            Ok(WatchEvent::Resync(snapshot)) => Some(snapshot.completeness),
            Ok(_) => panic!("expected a Resync"),
            Err(_) => None,
        };
        for _ in 0..3 {
            cache.failed();
            tokio::time::advance(STALE_AFTER / 2).await;
        }
        assert_eq!(next_resync(), Some(Completeness::Estimated));
        // Further errors change nothing.
        cache.failed();
        assert_eq!(next_resync(), None);

        // Recovered by silence.
        tokio::time::advance(RECOVERED_AFTER).await;
        cache.recheck();
        assert_eq!(next_resync(), Some(Completeness::Exact));
        assert_eq!(next_resync(), None);

        // Recovered by an event from the API server.
        for _ in 0..3 {
            cache.failed();
            tokio::time::advance(STALE_AFTER / 2).await;
        }
        assert_eq!(next_resync(), Some(Completeness::Estimated));
        cache.apply(watcher::Event::Apply(ready()));
        assert_eq!(next_resync(), Some(Completeness::Exact));
        cache.recheck();
        assert_eq!(next_resync(), None);

        // Recovered by a relist, which announces only its own view.
        for _ in 0..3 {
            cache.failed();
            tokio::time::advance(STALE_AFTER / 2).await;
        }
        assert_eq!(next_resync(), Some(Completeness::Estimated));
        cache.apply(watcher::Event::InitApply(ready()));
        assert_eq!(next_resync(), None);
        cache.apply(watcher::Event::InitDone);
        assert_eq!(next_resync(), Some(Completeness::Exact));
        assert_eq!(next_resync(), None);

        // An error after a quiet spell ends the old run first, though
        // `recheck` has not run.
        for _ in 0..3 {
            cache.failed();
            tokio::time::advance(STALE_AFTER / 2).await;
        }
        assert_eq!(next_resync(), Some(Completeness::Estimated));
        tokio::time::advance(RECOVERED_AFTER).await;
        assert_eq!(cache.failed(), Duration::ZERO);
        assert_eq!(next_resync(), Some(Completeness::Exact));
        assert_eq!(next_resync(), None);
    }

    #[tokio::test(start_paused = true)]
    async fn the_watch_ends_a_run_of_errors_that_falls_silent() {
        let cache = cache();
        sync(
            &cache,
            vec![slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)])],
        );
        tokio::time::advance(REMOVAL_HOLD).await;
        cache.recheck();
        let mut events = cache.events.subscribe();
        let (errors, watch) = futures::channel::mpsc::unbounded();
        let stop = CancellationToken::new();
        let following = tokio::spawn({
            let (cache, stop) = (Arc::clone(&cache), stop.clone());
            async move { follow(watch, "test", &cache, &stop).await }
        });
        for _ in 0..3 {
            errors
                .unbounded_send(Err(watcher::Error::NoResourceVersion))
                .unwrap();
            tokio::task::yield_now().await;
            tokio::time::advance(STALE_AFTER / 2).await;
        }
        let resync = tokio::time::timeout(Duration::from_secs(1), events.recv()).await;
        assert!(
            matches!(resync, Ok(Ok(WatchEvent::Resync(s))) if s.completeness == Completeness::Estimated)
        );

        // kube resumed the watch without an event, so only the loop's timer
        // can end the run.
        tokio::time::advance(RECOVERED_AFTER).await;
        let resync = tokio::time::timeout(Duration::from_secs(1), events.recv()).await;
        assert!(
            matches!(resync, Ok(Ok(WatchEvent::Resync(s))) if s.completeness == Completeness::Exact)
        );
        stop.cancel();
        following.await.unwrap();
    }

    /// The clusters of the pools a complete list names, sorted.
    fn complete_list(cache: &SliceCache<PoolIndex>) -> Vec<String> {
        let snapshot = cache.snapshot().unwrap();
        assert_eq!(snapshot.completeness, Completeness::Exact);
        let mut clusters: Vec<String> = snapshot
            .items
            .into_iter()
            .map(|pool| pool.key.cluster_id().to_owned())
            .collect();
        clusters.sort();
        clusters
    }

    #[tokio::test(start_paused = true)]
    async fn a_pool_that_leaves_stays_listed_for_a_while() {
        let cache = cache();
        let west = || slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)]);
        let ohio = || slice("ohio", "mocker", "d3e4f", &[("10.42.0.1", true)]);
        sync(&cache, vec![west(), ohio()]);
        tokio::time::advance(REMOVAL_HOLD).await;
        assert_eq!(complete_list(&cache), ["ohio", "west"]);

        // An MCS implementation drops a healthy cluster's import for a while,
        // as when its registry restarts. Complete lists keep the pool, so it
        // keeps its traffic, while other pools' changes still reach readers.
        cache.apply(watcher::Event::Delete(ohio()));
        assert!(listing(&cache, &key("ohio", "mocker")).is_none());
        assert_eq!(complete_list(&cache), ["ohio", "west"]);
        tokio::time::advance(REMOVAL_HOLD / 2).await;
        cache.apply(watcher::Event::Apply(ohio()));
        tokio::time::advance(REMOVAL_HOLD).await;
        cache.recheck();
        assert_eq!(complete_list(&cache), ["ohio", "west"]);

        // A pool that stays gone leaves once its hold runs out.
        cache.apply(watcher::Event::Delete(ohio()));
        tokio::time::advance(REMOVAL_HOLD / 2).await;
        assert_eq!(complete_list(&cache), ["ohio", "west"]);
        tokio::time::advance(REMOVAL_HOLD / 2).await;
        assert_eq!(complete_list(&cache), ["west"]);

        // So does one that a relist no longer lists.
        sync(&cache, vec![west(), ohio()]);
        sync(&cache, vec![west()]);
        assert_eq!(complete_list(&cache), ["ohio", "west"]);
        tokio::time::advance(REMOVAL_HOLD).await;
        assert_eq!(complete_list(&cache), ["west"]);
    }

    #[tokio::test(start_paused = true)]
    async fn a_pool_whose_slices_go_one_at_a_time_is_held_as_it_was_before() {
        // An MCS implementation that drops a cluster's imports deletes their
        // slices one at a time. A pool that leaves within a minute of the
        // first deletion is held, for a minute, as it was before that
        // deletion: not without frontends, or at its IPv6 ones.
        let cache = cache();
        let west = key("west", "mocker");
        let relay = || slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)]);
        let ipv4 = || frontend_pod_slice("f1", "IPv4", &[("frontend-a", "10.43.0.7")]);
        let ipv6 = || frontend_pod_slice("f2", "IPv6", &[("frontend-a", "fd00::7")]);
        sync(&cache, vec![relay(), ipv4(), ipv6()]);
        let before = listing(&cache, &west).expect("live pool");
        let mut next_event = cache.item_events();
        let mut next_frontends = || match next_event() {
            Some(WatchEvent::Upserted(pool)) if pool.key == west => pool.frontends,
            other => panic!("expected the pool, got {other:?}"),
        };

        // While the pool is live, it follows each deletion.
        cache.apply(watcher::Event::Delete(ipv4()));
        assert_eq!(
            next_frontends(),
            [Url::parse("http://[fd00::7]:8000/").unwrap()]
        );
        tokio::time::advance(REMOVAL_HOLD / 4).await;
        cache.apply(watcher::Event::Delete(ipv6()));
        assert!(next_frontends().is_empty());
        tokio::time::advance(REMOVAL_HOLD / 4).await;

        // When it leaves, watchers learn it as it was before, for a minute
        // from then.
        cache.apply(watcher::Event::Delete(relay()));
        let left = tokio::time::Instant::now();
        assert_eq!(next_frontends(), before.frontends);
        assert_eq!(cache.pin_count(), 0);
        tokio::time::advance(REMOVAL_HOLD / 2).await;
        cache.recheck();
        assert_eq!(cache.snapshot().unwrap().items, [before]);
        assert_eq!(cache.next_recheck(), Some(left + REMOVAL_HOLD));
        tokio::time::advance(REMOVAL_HOLD / 2).await;
        cache.recheck();
        assert!(matches!(next_event(), Some(WatchEvent::Removed(k)) if k == west));
        assert!(cache.snapshot().unwrap().items.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn a_pool_that_leaves_as_watchers_know_it_sends_no_update() {
        // An IPv4 frontend slice without Ready endpoints leaves no frontends
        // listed, as does no frontend slice: the pool leaves as it was before
        // the first deletion.
        let cache = cache();
        let relay = || slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)]);
        let ipv4 = || frontend_slice("west", "mocker", &[("10.43.0.7", false)]);
        let ipv6 = || frontend_pod_slice("f2", "IPv6", &[("frontend-a", "fd00::7")]);
        sync(&cache, vec![relay(), ipv4(), ipv6()]);
        let before = listing(&cache, &key("west", "mocker")).expect("live pool");
        assert!(before.frontends.is_empty());
        cache.apply(watcher::Event::Delete(ipv4()));
        cache.apply(watcher::Event::Delete(ipv6()));
        let mut next_event = cache.item_events();
        cache.apply(watcher::Event::Delete(relay()));
        assert!(next_event().is_none());
        assert_eq!(cache.snapshot().unwrap().items, [before]);
    }

    #[tokio::test(start_paused = true)]
    async fn only_deletions_within_the_hold_pin_a_pool() {
        let pool = key("west", "mocker");
        let relay =
            |suffix: &str, address: &str| slice("west", "mocker", suffix, &[(address, true)]);
        let frontend = || frontend_slice("west", "mocker", &[("10.43.0.2", true)]);
        // A live pool with these Relay slices whose frontend slice was just
        // deleted, and the pool as it was before.
        let started = |relays: &[(&str, &str)]| {
            let cache = cache();
            let mut slices: Vec<EndpointSlice> = relays
                .iter()
                .map(|&(suffix, address)| relay(suffix, address))
                .collect();
            slices.push(frontend());
            sync(&cache, slices);
            let before = listing(&cache, &pool).expect("live pool");
            cache.apply(watcher::Event::Delete(frontend()));
            (cache, before)
        };
        let current = |cache: &SliceCache<PoolIndex>| listing(cache, &pool).expect("live pool");
        let held = |cache: &SliceCache<PoolIndex>| match cache.snapshot().unwrap().items.as_slice()
        {
            [held] => held.clone(),
            items => panic!("expected one pool, got {items:?}"),
        };

        // A relist that no longer lists the pool counts as a deletion.
        let (cache, before) = started(&[("a1b2c", "10.43.0.1")]);
        sync(&cache, Vec::new());
        assert_eq!(held(&cache), before);
        assert_eq!(cache.pin_count(), 0);

        // One that lists it unpins it, as the pool may have changed.
        let (cache, _) = started(&[("a1b2c", "10.43.0.1")]);
        let moved = frontend_slice("west", "mocker", &[("10.43.0.9", true)]);
        sync(&cache, vec![relay("a1b2c", "10.43.0.1"), moved]);
        let relisted = current(&cache);
        cache.apply(watcher::Event::Delete(relay("a1b2c", "10.43.0.1")));
        assert_eq!(held(&cache), relisted);

        // A slice update that changes the pool unpins it.
        let (cache, _) = started(&[("a1b2c", "10.43.0.1")]);
        cache.apply(watcher::Event::Apply(relay("a1b2c", "10.43.0.3")));
        let updated = current(&cache);
        cache.apply(watcher::Event::Delete(relay("a1b2c", "10.43.0.3")));
        assert_eq!(held(&cache), updated);

        // So does one that removes it.
        let (cache, _) = started(&[("a1b2c", "10.43.0.1")]);
        let live = current(&cache);
        let unready = slice("west", "mocker", "a1b2c", &[("10.43.0.1", false)]);
        cache.apply(watcher::Event::Apply(unready));
        assert_eq!(held(&cache), live);

        // A pin lasts as long as the hold.
        let (cache, _) = started(&[("a1b2c", "10.43.0.1")]);
        tokio::time::advance(REMOVAL_HOLD).await;
        let live = current(&cache);
        cache.apply(watcher::Event::Delete(relay("a1b2c", "10.43.0.1")));
        assert_eq!(held(&cache), live);

        // A deletion after that pins the pool again.
        let (cache, _) = started(&[("a1b2c", "10.43.0.1"), ("d3e4f", "10.43.0.4")]);
        tokio::time::advance(REMOVAL_HOLD).await;
        let live = current(&cache);
        cache.apply(watcher::Event::Delete(relay("d3e4f", "10.43.0.4")));
        cache.apply(watcher::Event::Delete(relay("a1b2c", "10.43.0.1")));
        assert_eq!(held(&cache), live);
    }

    #[tokio::test(start_paused = true)]
    async fn a_list_is_partial_for_a_while_after_it_empties_or_refills() {
        // An MCS implementation that dropped every import, as during an outage
        // of its store, looks the same as no pools at all, and it imports them
        // again one by one. It may also still be importing when this replica
        // starts. After the hold, an empty list is complete.
        let cache = cache();
        let west = || slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)]);
        let ohio = || slice("ohio", "mocker", "d3e4f", &[("10.42.0.1", true)]);
        sync(&cache, vec![west()]);
        assert_eq!(completeness(&cache), Completeness::Estimated);
        cache.apply(watcher::Event::Apply(ohio()));
        tokio::time::advance(REMOVAL_HOLD).await;
        assert_eq!(complete_list(&cache), ["ohio", "west"]);

        // Every import goes away. The list is partial for the hold, and then
        // complete and empty, so routers drop the pools that are gone.
        cache.apply(watcher::Event::Delete(west()));
        cache.apply(watcher::Event::Delete(ohio()));
        assert_eq!(completeness(&cache), Completeness::Estimated);
        tokio::time::advance(REMOVAL_HOLD / 2).await;
        cache.recheck();
        assert_eq!(completeness(&cache), Completeness::Estimated);
        tokio::time::advance(REMOVAL_HOLD / 2).await;
        cache.recheck();
        assert!(complete_list(&cache).is_empty());

        // The first import back does not make a complete list of one pool.
        cache.apply(watcher::Event::Apply(west()));
        assert_eq!(completeness(&cache), Completeness::Estimated);
        tokio::time::advance(REMOVAL_HOLD / 2).await;
        cache.apply(watcher::Event::Apply(ohio()));
        assert_eq!(completeness(&cache), Completeness::Estimated);
        tokio::time::advance(REMOVAL_HOLD / 2).await;
        assert_eq!(complete_list(&cache), ["ohio", "west"]);
    }

    #[tokio::test(start_paused = true)]
    async fn the_watch_completes_a_list_that_stays_empty() {
        // No watch event comes, so only the loop's timer can end the hold of
        // a first sync that found no pools.
        let cache = cache();
        sync(&cache, Vec::new());
        assert_eq!(completeness(&cache), Completeness::Estimated);
        let mut events = cache.events.subscribe();
        let (_slices, watch) = futures::channel::mpsc::unbounded();
        let stop = CancellationToken::new();
        let following = tokio::spawn({
            let (cache, stop) = (Arc::clone(&cache), stop.clone());
            async move { follow(watch, "test", &cache, &stop).await }
        });
        tokio::time::advance(REMOVAL_HOLD).await;
        let resync = tokio::time::timeout(Duration::from_secs(1), events.recv()).await;
        let Ok(Ok(WatchEvent::Resync(snapshot))) = resync else {
            panic!("expected Resync");
        };
        assert_eq!(snapshot.completeness, Completeness::Exact);
        assert!(snapshot.items.is_empty());
        stop.cancel();
        following.await.unwrap();
    }

    #[tokio::test]
    async fn watchers_get_a_resync_once_a_signal_comes() {
        // As when Karmada's clusters are first read after watches started, so
        // that watchers can place the pools in their regions.
        let cache = cache();
        sync(
            &cache,
            vec![slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)])],
        );
        let mut events = cache.events.subscribe();
        let (signal, signalled) = tokio::sync::oneshot::channel::<()>();
        cache.resync_after(
            async move {
                let _ = signalled.await;
            },
            CancellationToken::new(),
        );
        // The task runs, but sends nothing before the signal.
        tokio::task::yield_now().await;
        assert!(events.try_recv().is_err());
        signal.send(()).unwrap();
        let resync = tokio::time::timeout(Duration::from_secs(1), events.recv()).await;
        let Ok(Ok(WatchEvent::Resync(snapshot))) = resync else {
            panic!("expected Resync");
        };
        assert_eq!(snapshot.items, cache.snapshot().unwrap().items);
    }

    #[tokio::test(start_paused = true)]
    async fn the_watch_ends_holds_that_run_out() {
        let cache = cache();
        let ohio = slice("ohio", "mocker", "d3e4f", &[("10.42.0.1", true)]);
        let west = slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)]);
        sync(&cache, vec![west, ohio.clone()]);
        let mut events = cache.events.subscribe();
        let (slices, watch) = futures::channel::mpsc::unbounded();
        let stop = CancellationToken::new();
        let following = tokio::spawn({
            let (cache, stop) = (Arc::clone(&cache), stop.clone());
            async move { follow(watch, "test", &cache, &stop).await }
        });
        // No watch event comes, so only the loop's timer can end the first
        // sync's hold.
        tokio::time::advance(REMOVAL_HOLD).await;
        let resync = tokio::time::timeout(Duration::from_secs(1), events.recv()).await;
        assert!(
            matches!(resync, Ok(Ok(WatchEvent::Resync(s))) if s.completeness == Completeness::Exact)
        );

        // A pool that leaves stays listed, so watchers hear nothing until its
        // hold runs out, and then only from the timer.
        slices
            .unbounded_send(Ok(watcher::Event::Delete(ohio)))
            .unwrap();
        while listing(&cache, &key("ohio", "mocker")).is_some() {
            tokio::task::yield_now().await;
        }
        tokio::time::advance(REMOVAL_HOLD / 2).await;
        assert!(events.try_recv().is_err());
        tokio::time::advance(REMOVAL_HOLD / 2).await;
        let removed = tokio::time::timeout(Duration::from_secs(1), events.recv()).await;
        assert!(matches!(removed, Ok(Ok(WatchEvent::Removed(k))) if k == key("ohio", "mocker")));
        assert_eq!(completeness(&cache), Completeness::Exact);
        assert!(events.try_recv().is_err());
        stop.cancel();
        following.await.unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn relist_replaces_everything() {
        let cache = cache();
        sync(
            &cache,
            vec![slice("west", "old", "a1b2c", &[("10.43.0.1", true)])],
        );
        tokio::time::advance(REMOVAL_HOLD).await;
        cache.recheck();
        let mut events = cache.events.subscribe();
        cache.apply(watcher::Event::Init);
        cache.apply(watcher::Event::InitApply(slice(
            "west",
            "new",
            "d3e4f",
            &[("10.43.0.2", true)],
        )));
        // The old view stays until the relist completes.
        assert!(listing(&cache, &key("west", "old")).is_some());
        cache.apply(watcher::Event::InitDone);
        let WatchEvent::Resync(snapshot) = events.try_recv().unwrap() else {
            panic!("expected Resync");
        };
        // The pool the relist no longer lists stays listed for the hold.
        let mut names: Vec<String> = snapshot
            .items
            .into_iter()
            .map(|listing| listing.key.dgd_name().to_owned())
            .collect();
        names.sort();
        assert_eq!(names, ["new", "old"]);
        assert!(listing(&cache, &key("west", "old")).is_none());
        assert!(events.try_recv().is_err());
        tokio::time::advance(REMOVAL_HOLD).await;
        cache.recheck();
        assert!(matches!(events.try_recv(), Ok(WatchEvent::Removed(k)) if k == key("west", "old")));
        assert!(events.try_recv().is_err());
    }

    #[test]
    fn a_failed_relist_starts_over() {
        let cache = cache();
        sync(&cache, Vec::new());
        // A relist fails after its first slices, as a paged one could.
        cache.apply(watcher::Event::InitApply(slice(
            "west",
            "gone",
            "a1b2c",
            &[("10.43.0.1", true)],
        )));
        cache.failed();
        cache.apply(watcher::Event::InitApply(slice(
            "west",
            "kept",
            "d3e4f",
            &[("10.43.0.2", true)],
        )));
        cache.apply(watcher::Event::InitDone);
        assert!(listing(&cache, &key("west", "gone")).is_none());
        assert!(listing(&cache, &key("west", "kept")).is_some());
    }

    #[tokio::test(start_paused = true)]
    async fn watch_starts_with_added_then_resync() {
        let cache = cache();
        let cancel = CancellationToken::new();
        let mut stream = cache.subscribe(cancel.clone(), CancellationToken::new());
        // Polled once, so it subscribes before the first list completes.
        assert!(stream.next().now_or_never().is_none());
        sync(
            &cache,
            vec![slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)])],
        );
        assert!(matches!(
            stream.next().await,
            Some(Ok(WatchEvent::Upserted(_)))
        ));
        assert!(
            matches!(stream.next().await, Some(Ok(WatchEvent::Resync(s))) if s.items.len() == 1)
        );
        cache.apply(watcher::Event::Delete(slice(
            "west",
            "mocker",
            "a1b2c",
            &[],
        )));
        // The pool stays listed for the hold.
        tokio::time::advance(REMOVAL_HOLD).await;
        cache.recheck();
        assert!(matches!(
            stream.next().await,
            Some(Ok(WatchEvent::Removed(_)))
        ));
        cancel.cancel();
        assert!(stream.next().await.is_none());
    }

    #[tokio::test]
    async fn late_subscriber_gets_the_current_pools() {
        let cache = cache();
        sync(
            &cache,
            vec![slice("west", "mocker", "a1b2c", &[("10.43.0.1", true)])],
        );
        let mut stream = cache.subscribe(CancellationToken::new(), CancellationToken::new());
        assert!(
            matches!(stream.next().await, Some(Ok(WatchEvent::Upserted(r))) if r.key == key("west", "mocker"))
        );
        assert!(matches!(
            stream.next().await,
            Some(Ok(WatchEvent::Resync(_)))
        ));
    }
}
