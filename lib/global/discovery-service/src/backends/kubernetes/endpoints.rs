// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Router replicas from the EndpointSlices that MCS imports. The Global
//! Discovery Service serves them to PoolRelays as `GET /routers`. Router
//! replicas find each other through the Dynamo runtime, not through this.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::net::{IpAddr, SocketAddr};

use crate::pool_discovery::{
    Directory, DiscoveryError, RouterReplica, RouterReplicaId, Snapshot, WatchStream,
};
use async_trait::async_trait;
use k8s_openapi::api::discovery::v1::EndpointSlice;
use kube::{Api, Client};
use tokio_util::sync::CancellationToken;
use url::Url;

use super::cache::{Change, SliceDirectory, SliceIndex, SliceKey, ready_endpoints, tcp_port};
use super::mcs::{self, Import, MAX_SERVICE_NAME};

/// A Service exported through MCS, such as the Global Router's. It need not
/// be headless: imported slices list every pod, and readers use slices, not
/// DNS.
#[derive(Clone, Debug)]
pub struct ExportedService {
    pub namespace: String,
    pub name: String,
    /// The named port its replicas are reached on, for example the router's
    /// state stream.
    pub port_name: String,
}

impl ExportedService {
    /// Every MCS implementation can import the Service: its name has at most
    /// [`MAX_SERVICE_NAME`] characters.
    pub fn check(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.name.len() <= MAX_SERVICE_NAME,
            "the Service name {:?} has {} characters, and a Service exported through MCS may have \
             at most {MAX_SERVICE_NAME}: some implementations import it as derived-<name>, which \
             must fit in 63",
            self.name,
            self.name.len(),
        );
        Ok(())
    }
}

/// Ready replicas from a Service's imported slices, named
/// `<source cluster>/<pod>`, or `<source cluster>/<address>` when a slice
/// does not name the pod. A replica that leaves stays listed for a minute.
#[derive(Debug)]
pub struct McsReplicaDirectory(SliceDirectory<ReplicaIndex>);

impl McsReplicaDirectory {
    /// The Service's slices as MCS imports them into the cluster `client`
    /// reaches. The client's connect and read timeouts should add up to under
    /// 90 s, so a server that stops answering shows up as failures. Fails for
    /// a Service that not every MCS implementation can import.
    pub fn new(client: Client, service: &ExportedService) -> anyhow::Result<Self> {
        service.check()?;
        Ok(Self(SliceDirectory::new(
            Api::namespaced(client, &service.namespace),
            mcs::IMPORTED_SELECTOR.to_owned(),
            format!("router Service {}/{}", service.namespace, service.name),
            ReplicaNaming {
                service: service.name.clone(),
                port_name: service.port_name.clone(),
            },
        )))
    }
}

#[async_trait]
impl Directory<RouterReplica, RouterReplicaId> for McsReplicaDirectory {
    async fn list(&self) -> Result<Snapshot<RouterReplica>, DiscoveryError> {
        self.0.list().await
    }

    async fn list_and_watch(
        &self,
        cancel_token: Option<CancellationToken>,
    ) -> Result<WatchStream<RouterReplica, RouterReplicaId>, DiscoveryError> {
        self.0.list_and_watch(cancel_token).await
    }
}

/// Turns one imported slice into replicas.
struct ReplicaNaming {
    service: String,
    port_name: String,
}

impl ReplicaNaming {
    /// Ready endpoints only. The URL comes from the endpoint's address and
    /// the named port, formatted through `SocketAddr` so IPv6 gets brackets.
    /// Per-pod DNS names are not used: they exist only for pods with
    /// hostnames. `None` for a slice of another Service, a slice whose source
    /// cluster is unknown, or one without the named port.
    fn replicas(&self, slice: &EndpointSlice) -> Option<Vec<RouterReplica>> {
        let import = Import::from_slice(slice).filter(|import| import.service == self.service)?;
        let Some(cluster) = import.cluster else {
            mcs::warn_unknown_cluster(slice, &self.service);
            return None;
        };
        let Some(port) = tcp_port(slice, &self.port_name) else {
            // The slice is the router Service's, so the name is misconfigured.
            tracing::warn!(
                slice = slice.metadata.name.as_deref().unwrap_or_default(),
                port_name = %self.port_name,
                "router EndpointSlice has no TCP port of that name; its replicas are not listed"
            );
            return None;
        };
        let replicas = ready_endpoints(slice)
            .filter_map(|endpoint| {
                // An endpoint's addresses are interchangeable, so the first is
                // enough.
                let address: IpAddr = endpoint.addresses.first()?.parse().ok()?;
                let url = Url::parse(&format!("http://{}", SocketAddr::new(address, port))).ok()?;
                let name = endpoint
                    .target_ref
                    .as_ref()
                    .and_then(|target| target.name.clone())
                    .unwrap_or_else(|| address.to_string());
                Some(RouterReplica {
                    replica: RouterReplicaId(format!("{cluster}/{name}")),
                    url,
                })
            })
            .collect();
        Some(replicas)
    }
}

#[derive(Default)]
struct ReplicaIndex {
    /// The replicas each slice lists.
    slices: HashMap<SliceKey, Vec<RouterReplica>>,
    /// Every listed replica, with the slices that list it.
    replicas: HashMap<RouterReplicaId, BTreeMap<SliceKey, RouterReplica>>,
}

impl ReplicaIndex {
    fn served(&self, id: &RouterReplicaId) -> Option<&RouterReplica> {
        served_from(self.replicas.get(id)?)
    }
}

/// A replica in several slices is served at its IPv4 address if it has one,
/// as on a dual-stack cluster, so its URL does not depend on how the slices
/// are named. Otherwise from the first slice in key order.
fn served_from(listed: &BTreeMap<SliceKey, RouterReplica>) -> Option<&RouterReplica> {
    listed
        .values()
        .find(|endpoint| matches!(endpoint.url.host(), Some(url::Host::Ipv4(_))))
        .or_else(|| listed.values().next())
}

impl SliceIndex for ReplicaIndex {
    type Item = RouterReplica;
    type Key = RouterReplicaId;
    type Rules = ReplicaNaming;
    type Entry = Vec<RouterReplica>;

    fn entry(naming: &ReplicaNaming, slice: &EndpointSlice) -> Option<Vec<RouterReplica>> {
        naming.replicas(slice)
    }

    fn key(replica: &RouterReplica) -> &RouterReplicaId {
        &replica.replica
    }

    /// Touches only the replicas this slice lists now or listed before.
    fn upsert(
        &mut self,
        _naming: &ReplicaNaming,
        key: SliceKey,
        entry: Option<Vec<RouterReplica>>,
    ) -> Vec<Change<RouterReplica>> {
        let old = self.slices.remove(&key).unwrap_or_default();
        let new = entry.unwrap_or_default();
        let touched: HashSet<RouterReplicaId> = old
            .iter()
            .chain(&new)
            .map(|endpoint| endpoint.replica.clone())
            .collect();
        let before: Vec<(RouterReplicaId, Option<RouterReplica>)> = touched
            .into_iter()
            .map(|id| {
                let served = self.served(&id).cloned();
                (id, served)
            })
            .collect();
        for endpoint in &old {
            if let Some(listed) = self.replicas.get_mut(&endpoint.replica) {
                listed.remove(&key);
                if listed.is_empty() {
                    self.replicas.remove(&endpoint.replica);
                }
            }
        }
        for endpoint in &new {
            self.replicas
                .entry(endpoint.replica.clone())
                .or_default()
                .insert(key.clone(), endpoint.clone());
        }
        if !new.is_empty() {
            self.slices.insert(key, new);
        }
        before
            .into_iter()
            .filter_map(|(id, before)| match (before, self.served(&id)) {
                (Some(before), None) => Some(Change::Removed(before)),
                (before, Some(after)) if before.as_ref() != Some(after) => Some(Change::Upserted {
                    before,
                    after: after.clone(),
                }),
                _ => None,
            })
            .collect()
    }

    /// A relist: every slice at once. Rebuilds every replica; the cache
    /// publishes one `Resync` instead of per-replica events.
    fn replace(
        &mut self,
        _naming: &ReplicaNaming,
        entries: HashMap<SliceKey, Vec<RouterReplica>>,
    ) -> Vec<RouterReplica> {
        let before = std::mem::take(&mut self.replicas);
        for (key, endpoints) in &entries {
            for endpoint in endpoints {
                self.replicas
                    .entry(endpoint.replica.clone())
                    .or_default()
                    .insert(key.clone(), endpoint.clone());
            }
        }
        self.slices = entries
            .into_iter()
            .filter(|(_, endpoints)| !endpoints.is_empty())
            .collect();
        before
            .into_iter()
            .filter(|(id, _)| !self.replicas.contains_key(id))
            .filter_map(|(_, listed)| served_from(&listed).cloned())
            .collect()
    }

    fn items(&self) -> Vec<RouterReplica> {
        self.replicas
            .values()
            .filter_map(served_from)
            .cloned()
            .collect()
    }

    fn contains(&self, id: &RouterReplicaId) -> bool {
        self.replicas.contains_key(id)
    }

    fn is_empty(&self) -> bool {
        self.replicas.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use futures::StreamExt;
    use k8s_openapi::api::core::v1::ObjectReference;
    use k8s_openapi::api::discovery::v1::{Endpoint, EndpointConditions, EndpointPort};
    use k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta;
    use kube::runtime::watcher;

    use super::super::cache::{REMOVAL_HOLD, SliceCache};
    use super::super::fake_api;
    use super::super::mcs::karmada::SLICE_MANAGER;
    use super::super::mcs::{
        IMPORTED_SELECTOR, KUBERNETES_SERVICE_NAME_LABEL, MANAGED_BY_LABEL, SERVICE_NAME_LABEL,
        SOURCE_CLUSTER_LABEL,
    };
    use super::*;
    use crate::pool_discovery::{Completeness, WatchEvent};

    const ROUTER: &str = "global-router";

    fn naming() -> ReplicaNaming {
        ReplicaNaming {
            service: ROUTER.to_owned(),
            port_name: "state".to_owned(),
        }
    }

    fn router_service(name: String) -> ExportedService {
        ExportedService {
            namespace: "dynamo".to_owned(),
            name,
            port_name: "state".to_owned(),
        }
    }

    /// Like [`slice`], with the standard MCS labels instead of Karmada's
    /// names.
    fn standard_slice(
        cluster: &str,
        suffix: &str,
        endpoints: &[(&str, Option<bool>, Option<&str>)],
    ) -> EndpointSlice {
        let mut slice = slice(cluster, suffix, endpoints);
        slice.metadata.name = Some(format!("{ROUTER}-{suffix}"));
        slice.metadata.labels = Some(BTreeMap::from([
            (SOURCE_CLUSTER_LABEL.to_owned(), cluster.to_owned()),
            (SERVICE_NAME_LABEL.to_owned(), ROUTER.to_owned()),
        ]));
        slice
    }

    #[tokio::test]
    async fn one_directory_lists_routers_from_every_naming_scheme() {
        // Named the Karmada way, from `ohio`, and the standard way, from
        // `west`; another Service's slice; Karmada's names on a slice that
        // another controller manages, which is no import; and the standard
        // labels on a slice of Kubernetes' own controller, which the selector
        // leaves out.
        let mut other_service = standard_slice("west", "g5h6i", &[("10.43.0.6", Some(true), None)]);
        other_service
            .metadata
            .labels
            .as_mut()
            .unwrap()
            .insert(SERVICE_NAME_LABEL.to_owned(), "echo".to_owned());
        let mut unrelated = slice("north", "j7k8l", &[("10.44.0.5", Some(true), None)]);
        unrelated.metadata.labels.as_mut().unwrap().insert(
            MANAGED_BY_LABEL.to_owned(),
            "endpointslice-controller.example.com".to_owned(),
        );
        let mut native = standard_slice(
            "east",
            "m9n0p",
            &[("10.45.0.5", Some(true), Some("global-router-0"))],
        );
        native.metadata.labels.as_mut().unwrap().insert(
            MANAGED_BY_LABEL.to_owned(),
            "endpointslice-controller.k8s.io".to_owned(),
        );
        let slices = [
            slice(
                "ohio",
                "a1b2c",
                &[("10.42.0.5", Some(true), Some("global-router-0"))],
            ),
            standard_slice(
                "west",
                "d3e4f",
                &[("10.43.0.5", Some(true), Some("global-router-0"))],
            ),
            other_service,
            unrelated,
            native,
        ];
        // The fake API applies the directory's selector, so a selector for
        // one naming scheme would leave the other's router out.
        let (client, requests) = fake_api::serve(&slices).await;
        let routers = McsReplicaDirectory::new(client, &router_service(ROUTER.to_owned())).unwrap();
        let expected = [
            (
                "ohio/global-router-0".to_owned(),
                "http://10.42.0.5:50051/".to_owned(),
            ),
            (
                "west/global-router-0".to_owned(),
                "http://10.43.0.5:50051/".to_owned(),
            ),
        ];
        assert_eq!(replicas_of(routers.list().await.unwrap()), expected);
        let mut watch = routers.list_and_watch(None).await.unwrap();
        let watched = loop {
            match watch.next().await {
                Some(Ok(WatchEvent::Upserted(_))) => {}
                Some(Ok(WatchEvent::Resync(snapshot))) => break replicas_of(snapshot),
                other => panic!("expected the routers, got {other:?}"),
            }
        };
        assert_eq!(watched, expected);

        // Every request was for the Service's namespace, under one selector.
        let requests = requests.lock().unwrap().clone();
        assert!(requests.len() >= 2, "{requests:?}");
        for (path, selector) in requests {
            assert_eq!(
                path,
                "/apis/discovery.k8s.io/v1/namespaces/dynamo/endpointslices"
            );
            assert_eq!(selector, IMPORTED_SELECTOR);
        }
    }

    #[tokio::test]
    async fn a_router_service_that_not_every_implementation_imports_is_refused() {
        // Never asked: the directory lists nothing until first used.
        let client =
            Client::try_from(kube::Config::new("http://127.0.0.1:1".parse().unwrap())).unwrap();
        let longest = router_service("r".repeat(MAX_SERVICE_NAME));
        assert!(McsReplicaDirectory::new(client.clone(), &longest).is_ok());
        let longer = router_service("r".repeat(MAX_SERVICE_NAME + 1));
        let error = McsReplicaDirectory::new(client, &longer).unwrap_err();
        assert!(error.to_string().contains("at most 55"), "{error}");
    }

    /// A Karmada-imported slice of the router Service from `cluster`, with
    /// endpoints as (address, Ready, pod).
    fn slice(
        cluster: &str,
        suffix: &str,
        endpoints: &[(&str, Option<bool>, Option<&str>)],
    ) -> EndpointSlice {
        EndpointSlice {
            address_type: "IPv4".to_owned(),
            metadata: ObjectMeta {
                name: Some(format!("imported-{cluster}-{ROUTER}-{suffix}")),
                namespace: Some("dynamo".to_owned()),
                labels: Some(BTreeMap::from([
                    (MANAGED_BY_LABEL.to_owned(), SLICE_MANAGER.to_owned()),
                    (
                        KUBERNETES_SERVICE_NAME_LABEL.to_owned(),
                        format!("derived-{ROUTER}"),
                    ),
                ])),
                ..Default::default()
            },
            ports: Some(vec![EndpointPort {
                name: Some("state".to_owned()),
                port: Some(50051),
                ..Default::default()
            }]),
            endpoints: endpoints
                .iter()
                .map(|(address, ready, pod)| Endpoint {
                    addresses: vec![(*address).to_owned()],
                    conditions: Some(EndpointConditions {
                        ready: *ready,
                        ..Default::default()
                    }),
                    target_ref: pod.map(|pod| ObjectReference {
                        kind: Some("Pod".to_owned()),
                        name: Some(pod.to_owned()),
                        ..Default::default()
                    }),
                    ..Default::default()
                })
                .collect(),
        }
    }

    fn cache() -> Arc<SliceCache<ReplicaIndex>> {
        Arc::new(SliceCache::new(naming()))
    }

    fn sync(cache: &SliceCache<ReplicaIndex>, slices: Vec<EndpointSlice>) {
        cache.apply(watcher::Event::Init);
        for slice in slices {
            cache.apply(watcher::Event::InitApply(slice));
        }
        cache.apply(watcher::Event::InitDone);
    }

    fn id(name: &str) -> RouterReplicaId {
        RouterReplicaId(name.to_owned())
    }

    /// Listed replicas as (id, URL), sorted.
    fn replicas_of(listed: Snapshot<RouterReplica>) -> Vec<(String, String)> {
        let mut replicas: Vec<(String, String)> = listed
            .items
            .into_iter()
            .map(|endpoint| (endpoint.replica.0, endpoint.url.to_string()))
            .collect();
        replicas.sort();
        replicas
    }

    /// Served replicas as (id, URL), sorted.
    fn served(cache: &SliceCache<ReplicaIndex>) -> Vec<(String, String)> {
        replicas_of(cache.snapshot().expect("synced"))
    }

    #[test]
    fn ready_endpoints_become_replicas() {
        let cache = cache();
        sync(
            &cache,
            vec![slice(
                "ohio",
                "a1b2c",
                &[
                    ("10.42.0.5", Some(true), Some("global-router-0")),
                    // The EndpointSlice API reads a missing `ready` as ready.
                    ("10.42.0.6", None, None),
                    ("10.42.0.7", Some(false), Some("global-router-2")),
                ],
            )],
        );
        assert_eq!(
            served(&cache),
            [
                (
                    "ohio/10.42.0.6".to_owned(),
                    "http://10.42.0.6:50051/".to_owned()
                ),
                (
                    "ohio/global-router-0".to_owned(),
                    "http://10.42.0.5:50051/".to_owned()
                ),
            ]
        );
    }

    #[test]
    fn brackets_ipv6_addresses() {
        let cache = cache();
        let mut ipv6 = slice(
            "ohio",
            "a1b2c",
            &[("fd00::5", Some(true), Some("global-router-0"))],
        );
        ipv6.address_type = "IPv6".to_owned();
        sync(&cache, vec![ipv6]);
        assert_eq!(
            served(&cache),
            [(
                "ohio/global-router-0".to_owned(),
                "http://[fd00::5]:50051/".to_owned()
            )]
        );
    }

    #[test]
    fn skips_slices_without_the_port_or_of_another_service() {
        let mut no_port = slice("ohio", "a1b2c", &[("10.42.0.5", Some(true), None)]);
        no_port.ports = Some(Vec::new());
        let mut other = slice("ohio", "d3e4f", &[("10.42.0.6", Some(true), None)]);
        other.metadata.labels.as_mut().unwrap().insert(
            KUBERNETES_SERVICE_NAME_LABEL.to_owned(),
            "derived-echo".to_owned(),
        );
        // Only the named TCP port counts, and not port 0.
        let mut udp = slice("ohio", "g5h6i", &[("10.42.0.7", Some(true), None)]);
        udp.ports.as_mut().unwrap()[0].protocol = Some("UDP".to_owned());
        let mut zero = slice("ohio", "j7k8l", &[("10.42.0.8", Some(true), None)]);
        zero.ports.as_mut().unwrap()[0].port = Some(0);
        let cache = cache();
        sync(&cache, vec![no_port, other, udp, zero]);
        assert!(served(&cache).is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn changes_publish_added_and_removed() {
        let cache = cache();
        sync(&cache, Vec::new());
        let mut next_event = cache.item_events();
        let router = |address, ready| {
            slice(
                "ohio",
                "a1b2c",
                &[(address, Some(ready), Some("global-router-0"))],
            )
        };

        cache.apply(watcher::Event::Apply(router("10.42.0.5", true)));
        assert!(
            matches!(next_event().unwrap(), WatchEvent::Upserted(e) if e.replica == id("ohio/global-router-0"))
        );
        cache.apply(watcher::Event::Apply(router("10.42.0.5", true)));
        assert!(next_event().is_none());
        // The pod moves to a new address: the replica changes.
        cache.apply(watcher::Event::Apply(router("10.42.0.9", true)));
        assert!(
            matches!(next_event().unwrap(), WatchEvent::Upserted(e) if e.url.as_str() == "http://10.42.0.9:50051/")
        );
        // It stops being Ready. It stays listed for the hold, and watchers
        // learn it left only then.
        cache.apply(watcher::Event::Apply(router("10.42.0.9", false)));
        assert!(cache.read().index.replicas.is_empty());
        assert!(next_event().is_none());
        assert_eq!(served(&cache).len(), 1);
        tokio::time::advance(REMOVAL_HOLD).await;
        cache.recheck();
        assert!(
            matches!(next_event().unwrap(), WatchEvent::Removed(r) if r == id("ohio/global-router-0"))
        );
        assert!(served(&cache).is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn a_router_list_is_partial_for_a_while_after_it_empties_or_refills() {
        // PoolRelays keep the routers they know while the list is partial, so
        // an MCS implementation that drops imports for a while, and imports
        // them again one by one, cuts no stream. After the hold, an empty list
        // is complete, so PoolRelays stop dialing routers that scaled to zero.
        let complete = |cache: &SliceCache<ReplicaIndex>| {
            cache.snapshot().unwrap().completeness == Completeness::Exact
        };
        let router = || {
            slice(
                "ohio",
                "a1b2c",
                &[("10.42.0.5", Some(true), Some("global-router-0"))],
            )
        };
        let cache = cache();
        sync(&cache, Vec::new());
        assert!(!complete(&cache));
        cache.apply(watcher::Event::Apply(router()));
        assert!(!complete(&cache));
        tokio::time::advance(REMOVAL_HOLD).await;
        assert!(complete(&cache));

        // The last router leaves.
        cache.apply(watcher::Event::Delete(router()));
        assert!(!complete(&cache));
        tokio::time::advance(REMOVAL_HOLD).await;
        cache.recheck();
        assert!(complete(&cache));
        assert!(served(&cache).is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn a_replica_that_leaves_stays_listed_for_a_while() {
        let cache = cache();
        let two = [
            ("10.42.0.5", Some(true), Some("global-router-0")),
            ("10.42.0.6", Some(true), Some("global-router-1")),
        ];
        sync(&cache, vec![slice("ohio", "a1b2c", &two)]);
        tokio::time::advance(REMOVAL_HOLD).await;
        let complete_list = |cache: &SliceCache<ReplicaIndex>| {
            let snapshot = cache.snapshot().unwrap();
            assert_eq!(snapshot.completeness, Completeness::Exact);
            served(cache)
                .into_iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>()
        };
        // The list stays complete and keeps the replica that left, so
        // PoolRelays keep their streams to it for the hold.
        cache.apply(watcher::Event::Apply(slice("ohio", "a1b2c", &two[..1])));
        assert_eq!(
            complete_list(&cache),
            ["ohio/global-router-0", "ohio/global-router-1"]
        );
        tokio::time::advance(REMOVAL_HOLD).await;
        assert_eq!(complete_list(&cache), ["ohio/global-router-0"]);
    }

    #[tokio::test(start_paused = true)]
    async fn replica_in_two_slices_stays_until_both_drop_it() {
        let cache = cache();
        let first = slice(
            "ohio",
            "a1b2c",
            &[("10.42.0.5", Some(true), Some("global-router-0"))],
        );
        let second = slice(
            "ohio",
            "d3e4f",
            &[("10.42.0.5", Some(true), Some("global-router-0"))],
        );
        sync(&cache, vec![first.clone(), second]);
        assert_eq!(served(&cache).len(), 1);
        let mut events = cache.events.subscribe();
        let listed = |cache: &SliceCache<ReplicaIndex>| {
            cache.read().index.contains(&id("ohio/global-router-0"))
        };
        cache.apply(watcher::Event::Delete(first));
        assert!(events.try_recv().is_err());
        assert!(listed(&cache));
        cache.apply(watcher::Event::Delete(slice("ohio", "d3e4f", &[])));
        assert!(!listed(&cache));
        tokio::time::advance(REMOVAL_HOLD).await;
        cache.recheck();
        assert!(matches!(events.try_recv().unwrap(), WatchEvent::Removed(_)));
        assert!(served(&cache).is_empty());
    }

    #[test]
    fn a_dual_stack_replica_is_served_at_its_ipv4_address() {
        let cache = cache();
        // The IPv6 slice's name sorts first.
        let mut ipv6 = slice(
            "ohio",
            "a1b2c",
            &[("fd00::5", Some(true), Some("global-router-0"))],
        );
        ipv6.address_type = "IPv6".to_owned();
        let ipv4 = slice(
            "ohio",
            "d3e4f",
            &[("10.42.0.5", Some(true), Some("global-router-0"))],
        );
        sync(&cache, vec![ipv6, ipv4]);
        assert_eq!(
            served(&cache),
            [(
                "ohio/global-router-0".to_owned(),
                "http://10.42.0.5:50051/".to_owned()
            )]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_dual_stack_replica_that_leaves_is_held_at_its_ipv4_address() {
        // MCS deletes the IPv4 slice first. The live replica moves to its
        // IPv6 address, but once it leaves, it is held at its IPv4 one.
        let cache = cache();
        let mut ipv6 = slice(
            "ohio",
            "a1b2c",
            &[("fd00::5", Some(true), Some("global-router-0"))],
        );
        ipv6.address_type = "IPv6".to_owned();
        let ipv4 = slice(
            "ohio",
            "d3e4f",
            &[("10.42.0.5", Some(true), Some("global-router-0"))],
        );
        sync(&cache, vec![ipv6.clone(), ipv4.clone()]);
        let mut next_url = {
            let mut next_event = cache.item_events();
            move || match next_event() {
                Some(WatchEvent::Upserted(replica)) => replica.url.to_string(),
                other => panic!("expected the replica, got {other:?}"),
            }
        };
        let held = [(
            "ohio/global-router-0".to_owned(),
            "http://10.42.0.5:50051/".to_owned(),
        )];

        cache.apply(watcher::Event::Delete(ipv4));
        assert_eq!(next_url(), "http://[fd00::5]:50051/");
        cache.apply(watcher::Event::Delete(ipv6));
        assert_eq!(next_url(), "http://10.42.0.5:50051/");
        assert_eq!(served(&cache), held);
        tokio::time::advance(REMOVAL_HOLD).await;
        assert!(served(&cache).is_empty());
    }

    #[test]
    fn replicas_from_two_clusters_keep_their_names_apart() {
        let cache = cache();
        sync(
            &cache,
            vec![
                slice(
                    "ohio",
                    "a1b2c",
                    &[("10.42.0.5", Some(true), Some("global-router-0"))],
                ),
                slice(
                    "west",
                    "d3e4f",
                    &[("10.43.0.5", Some(true), Some("global-router-0"))],
                ),
            ],
        );
        let ids: Vec<String> = served(&cache).into_iter().map(|(id, _)| id).collect();
        assert_eq!(ids, ["ohio/global-router-0", "west/global-router-0"]);
    }

    #[tokio::test(start_paused = true)]
    async fn relist_replaces_everything() {
        let cache = cache();
        sync(
            &cache,
            vec![slice(
                "ohio",
                "a1b2c",
                &[("10.42.0.5", Some(true), Some("global-router-0"))],
            )],
        );
        let mut events = cache.events.subscribe();
        sync(
            &cache,
            vec![slice(
                "west",
                "d3e4f",
                &[("10.43.0.5", Some(true), Some("global-router-1"))],
            )],
        );
        let WatchEvent::Resync(snapshot) = events.try_recv().unwrap() else {
            panic!("expected Resync");
        };
        // The replica the relist no longer lists stays listed for the hold.
        let mut ids: Vec<String> = snapshot.items.into_iter().map(|e| e.replica.0).collect();
        ids.sort();
        assert_eq!(ids, ["ohio/global-router-0", "west/global-router-1"]);
        tokio::time::advance(REMOVAL_HOLD).await;
        cache.recheck();
        assert!(
            matches!(events.try_recv().unwrap(), WatchEvent::Removed(r) if r == id("ohio/global-router-0"))
        );
        assert_eq!(
            served(&cache),
            [(
                "west/global-router-1".to_owned(),
                "http://10.43.0.5:50051/".to_owned()
            )]
        );
    }
}
