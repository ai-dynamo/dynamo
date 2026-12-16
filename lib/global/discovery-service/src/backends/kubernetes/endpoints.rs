// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Router replicas for `GET /routers`, which the Global Discovery Service
//! serves to PoolRelays, from the EndpointSlices that MCS imports, and, once
//! an import names this cluster, those here from the router Service's own.
//! Router replicas find each other through the Dynamo runtime, not through
//! this.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use crate::pool_discovery::{
    Completeness, Directory, DiscoveryError, RouterReplica, RouterReplicaId, Snapshot, WatchEvent,
    WatchStream,
};
use async_trait::async_trait;
use futures::StreamExt;
use k8s_openapi::api::discovery::v1::EndpointSlice;
use kube::{Api, Client};
use tokio_util::sync::CancellationToken;
use url::Url;

use super::cache::{
    Change, SliceDirectory, SliceIndex, SliceKey, http_url, ready_endpoints, tcp_port,
};
use super::mcs::{self, ClusterlessImports, Import, MAX_SERVICE_NAME};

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

/// Ready replicas of a Service, named `<cluster>/<pod>`, or
/// `<cluster>/<address>` when a slice does not name the pod, from its
/// imported slices. Once an import shows this cluster's name, those here come
/// from the Service's own slices, which stay current while MCS cannot update
/// its imports. A replica that leaves stays listed for a minute.
#[derive(Debug)]
pub struct McsReplicaDirectory {
    imported: SliceDirectory<ReplicaIndex>,
    local: SliceDirectory<ReplicaIndex>,
    cluster: Arc<LocalCluster>,
}

impl McsReplicaDirectory {
    /// The Service's own slices and its imported slices in the cluster that
    /// `client` reaches. The client's connect and read timeouts should add up
    /// to under 90 s, so a server that stops answering shows up as failures.
    /// Fails for a Service that not every MCS implementation can import.
    pub fn new(client: Client, service: &ExportedService) -> anyhow::Result<Self> {
        service.check()?;
        let slices = Api::namespaced(client, &service.namespace);
        let wanted = format!("router Service {}/{}", service.namespace, service.name);
        let naming = |source| ReplicaNaming {
            service: service.name.clone(),
            port_name: service.port_name.clone(),
            source,
        };
        Ok(Self {
            imported: SliceDirectory::new(
                slices.clone(),
                mcs::imported_selector(),
                wanted.clone(),
                naming(SliceSource::Imported(ClusterlessImports::default())),
            ),
            local: SliceDirectory::new(
                slices,
                mcs::local_selector(&service.name),
                format!("{wanted}, in this cluster"),
                naming(SliceSource::Local),
            ),
            cluster: Arc::default(),
        })
    }
}

#[async_trait]
impl Directory<RouterReplica, RouterReplicaId> for McsReplicaDirectory {
    async fn list(&self) -> Result<Snapshot<RouterReplica>, DiscoveryError> {
        let (imported, local) = tokio::try_join!(self.imported.list(), self.local.list())?;
        Ok(Snapshot {
            items: self.cluster.merge(&imported.items, &local.items),
            completeness: exact_if_both(imported.completeness, local.completeness),
        })
    }

    async fn list_and_watch(
        &self,
        cancel_token: Option<CancellationToken>,
    ) -> Result<WatchStream<RouterReplica, RouterReplicaId>, DiscoveryError> {
        let cancel = cancel_token.unwrap_or_default();
        let imported = self.imported.list_and_watch(Some(cancel.clone())).await?;
        let local = self.local.list_and_watch(Some(cancel)).await?;
        Ok(merged_watch(imported, local, Arc::clone(&self.cluster)))
    }
}

/// `Exact` only when both lists are.
fn exact_if_both(first: Completeness, second: Completeness) -> Completeness {
    if first == Completeness::Exact && second == Completeness::Exact {
        Completeness::Exact
    } else {
        Completeness::Estimated
    }
}

/// This cluster's names in MCS. An imported replica served at the URL of one
/// here is that replica, imported from here: this mode needs pod addresses
/// that are unique across clusters. A name, once learned, is kept, so the
/// imports from here stay out while MCS cannot update them.
#[derive(Debug, Default)]
struct LocalCluster {
    names: Mutex<Names>,
    /// Set once the wait for a first name is logged.
    waiting: AtomicBool,
}

#[derive(Debug, Default)]
struct Names {
    /// Every name learned, kept until the service restarts.
    learned: BTreeSet<String>,
    /// The name the replicas here were last listed under.
    listed_as: Option<String>,
}

impl LocalCluster {
    /// Once this cluster has a name, the replicas here, named as their imports
    /// are now (the first name, sorted, when two implementations import them),
    /// and the imports from other clusters. While no import matches a replica
    /// here, the last name used stays; before any did, the imports alone, so
    /// learning a name renames no replica that PoolRelays already stream to.
    fn merge<'a>(
        &self,
        imported: impl IntoIterator<Item = &'a RouterReplica>,
        local: impl IntoIterator<Item = &'a RouterReplica>,
    ) -> Vec<RouterReplica> {
        let local: Vec<&RouterReplica> = local.into_iter().collect();
        let urls: HashSet<&Url> = local.iter().map(|replica| &replica.url).collect();
        let imported: Vec<(&str, &RouterReplica)> = imported
            .into_iter()
            .filter_map(|replica| Some((source_cluster(replica)?, replica)))
            .collect();
        let matching: BTreeSet<&str> = imported
            .iter()
            .filter(|(_, replica)| urls.contains(&replica.url))
            .map(|(cluster, _)| *cluster)
            .collect();
        let mut names = self.names.lock().unwrap_or_else(PoisonError::into_inner);
        for &cluster in &matching {
            if names.learned.insert(cluster.to_owned()) {
                tracing::info!(
                    cluster,
                    "MCS names this cluster {cluster}: its router replicas are listed from the \
                     router Service's own EndpointSlices, not from their imports"
                );
            }
        }
        if let Some(&first) = matching.first()
            && names.listed_as.as_deref() != Some(first)
            && let Some(before) = names.listed_as.replace(first.to_owned())
        {
            tracing::info!(
                before,
                now = first,
                "the router replicas here are now listed as {first}/<pod>, not {before}/<pod>, \
                 as MCS names their imports"
            );
        }
        let Some(name) = names.listed_as.as_deref() else {
            if !local.is_empty() && !self.waiting.swap(true, Ordering::Relaxed) {
                tracing::info!(
                    "no import names this cluster yet: its router replicas are listed from their \
                     imports until MCS imports one at the address of a router replica here"
                );
            }
            return imported
                .into_iter()
                .map(|(_, replica)| replica.clone())
                .collect();
        };
        local
            .into_iter()
            .map(|replica| RouterReplica {
                replica: RouterReplicaId(format!("{name}/{}", replica.replica.0)),
                url: replica.url.clone(),
            })
            .chain(
                imported
                    .into_iter()
                    .filter(|(cluster, _)| !names.learned.contains(*cluster))
                    .map(|(_, replica)| replica.clone()),
            )
            .collect()
    }
}

/// The cluster an imported replica comes from. [`ReplicaNaming`] names it
/// `<cluster>/<pod>`, and a cluster name has no `/`.
fn source_cluster(replica: &RouterReplica) -> Option<&str> {
    replica
        .replica
        .0
        .split_once('/')
        .map(|(cluster, _)| cluster)
}

/// The merged lists as one watch stream. It starts once both streams have,
/// ends when either does, and turns each of their events into the changes it
/// makes to the merged list. Router replicas number in the tens, so each
/// event merges again.
fn merged_watch(
    imported: WatchStream<RouterReplica, RouterReplicaId>,
    local: WatchStream<RouterReplica, RouterReplicaId>,
    cluster: Arc<LocalCluster>,
) -> WatchStream<RouterReplica, RouterReplicaId> {
    Box::pin(async_stream::stream! {
        let mut events = futures::stream::select(
            imported
                .map(|event| Some((IMPORTED, event)))
                .chain(futures::stream::iter([None])),
            local
                .map(|event| Some((LOCAL, event)))
                .chain(futures::stream::iter([None])),
        );
        let mut lists = [Listed::default(), Listed::default()];
        let mut shown: Option<HashMap<RouterReplicaId, RouterReplica>> = None;
        while let Some(Some((side, event))) = events.next().await {
            let event = match event {
                Ok(event) => event,
                Err(error) => {
                    yield Err(error);
                    continue;
                }
            };
            let resync = lists[side].apply(event);
            let [imported, local] = &lists;
            let (Some(first), Some(second)) = (imported.completeness, local.completeness) else {
                continue;
            };
            let merged: HashMap<RouterReplicaId, RouterReplica> = cluster
                .merge(imported.items.values(), local.items.values())
                .into_iter()
                .map(|replica| (replica.replica.clone(), replica))
                .collect();
            let before = shown.take();
            for (id, replica) in &merged {
                if before.as_ref().and_then(|before| before.get(id)) != Some(replica) {
                    yield Ok(WatchEvent::Upserted(replica.clone()));
                }
            }
            for id in before.iter().flat_map(HashMap::keys) {
                if !merged.contains_key(id) {
                    yield Ok(WatchEvent::Removed(id.clone()));
                }
            }
            if before.is_none() || resync {
                yield Ok(WatchEvent::Resync(Snapshot {
                    items: merged.values().cloned().collect(),
                    completeness: exact_if_both(first, second),
                }));
            }
            shown = Some(merged);
        }
    })
}

/// The indexes of the two lists in [`merged_watch`].
const IMPORTED: usize = 0;
const LOCAL: usize = 1;

/// One list as its watch stream has shown it so far.
#[derive(Default)]
struct Listed {
    items: HashMap<RouterReplicaId, RouterReplica>,
    /// From the last `Resync`; `None` until the first.
    completeness: Option<Completeness>,
}

impl Listed {
    /// Returns whether `event` was a `Resync`.
    fn apply(&mut self, event: WatchEvent<RouterReplica, RouterReplicaId>) -> bool {
        match event {
            WatchEvent::Upserted(replica) => {
                self.items.insert(replica.replica.clone(), replica);
                false
            }
            WatchEvent::Removed(id) => {
                self.items.remove(&id);
                false
            }
            WatchEvent::Resync(snapshot) => {
                self.items = snapshot
                    .items
                    .into_iter()
                    .map(|replica| (replica.replica.clone(), replica))
                    .collect();
                self.completeness = Some(snapshot.completeness);
                true
            }
        }
    }
}

/// Turns one slice of the router Service into replicas.
struct ReplicaNaming {
    service: String,
    port_name: String,
    source: SliceSource,
}

/// Where a directory's slices come from.
enum SliceSource {
    /// MCS imports them. Logs the router Service once if its imported slices
    /// name no cluster.
    Imported(ClusterlessImports),
    /// Kubernetes makes them for the Service in this cluster. Their replicas
    /// are named by pod alone, and [`LocalCluster`] adds the cluster.
    Local,
}

impl ReplicaNaming {
    /// Ready endpoints only. The URL comes from the endpoint's address and
    /// the named port, formatted through `SocketAddr` so IPv6 gets brackets.
    /// Per-pod DNS names are not used: they exist only for pods with
    /// hostnames. `None` for an import of another Service, an import whose
    /// source cluster is unknown, or a slice without the named port.
    fn replicas(&self, slice: &EndpointSlice) -> Option<Vec<RouterReplica>> {
        let prefix = match &self.source {
            SliceSource::Imported(clusterless) => {
                let import =
                    Import::from_slice(slice).filter(|import| import.service == self.service)?;
                let Some(cluster) = import.cluster else {
                    clusterless.warn_once(slice, &self.service);
                    return None;
                };
                format!("{cluster}/")
            }
            // Its selector takes only the Service's own slices.
            SliceSource::Local => String::new(),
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
                let url = http_url(SocketAddr::new(address, port))?;
                let name = endpoint
                    .target_ref
                    .as_ref()
                    .and_then(|target| target.name.clone())
                    .unwrap_or_else(|| address.to_string());
                Some(RouterReplica {
                    replica: RouterReplicaId(format!("{prefix}{name}")),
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

    /// A cluster that runs no router replica has no slices of its own.
    fn warn_when_empty(naming: &ReplicaNaming) -> bool {
        matches!(naming.source, SliceSource::Imported(_))
    }
}

#[cfg(test)]
mod tests {
    use futures::FutureExt;
    use k8s_openapi::api::core::v1::ObjectReference;
    use k8s_openapi::api::discovery::v1::{Endpoint, EndpointConditions, EndpointPort};
    use k8s_openapi::apimachinery::pkg::apis::meta::v1::ObjectMeta;
    use kube::core::Selector;
    use kube::runtime::watcher;

    use super::super::cache::{REMOVAL_HOLD, SliceCache};
    use super::super::fake_api;
    use super::super::mcs::testing::{Scheme, imported};
    use super::super::mcs::{
        KUBERNETES_SERVICE_NAME_LABEL, MANAGED_BY_LABEL, SERVICE_NAME_LABEL, imported_selector,
        local_selector,
    };
    use super::*;

    const ROUTER: &str = "global-router";

    fn naming() -> ReplicaNaming {
        ReplicaNaming {
            service: ROUTER.to_owned(),
            port_name: "state".to_owned(),
            source: SliceSource::Imported(ClusterlessImports::default()),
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
        slice.metadata = imported(Scheme::Standard, cluster, ROUTER, suffix);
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
        // The fake API answers only the directory's two selectors, with the
        // slices that each matches, as the API server would.
        let (client, requests) = fake_api::serve_selected(&slices, selectors()).await;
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

        // Every request was for the Service's namespace, under each selector.
        let requests = requests.lock().unwrap().clone();
        let mut used: Vec<String> = requests
            .iter()
            .map(|(path, selector)| {
                assert_eq!(
                    path,
                    "/apis/discovery.k8s.io/v1/namespaces/dynamo/endpointslices"
                );
                selector.clone()
            })
            .collect();
        used.sort();
        used.dedup();
        let mut expected: Vec<String> = selectors().map(|selector| selector.to_string()).into();
        expected.sort();
        assert_eq!(used, expected);
    }

    /// The selectors of the imported slices and of the router Service's own.
    fn selectors() -> [Selector; 2] {
        [imported_selector(), local_selector(ROUTER)]
    }

    #[tokio::test]
    async fn the_routers_here_are_listed_from_their_own_slices() {
        // MCS cannot update its imports. Here, in `ohio`, global-router-1 was
        // replaced by global-router-2, but its import is still listed, next
        // to the import of the router in `west`.
        let slices = [
            slice(
                "ohio",
                "a1b2c",
                &[
                    ("10.42.0.5", Some(true), Some("global-router-0")),
                    ("10.42.0.6", Some(true), Some("global-router-1")),
                ],
            ),
            standard_slice(
                "west",
                "d3e4f",
                &[("10.43.0.5", Some(true), Some("global-router-0"))],
            ),
            local_slice(
                "g5h6i",
                &[
                    ("10.42.0.5", Some(true), Some("global-router-0")),
                    ("10.42.0.7", Some(true), Some("global-router-2")),
                    ("10.42.0.8", Some(false), Some("global-router-3")),
                ],
            ),
        ];
        let (client, _) = fake_api::serve_selected(&slices, selectors()).await;
        let routers = McsReplicaDirectory::new(client, &router_service(ROUTER.to_owned())).unwrap();
        // The replacement is listed, under the name of this cluster's import of
        // global-router-0, and the replaced router is not.
        let expected = [
            (
                "ohio/global-router-0".to_owned(),
                "http://10.42.0.5:50051/".to_owned(),
            ),
            (
                "ohio/global-router-2".to_owned(),
                "http://10.42.0.7:50051/".to_owned(),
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
    }

    fn replica(id: &str, address: &str) -> RouterReplica {
        RouterReplica {
            replica: RouterReplicaId(id.to_owned()),
            url: http_url(SocketAddr::new(address.parse().unwrap(), 50051)).unwrap(),
        }
    }

    fn merged(replicas: Vec<RouterReplica>) -> Vec<(String, String)> {
        replicas_of(Snapshot {
            items: replicas,
            completeness: Completeness::Exact,
        })
    }

    fn pairs<const N: usize>(expected: [(&str, &str); N]) -> Vec<(String, String)> {
        expected
            .into_iter()
            .map(|(id, url)| (id.to_owned(), url.to_owned()))
            .collect()
    }

    #[test]
    fn a_learned_name_keeps_this_clusters_imports_out() {
        let cluster = LocalCluster::default();
        let frozen = [
            replica("ohio/global-router-0", "fd00::5"),
            replica("ohio/global-router-1", "10.42.0.6"),
            replica("west/global-router-0", "10.43.0.5"),
        ];
        // No import is at the address of a router here, as after a restart
        // once every router here was replaced: the imports alone.
        let replaced = [replica("global-router-3", "10.42.0.8")];
        assert_eq!(
            merged(cluster.merge(&frozen, &replaced)),
            pairs([
                ("ohio/global-router-0", "http://[fd00::5]:50051/"),
                ("ohio/global-router-1", "http://10.42.0.6:50051/"),
                ("west/global-router-0", "http://10.43.0.5:50051/"),
            ])
        );
        // One is: the routers here take the name their imports have.
        let here = [
            replica("global-router-0", "fd00::5"),
            replica("global-router-2", "10.42.0.7"),
        ];
        assert_eq!(
            merged(cluster.merge(&frozen, &here)),
            pairs([
                ("ohio/global-router-0", "http://[fd00::5]:50051/"),
                ("ohio/global-router-2", "http://10.42.0.7:50051/"),
                ("west/global-router-0", "http://10.43.0.5:50051/"),
            ])
        );
        // Every router here is replaced again, and the name is kept.
        assert_eq!(
            merged(cluster.merge(&frozen, &replaced)),
            pairs([
                ("ohio/global-router-3", "http://10.42.0.8:50051/"),
                ("west/global-router-0", "http://10.43.0.5:50051/"),
            ])
        );
    }

    #[test]
    fn the_routers_here_take_the_first_name_their_imports_have_now() {
        let cluster = LocalCluster::default();
        let here = [replica("global-router-0", "10.42.0.5")];
        // Two implementations import this cluster, under two names.
        let both = [
            replica("ohio/global-router-0", "10.42.0.5"),
            replica("aws-ohio/global-router-0", "10.42.0.5"),
        ];
        assert_eq!(
            merged(cluster.merge(&both, &here)),
            pairs([("aws-ohio/global-router-0", "http://10.42.0.5:50051/")])
        );
        // The one that names it aws-ohio is removed: the router takes the
        // other name, as in a service that starts now.
        let after = [replica("ohio/global-router-0", "10.42.0.5")];
        let expected = pairs([("ohio/global-router-0", "http://10.42.0.5:50051/")]);
        assert_eq!(merged(cluster.merge(&after, &here)), expected);
        assert_eq!(
            merged(LocalCluster::default().merge(&after, &here)),
            expected
        );
    }

    #[test]
    fn the_merged_watch_starts_with_both_lists_and_follows_their_changes() {
        let (imported_events, imported) = futures::channel::mpsc::unbounded();
        let (local_events, local) = futures::channel::mpsc::unbounded();
        let mut watch = merged_watch(
            Box::pin(imported.map(Ok)),
            Box::pin(local.map(Ok)),
            Arc::default(),
        );
        // A change shows at once, so a missing event fails rather than waits.
        let mut next = || watch.next().now_or_never().flatten();
        let resync = |items, completeness| {
            WatchEvent::Resync(Snapshot {
                items,
                completeness,
            })
        };
        imported_events
            .unbounded_send(resync(
                vec![
                    replica("ohio/global-router-0", "10.42.0.5"),
                    replica("west/global-router-0", "10.43.0.5"),
                ],
                Completeness::Exact,
            ))
            .unwrap();
        assert!(next().is_none(), "waits for both lists");
        local_events
            .unbounded_send(resync(
                vec![replica("global-router-0", "10.42.0.5")],
                Completeness::Estimated,
            ))
            .unwrap();
        let mut upserted = Vec::new();
        let snapshot = loop {
            match next() {
                Some(Ok(WatchEvent::Upserted(replica))) => upserted.push(replica),
                Some(Ok(WatchEvent::Resync(snapshot))) => break snapshot,
                other => panic!("expected the routers, got {other:?}"),
            }
        };
        let expected = pairs([
            ("ohio/global-router-0", "http://10.42.0.5:50051/"),
            ("west/global-router-0", "http://10.43.0.5:50051/"),
        ]);
        assert_eq!(merged(upserted), expected);
        assert_eq!(snapshot.completeness, Completeness::Estimated);
        assert_eq!(merged(snapshot.items), expected);

        // The router here is replaced, while its import stays.
        local_events
            .unbounded_send(WatchEvent::Upserted(replica(
                "global-router-1",
                "10.42.0.6",
            )))
            .unwrap();
        assert!(matches!(
            next(),
            Some(Ok(WatchEvent::Upserted(replica))) if replica.replica == id("ohio/global-router-1")
        ));
        local_events
            .unbounded_send(WatchEvent::Removed(id("global-router-0")))
            .unwrap();
        assert!(matches!(
            next(),
            Some(Ok(WatchEvent::Removed(removed))) if removed == id("ohio/global-router-0")
        ));
        assert!(next().is_none());

        // A list turns complete, then the other turns partial: each shows,
        // with no change to the routers.
        local_events
            .unbounded_send(resync(
                vec![replica("global-router-1", "10.42.0.6")],
                Completeness::Exact,
            ))
            .unwrap();
        assert!(matches!(
            next(),
            Some(Ok(WatchEvent::Resync(snapshot))) if snapshot.completeness == Completeness::Exact
        ));
        imported_events
            .unbounded_send(resync(
                vec![
                    replica("ohio/global-router-0", "10.42.0.5"),
                    replica("west/global-router-0", "10.43.0.5"),
                ],
                Completeness::Estimated,
            ))
            .unwrap();
        assert!(matches!(
            next(),
            Some(Ok(WatchEvent::Resync(snapshot)))
                if snapshot.completeness == Completeness::Estimated
        ));
        assert!(next().is_none());
        // Either list ending ends the merged one.
        drop(local_events);
        assert!(matches!(watch.next().now_or_never(), Some(None)));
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
            metadata: imported(Scheme::Karmada, cluster, ROUTER, suffix),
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

    /// The router Service's own slice in this cluster, as Kubernetes makes
    /// it, with endpoints as in [`slice`].
    fn local_slice(
        suffix: &str,
        endpoints: &[(&str, Option<bool>, Option<&str>)],
    ) -> EndpointSlice {
        let mut slice = slice("ohio", suffix, endpoints);
        slice.metadata = ObjectMeta {
            name: Some(format!("{ROUTER}-{suffix}")),
            namespace: Some("dynamo".to_owned()),
            labels: Some(BTreeMap::from([
                (KUBERNETES_SERVICE_NAME_LABEL.to_owned(), ROUTER.to_owned()),
                (
                    MANAGED_BY_LABEL.to_owned(),
                    "endpointslice-controller.k8s.io".to_owned(),
                ),
            ])),
            ..Default::default()
        };
        slice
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
