// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Each pool cluster's region, for pools whose imported slices name none: MCS
//! names a pool's cluster, and only some implementations name its region.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Duration;

use dynamo_global_common::PoolLocation;
use futures::{FutureExt, StreamExt};
use kube::api::{ApiResource, DynamicObject, GroupVersionKind};
use kube::runtime::reflector::{self, Store, store::Writer};
use kube::runtime::watcher;
use kube::{Api, Client};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use super::cache::{WATCH_TIMEOUT_SECS, retried};
use crate::pool_discovery::PoolListing;

/// How long after the region watch starts lists wait for Karmada's clusters to
/// be read, so a replica that just started does not list its pools under a
/// stand-in region. Short, since readiness and `GET /pools` wait for it too.
/// Watchers that start without the regions get a `Resync` once they are read.
pub(super) const FIRST_READ_WAIT: Duration = Duration::from_secs(3);

/// How long before an API server that serves no Karmada `Cluster` objects is
/// asked again: a member cluster never will, a control plane may while it
/// starts.
const NOT_SERVED_RECHECK: Duration = Duration::from_secs(300);

/// Where each pool cluster is, by the name MCS gives the cluster, for pools
/// whose slices name no region: with Karmada, the `spec.region` of its member
/// `Cluster`, then its configured region, then the cluster's own name, as a
/// stand-in that is logged once.
pub struct ClusterRegions {
    configured: HashMap<String, PoolLocation>,
    karmada: Option<KarmadaRegions>,
    /// Clusters already logged as having no region.
    unplaced: Mutex<HashSet<String>>,
    /// Clusters already logged as placed by Karmada, not their configured
    /// region.
    overridden: Mutex<HashSet<String>>,
}

impl ClusterRegions {
    /// `karmada`, a client of the Karmada control plane, gives each member
    /// `Cluster`'s `spec.region`; the watch starts on first use and needs
    /// `get`, `list` and `watch` on `clusters.cluster.karmada.io`.
    /// `configured` maps a cluster's MCS name to its location otherwise.
    pub fn new(configured: HashMap<String, PoolLocation>, karmada: Option<Client>) -> Self {
        Self {
            configured,
            karmada: karmada.map(KarmadaRegions::new),
            unplaced: Mutex::default(),
            overridden: Mutex::default(),
        }
    }

    /// Waits until Karmada's clusters have been read once or cannot be, at
    /// most until [`FIRST_READ_WAIT`] after the watch started.
    pub(super) async fn first_read(&self) {
        if let Some(karmada) = &self.karmada {
            karmada.first_read().await;
        }
    }

    /// Resolves once Karmada's clusters have first been read, however long
    /// that takes. `None` without Karmada, or once they have been read. Have
    /// one such future wait at a time: kube's store wakes only the last one
    /// polled.
    pub(super) fn pending_read(&self) -> Option<impl Future<Output = ()> + Send + 'static> {
        let karmada = self.karmada.as_ref()?;
        karmada.ensure_watching();
        let store = karmada.store.clone();
        let mut read = Box::pin(async move {
            // An error means the watch ended, so no read will come.
            if store.wait_until_ready().await.is_err() {
                std::future::pending::<()>().await;
            }
        });
        // One poll tells whether they have been read already.
        read.as_mut().now_or_never().is_none().then_some(read)
    }

    /// Gives each listing whose slices named no region (an empty one) its
    /// cluster's location.
    pub(super) fn locate(&self, listings: &mut [PoolListing]) {
        for listing in listings
            .iter_mut()
            .filter(|listing| listing.location.region.is_empty())
        {
            let cluster = listing.key.cluster_id();
            let karmada = self
                .karmada
                .as_ref()
                .and_then(|karmada| karmada.location(cluster));
            listing.location = match (karmada, self.configured.get(cluster)) {
                (Some(karmada), Some(configured)) => {
                    if karmada.region != configured.region {
                        self.warn_overridden(cluster, &karmada, configured);
                    }
                    karmada
                }
                (Some(karmada), None) => karmada,
                (None, Some(configured)) => configured.clone(),
                (None, None) => self.stand_in(cluster),
            };
        }
    }

    fn warn_overridden(&self, cluster: &str, karmada: &PoolLocation, configured: &PoolLocation) {
        let mut overridden = self
            .overridden
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !overridden.contains(cluster) {
            overridden.insert(cluster.to_owned());
            tracing::warn!(
                cluster,
                karmada_region = %karmada.region,
                cluster_region = %configured.region,
                "the member Cluster's spec.region and --cluster-region name different regions \
                 for this pool cluster; its pools are listed in the member Cluster's region"
            );
        }
    }

    fn stand_in(&self, cluster: &str) -> PoolLocation {
        let mut unplaced = self.unplaced.lock().unwrap_or_else(PoisonError::into_inner);
        if !unplaced.contains(cluster) {
            unplaced.insert(cluster.to_owned());
            tracing::warn!(
                cluster,
                "no region is known for this pool cluster, so its pools are listed with the \
                 cluster's name as their region; set --cluster-region for it, or a usable \
                 spec.region on its member Cluster when this service reads Karmada's control \
                 plane"
            );
        }
        PoolLocation {
            region: cluster.to_owned(),
            availability_zone: None,
            datacenter: None,
        }
    }
}

impl fmt::Debug for ClusterRegions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClusterRegions")
            .field("configured", &self.configured)
            .field("karmada", &self.karmada.is_some())
            .finish_non_exhaustive()
    }
}

/// Karmada's member `Cluster`s, from one reflector.
struct KarmadaRegions {
    clusters: Api<DynamicObject>,
    store: Store<DynamicObject>,
    /// Taken when the watch starts.
    writer: Mutex<Option<Writer<DynamicObject>>>,
    /// Lists stop waiting: the clusters have been read once or cannot be, or
    /// [`FIRST_READ_WAIT`] has passed since the watch started.
    settled: watch::Sender<bool>,
    watching: OnceLock<()>,
    stop: CancellationToken,
    /// Each member's `spec.region` last logged as unusable.
    unusable: Mutex<HashMap<String, serde_json::Value>>,
}

impl KarmadaRegions {
    fn new(client: Client) -> Self {
        let gvk = GroupVersionKind::gvk("cluster.karmada.io", "v1alpha1", "Cluster");
        let resource = ApiResource::from_gvk(&gvk);
        let writer = Writer::new(resource.clone());
        Self {
            clusters: Api::all_with(client, &resource),
            store: writer.as_reader(),
            writer: Mutex::new(Some(writer)),
            settled: watch::Sender::new(false),
            watching: OnceLock::new(),
            stop: CancellationToken::new(),
            unusable: Mutex::default(),
        }
    }

    /// A member's location, from its `spec.region`. A region that cannot be
    /// used is logged unless it is the last one logged for the member.
    fn location(&self, cluster: &str) -> Option<PoolLocation> {
        self.ensure_watching();
        let member = self
            .store
            .find(|member| member.metadata.name.as_deref() == Some(cluster))?;
        let region = member
            .data
            .get("spec")?
            .get("region")
            .filter(|region| !region.is_null())?;
        let location = region.as_str().and_then(PoolLocation::in_region);
        if location.is_none() {
            let mut unusable = self.unusable.lock().unwrap_or_else(PoisonError::into_inner);
            if unusable.get(cluster) != Some(region) {
                unusable.insert(cluster.to_owned(), region.clone());
                tracing::warn!(
                    cluster,
                    %region,
                    "the member Cluster's spec.region cannot be a pool region: it must be a \
                     non-empty string without surrounding whitespace or control characters; \
                     its pools are placed as if it named none"
                );
            }
        }
        location
    }

    /// The watch settles on every path, so no caller waits longer than
    /// [`FIRST_READ_WAIT`] after it started, even one that gave up earlier.
    async fn first_read(&self) {
        self.ensure_watching();
        let mut settled = self.settled.subscribe();
        // The sender lives in `self`, so the wait cannot fail.
        let _ = settled.wait_for(|settled| *settled).await;
    }

    /// Every caller runs in a Tokio runtime, so the spawn is safe.
    fn ensure_watching(&self) {
        self.watching.get_or_init(|| {
            let writer = self
                .writer
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            if let Some(writer) = writer {
                tokio::spawn(watch_clusters(
                    self.clusters.clone(),
                    writer,
                    self.settled.clone(),
                    self.stop.clone(),
                ));
            }
        });
    }
}

impl Drop for KarmadaRegions {
    fn drop(&mut self) {
        self.stop.cancel();
    }
}

/// Keeps `writer`'s store current until `stop`. An API server that serves no
/// `Cluster`s, as a member cluster does not, is asked again only rarely.
async fn watch_clusters(
    clusters: Api<DynamicObject>,
    writer: Writer<DynamicObject>,
    settled: watch::Sender<bool>,
    stop: CancellationToken,
) {
    // As the EndpointSlice watch: lists from the API server's cache, and a
    // server that stops answering fails within the client's read timeout.
    let config = watcher::Config {
        page_size: None,
        ..watcher::Config::default()
            .any_semantic()
            .timeout(WATCH_TIMEOUT_SECS)
    };
    // The reflector sees `Init`, which starts each relist; `retried` then
    // drops it, so a failing list backs off.
    let mut events = std::pin::pin!(retried(reflector::reflector(
        writer,
        watcher(clusters, config)
    )));
    // Lists stop waiting by then, whatever the watch has done: a list can hang
    // until the client's read timeout, and a failed one is retried.
    let mut first_read_wait = std::pin::pin!(tokio::time::sleep(FIRST_READ_WAIT));
    let mut last_error = None;
    loop {
        let event = tokio::select! {
            biased;
            () = stop.cancelled() => return,
            () = &mut first_read_wait, if !*settled.borrow() => {
                settled.send_replace(true);
                continue;
            }
            event = events.next() => event,
        };
        match event {
            Some(Ok(event)) => {
                if last_error.take().is_some() {
                    tracing::info!("reading Karmada's Cluster objects for pool regions again");
                }
                if matches!(event, watcher::Event::InitDone) {
                    settled.send_replace(true);
                }
            }
            Some(Err(error)) => {
                let reason = error.to_string();
                let not_served = not_served(&error);
                if last_error.as_ref() != Some(&reason) {
                    if not_served {
                        tracing::info!(
                            "this API server serves no Karmada Cluster objects, so it is not \
                             the Karmada control plane; pool regions come from --cluster-region"
                        );
                    } else {
                        tracing::warn!(
                            error = reason,
                            "cannot read Karmada's Cluster objects for pool regions; regions \
                             come from --cluster-region or the cluster's name until they can be read"
                        );
                    }
                    last_error = Some(reason);
                }
                if not_served {
                    settled.send_replace(true);
                    tokio::select! {
                        () = stop.cancelled() => return,
                        () = tokio::time::sleep(NOT_SERVED_RECHECK) => {}
                    }
                }
            }
            None => {
                settled.send_replace(true);
                return;
            }
        }
    }
}

/// The API server answered the list with 404: it has no such resource.
fn not_served(error: &watcher::Error) -> bool {
    matches!(
        error,
        watcher::Error::InitialListFailed(kube::Error::Api(response)) if response.code == 404
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn listing(cluster: &str, region: &str) -> PoolListing {
        PoolListing {
            key: dynamo_global_common::PoolKey::new(cluster, "dynamo", "mocker").unwrap(),
            location: PoolLocation {
                region: region.to_owned(),
                availability_zone: None,
                datacenter: None,
            },
            frontends: Vec::new(),
            relay_identities: Vec::new(),
        }
    }

    /// Karmada's regions, read from `clusters` rather than a watch.
    fn karmada_regions(clusters: &[serde_json::Value]) -> KarmadaRegions {
        // The watch counts as started, so this client is never asked.
        let config = kube::Config::new("http://127.0.0.1:1".parse().unwrap());
        let karmada = KarmadaRegions::new(Client::try_from(config).unwrap());
        karmada.watching.set(()).unwrap();
        let mut writer = karmada.writer.lock().unwrap().take().unwrap();
        for cluster in clusters {
            let cluster = serde_json::from_value(cluster.clone()).unwrap();
            writer.apply_watcher_event(&watcher::Event::Apply(cluster));
        }
        karmada
    }

    #[tokio::test]
    async fn karmada_regions_that_override_the_flag_or_cannot_be_used_are_logged() {
        let member = |name: &str, spec: serde_json::Value| serde_json::json!({"metadata": {"name": name}, "spec": spec});
        let karmada = karmada_regions(&[
            member("east", serde_json::json!({"region": "us-east-2"})),
            member("west", serde_json::json!({"region": " us-west-1"})),
            member("north", serde_json::json!({"region": 7})),
            member("south", serde_json::json!({})),
            member("central", serde_json::json!({"region": null})),
        ]);
        let configured = [("east", "eu-west-9"), ("west", "us-west-2")].map(|(cluster, region)| {
            (cluster.to_owned(), PoolLocation::in_region(region).unwrap())
        });
        let regions = ClusterRegions {
            karmada: Some(karmada),
            ..ClusterRegions::new(HashMap::from(configured), None)
        };
        let mut listings =
            ["east", "west", "north", "south", "central"].map(|cluster| listing(cluster, ""));
        regions.locate(&mut listings);
        let regions_of = |listings: &[PoolListing]| {
            listings
                .iter()
                .map(|listing| listing.location.region.clone())
                .collect::<Vec<_>>()
        };
        // Karmada wins over the flag; a region that cannot be used is
        // ignored, and a member without one, or with a null one, falls back
        // quietly.
        assert_eq!(
            regions_of(&listings),
            ["us-east-2", "us-west-2", "north", "south", "central"]
        );
        let overridden = regions.overridden.lock().unwrap().clone();
        assert_eq!(overridden, HashSet::from(["east".to_owned()]));
        let unusable = regions
            .karmada
            .as_ref()
            .unwrap()
            .unusable
            .lock()
            .unwrap()
            .clone();
        assert_eq!(
            unusable,
            HashMap::from([
                ("west".to_owned(), serde_json::json!(" us-west-1")),
                ("north".to_owned(), serde_json::json!(7)),
            ])
        );
        let unplaced = regions.unplaced.lock().unwrap().clone();
        assert_eq!(
            unplaced,
            HashSet::from(["north", "south", "central"].map(str::to_owned))
        );
    }

    #[tokio::test]
    async fn a_slices_region_then_a_configured_one_then_the_name_places_a_pool() {
        let east = PoolLocation::in_region("us-east-2").unwrap();
        let regions = ClusterRegions::new(HashMap::from([("east".to_owned(), east)]), None);
        regions.first_read().await;
        let mut listings = [
            listing("east", "eu-west-3"),
            listing("east", ""),
            listing("west", ""),
        ];
        regions.locate(&mut listings);
        assert_eq!(listings[0].location.region, "eu-west-3");
        assert_eq!(listings[1].location.region, "us-east-2");
        assert_eq!(listings[2].location.region, "west");
        assert_eq!(listings[2].location.availability_zone, None);
    }

    #[tokio::test]
    async fn pending_read_resolves_once_the_clusters_are_first_listed() {
        assert!(
            ClusterRegions::new(HashMap::new(), None)
                .pending_read()
                .is_none()
        );
        let config = kube::Config::new("http://127.0.0.1:1".parse().unwrap());
        let karmada = KarmadaRegions::new(Client::try_from(config).unwrap());
        let mut writer = karmada.writer.lock().unwrap().take().unwrap();
        let regions = ClusterRegions {
            karmada: Some(karmada),
            ..ClusterRegions::new(HashMap::new(), None)
        };
        let mut read = std::pin::pin!(regions.pending_read().unwrap());
        // As the region watch applies a list: it starts, and ends at `InitDone`.
        writer.apply_watcher_event(&watcher::Event::Init);
        assert!(read.as_mut().now_or_never().is_none());
        writer.apply_watcher_event(&watcher::Event::InitDone);
        assert!(read.as_mut().now_or_never().is_some());
        // Once they have been read, there is nothing to wait for.
        assert!(regions.pending_read().is_none());
    }
}
