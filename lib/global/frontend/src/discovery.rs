// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::Arc;
use std::time::Duration;

use dynamo_global_common::{PoolId, PoolKey, PoolListing, parse_address_identity};
use dynamo_global_discovery_client::{GlobalDiscoveryClient, PoolCache};
use dynamo_global_router::Pool;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use crate::PoolSnapshot;

/// The addresses of the PoolRelays that Global Discovery lists for each
/// pool. Pools that list no address are left out.
pub(crate) type RelayAddresses = HashMap<PoolId, Vec<IpAddr>>;

/// Pools from Global Discovery. A listing says where a pool is, not what it
/// serves, so each pool's `model` is empty, and only
/// [`crate::RelayGatedPoolCatalog::for_discovery`] takes them: it gives each
/// pool the models its live Relay views report ready.
#[derive(Clone)]
pub struct DiscoveredPools {
    pub(crate) pools: watch::Receiver<Arc<PoolSnapshot>>,
    /// What the router checks the Relays that stream for each pool against.
    pub(crate) relays: watch::Receiver<Arc<RelayAddresses>>,
}

impl DiscoveredPools {
    /// The pools as last listed.
    pub fn borrow(&self) -> watch::Ref<'_, Arc<PoolSnapshot>> {
        self.pools.borrow()
    }

    /// As [`Self::borrow`], marking the pools seen.
    pub fn borrow_and_update(&mut self) -> watch::Ref<'_, Arc<PoolSnapshot>> {
        self.pools.borrow_and_update()
    }

    /// Waits for pools not yet seen. Fails once discovery stops.
    pub async fn changed(&mut self) -> Result<(), watch::error::RecvError> {
        self.pools.changed().await
    }
}

/// Candidate pools from GDS. Partial lists add and update pools; only complete
/// lists remove them.
pub fn discover_pools(
    client: GlobalDiscoveryClient,
    interval: Duration,
    cancel: CancellationToken,
) -> DiscoveredPools {
    let cache = PoolCache::spawn(client, interval, cancel.clone());
    let (sender, pools) = watch::channel(Arc::new(PoolSnapshot::default()));
    let (relay_sender, relays) = watch::channel(Arc::new(RelayAddresses::new()));
    tokio::spawn(async move {
        // Own the cache until the adapter stops, including while discovery is
        // unchanged. Dropping it stops its refresh task.
        let mut discovered = cache.subscribe();
        loop {
            let (next, next_relays) = snapshot(&discovered.borrow_and_update());
            publish(&sender, next);
            publish(&relay_sender, next_relays);
            tokio::select! {
                _ = cancel.cancelled() => break,
                _ = sender.closed() => break,
                changed = discovered.changed() => {
                    if changed.is_err() {
                        break;
                    }
                },
            }
        }
    });
    DiscoveredPools { pools, relays }
}

/// The pools `listings` give, sorted by name, and the addresses of their
/// listed PoolRelays.
fn snapshot(listings: &HashMap<PoolKey, PoolListing>) -> (PoolSnapshot, RelayAddresses) {
    let mut pools = Vec::with_capacity(listings.len());
    let mut relays = RelayAddresses::new();
    for listing in listings.values() {
        let pool = Pool::new(
            &listing.key,
            "",
            &listing.location.region,
            listing.frontends.clone(),
        );
        let addresses: Vec<_> = listing
            .relay_identities
            .iter()
            .filter_map(|identity| parse_address_identity(identity))
            .collect();
        if !addresses.is_empty() {
            relays.insert(pool.id.clone(), addresses);
        }
        pools.push(pool);
    }
    // The cache is a map; stable order avoids changing selectors or
    // notifying subscribers when only the map's iteration order differs.
    pools.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    (PoolSnapshot::new(pools), relays)
}

/// Sends `next`, unless it is what watchers have.
fn publish<T: PartialEq>(sender: &watch::Sender<Arc<T>>, next: T) {
    sender.send_if_modified(|current| {
        if **current == next {
            return false;
        }
        *current = Arc::new(next);
        true
    });
}

#[cfg(test)]
mod tests {
    use dynamo_global_common::{PoolIdDeriver, PoolLocation, PoolsResponse, V1PoolIdDeriver};

    use super::*;

    /// The listing of `cluster`'s pool, naming `relays`.
    fn listing(cluster: &str, relays: &[&str]) -> PoolListing {
        PoolListing {
            key: PoolKey::new(cluster, "dynamo", "mocker").unwrap(),
            location: PoolLocation {
                region: "us-east-2".to_owned(),
                availability_zone: None,
                datacenter: None,
            },
            frontends: Vec::new(),
            relay_identities: relays.iter().map(|&relay| relay.to_owned()).collect(),
        }
    }

    /// Waits until `relays` lists only `relay` for `pool`.
    async fn until_listed(
        relays: &mut watch::Receiver<Arc<RelayAddresses>>,
        pool: &PoolId,
        relay: &str,
    ) {
        let wanted = vec![relay.parse::<IpAddr>().unwrap()];
        let listed = relays.wait_for(|relays| relays.get(pool) == Some(&wanted));
        let listed = tokio::time::timeout(Duration::from_secs(5), listed).await;
        assert!(listed.unwrap().is_ok());
    }

    #[tokio::test]
    async fn discovery_sends_a_relay_change_to_relay_watchers_only() {
        let relayed_by = |relay: &str| PoolsResponse {
            pools: vec![listing("east", &[relay])],
            complete: true,
        };
        let served = Arc::new(parking_lot::Mutex::new(relayed_by("ip:10.42.0.5")));
        let gds = axum::Router::new().route(
            "/pools",
            axum::routing::get({
                let served = served.clone();
                move || std::future::ready(axum::Json(served.lock().clone()))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, gds).await });
        let client = GlobalDiscoveryClient::new(url.parse().unwrap(), Duration::from_secs(1));
        let cancel = CancellationToken::new();
        let mut discovered =
            discover_pools(client.unwrap(), Duration::from_millis(20), cancel.clone());
        let east = V1PoolIdDeriver.derive(&PoolKey::new("east", "dynamo", "mocker").unwrap());
        let mut relays = discovered.relays.clone();

        until_listed(&mut relays, &east, "10.42.0.5").await;
        // The pools list the pool too. Mark them seen.
        assert_eq!(discovered.borrow_and_update().pools().len(), 1);
        // The Relay restarts with a new address: the pools stay as they were.
        *served.lock() = relayed_by("ip:10.42.0.6");
        until_listed(&mut relays, &east, "10.42.0.6").await;
        assert!(!discovered.pools.has_changed().unwrap());
        cancel.cancel();
    }

    #[test]
    fn a_snapshot_keeps_the_relay_addresses_listed_for_each_pool() {
        let listings = [
            listing(
                "west",
                &["ip:10.44.0.9", "spiffe://west/relay", "ip:fd00::9"],
            ),
            listing("east", &[]),
            listing("north", &["spiffe://north/relay"]),
        ];
        let listings = listings
            .into_iter()
            .map(|listing| (listing.key.clone(), listing))
            .collect();
        let (pools, relays) = snapshot(&listings);
        let names = pools.pools().iter().map(|pool| pool.name.as_str());
        assert_eq!(
            names.collect::<Vec<_>>(),
            [
                "east/dynamo/mocker",
                "north/dynamo/mocker",
                "west/dynamo/mocker"
            ]
        );
        // Only addresses are kept, and only for pools that list one.
        let west = V1PoolIdDeriver.derive(&PoolKey::new("west", "dynamo", "mocker").unwrap());
        let listed = vec!["10.44.0.9".parse().unwrap(), "fd00::9".parse().unwrap()];
        assert_eq!(relays, RelayAddresses::from([(west, listed)]));
    }
}
