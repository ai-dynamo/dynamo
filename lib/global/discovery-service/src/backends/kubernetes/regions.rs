// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Each pool cluster's region, for pools whose imported slices name none: MCS
//! names a pool's cluster, and only some implementations name its region.

use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, PoisonError};

use dynamo_global_common::PoolLocation;

use crate::pool_discovery::PoolListing;

/// Where each pool cluster is, by the name MCS gives the cluster, for pools
/// whose slices name no region: its configured region, else the cluster's
/// own name, as a stand-in that is logged once. The same for every MCS
/// implementation.
#[derive(Debug)]
pub struct ClusterRegions {
    configured: HashMap<String, PoolLocation>,
    /// Clusters already logged as having no region.
    unplaced: Mutex<HashSet<String>>,
}

impl ClusterRegions {
    /// `configured` maps a cluster's MCS name to its location.
    pub fn new(configured: HashMap<String, PoolLocation>) -> Self {
        Self {
            configured,
            unplaced: Mutex::default(),
        }
    }

    /// Gives each listing whose slices named no region (an empty one) its
    /// cluster's location.
    pub(super) fn locate(&self, listings: &mut [PoolListing]) {
        for listing in listings
            .iter_mut()
            .filter(|listing| listing.location.region.is_empty())
        {
            let cluster = listing.key.cluster_id();
            listing.location = match self.configured.get(cluster) {
                Some(configured) => configured.clone(),
                None => self.stand_in(cluster),
            };
        }
    }

    fn stand_in(&self, cluster: &str) -> PoolLocation {
        let mut unplaced = self.unplaced.lock().unwrap_or_else(PoisonError::into_inner);
        if !unplaced.contains(cluster) {
            unplaced.insert(cluster.to_owned());
            tracing::warn!(
                cluster,
                "no region is known for this pool cluster, so its pools are listed with the \
                 cluster's name as their region; set --cluster-region for it"
            );
        }
        PoolLocation {
            region: cluster.to_owned(),
            availability_zone: None,
            datacenter: None,
        }
    }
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

    #[test]
    fn a_slices_region_then_a_configured_one_then_the_name_places_a_pool() {
        let east = PoolLocation::in_region("us-east-2").unwrap();
        let regions = ClusterRegions::new(HashMap::from([("east".to_owned(), east)]));
        let mut listings = [
            listing("east", "eu-west-3"),
            listing("east", ""),
            listing("west", ""),
            listing("west", ""),
        ];
        regions.locate(&mut listings);
        assert_eq!(listings[0].location.region, "eu-west-3");
        assert_eq!(listings[1].location.region, "us-east-2");
        assert_eq!(listings[2].location.region, "west");
        assert_eq!(listings[2].location.availability_zone, None);
        // The stand-in is logged once per cluster.
        assert_eq!(listings[3].location.region, "west");
        let unplaced = regions.unplaced.lock().unwrap().clone();
        assert_eq!(unplaced, HashSet::from(["west".to_owned()]));
    }
}
