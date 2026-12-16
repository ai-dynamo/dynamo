// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The MCS backend, using SIG Multicluster: pools ([`McsPoolDirectory`]) and
//! Global Router replicas ([`McsReplicaDirectory`]) from the EndpointSlices
//! that MCS imports, and the router replicas in this cluster from the router
//! Service's own, which stay current while MCS cannot update its imports.
//!
//! It assumes a trusted network where pod addresses are reachable between
//! clusters (for example Azure CNI with peered VNets, or the AWS VPC CNI with
//! peered VPCs), and an MCS implementation.
//!
//! Each directory watches every slice that Kubernetes' own controllers do not
//! manage, and reads each the way its labels call for: by the standard
//! `multicluster.kubernetes.io` labels, or through an internal adapter for an
//! implementation that names slices its own way. A slice's region label
//! (`topology.kubernetes.io/region`) becomes the pool's region.
//!
//! Each pool's PoolRelay Service, named `<DGD name>-pool-relay` by default,
//! needs a `ServiceExport`, and so does the router's Service in the hub, so
//! its replicas appear in every importing cluster. A pool is live while a
//! PoolRelay endpoint is Ready, and its `relay_identities` are the addresses
//! of every Ready PoolRelay pod, for routers on a trusted network.
//!
//! A pool's frontends come from its exported `<DGD name>-frontend` Service,
//! and, without a region label, its region from [`ClusterRegions`]. Routers
//! learn what it serves from its PoolRelays' state streams, so this backend
//! takes no registrations.
//!
//! An exported Service name has at most [`MAX_SERVICE_NAME`] characters, DGD
//! names up to 44 with the default `-pool-relay` suffix: some implementations
//! import a Service as `derived-<name>`, which must fit a 63-character label
//! value. [`McsReplicaDirectory::new`] refuses a longer router Service name.
//!
//! ```ignore
//! let regions = ClusterRegions::new(configured);
//! let pools = McsPoolDirectory::new(client.clone(), suffix, frontends, regions)?;
//! let routers = McsReplicaDirectory::new(client, &router)?;
//! ```

mod cache;
mod endpoints;
#[cfg(test)]
mod fake_api;
mod hub;
mod mcs;
mod regions;

pub use endpoints::{ExportedService, McsReplicaDirectory};
pub use hub::{FrontendService, McsPoolDirectory};
pub use mcs::MAX_SERVICE_NAME;
pub use regions::ClusterRegions;
