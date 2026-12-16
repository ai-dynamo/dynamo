// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The MCS backend: pools ([`McsPoolDirectory`]) and Global Router replicas
//! ([`McsReplicaDirectory`]) from the EndpointSlices that MCS imports, by their
//! standard labels or a known implementation's names, and, once an import
//! names this cluster, its router replicas from the router Service's own. The
//! Global Discovery Service configuration reference says what MCS must provide.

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
