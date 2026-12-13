// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod occupancy;
mod selector;
mod types;
mod worker_metrics;

pub(crate) use occupancy::get_or_create_routing_occupancy_state;
pub use occupancy::{OccupancyReservation, OccupancySelection, RoutingOccupancyState};
pub use selector::{InstanceSelector, ModeSelectors};
pub use types::RouteTarget;

/// Experimental routing-policy extensions with no compatibility guarantee.
pub mod experimental {
    pub use super::worker_metrics::{
        WorkerMetricsStore, get_or_create_worker_metrics_store, worker_metrics_enabled,
    };
}
