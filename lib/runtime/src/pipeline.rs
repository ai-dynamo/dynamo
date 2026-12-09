// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime adapters and compatibility exports for the local pipeline.

pub use dynamo_pipeline::pipeline::*;
pub mod network;
pub use crate::routing_policy::{
    InstanceSelector, ModeSelectors, OccupancyReservation, OccupancySelection, RouteTarget,
    RoutingOccupancyState,
};
pub use network::egress::addressed_router::{
    AddressedPushRouter, AddressedRequest, StreamingDispatch, attach_first_response_guard,
    propagate_first_response_guard,
};
pub use network::egress::push_router::{
    MultimodalCacheIndex, MultimodalCacheKeyExtractor, NoUntriedInstances, PinnedRoute,
    PreDispatchFailure, PushRouter, PushRouterOptions, ROUTE_ATTEMPT_EXCLUSIONS_KEY,
    RouteAttemptExclusions, RouterMode, WorkerLoadMonitor,
};
