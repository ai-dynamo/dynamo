// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use axum::Router;

use super::{RouteDoc, service_v2};

pub use crate::frontend_input::busy_threshold::{
    BusyThresholdRequest, BusyThresholdResponse, ErrorResponse, ListBusyThresholdsResponse,
};

pub fn busy_threshold_router(
    state: Arc<service_v2::State>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    crate::frontend_input::busy_threshold::router(
        state.manager_clone(),
        path.as_deref().unwrap_or("/busy_threshold"),
    )
}
