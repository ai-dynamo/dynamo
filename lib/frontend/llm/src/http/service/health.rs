// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use axum::Router;

use super::{RouteDoc, service_v2};

pub fn health_check_router(
    state: Arc<service_v2::State>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    crate::frontend_input::health::health_check_router(
        state.service_observer(),
        state.discovery(),
        state.manager_clone(),
        path,
    )
}

pub fn live_check_router(
    state: Arc<service_v2::State>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    crate::frontend_input::health::live_check_router(state.cancel_token().clone(), path)
}
