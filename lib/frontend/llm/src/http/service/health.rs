// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use axum::Router;

use super::{RouteDoc, service_v2};

pub use crate::frontend_input::health::configured_health_path;

pub fn health_check_router(
    state: Arc<service_v2::State>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    let (docs, router) = crate::frontend_input::health::health_check_router(
        state.service_observer(),
        state.discovery(),
        path,
    );
    (
        docs,
        router.with_state(Arc::new(move || state.has_any_serving_ready_model())),
    )
}

pub fn live_check_router(
    state: Arc<service_v2::State>,
    path: Option<String>,
) -> (Vec<RouteDoc>, Router) {
    crate::frontend_input::health::live_check_router(state.cancel_token().clone(), path)
}
