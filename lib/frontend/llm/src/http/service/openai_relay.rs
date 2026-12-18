// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct OpenAI routes. The upstream server owns the session protocol.

use std::sync::Arc;

use dynamo_model_card::{endpoint_type::EndpointType, model_type::ModelType};

use super::{EndpointRoutes, service_v2::State as Service, websocket::native};

const SOCKETS: [(EndpointType, ModelType, &str); 2] = [
    (EndpointType::Realtime, ModelType::Realtime, "/v1/realtime"),
    (
        EndpointType::Audios,
        ModelType::Audios,
        "/v1/audio/speech/stream",
    ),
];

pub(crate) fn model_types() -> ModelType {
    SOCKETS.iter().map(|(_, ty, _)| *ty).collect()
}

pub(super) fn override_routes(
    service: &Arc<Service>,
    routes: &mut EndpointRoutes,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        !service.media_rejection().enabled(),
        "The OpenAI relay cannot enforce media rejection"
    );
    for (endpoint, model_type, path) in SOCKETS {
        routes.insert(endpoint, native::router(service.clone(), model_type, path));
    }
    Ok(())
}
