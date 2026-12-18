// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Direct OpenAI routes. The upstream server owns the session protocol.

mod http;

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
    let sockets: ModelType = SOCKETS.iter().map(|(_, ty, _)| *ty).collect();
    sockets | http::model_types()
}

pub(super) fn override_routes(
    service: &Arc<Service>,
    routes: &mut EndpointRoutes,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        !service.media_rejection().enabled(),
        "The OpenAI relay cannot enforce media rejection"
    );
    http::override_routes(service, routes)?;
    for (endpoint, model_type, path) in SOCKETS {
        let (mut docs, mut router) = native::router(service.clone(), model_type, path);
        // Speech synthesis shares one endpoint gate for POST and WebSocket input.
        if endpoint == EndpointType::Audios {
            let Some((http_docs, http_router)) = routes.remove(&endpoint) else {
                anyhow::bail!("Missing speech synthesis route");
            };
            docs.extend(http_docs);
            router = router.merge(http_router);
        }
        routes.insert(endpoint, (docs, router));
    }
    Ok(())
}
