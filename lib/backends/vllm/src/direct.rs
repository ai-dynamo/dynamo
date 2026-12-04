// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! vLLM engines a frontend dials directly, with no sidecar beside them.

use std::sync::Arc;

use dynamo_backend_common::direct::{DirectEngineFactory, DirectEngineOptions, DirectEngineSpec};
use futures::FutureExt;

use crate::{GrpcEndpoint, VllmEngine, VllmEngineOptions};

/// Build each listed engine with [`VllmEngine::connect`], using the role and
/// model metadata reported by vLLM.
pub fn direct_engine_factory(options: DirectEngineOptions) -> DirectEngineFactory {
    Arc::new(move |spec: &DirectEngineSpec| {
        let options = options.clone();
        let endpoint = GrpcEndpoint::parse(&spec.url, "--engine-url");
        async move {
            let engine_options = VllmEngineOptions::new(endpoint?);
            let mut direct = VllmEngine::connect_direct(engine_options).await?;
            for config in &mut direct.registrations {
                options.apply(config);
            }
            Ok(direct)
        }
        .boxed()
    })
}
