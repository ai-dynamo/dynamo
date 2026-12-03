// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! vLLM engines a frontend dials directly, with no sidecar beside them.

use std::sync::Arc;

use dynamo_backend_common::LLMEngine;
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
            let mut engine_options = VllmEngineOptions::new(endpoint?);
            engine_options.discover_disaggregation_mode = true;
            let (engine, mut config) = VllmEngine::connect(engine_options).await?;
            options.apply(&mut config);
            Ok((Arc::new(engine) as Arc<dyn LLMEngine>, config))
        }
        .boxed()
    })
}
