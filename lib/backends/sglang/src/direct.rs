// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang engines a frontend dials directly, with no sidecar beside them.

use std::sync::Arc;

use dynamo_backend_common::LLMEngine;
use dynamo_backend_common::direct::{
    DirectEngine, DirectEngineFactory, DirectEngineOptions, DirectEngineSpec,
};
use futures::FutureExt;

use crate::GrpcEndpoint;
use crate::engine::{BootstrapHostFallback, SglangEngine, SglangEngineOptions};

/// Build each listed engine with [`SglangEngine::connect`], from what the
/// engine reports: its role, model, parsers, listeners and KV publishers.
///
/// Three things differ from what the SGLang sidecar builds:
/// - A prefill engine's bootstrap host falls back to the host the engine is
///   dialed at, not to this process's address, which is the frontend's.
/// - The namespace is the frontend's.
/// - The tokenizer path is the frontend's `--model-path` when it has one and
///   the path the engine reports does not exist on the frontend's host.
pub fn direct_engine_factory(options: DirectEngineOptions) -> DirectEngineFactory {
    Arc::new(move |spec: &DirectEngineSpec| {
        let options = options.clone();
        let endpoint = GrpcEndpoint::parse(&spec.url, "--engine-url");
        async move {
            let mut engine_options = SglangEngineOptions::new(endpoint?);
            engine_options.bootstrap_host_fallback = BootstrapHostFallback::EndpointHost;
            let (engine, mut config) = SglangEngine::connect(engine_options).await?;
            options.apply(&mut config);
            Ok(DirectEngine::single(
                Arc::new(engine) as Arc<dyn LLMEngine>,
                config,
            ))
        }
        .boxed()
    })
}
