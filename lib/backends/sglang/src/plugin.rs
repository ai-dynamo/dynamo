// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang as an engine plugin: the `sglang` engine type, for a frontend that dials SGLang
//! directly. The SGLang sidecar keeps its own command line and builds the engine itself.

use std::sync::Arc;

use dynamo_backend_common::plugins::*;
use futures::FutureExt;

use crate::GrpcEndpoint;
use crate::engine::{BootstrapHostFallback, SglangEngine, SglangEngineOptions};

/// The engine type SGLang registers as.
pub const ENGINE_TYPE: &str = "sglang";

/// Register the `sglang` engine type for the direct host. It takes no parameters.
///
/// It does not list [`EngineHost::Sidecar`]: the SGLang sidecar's flags (transport, bootstrap
/// host, structural tag) are not parameters yet, so a sidecar built here would drop them.
pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register(
        ENGINE_TYPE,
        &[EngineHost::Direct],
        Arc::new(|parameters: &EngineParameters| {
            parameters.expect_none()?;
            Ok(engine_factory())
        }),
    )
}

/// Build each target with [`SglangEngine::connect`], from what the engine reports: its role,
/// model, parsers, listeners and KV publishers.
///
/// A prefill engine's bootstrap host falls back to this process's address beside SGLang, and to
/// the host the engine is dialed at from a frontend, whose own address is not SGLang's.
pub fn engine_factory() -> EngineFactory {
    Arc::new(|target: EngineTarget| {
        async move {
            let mut options =
                SglangEngineOptions::new(GrpcEndpoint::parse(&target.url, "--engine-url")?);
            options.bootstrap_host_fallback = match target.host {
                EngineHost::Direct => BootstrapHostFallback::EndpointHost,
                _ => BootstrapHostFallback::LocalAddress,
            };
            options.worker = target.worker;
            let (engine, config) = SglangEngine::connect(options).await?;
            Ok((EngineKind::Llm(Arc::new(engine)), config))
        }
        .boxed()
    })
}
