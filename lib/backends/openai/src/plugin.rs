// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Register the OpenAI engine for direct mode.

use std::sync::Arc;

use dynamo_backend_common::{ModelInput, error::invalid_argument, plugins::*};
use futures::FutureExt;

use crate::{OpenAiEngine, Transport};

pub const ENGINE_TYPE: &str = "openai";

pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register(ENGINE_TYPE, &[EngineHost::Direct], Arc::new(factory))
}

fn factory(parameters: &EngineParameters) -> Result<EngineFactory, EngineProviderError> {
    parameters.expect_none()?;
    let transport =
        Transport::new().map_err(|e| EngineProviderError::new(format!("OpenAI transport: {e}")))?;
    Ok(Arc::new(move |target: EngineTarget| {
        let transport = transport.clone();
        async move {
            let engine = OpenAiEngine::new(&target.url, transport)
                .map_err(|e| invalid_argument(format!("OpenAI engine: {e}")))?;
            let config = WorkerConfig {
                component: ENGINE_TYPE.into(),
                model_input: ModelInput::Text,
                ..target.worker
            };
            Ok(EngineBuild::one(
                EngineKind::Frames(Arc::new(engine)),
                config,
            ))
        }
        .boxed()
    }))
}
