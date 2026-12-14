// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Register the OpenAI HTTP engine for direct mode.

use std::sync::Arc;

use dynamo_backend_common::{ModelInput, error::invalid_argument, plugins::*};
use futures::FutureExt;

use crate::OpenAiEngine;

pub const ENGINE_TYPE: &str = "openai";

pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register(ENGINE_TYPE, &[EngineHost::Direct], Arc::new(factory))
}

fn factory(parameters: &EngineParameters) -> Result<EngineFactory, EngineProviderError> {
    parameters.expect_none()?;
    Ok(Arc::new(|target: EngineTarget| {
        async move {
            let engine = OpenAiEngine::new(&target.url)
                .map_err(|e| invalid_argument(format!("OpenAI engine: {e}")))?;
            // /v1/models lists IDs without per-model routes. Let the server
            // reject requests for operations it doesn't support.
            let config = WorkerConfig {
                component: ENGINE_TYPE.into(),
                model_input: ModelInput::Text,
                endpoint_types: "chat,completions,audios".into(),
                ..target.worker
            };
            Ok(EngineBuild::one(EngineKind::Raw(Arc::new(engine)), config))
        }
        .boxed()
    }))
}
