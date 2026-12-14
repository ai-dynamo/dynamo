// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Serve a configured subset of an OpenAI server's routes in direct mode.

use std::sync::Arc;

use dynamo_backend_common::{ModelInput, error::invalid_argument, plugins::*};
use futures::FutureExt;
use serde::Deserialize;

use crate::OpenAiEngine;

pub const ENGINE_TYPE: &str = "openai";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    model: Option<String>,
    endpoints: Option<String>,
}

pub fn register(registry: &mut EnginePluginRegistry) -> Result<(), EnginePluginRegistryError> {
    registry.register(ENGINE_TYPE, &[EngineHost::Direct], Arc::new(factory))
}

fn factory(parameters: &EngineParameters) -> Result<EngineFactory, EngineProviderError> {
    let Parameters { model, endpoints } = parameters.deserialize()?;
    if model.as_deref().is_some_and(|id| id.trim().is_empty()) {
        return Err(EngineProviderError::new("model must be a nonempty ID"));
    }
    // /v1/models doesn't tell us which routes a server implements.
    let endpoints = endpoints.unwrap_or_else(|| "chat".into());
    for name in endpoints.split(',').map(str::trim) {
        if !matches!(name, "chat" | "completions" | "audios") {
            return Err(EngineProviderError::new(format!(
                "unsupported OpenAI endpoint {name:?}"
            )));
        }
    }
    Ok(Arc::new(move |target: EngineTarget| {
        let model = model.clone();
        let config = WorkerConfig {
            component: ENGINE_TYPE.into(),
            model_input: ModelInput::Text,
            endpoint_types: endpoints.clone(),
            ..target.worker
        };
        async move {
            let engine = OpenAiEngine::new(&target.url, model)
                .map_err(|e| invalid_argument(format!("OpenAI engine: {e}")))?;
            Ok(EngineBuild::one(EngineKind::Raw(Arc::new(engine)), config))
        }
        .boxed()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_settings_before_connecting() {
        for json in [
            r#"{"endpoints":"chat,images"}"#,
            r#"{"endpoint":"audios"}"#,
            r#"{"model":""}"#,
        ] {
            assert!(factory(&EngineParameters::from_json(json).unwrap()).is_err());
        }
    }
}
