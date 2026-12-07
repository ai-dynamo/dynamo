// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Embedded Switchyard routing for OpenAI Chat Completions.
use std::{path::PathBuf, sync::Arc};

use async_trait::async_trait;
use dynamo_model_selector::{
    ModelCatalogView, ModelEndpoint, ModelSelectionDecision, ModelSelectionError,
    ModelSelectionRequest, ModelSelector, ModelSelectorRegistry, RegistryError, VirtualModel,
};
use serde::Deserialize;
use switchyard_protocol::{Metadata, Request};
use switchyard_runner::Runner;
use switchyard_translation::{
    DeterministicIdPolicy, LossyConversionPolicy, PreservationPolicy, TranslationPolicy,
    codecs::{FormatCodec, openai_chat::OpenAiChatCodec},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    routes_file: PathBuf,
}

struct SwitchyardSelector {
    runner: Runner,
    models: Vec<VirtualModel>,
}

pub fn register(registry: &mut ModelSelectorRegistry) -> Result<(), RegistryError> {
    registry.register(
        "switchyard",
        Arc::new(|params| {
            let config: Config =
                serde_json::from_value(params.clone()).map_err(|e| e.to_string())?;
            let runner = Runner::load(&config.routes_file).map_err(|e| e.to_string())?;
            let models = runner
                .models()
                .map(|model| VirtualModel::new(model.id.as_str()))
                .collect();
            Ok(Arc::new(SwitchyardSelector { runner, models }))
        }),
    )
}

fn bad_request(error: impl ToString) -> ModelSelectionError {
    ModelSelectionError::Rejected {
        status: 400,
        message: error.to_string(),
    }
}

#[async_trait]
impl ModelSelector for SwitchyardSelector {
    fn name(&self) -> &str {
        "switchyard"
    }

    fn virtual_models(&self) -> &[VirtualModel] {
        &self.models
    }

    fn handles_model(&self, model: &str) -> bool {
        self.runner.route(model).is_some()
    }

    async fn select(
        &self,
        request: &ModelSelectionRequest<'_>,
        _catalog: &dyn ModelCatalogView,
    ) -> Result<ModelSelectionDecision, ModelSelectionError> {
        if request.endpoint != ModelEndpoint::ChatCompletions {
            return Err(bad_request(
                "Switchyard routing requires a chat completions request",
            ));
        }
        let route = self
            .runner
            .route(request.requested_model)
            .ok_or_else(|| bad_request("unknown Switchyard route"))?;
        let body = request
            .raw_body
            .ok_or_else(|| bad_request("missing request body"))?;
        let raw = serde_json::from_slice(body).map_err(bad_request)?;
        let policy = TranslationPolicy {
            preservation: PreservationPolicy::Disabled,
            lossy_conversion_policy: LossyConversionPolicy::Reject,
            deterministic_ids: DeterministicIdPolicy::Preserve,
            ..Default::default()
        };
        let llm_request = OpenAiChatCodec
            .decode_request(&raw, &policy)
            .map_err(bad_request)?
            .request;
        let mut metadata = Metadata::from_headers(request.headers);
        if let Some(id) = metadata
            .session_id
            .as_deref()
            .or(request.session.map(|s| s.session_id))
        {
            // Scope SDK session state using the same tenant boundary as pool affinity.
            metadata.session_id = Some(format!(
                "{}:{}:{}",
                request.tenant.len(),
                request.tenant,
                id
            ));
        }
        let mut original = llm_request.clone();
        original.model = None;
        let outcome = route
            .decide(Request {
                llm_request,
                metadata: Some(metadata),
                raw_request: None,
            })
            .await
            .map_err(|e| ModelSelectionError::Unavailable(e.to_string()))?;
        let model = route
            .provider_model(
                outcome
                    .selected_model_id()
                    .map_err(|e| ModelSelectionError::InvalidResponse(e.to_string()))?,
            )
            .as_str()
            .to_owned();
        let mut selected = outcome.request.llm_request;
        selected.model = None;
        if outcome.response.is_some() || selected != original {
            return Err(ModelSelectionError::InvalidResponse(
                "Switchyard route must return only a model decision".into(),
            ));
        }
        Ok(ModelSelectionDecision::new(model))
    }
}
