// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Upstream-gateway header model selector.
//!
//! When an upstream Envoy or agentgateway deployment runs Switchyard (or
//! another `ext_proc` router) in `PreRouting` and stamps the chosen model into
//! a trusted header such as `X-Gateway-Model-Name`, this selector reads that
//! header and exposes it through the unified [`ModelSelector`] interface.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::types::{
    ModelCatalogView, ModelSelectionDecision, ModelSelectionError, ModelSelectionRequest,
    ModelSelector, SelectorInputs, VirtualModel,
};

/// Default header name written by Switchyard / GAIE Envoy gateways.
pub const DEFAULT_MODEL_HEADER: &str = "x-gateway-model-name";

/// Configuration for [`HeaderModelSelector`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeaderSelectorConfig {
    /// Trusted HTTP header carrying the chosen concrete model name.
    #[serde(default = "default_header_name")]
    pub header_name: String,
    /// Virtual model IDs handled by this selector (for example `["auto"]`).
    /// Ignored when `handle_all` is `true`.
    #[serde(default = "default_virtual_models")]
    pub virtual_models: Vec<String>,
    /// When `true`, inspect the header on every request regardless of the
    /// body's `model` field.
    #[serde(default)]
    pub handle_all: bool,
    /// When `true` and the header is absent, keep the body's `requested_model`
    /// instead of returning an error.
    #[serde(default)]
    pub passthrough_if_missing: bool,
}

fn default_header_name() -> String {
    DEFAULT_MODEL_HEADER.to_owned()
}

fn default_virtual_models() -> Vec<String> {
    vec!["auto".to_owned()]
}

impl Default for HeaderSelectorConfig {
    fn default() -> Self {
        Self {
            header_name: default_header_name(),
            virtual_models: default_virtual_models(),
            handle_all: false,
            passthrough_if_missing: false,
        }
    }
}

/// Reads the selected model from an upstream gateway header.
pub struct HeaderModelSelector {
    header_name: String,
    virtual_models: Vec<VirtualModel>,
    handle_all: bool,
    passthrough_if_missing: bool,
}

impl HeaderModelSelector {
    pub fn new(config: HeaderSelectorConfig) -> Result<Self, String> {
        let header_name = config.header_name.trim().to_ascii_lowercase();
        if header_name.is_empty() {
            return Err("header selector header_name must be nonempty".to_owned());
        }
        http::HeaderName::from_bytes(header_name.as_bytes()).map_err(|error| {
            format!("invalid header selector header_name {header_name:?}: {error}")
        })?;
        let virtual_models = config
            .virtual_models
            .into_iter()
            .filter(|id| !id.trim().is_empty())
            .map(VirtualModel::new)
            .collect();
        Ok(Self {
            header_name,
            virtual_models,
            handle_all: config.handle_all,
            passthrough_if_missing: config.passthrough_if_missing,
        })
    }
}

#[async_trait]
impl ModelSelector for HeaderModelSelector {
    fn name(&self) -> &str {
        "header"
    }

    fn virtual_models(&self) -> &[VirtualModel] {
        &self.virtual_models
    }

    fn handles_model(&self, requested_model: &str) -> bool {
        self.handle_all
            || self
                .virtual_models
                .iter()
                .any(|model| model.id == requested_model)
    }

    fn required_inputs(&self) -> SelectorInputs {
        SelectorInputs::HEADERS
    }

    async fn select(
        &self,
        request: &ModelSelectionRequest<'_>,
        _catalog: &dyn ModelCatalogView,
    ) -> Result<ModelSelectionDecision, ModelSelectionError> {
        let value = request
            .headers
            .get(self.header_name.as_str())
            .and_then(|value| value.to_str().ok())
            .map(str::trim)
            .filter(|value| !value.is_empty());

        match value {
            Some(selected) => Ok(ModelSelectionDecision::new(selected)),
            None if self.passthrough_if_missing => {
                Ok(ModelSelectionDecision::new(request.requested_model))
            }
            None => Err(ModelSelectionError::MissingInput(format!(
                "missing or empty model header `{}`",
                self.header_name
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use http::{HeaderMap, HeaderName, HeaderValue};

    use super::*;
    use crate::resilience::{
        BreakerConfig, FailurePolicy, ResilienceConfig, ResilientModelSelector,
    };
    use crate::types::StaticCatalogView;

    #[tokio::test]
    async fn selects_model_from_gateway_header() {
        let selector = HeaderModelSelector::new(HeaderSelectorConfig::default()).unwrap();
        let catalog = StaticCatalogView::new(["Qwen/Qwen3.5-27B"]);

        let mut headers = HeaderMap::new();
        headers.insert(
            HeaderName::from_static("x-gateway-model-name"),
            HeaderValue::from_static("Qwen/Qwen3.5-27B"),
        );
        let req = ModelSelectionRequest::new("auto", "/v1/chat/completions", &headers);
        assert_eq!(
            selector
                .select(&req, &catalog)
                .await
                .unwrap()
                .selected_model,
            "Qwen/Qwen3.5-27B"
        );

        let empty = HeaderMap::new();
        let req = ModelSelectionRequest::new("auto", "/v1/chat/completions", &empty);
        let err = selector.select(&req, &catalog).await.unwrap_err();
        assert!(matches!(err, ModelSelectionError::MissingInput(_)));
        assert!(!err.counts_toward_breaker());
    }

    #[tokio::test]
    async fn missing_gateway_header_does_not_open_circuit_breaker() {
        let inner = Arc::new(HeaderModelSelector::new(HeaderSelectorConfig::default()).unwrap());
        let selector = ResilientModelSelector::new(
            inner,
            ResilienceConfig {
                breaker: BreakerConfig {
                    failures: 1,
                    cooldown_ms: 60_000,
                },
                on_failure: FailurePolicy::FailClosed,
                ..ResilienceConfig::default()
            },
        );
        let catalog = StaticCatalogView::new(["Qwen/Qwen3.5-27B"]);

        // Request missing the header fails with MissingInput without tripping the breaker.
        let empty = HeaderMap::new();
        let missing_req = ModelSelectionRequest::new("auto", "/v1/chat/completions", &empty);
        assert!(matches!(
            selector.select(&missing_req, &catalog).await,
            Err(ModelSelectionError::MissingInput(_))
        ));

        // Subsequent request with a valid header still succeeds immediately.
        let mut valid_headers = HeaderMap::new();
        valid_headers.insert(
            HeaderName::from_static("x-gateway-model-name"),
            HeaderValue::from_static("Qwen/Qwen3.5-27B"),
        );
        let valid_req = ModelSelectionRequest::new("auto", "/v1/chat/completions", &valid_headers);
        assert_eq!(
            selector
                .select(&valid_req, &catalog)
                .await
                .unwrap()
                .selected_model,
            "Qwen/Qwen3.5-27B"
        );
    }
}
