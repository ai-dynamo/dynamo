// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! In-process static route/alias model selector.
//!
//! Maps virtual model names (for example `"auto"`) to concrete target models,
//! with optional header-based overrides. Runs completely in-process with zero
//! network overhead.

use std::collections::BTreeMap;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::types::{
    ModelCatalogView, ModelSelectionDecision, ModelSelectionError, ModelSelectionRequest,
    ModelSelector, SelectorInputs, VirtualModel,
};

/// Configuration for [`StaticModelSelector`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StaticSelectorConfig {
    /// Virtual model ID -> default target model ID (for example `{"auto": "Qwen/Qwen3.5-27B"}`).
    #[serde(default)]
    pub routes: BTreeMap<String, String>,
    /// Optional header name whose value overrides routing via `header_routes`.
    #[serde(default)]
    pub route_header: Option<String>,
    /// Header value -> target model ID, checked when `route_header` is set.
    #[serde(default)]
    pub header_routes: BTreeMap<String, String>,
    /// Optional fallback model when `handle_all` is true and no route matches.
    #[serde(default)]
    pub default_model: Option<String>,
    /// When `true`, evaluate all requests instead of only those in `routes`.
    #[serde(default)]
    pub handle_all: bool,
}

/// In-process selector backed by a static route map and optional header rules.
pub struct StaticModelSelector {
    config: StaticSelectorConfig,
    virtual_models: Vec<VirtualModel>,
}

impl StaticModelSelector {
    pub fn new(config: StaticSelectorConfig) -> Result<Self, String> {
        if config.routes.is_empty() && config.default_model.is_none() {
            return Err("static selector requires at least one route or default_model".to_owned());
        }
        for (virtual_id, target) in &config.routes {
            if virtual_id.trim().is_empty() || target.trim().is_empty() {
                return Err("static selector route keys and targets must be nonempty".to_owned());
            }
        }
        for (header_value, target) in &config.header_routes {
            if header_value.trim().is_empty() || target.trim().is_empty() {
                return Err(
                    "static selector header_routes keys and targets must be nonempty".to_owned(),
                );
            }
        }
        if let Some(default_model) = &config.default_model
            && default_model.trim().is_empty()
        {
            return Err("static selector default_model must be nonempty".to_owned());
        }
        let virtual_models = config
            .routes
            .keys()
            .map(|id| VirtualModel::new(id.clone()))
            .collect();
        Ok(Self {
            config,
            virtual_models,
        })
    }
}

#[async_trait]
impl ModelSelector for StaticModelSelector {
    fn name(&self) -> &str {
        "static"
    }

    fn virtual_models(&self) -> &[VirtualModel] {
        &self.virtual_models
    }

    fn handles_model(&self, requested_model: &str) -> bool {
        self.config.handle_all || self.config.routes.contains_key(requested_model)
    }

    fn required_inputs(&self) -> SelectorInputs {
        if self.config.route_header.is_some() {
            SelectorInputs::HEADERS
        } else {
            SelectorInputs::NONE
        }
    }

    async fn select(
        &self,
        request: &ModelSelectionRequest<'_>,
        _catalog: &dyn ModelCatalogView,
    ) -> Result<ModelSelectionDecision, ModelSelectionError> {
        if let Some(header_name) = &self.config.route_header
            && let Some(value) = request
                .headers
                .get(header_name.as_str())
                .and_then(|value| value.to_str().ok())
                .map(str::trim)
            && let Some(target) = self.config.header_routes.get(value)
        {
            return Ok(ModelSelectionDecision::new(target.clone()));
        }

        if let Some(target) = self.config.routes.get(request.requested_model) {
            return Ok(ModelSelectionDecision::new(target.clone()));
        }

        if let Some(default_model) = &self.config.default_model {
            return Ok(ModelSelectionDecision::new(default_model.clone()));
        }

        Ok(ModelSelectionDecision::new(request.requested_model))
    }
}

#[cfg(test)]
mod tests {
    use http::{HeaderMap, HeaderName, HeaderValue};

    use super::*;
    use crate::types::StaticCatalogView;

    #[tokio::test]
    async fn routes_virtual_models_and_header_overrides() {
        let selector = StaticModelSelector::new(StaticSelectorConfig {
            routes: BTreeMap::from([("auto".to_owned(), "qwen-small".to_owned())]),
            route_header: Some("x-route-tier".to_owned()),
            header_routes: BTreeMap::from([("capable".to_owned(), "qwen-large".to_owned())]),
            default_model: None,
            handle_all: false,
        })
        .unwrap();

        assert!(selector.handles_model("auto"));
        assert!(!selector.handles_model("qwen-small"));
        assert_eq!(selector.virtual_models().len(), 1);
        assert_eq!(selector.virtual_models()[0].id, "auto");

        let catalog = StaticCatalogView::new(["qwen-small", "qwen-large"]);
        let empty = HeaderMap::new();
        let req = ModelSelectionRequest::new("auto", "/v1/chat/completions", &empty);
        assert_eq!(
            selector
                .select(&req, &catalog)
                .await
                .unwrap()
                .selected_model,
            "qwen-small"
        );

        let mut override_headers = HeaderMap::new();
        override_headers.insert(
            HeaderName::from_static("x-route-tier"),
            HeaderValue::from_static("capable"),
        );
        let req = ModelSelectionRequest::new("auto", "/v1/chat/completions", &override_headers);
        assert_eq!(
            selector
                .select(&req, &catalog)
                .await
                .unwrap()
                .selected_model,
            "qwen-large"
        );

        assert!(
            StaticModelSelector::new(StaticSelectorConfig {
                routes: BTreeMap::from([("auto".to_owned(), "qwen-small".to_owned())]),
                route_header: Some("x-route-tier".to_owned()),
                header_routes: BTreeMap::from([("capable".to_owned(), "   ".to_owned())]),
                default_model: None,
                handle_all: false,
            })
            .is_err()
        );
    }
}
