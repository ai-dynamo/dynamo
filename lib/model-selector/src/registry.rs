// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pluggable registry and YAML/JSON configuration schema for [`ModelSelector`]
//! implementations.
//!
//! Built-in adapters (`static`, `header`, `http`, `ext-proc`) and custom
//! in-process Rust selectors register under unique type names and are
//! constructed through the same [`ModelSelectorConfig`] surface, then wrapped
//! uniformly with [`ResilientModelSelector`].

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[cfg(feature = "ext-proc")]
use crate::adapters::ExtProcModelSelector;
#[cfg(feature = "http")]
use crate::adapters::HttpModelSelector;
use crate::adapters::{HeaderModelSelector, StaticModelSelector};
use crate::resilience::{ResilienceConfig, ResilientModelSelector, SelectorStats};
use crate::types::ModelSelector;

/// Factory function constructing a [`ModelSelector`] from its type-specific
/// configuration parameters.
pub type ModelSelectorFactory =
    Arc<dyn Fn(&Value) -> Result<Arc<dyn ModelSelector>, String> + Send + Sync>;

/// Top-level YAML/JSON configuration for a model selector.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSelectorConfig {
    /// Registered provider name (`static`, `header`, `http`, `ext-proc`, or a
    /// custom registered type).
    #[serde(rename = "type")]
    pub kind: String,
    /// Provider-specific configuration mapping.
    #[serde(default = "default_parameters")]
    pub parameters: Value,
    /// Timeout, circuit breaker, body-size guard, and fallback settings.
    #[serde(default)]
    pub resilience: ResilienceConfig,
}

fn default_parameters() -> Value {
    Value::Object(serde_json::Map::new())
}

impl ModelSelectorConfig {
    /// Parse a YAML or JSON configuration string (YAML is a superset of JSON).
    pub fn parse(input: &str) -> Result<Self, RegistryError> {
        serde_yaml::from_str(input).map_err(|error| RegistryError::InvalidConfig(error.to_string()))
    }

    /// Load a YAML or JSON configuration file from disk.
    pub fn from_file(path: &Path) -> Result<Self, RegistryError> {
        let contents = std::fs::read_to_string(path).map_err(|error| {
            RegistryError::InvalidConfig(format!("read {}: {error}", path.display()))
        })?;
        Self::parse(&contents)
    }
}

/// Errors returned while registering or constructing a [`ModelSelector`].
#[derive(Debug, thiserror::Error)]
pub enum RegistryError {
    #[error("invalid model selector configuration: {0}")]
    InvalidConfig(String),
    #[error("model selector type name must not be empty")]
    EmptyTypeName,
    #[error("model selector type `{0}` is already registered")]
    DuplicateType(String),
    #[error("unknown model selector type `{0}` (registered: {1})")]
    UnknownType(String, String),
    #[error("failed to construct model selector `{kind}`: {message}")]
    BuildFailed { kind: String, message: String },
}

/// Registry mapping selector type names to constructor factories.
///
/// Mirrors `RouterPluginRegistry`: callers start from
/// [`ModelSelectorRegistry::with_builtins`], register any custom in-process
/// selectors (for example an embedded Switchyard library or custom policy),
/// and resolve a [`ModelSelectorConfig`] into a [`ResilientModelSelector`].
#[derive(Default)]
pub struct ModelSelectorRegistry {
    providers: HashMap<String, ModelSelectorFactory>,
}

impl ModelSelectorRegistry {
    /// An empty registry with no built-in providers.
    pub fn new() -> Self {
        Self::default()
    }

    /// A registry pre-populated with Dynamo's built-in selectors:
    /// - `static`: in-process route/alias map and header overrides
    /// - `header`: trusted upstream gateway header (e.g. `X-Gateway-Model-Name`)
    /// - `http`: external HTTP/JSON webhook (when `http` feature is enabled)
    /// - `ext-proc`: Envoy `ext_proc` v3 gRPC client for Switchyard and other
    ///   `ext_proc` routers (when `ext-proc` feature is enabled)
    pub fn with_builtins() -> Self {
        let mut registry = Self::new();
        registry
            .register(
                "static",
                Arc::new(|params| {
                    let config = serde_json::from_value(params.clone())
                        .map_err(|error| format!("invalid static selector parameters: {error}"))?;
                    Ok(Arc::new(StaticModelSelector::new(config)?) as Arc<dyn ModelSelector>)
                }),
            )
            .expect("static provider registered once");

        registry
            .register(
                "header",
                Arc::new(|params| {
                    let config = serde_json::from_value(params.clone())
                        .map_err(|error| format!("invalid header selector parameters: {error}"))?;
                    Ok(Arc::new(HeaderModelSelector::new(config)?) as Arc<dyn ModelSelector>)
                }),
            )
            .expect("header provider registered once");

        #[cfg(feature = "http")]
        registry
            .register(
                "http",
                Arc::new(|params| {
                    let config = serde_json::from_value(params.clone())
                        .map_err(|error| format!("invalid http selector parameters: {error}"))?;
                    Ok(Arc::new(HttpModelSelector::new(config)?) as Arc<dyn ModelSelector>)
                }),
            )
            .expect("http provider registered once");

        #[cfg(feature = "ext-proc")]
        registry
            .register(
                "ext-proc",
                Arc::new(|params| {
                    let config = serde_json::from_value(params.clone()).map_err(|error| {
                        format!("invalid ext-proc selector parameters: {error}")
                    })?;
                    Ok(Arc::new(ExtProcModelSelector::new(config)?) as Arc<dyn ModelSelector>)
                }),
            )
            .expect("ext-proc provider registered once");

        registry
    }

    /// Register a custom [`ModelSelector`] provider under `kind`.
    pub fn register(
        &mut self,
        kind: impl Into<String>,
        factory: ModelSelectorFactory,
    ) -> Result<(), RegistryError> {
        let kind = kind.into().trim().to_owned();
        if kind.is_empty() {
            return Err(RegistryError::EmptyTypeName);
        }
        if self.providers.contains_key(&kind) {
            return Err(RegistryError::DuplicateType(kind));
        }
        self.providers.insert(kind, factory);
        Ok(())
    }

    /// Registered provider names in sorted order.
    pub fn registered_types(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.providers.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    /// Construct the configured selector wrapped with [`ResilientModelSelector`].
    pub fn build(
        &self,
        config: &ModelSelectorConfig,
    ) -> Result<Arc<ResilientModelSelector>, RegistryError> {
        self.build_with_stats(config, Arc::new(SelectorStats::default()))
    }

    /// Construct the configured selector wrapped with [`ResilientModelSelector`]
    /// and a caller-provided [`SelectorStats`] handle for metrics export.
    pub fn build_with_stats(
        &self,
        config: &ModelSelectorConfig,
        stats: Arc<SelectorStats>,
    ) -> Result<Arc<ResilientModelSelector>, RegistryError> {
        let kind = config.kind.trim();
        let Some(factory) = self.providers.get(kind) else {
            let registered = self.registered_types().join(", ");
            return Err(RegistryError::UnknownType(kind.to_owned(), registered));
        };
        let inner = factory(&config.parameters).map_err(|message| RegistryError::BuildFailed {
            kind: kind.to_owned(),
            message,
        })?;
        Ok(Arc::new(ResilientModelSelector::with_stats(
            inner,
            config.resilience.clone(),
            stats,
        )))
    }
}

#[cfg(test)]
mod tests {
    use async_trait::async_trait;
    use http::HeaderMap;

    use super::*;
    use crate::types::{
        ModelCatalogView, ModelSelectionDecision, ModelSelectionError, ModelSelectionRequest,
        StaticCatalogView,
    };

    struct CustomEmbeddedSelector {
        target: String,
    }

    #[async_trait]
    impl ModelSelector for CustomEmbeddedSelector {
        fn name(&self) -> &str {
            "custom-embedded"
        }

        fn handles_model(&self, requested_model: &str) -> bool {
            requested_model == "auto"
        }

        async fn select(
            &self,
            _request: &ModelSelectionRequest<'_>,
            _catalog: &dyn ModelCatalogView,
        ) -> Result<ModelSelectionDecision, ModelSelectionError> {
            Ok(ModelSelectionDecision::new(self.target.clone()))
        }
    }

    #[tokio::test]
    async fn registers_custom_selector_and_parses_yaml_config() {
        let mut registry = ModelSelectorRegistry::with_builtins();
        registry
            .register(
                "custom-embedded",
                Arc::new(|params| {
                    let target = params
                        .get("target")
                        .and_then(Value::as_str)
                        .ok_or_else(|| "missing `target`".to_owned())?;
                    Ok(Arc::new(CustomEmbeddedSelector {
                        target: target.to_owned(),
                    }) as Arc<dyn ModelSelector>)
                }),
            )
            .unwrap();

        let yaml = r#"
type: " custom-embedded "
parameters:
  target: Qwen/Qwen3.5-27B
resilience:
  timeout_ms: 250
  on_failure:
    mode: fallback
    model: Qwen/Qwen3.5-9B
"#;
        let config = ModelSelectorConfig::parse(yaml).unwrap();
        let selector = registry.build(&config).unwrap();

        let headers = HeaderMap::new();
        let req = ModelSelectionRequest::new("auto", "/v1/chat/completions", &headers);
        let catalog = StaticCatalogView::new(["Qwen/Qwen3.5-27B", "Qwen/Qwen3.5-9B"]);
        let decision = selector.select(&req, &catalog).await.unwrap();
        assert_eq!(decision.selected_model, "Qwen/Qwen3.5-27B");
        assert_eq!(
            selector
                .stats()
                .selected
                .load(std::sync::atomic::Ordering::Relaxed),
            1
        );
        assert_eq!(
            selector
                .stats()
                .fallbacks
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );
    }

    #[test]
    fn rejects_duplicate_and_unknown_types() {
        let mut registry = ModelSelectorRegistry::with_builtins();
        assert!(matches!(
            registry.register("static", Arc::new(|_| Err("dup".to_owned()))),
            Err(RegistryError::DuplicateType(_))
        ));
        let cfg = ModelSelectorConfig::parse("type: nonexistent\n").unwrap();
        assert!(matches!(
            registry.build(&cfg),
            Err(RegistryError::UnknownType(_, _))
        ));
    }

    #[test]
    fn builds_all_builtin_selector_configs() {
        let registry = ModelSelectorRegistry::with_builtins();

        let configs = [
            r#"
type: static
parameters:
  routes:
    auto: Qwen/Qwen3.5-27B
"#,
            r#"
type: header
parameters:
  header_name: x-gateway-model-name
  virtual_models: ["auto"]
"#,
            #[cfg(feature = "http")]
            r#"
type: http
parameters:
  url: http://127.0.0.1:9000/v1/select
  virtual_models: ["auto"]
"#,
            #[cfg(feature = "ext-proc")]
            r#"
type: ext-proc
parameters:
  endpoint: http://127.0.0.1:9002
  virtual_models: ["auto"]
"#,
        ];

        for yaml in configs {
            let config = ModelSelectorConfig::parse(yaml).unwrap();
            let selector = registry.build(&config).unwrap();
            assert!(selector.handles_model("auto"));
        }
    }
}
