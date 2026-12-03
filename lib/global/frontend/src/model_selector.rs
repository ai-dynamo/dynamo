// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CLI and configuration-file construction of the optional pre-routing
//! [`ModelSelector`].

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use clap::{Args, ValueEnum};
use dynamo_model_selector::{
    BreakerConfig, DEFAULT_MAX_BODY_BYTES, DEFAULT_MODEL_HEADER, DEFAULT_TIMEOUT, FailurePolicy,
    ModelSelector, ModelSelectorConfig, ModelSelectorRegistry, ResilienceConfig, SelectorStats,
};
use serde_json::json;
use url::Url;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ShorthandKind {
    /// In-process static route map (`--model-selector-route auto=<model>`).
    Static,
    /// Upstream gateway header (default `X-Gateway-Model-Name`).
    Header,
    /// External HTTP/JSON webhook (`--model-selector-url`).
    Http,
    /// External Envoy `ext_proc` v3 gRPC server such as Switchyard (`--model-selector-url`).
    ExtProc,
}

impl ShorthandKind {
    fn as_registry_type(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::Header => "header",
            Self::Http => "http",
            Self::ExtProc => "ext-proc",
        }
    }
}

#[derive(Args)]
pub(crate) struct ModelSelectorArgs {
    /// Path to a YAML or JSON model-selector configuration file. Supports all
    /// built-in types (`static`, `header`, `http`, `ext-proc`) and any custom
    /// selector registered in `ModelSelectorRegistry`.
    #[arg(
        long = "model-selector-config",
        env = "DYN_GLOBAL_MODEL_SELECTOR_CONFIG",
        conflicts_with = "model_selector_kind"
    )]
    model_selector_config: Option<PathBuf>,
    /// Shorthand built-in model selector type when not using `--model-selector-config`.
    #[arg(
        long = "model-selector",
        env = "DYN_GLOBAL_MODEL_SELECTOR",
        value_enum,
        conflicts_with = "model_selector_config"
    )]
    model_selector_kind: Option<ShorthandKind>,
    /// Endpoint URL for `--model-selector http` or `--model-selector ext-proc`.
    #[arg(
        long = "model-selector-url",
        env = "DYN_GLOBAL_MODEL_SELECTOR_URL",
        conflicts_with = "model_selector_config"
    )]
    model_selector_url: Option<Url>,
    /// Header name for `--model-selector header` or `--model-selector ext-proc`.
    #[arg(
        long = "model-selector-header",
        env = "DYN_GLOBAL_MODEL_SELECTOR_HEADER",
        default_value = DEFAULT_MODEL_HEADER,
        conflicts_with = "model_selector_config"
    )]
    model_selector_header: String,
    /// Virtual-to-concrete route mapping for `--model-selector static`, as
    /// `<virtual>=<target>`. Repeat for multiple routes.
    #[arg(
        long = "model-selector-route",
        env = "DYN_GLOBAL_MODEL_SELECTOR_ROUTES",
        value_delimiter = ',',
        value_parser = parse_route,
        conflicts_with = "model_selector_config"
    )]
    model_selector_routes: Vec<(String, String)>,
    /// Virtual model IDs handled by the shorthand selector (default `auto`).
    #[arg(
        long = "model-selector-virtual-model",
        env = "DYN_GLOBAL_MODEL_SELECTOR_VIRTUAL_MODELS",
        value_delimiter = ',',
        conflicts_with = "model_selector_config"
    )]
    model_selector_virtual_models: Vec<String>,
    /// Consult the shorthand selector for every requested model, not just
    /// virtual models.
    #[arg(
        long = "model-selector-handle-all",
        env = "DYN_GLOBAL_MODEL_SELECTOR_HANDLE_ALL",
        default_value_t = false,
        conflicts_with = "model_selector_config"
    )]
    model_selector_handle_all: bool,
    /// Deadline for one model-selection call, in milliseconds.
    #[arg(
        long = "model-selector-timeout-ms",
        env = "DYN_GLOBAL_MODEL_SELECTOR_TIMEOUT_MS",
        default_value_t = DEFAULT_TIMEOUT.as_millis() as u64,
        value_parser = clap::value_parser!(u64).range(1..),
        conflicts_with = "model_selector_config"
    )]
    model_selector_timeout_ms: u64,
    /// Maximum request body size in bytes sent to a body-reading selector.
    /// Set to `0` to disable the limit.
    #[arg(
        long = "model-selector-max-body-bytes",
        env = "DYN_GLOBAL_MODEL_SELECTOR_MAX_BODY_BYTES",
        default_value_t = DEFAULT_MAX_BODY_BYTES,
        conflicts_with = "model_selector_config"
    )]
    model_selector_max_body_bytes: usize,
    /// Consecutive selector failures before opening the circuit breaker.
    #[arg(
        long = "model-selector-breaker-failures",
        env = "DYN_GLOBAL_MODEL_SELECTOR_BREAKER_FAILURES",
        default_value_t = 5,
        value_parser = clap::value_parser!(u32).range(1..),
        conflicts_with = "model_selector_config"
    )]
    model_selector_breaker_failures: u32,
    /// Cooldown in milliseconds before one probe request retests an open breaker.
    #[arg(
        long = "model-selector-breaker-cooldown-ms",
        env = "DYN_GLOBAL_MODEL_SELECTOR_BREAKER_COOLDOWN_MS",
        default_value_t = 5_000,
        value_parser = clap::value_parser!(u64).range(1..),
        conflicts_with = "model_selector_config"
    )]
    model_selector_breaker_cooldown_ms: u64,
    /// Concrete fallback model when the selector fails, times out, or its
    /// breaker is open. Omit to fail closed with HTTP 503.
    #[arg(
        long = "model-selector-fallback-model",
        env = "DYN_GLOBAL_MODEL_SELECTOR_FALLBACK_MODEL",
        conflicts_with = "model_selector_config"
    )]
    model_selector_fallback_model: Option<String>,
}

fn parse_route(value: &str) -> Result<(String, String), String> {
    let (virtual_id, target) = value
        .split_once('=')
        .ok_or_else(|| format!("expected <virtual>=<target>, got {value}"))?;
    let virtual_id = virtual_id.trim();
    let target = target.trim();
    if virtual_id.is_empty() || target.is_empty() {
        return Err(format!(
            "virtual model and target must both be nonempty in {value}"
        ));
    }
    Ok((virtual_id.to_owned(), target.to_owned()))
}

pub(crate) type BuiltModelSelector = (Arc<dyn ModelSelector>, Arc<SelectorStats>);

impl ModelSelectorArgs {
    /// Build the configured [`ModelSelector`] and its [`SelectorStats`] handle,
    /// or `Ok(None)` when model selection is not enabled.
    pub(crate) fn build(
        &self,
        registry: &ModelSelectorRegistry,
    ) -> Result<Option<BuiltModelSelector>> {
        let config = if let Some(path) = &self.model_selector_config {
            ModelSelectorConfig::from_file(path)
                .with_context(|| format!("load model selector config {}", path.display()))?
        } else if let Some(kind) = self.model_selector_kind {
            self.shorthand_config(kind)?
        } else {
            if self.model_selector_url.is_some()
                || !self.model_selector_routes.is_empty()
                || !self.model_selector_virtual_models.is_empty()
                || self.model_selector_handle_all
                || self.model_selector_fallback_model.is_some()
            {
                bail!("model selector options require --model-selector or --model-selector-config");
            }
            return Ok(None);
        };

        let stats = Arc::new(SelectorStats::default());
        let selector = registry
            .build_with_stats(&config, stats.clone())
            .context("construct model selector")?;
        Ok(Some((selector as Arc<dyn ModelSelector>, stats)))
    }

    fn shorthand_config(&self, kind: ShorthandKind) -> Result<ModelSelectorConfig> {
        let virtual_models = if self.model_selector_virtual_models.is_empty() {
            vec!["auto".to_owned()]
        } else {
            self.model_selector_virtual_models.clone()
        };

        let parameters = match kind {
            ShorthandKind::Static => {
                if self.model_selector_routes.is_empty() {
                    bail!("--model-selector static requires at least one --model-selector-route");
                }
                let routes: BTreeMap<String, String> =
                    self.model_selector_routes.iter().cloned().collect();
                json!({
                    "routes": routes,
                    "handle_all": self.model_selector_handle_all,
                })
            }
            ShorthandKind::Header => {
                json!({
                    "header_name": self.model_selector_header,
                    "virtual_models": virtual_models,
                    "handle_all": self.model_selector_handle_all,
                })
            }
            ShorthandKind::Http => {
                let url = self
                    .model_selector_url
                    .as_ref()
                    .context("--model-selector http requires --model-selector-url")?;
                json!({
                    "url": url,
                    "virtual_models": virtual_models,
                    "handle_all": self.model_selector_handle_all,
                })
            }
            ShorthandKind::ExtProc => {
                let endpoint = self
                    .model_selector_url
                    .as_ref()
                    .context("--model-selector ext-proc requires --model-selector-url")?;
                json!({
                    "endpoint": endpoint,
                    "model_header": self.model_selector_header,
                    "virtual_models": virtual_models,
                    "handle_all": self.model_selector_handle_all,
                })
            }
        };

        let on_failure = match &self.model_selector_fallback_model {
            Some(model) => {
                if model.trim().is_empty() {
                    bail!("--model-selector-fallback-model must be nonempty");
                }
                FailurePolicy::Fallback {
                    model: model.trim().to_owned(),
                }
            }
            None => FailurePolicy::FailClosed,
        };

        Ok(ModelSelectorConfig {
            kind: kind.as_registry_type().to_owned(),
            parameters,
            resilience: ResilienceConfig {
                timeout_ms: self.model_selector_timeout_ms,
                max_body_bytes: (self.model_selector_max_body_bytes > 0)
                    .then_some(self.model_selector_max_body_bytes),
                breaker: BreakerConfig {
                    failures: self.model_selector_breaker_failures,
                    cooldown_ms: self.model_selector_breaker_cooldown_ms,
                },
                on_failure,
            },
        })
    }
}
