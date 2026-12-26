// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frontend Prometheus metric registration, the scrape route, and the NVTX
//! first-token hook on the request metrics, independent of the HTTP inference
//! handlers.

use std::{
    sync::{Arc, LazyLock},
    time::{SystemTime, UNIX_EPOCH},
};

use axum::Router;
use dynamo_discovery::{CommittedCatalog, ModelManager};
use dynamo_metrics::request::{Metrics, Registry, ServingLoadCollector};
use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_runtime::metrics::prometheus_names::{
    frontend_service, name_prefix, sanitize_frontend_prometheus_prefix,
};
use prometheus::{
    core::{Collector, Desc},
    proto::{Gauge, LabelPair, Metric, MetricFamily, MetricType},
};

use super::route_doc::RouteDoc;

const MODEL_READY_HELP: &str = "Whether the frontend can route at least one inference request for the model (1 = ready, 0 = not ready)";
const FRONTEND_METRICS_START_TIME_HELP: &str =
    "Time when frontend metrics were first initialized in this process, in Unix seconds";

static FRONTEND_METRICS_START_TIME_SECONDS: LazyLock<f64> = LazyLock::new(|| {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("frontend metrics initialization predates the Unix epoch")
        .as_secs_f64()
});

/// Mark each request's first output token with the request-keyed
/// `frontend.first_token` NVTX marker (the TTFT point) when `DYN_NVTX` is on.
/// Idempotent; a no-op when NVTX is off, so the collector never copies the id.
pub(crate) fn install_nvtx_first_token_hook() {
    if dynamo_runtime::nvtx::enabled() {
        dynamo_metrics::request::set_first_token_hook(|request_id| {
            dynamo_runtime::dynamo_nvtx_request_mark!("frontend.first_token", request_id);
        });
    }
}

/// Register a stable process identity in one frontend-local metrics registry.
///
/// The frontend creates a custom registry per service instance, so each
/// registry receives its own collector while all collectors expose the same
/// process-global initialization value, not the OS process start time.
pub fn register_frontend_metrics_start_time_metric(
    registry: &Registry,
) -> Result<(), prometheus::Error> {
    let gauge = prometheus::Gauge::new(
        "dynamo_frontend_metrics_start_time_seconds",
        FRONTEND_METRICS_START_TIME_HELP,
    )?;
    gauge.set(*FRONTEND_METRICS_START_TIME_SECONDS);
    registry.register(Box::new(gauge))
}

pub(crate) fn model_ready_metric_name(metrics_prefix: Option<&str>) -> String {
    let prefix =
        sanitize_frontend_prometheus_prefix(metrics_prefix.unwrap_or(name_prefix::FRONTEND));
    format!("{}_{}", prefix, frontend_service::MODEL_READY)
}

pub(crate) type ModelReadiness =
    Box<dyn Fn(&CommittedCatalog) -> Vec<(String, bool)> + Send + Sync>;

/// Evaluates model readiness at scrape time so worker registration and removal
/// are reflected without maintaining a second readiness state.
struct ModelReadyCollector {
    manager: Arc<ModelManager>,
    readiness: Option<ModelReadiness>,
    desc: Desc,
    metric_name: String,
}

impl ModelReadyCollector {
    fn new(
        manager: Arc<ModelManager>,
        metrics_prefix: Option<String>,
        readiness: Option<ModelReadiness>,
    ) -> Result<Self, prometheus::Error> {
        let metric_name = model_ready_metric_name(metrics_prefix.as_deref());
        let desc = Desc::new(
            metric_name.clone(),
            MODEL_READY_HELP.to_string(),
            vec!["model".to_string()],
            Default::default(),
        )?;
        Ok(Self {
            manager,
            readiness,
            desc,
            metric_name,
        })
    }
}

impl Collector for ModelReadyCollector {
    fn desc(&self) -> Vec<&Desc> {
        vec![&self.desc]
    }

    fn collect(&self) -> Vec<MetricFamily> {
        let readiness = match &self.readiness {
            Some(readiness) => readiness(&self.manager.catalog_snapshot()),
            None => self.manager.registered_model_readiness(),
        };
        if readiness.is_empty() {
            return Vec::new();
        }

        let mut metrics = Vec::with_capacity(readiness.len());
        for (model, ready) in readiness {
            let mut model_label = LabelPair::default();
            model_label.set_name("model".to_string());
            model_label.set_value(model);

            let mut gauge = Gauge::default();
            gauge.set_value(if ready { 1.0 } else { 0.0 });

            let mut metric = Metric::default();
            metric.set_label(vec![model_label]);
            metric.set_gauge(gauge);
            metrics.push(metric);
        }

        let mut family = MetricFamily::default();
        family.set_name(self.metric_name.clone());
        family.set_help(MODEL_READY_HELP.to_string());
        family.set_field_type(MetricType::GAUGE);
        family.set_metric(metrics);
        vec![family]
    }
}

pub fn register_model_ready_metric(
    registry: &Registry,
    manager: Arc<ModelManager>,
    metrics_prefix: Option<String>,
) -> Result<(), prometheus::Error> {
    register_model_ready_metric_with(registry, manager, metrics_prefix, None)
}

pub(crate) fn register_model_ready_metric_with(
    registry: &Registry,
    manager: Arc<ModelManager>,
    metrics_prefix: Option<String>,
    readiness: Option<ModelReadiness>,
) -> Result<(), prometheus::Error> {
    registry.register(Box::new(ModelReadyCollector::new(
        manager,
        metrics_prefix,
        readiness,
    )?))
}

struct ModelServingLoadCollector {
    manager: Arc<ModelManager>,
    metrics: ServingLoadCollector,
}

impl Collector for ModelServingLoadCollector {
    fn desc(&self) -> Vec<&Desc> {
        self.metrics.desc()
    }
    fn collect(&self) -> Vec<MetricFamily> {
        for view in self.manager.committed_model_views() {
            self.metrics.initialize_model(&view.name);
        }
        self.metrics.collect()
    }
}

pub(crate) fn register_with_model_manager(
    metrics: &Metrics,
    registry: &Registry,
    manager: Arc<ModelManager>,
) -> Result<(), prometheus::Error> {
    metrics.register_with_serving_load_collector(
        registry,
        Box::new(ModelServingLoadCollector {
            manager,
            metrics: metrics.serving_load_collector(),
        }),
    )
}

/// Adapt worker runtime configuration into scalar HTTP metric updates.
pub fn update_runtime_config_metrics(
    metrics: &Metrics,
    model_name: &str,
    runtime_config: &ModelRuntimeConfig,
) {
    metrics.update_runtime_config_metrics_raw(
        model_name,
        runtime_config.total_kv_blocks,
        runtime_config.max_num_seqs,
        runtime_config.max_num_batched_tokens,
    );
}

/// Adapt a model deployment card into plane-independent HTTP metric updates.
/// `migration_limit` is the frontend's configured limit: it is what `Migration`
/// enforces, while workers leave `card.migration_limit` at 0.
pub fn update_metrics_from_mdc(
    metrics: &Metrics,
    card: &ModelDeploymentCard,
    migration_limit: u32,
) {
    update_runtime_config_metrics(metrics, &card.display_name, &card.runtime_config);
    metrics.update_deployment_metrics(
        &card.display_name,
        card.effective_context_length(),
        card.kv_cache_block_size,
        migration_limit,
    );
    tracing::debug!(model = %card.display_name, "Successfully updated MDC metrics");
}

/// The `/metrics` router. With `drt_metrics`, `registry` must be attached to that tree.
pub(crate) fn router(
    registry: Registry,
    path: Option<String>,
    drt_metrics: Option<dynamo_runtime::metrics::MetricsRegistry>,
) -> (Vec<RouteDoc>, Router) {
    let (path, route) = dynamo_http_server::scrape::scrape_router(registry, path, drt_metrics);
    let doc = RouteDoc::new(axum::http::Method::GET, &path);
    (vec![doc], route)
}
