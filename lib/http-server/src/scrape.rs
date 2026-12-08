// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The route that serves a Prometheus registry in the text exposition format.

use std::sync::Arc;

use axum::{Router, extract::State, http::StatusCode, response::IntoResponse, routing::get};
use dynamo_runtime::metrics::scrape::ScrapeCoalescer;
use prometheus::{Encoder, Registry};

/// State for the scrape handler.
/// Optionally holds a reference to the DRT's [`MetricsRegistry`] so that
/// metrics created via `metrics().create*()` anywhere in the process are
/// automatically included in the `/metrics` response.
///
/// [`MetricsRegistry`]: dynamo_runtime::metrics::MetricsRegistry
struct MetricsHandlerState {
    registry: Registry,
    drt_metrics: Option<dynamo_runtime::metrics::MetricsRegistry>,
    /// Overlapping scrapes share one render, with or without a DRT.
    scrapes: ScrapeCoalescer,
}

/// Build the route that serves `registry` in the Prometheus text format, and return it
/// with the path it is mounted at (`/metrics` unless `path` overrides it).
///
/// When `drt_metrics` is provided, the handler serves the DRT's combined registry tree
/// instead, so `registry` must be attached to that tree
/// (`MetricsRegistry::add_prometheus_registry`) for its families to be served.
pub fn scrape_router(
    registry: Registry,
    path: Option<String>,
    drt_metrics: Option<dynamo_runtime::metrics::MetricsRegistry>,
) -> (String, Router) {
    let path = path.unwrap_or_else(|| "/metrics".to_string());

    let metrics_state = MetricsHandlerState {
        registry,
        drt_metrics,
        scrapes: ScrapeCoalescer::new(),
    };

    let route = Router::new()
        .route(&path, get(handler_metrics))
        .with_state(Arc::new(metrics_state));
    (path, route)
}

impl MetricsHandlerState {
    /// The `/metrics` body: with a DRT, its combined output, which includes
    /// this service's registry once it is attached; otherwise this service's
    /// own registry.
    fn render(&self) -> anyhow::Result<String> {
        if let Some(drt_metrics) = &self.drt_metrics {
            return drt_metrics.prometheus_expfmt_combined();
        }
        let mut buffer = vec![];
        prometheus::TextEncoder::new().encode(&self.registry.gather(), &mut buffer)?;
        Ok(String::from_utf8(buffer)?)
    }
}

/// Renders on the blocking pool, since the gather runs update callbacks, some
/// of which take the Python GIL. Concurrent scrapes share one render rather
/// than each gathering the whole tree; a panicking render is logged at error
/// by the coalescer.
async fn handler_metrics(State(state): State<Arc<MetricsHandlerState>>) -> impl IntoResponse {
    let render_state = state.clone();
    match state.scrapes.render(move || render_state.render()).await {
        Ok(metrics) => (
            StatusCode::OK,
            [(
                axum::http::header::CONTENT_TYPE,
                "text/plain; charset=utf-8",
            )],
            metrics,
        )
            .into_response(),
        Err(error) => {
            tracing::warn!(%error, "Failed to encode metrics");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to encode metrics",
            )
                .into_response()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_runtime::metrics::{AttachedPrometheusRegistry, MetricsRegistry};

    fn declared(text: &str) -> Vec<&str> {
        text.lines()
            .filter_map(|line| line.strip_prefix("# TYPE "))
            .filter_map(|rest| rest.split_whitespace().next())
            .collect()
    }

    fn counter(registry: &Registry, name: &str) {
        registry
            .register(Box::new(prometheus::IntCounter::new(name, "help").unwrap()))
            .unwrap();
    }

    /// Wire the handler state the way `HttpService::build` does: the local
    /// registry attached to the DRT tree, the handler serving the tree.
    fn attached(
        local: Registry,
        drt: &MetricsRegistry,
    ) -> (MetricsHandlerState, AttachedPrometheusRegistry) {
        let attachment = drt.add_prometheus_registry(local.clone());
        let state = MetricsHandlerState {
            registry: local,
            drt_metrics: Some(drt.clone()),
            scrapes: ScrapeCoalescer::new(),
        };
        (state, attachment)
    }

    /// Concurrent scrapes share one render instead of each gathering the
    /// whole tree on the blocking pool. Mirrors the system-status server's
    /// `scrapes_queue_on_the_gate_and_share_the_next_render`.
    #[test]
    fn concurrent_scrapes_share_one_render() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .max_blocking_threads(2)
            .enable_all()
            .build()
            .expect("runtime");
        rt.block_on(async {
            // A DRT-tree callback that reports each render start and blocks
            // until the test releases it.
            let drt = MetricsRegistry::new();
            let (started_tx, mut started) = tokio::sync::mpsc::unbounded_channel();
            let (release, release_rx) = std::sync::mpsc::channel::<()>();
            let release_rx = std::sync::Mutex::new(release_rx);
            drt.add_expfmt_callback(Arc::new(move || {
                let _ = started_tx.send(());
                release_rx.lock().unwrap().recv().expect("release");
                Ok("engine_metric 1\n".to_string())
            }));
            let local = Registry::new();
            counter(&local, "dynamo_frontend_requests_total");
            let (state, _attachment) = attached(local, &drt);
            let state = Arc::new(state);
            let handler = || {
                let state = state.clone();
                Box::pin(async move {
                    let response = handler_metrics(State(state)).await.into_response();
                    assert_eq!(response.status(), StatusCode::OK);
                    axum::body::to_bytes(response.into_body(), usize::MAX)
                        .await
                        .expect("body")
                })
            };

            // The first scrape is rendering when two more arrive. Polling
            // each to Pending samples its arrival and parks it on the gate
            // before the first render is released, so both arrivals precede
            // the second render.
            let within = std::time::Duration::from_secs(5);
            let first = tokio::spawn(handler());
            tokio::time::timeout(within, started.recv())
                .await
                .expect("first render started")
                .expect("started");
            let mut second = handler();
            let mut third = handler();
            assert!(futures::poll!(second.as_mut()).is_pending());
            assert!(futures::poll!(third.as_mut()).is_pending());
            let second = tokio::spawn(second);
            let third = tokio::spawn(third);

            // The second scrape renders once the first finishes; the third
            // arrived before that render started and shares it.
            release.send(()).unwrap();
            tokio::time::timeout(within, first)
                .await
                .expect("first scrape finished")
                .expect("first scrape");
            tokio::time::timeout(within, started.recv())
                .await
                .expect("second render started")
                .expect("started");
            release.send(()).unwrap();
            let second = tokio::time::timeout(within, second)
                .await
                .expect("second scrape finished")
                .expect("second scrape");
            let third = tokio::time::timeout(within, third)
                .await
                .expect("third scrape finished")
                .expect("third scrape");
            assert_eq!(second, third);
            let text = std::str::from_utf8(&second).unwrap();
            assert!(text.contains("engine_metric 1"), "{text}");
            assert!(text.contains("dynamo_frontend_requests_total"), "{text}");
            assert!(
                started.try_recv().is_err(),
                "the third scrape must share the second render, not start its own"
            );
        });
    }

    /// A frontend family whose type conflicts with a DRT family of the same
    /// name is skipped (#18910): the DRT tree is gathered first, so its
    /// family wins, and every other frontend family is still served.
    #[test]
    fn conflicting_frontend_family_loses_to_drt_and_others_are_served() {
        let drt = MetricsRegistry::new();
        let gauge = prometheus::IntGauge::new("dynamo_conflict", "gauge help").unwrap();
        gauge.set(3);
        drt.get_prometheus_registry()
            .register(Box::new(gauge))
            .unwrap();
        let local = Registry::new();
        counter(&local, "dynamo_conflict");
        counter(&local, "dynamo_frontend_requests_total");
        let (state, _attachment) = attached(local, &drt);

        let text = state.render().unwrap();
        assert!(
            text.lines()
                .any(|line| line == "# TYPE dynamo_conflict gauge"),
            "{text}"
        );
        assert!(
            text.lines().any(|line| line == "dynamo_conflict 3"),
            "{text}"
        );
        assert_eq!(
            declared(&text),
            ["dynamo_conflict", "dynamo_frontend_requests_total"],
            "{text}"
        );
    }
}
