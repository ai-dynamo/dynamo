// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transport-agnostic worker metric ingestion into [`DataLayerWriter`].
//!
//! Any producer — Prometheus scrape, HTTP JSON poll, gRPC streaming (`grpc_ingest`),
//! or an in-process push channel (NATS/ZMQ/OpenEngine) — normalizes observations into
//! [`WorkerMetricBatch`] and writes them through [`DataLayerWriter::ingest_batch`].

use std::collections::{BTreeMap, HashMap};
use std::time::Duration;

use async_trait::async_trait;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use serde::Deserialize;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::layer::{DataLayerWriter, now_epoch_ms};

/// Normalized metric batch for one worker rank from any transport.
#[derive(Debug, Clone)]
pub struct WorkerMetricBatch {
    pub worker: WorkerWithDpRank,
    pub observed_at_ms: u64,
    pub kv_used_blocks: Option<u64>,
    pub metrics: Vec<(String, f64)>,
    pub urgent: bool,
}

impl WorkerMetricBatch {
    pub fn new(worker: WorkerWithDpRank, observed_at_ms: u64) -> Self {
        Self {
            worker,
            observed_at_ms: if observed_at_ms == 0 {
                now_epoch_ms()
            } else {
                observed_at_ms
            },
            kv_used_blocks: None,
            metrics: Vec::new(),
            urgent: false,
        }
    }

    pub fn with_kv_used_blocks(mut self, blocks: Option<u64>) -> Self {
        self.kv_used_blocks = blocks;
        self
    }

    pub fn with_urgent(mut self, urgent: bool) -> Self {
        self.urgent = urgent;
        self
    }

    pub fn push_metric(mut self, name: impl Into<String>, value: f64) -> Self {
        if value.is_finite() {
            self.metrics.push((name.into(), value));
        }
        self
    }
}

/// Pluggable background metric producer feeding one [`DataLayerWriter`].
#[async_trait]
pub trait WorkerMetricSource: Send + 'static {
    fn name(&self) -> &str;

    async fn run(self: Box<Self>, writer: DataLayerWriter, cancel: CancellationToken);
}

/// Manages a heterogeneous set of [`WorkerMetricSource`] tasks (Prometheus, HTTP JSON,
/// gRPC stream, push channels) feeding one pool's [`DataLayerWriter`].
pub struct MetricIngestManager {
    writer: DataLayerWriter,
    cancel: CancellationToken,
    tasks: Vec<JoinHandle<()>>,
}

impl MetricIngestManager {
    pub fn new(writer: DataLayerWriter, cancel: CancellationToken) -> Self {
        Self {
            writer,
            cancel: cancel.child_token(),
            tasks: Vec::new(),
        }
    }

    pub fn spawn(&mut self, source: impl WorkerMetricSource) {
        let writer = self.writer.clone();
        let cancel = self.cancel.child_token();
        let boxed: Box<dyn WorkerMetricSource> = Box::new(source);
        self.tasks.push(tokio::spawn(async move {
            boxed.run(writer, cancel).await;
        }));
    }

    pub async fn shutdown(mut self) {
        self.cancel.cancel();
        for task in std::mem::take(&mut self.tasks) {
            let _ = task.await;
        }
    }
}

impl Drop for MetricIngestManager {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

/// In-process push source backed by a `tokio::sync::mpsc::Receiver<WorkerMetricBatch>`.
///
/// Use this to adapt event-plane subscriptions (NATS, ZMQ), OpenEngine `Control.GetLoad`
/// pollers, or custom engine callbacks into [`DataLayer`].
pub struct ChannelMetricSource {
    label: String,
    rx: mpsc::Receiver<WorkerMetricBatch>,
}

impl ChannelMetricSource {
    pub fn new(label: impl Into<String>, rx: mpsc::Receiver<WorkerMetricBatch>) -> Self {
        Self {
            label: label.into(),
            rx,
        }
    }
}

#[async_trait]
impl WorkerMetricSource for ChannelMetricSource {
    fn name(&self) -> &str {
        &self.label
    }

    async fn run(mut self: Box<Self>, writer: DataLayerWriter, cancel: CancellationToken) {
        loop {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => break,
                batch = self.rx.recv() => match batch {
                    Some(batch) => writer.ingest_batch(&batch),
                    None => break,
                }
            }
        }
    }
}

/// HTTP JSON metric scraper (for endpoints returning `{"observed_at_ms", "engine_load", "metrics"}`).
pub struct HttpJsonMetricSource {
    label: String,
    worker: WorkerWithDpRank,
    addr: String,
    path: String,
    interval: Duration,
    urgent: bool,
}

impl HttpJsonMetricSource {
    pub fn new(
        worker: WorkerWithDpRank,
        addr: impl Into<String>,
        path: impl Into<String>,
        interval: Duration,
    ) -> Self {
        let addr = addr.into();
        let path = path.into();
        Self {
            label: format!("http-json({addr}{path})"),
            worker,
            addr,
            path,
            interval: interval.max(Duration::from_millis(10)),
            urgent: true,
        }
    }

    pub fn with_urgent(mut self, urgent: bool) -> Self {
        self.urgent = urgent;
        self
    }
}

#[derive(Debug, Deserialize)]
struct JsonEngineLoad {
    #[serde(default)]
    used_kv_blocks: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct JsonMetricsPayload {
    #[serde(default)]
    observed_at_ms: u64,
    #[serde(default)]
    engine_load: Option<JsonEngineLoad>,
    #[serde(default)]
    metrics: BTreeMap<String, f64>,
}

#[async_trait]
impl WorkerMetricSource for HttpJsonMetricSource {
    fn name(&self) -> &str {
        &self.label
    }

    async fn run(self: Box<Self>, writer: DataLayerWriter, cancel: CancellationToken) {
        let mut ticker = tokio::time::interval(self.interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => break,
                _ = ticker.tick() => {
                    match http_get_body(&self.addr, &self.path).await {
                        Ok(body) => match serde_json::from_str::<JsonMetricsPayload>(&body) {
                            Ok(payload) => {
                                let mut batch = WorkerMetricBatch::new(self.worker, payload.observed_at_ms)
                                    .with_kv_used_blocks(payload.engine_load.and_then(|l| l.used_kv_blocks))
                                    .with_urgent(self.urgent);
                                for (k, v) in payload.metrics {
                                    if v.is_finite() {
                                        batch.metrics.push((k, v));
                                    }
                                }
                                writer.ingest_batch(&batch);
                            }
                            Err(err) => {
                                tracing::debug!(source = %self.label, error = %err, "failed to parse HTTP JSON metrics payload");
                            }
                        },
                        Err(err) => {
                            tracing::debug!(source = %self.label, error = %err, "failed to scrape HTTP JSON metrics");
                        }
                    }
                }
            }
        }
    }
}

/// Prometheus text exposition scraper (e.g. `/metrics` from vLLM, SGLang, TRT-LLM, or `dynamo-server`).
pub struct PrometheusMetricSource {
    label: String,
    worker: WorkerWithDpRank,
    addr: String,
    path: String,
    interval: Duration,
    /// Optional `prometheus_metric_name -> datalayer_metric_name` filter/remap.
    /// When empty, all finite numeric samples are ingested under their Prometheus name.
    metric_map: HashMap<String, String>,
    /// Optional Prometheus metric name whose value populates `kv_used_blocks`.
    kv_used_blocks_metric: Option<String>,
    urgent: bool,
}

impl PrometheusMetricSource {
    pub fn new(
        worker: WorkerWithDpRank,
        addr: impl Into<String>,
        path: impl Into<String>,
        interval: Duration,
    ) -> Self {
        let addr = addr.into();
        let path = path.into();
        Self {
            label: format!("prometheus({addr}{path})"),
            worker,
            addr,
            path,
            interval: interval.max(Duration::from_millis(10)),
            metric_map: HashMap::new(),
            kv_used_blocks_metric: None,
            urgent: false,
        }
    }

    /// Map a Prometheus metric name into a DataLayer custom metric name.
    pub fn with_metric_mapping(
        mut self,
        prom_name: impl Into<String>,
        datalayer_name: impl Into<String>,
    ) -> Self {
        self.metric_map
            .insert(prom_name.into(), datalayer_name.into());
        self
    }

    /// Designate a Prometheus gauge whose rounded value updates `kv_used_blocks`.
    pub fn with_kv_used_blocks_metric(mut self, prom_name: impl Into<String>) -> Self {
        self.kv_used_blocks_metric = Some(prom_name.into());
        self
    }

    pub fn with_urgent(mut self, urgent: bool) -> Self {
        self.urgent = urgent;
        self
    }
}

#[async_trait]
impl WorkerMetricSource for PrometheusMetricSource {
    fn name(&self) -> &str {
        &self.label
    }

    async fn run(self: Box<Self>, writer: DataLayerWriter, cancel: CancellationToken) {
        let mut ticker = tokio::time::interval(self.interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => break,
                _ = ticker.tick() => {
                    match http_get_body(&self.addr, &self.path).await {
                        Ok(body) => {
                            let samples = parse_prometheus_text(&body);
                            let mut batch = WorkerMetricBatch::new(self.worker, now_epoch_ms())
                                .with_urgent(self.urgent);
                            for (prom_name, value) in samples {
                                if self.kv_used_blocks_metric.as_deref() == Some(prom_name.as_str())
                                    && value >= 0.0
                                {
                                    batch.kv_used_blocks = Some(value.round() as u64);
                                }
                                if self.metric_map.is_empty() {
                                    batch.metrics.push((prom_name, value));
                                } else if let Some(target_name) = self.metric_map.get(&prom_name) {
                                    batch.metrics.push((target_name.clone(), value));
                                }
                            }
                            writer.ingest_batch(&batch);
                        }
                        Err(err) => {
                            tracing::debug!(source = %self.label, error = %err, "failed to scrape Prometheus metrics");
                        }
                    }
                }
            }
        }
    }
}

/// Parse Prometheus text exposition lines (`metric_name[{labels}] value [timestamp]`)
/// into `(metric_name, f64)` pairs, ignoring comments, blank lines, and non-finite values.
pub fn parse_prometheus_text(body: &str) -> Vec<(String, f64)> {
    let mut out = Vec::new();
    for raw_line in body.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (metric_part, rest) = if let Some(open) = line.find('{') {
            let Some(close) = find_closing_brace(line, open) else {
                continue;
            };
            (&line[..open], line[close + 1..].trim_start())
        } else {
            let mut parts = line.splitn(2, char::is_whitespace);
            let Some(name) = parts.next() else {
                continue;
            };
            (name, parts.next().unwrap_or("").trim_start())
        };
        let metric_name = metric_part.trim();
        if metric_name.is_empty() {
            continue;
        }
        let Some(val_token) = rest.split_whitespace().next() else {
            continue;
        };
        if let Ok(value) = val_token.parse::<f64>()
            && value.is_finite()
        {
            out.push((metric_name.to_string(), value));
        }
    }
    out
}

fn find_closing_brace(line: &str, open: usize) -> Option<usize> {
    let mut in_quotes = false;
    let mut escaped = false;
    for (rel_idx, ch) in line[open + 1..].char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => escaped = true,
            '"' => in_quotes = !in_quotes,
            '}' if !in_quotes => return Some(open + 1 + rel_idx),
            _ => {}
        }
    }
    None
}

async fn http_get_body(addr: &str, path: &str) -> std::io::Result<String> {
    let mut stream = TcpStream::connect(addr).await?;
    let req = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).await?;
    stream.flush().await?;

    let mut resp = Vec::new();
    stream.read_to_end(&mut resp).await?;
    let text = String::from_utf8(resp)
        .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
    let Some((head, body)) = text.split_once("\r\n\r\n") else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "malformed HTTP response",
        ));
    };
    let status = head.lines().next().unwrap_or("");
    if !status.contains(" 200 ") {
        return Err(std::io::Error::other(format!("HTTP error: {status}")));
    }
    Ok(body.to_string())
}
