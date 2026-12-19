// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Transport-agnostic worker metric ingestion into [`DataLayerWriter`].
//!
//! Any transport (gRPC streaming via `grpc_ingest`, or future Prometheus/HTTP/NATS/ZMQ
//! adapters) implements [`WorkerMetricSource`], normalizes observations into
//! [`WorkerMetricBatch`], and writes through [`DataLayerWriter::ingest_batch`].

use async_trait::async_trait;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::layer::{DataLayerWriter, now_epoch_ms};

/// Normalized metric batch for one worker rank from any transport.
#[derive(Debug, Clone)]
pub struct WorkerMetricBatch {
    pub worker: WorkerWithDpRank,
    /// When the router received the batch, on the router's clock; the writer stores nothing
    /// later than its own clock. A source must not pass a worker's clock through.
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
    /// Names the source in the log when its task fails.
    fn name(&self) -> &str;

    async fn run(self: Box<Self>, writer: DataLayerWriter, cancel: CancellationToken);
}

/// Manages a set of [`WorkerMetricSource`] tasks feeding one pool's [`DataLayerWriter`].
pub struct MetricIngestManager {
    writer: DataLayerWriter,
    cancel: CancellationToken,
    /// Each source's name and task.
    tasks: Vec<(String, JoinHandle<()>)>,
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
        let name = source.name().to_owned();
        let boxed: Box<dyn WorkerMetricSource> = Box::new(source);
        let task = tokio::spawn(async move {
            boxed.run(writer, cancel).await;
        });
        self.tasks.push((name, task));
    }

    /// Cancel every source and wait for its task. A source that panicked is logged: its
    /// worker's samples stopped updating when it did.
    pub async fn shutdown(mut self) {
        self.cancel.cancel();
        for (name, task) in std::mem::take(&mut self.tasks) {
            if let Err(error) = task.await
                && error.is_panic()
            {
                tracing::error!(source = %name, %error, "worker metric source panicked");
            }
        }
    }
}

impl Drop for MetricIngestManager {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

/// In-process push source backed by a `tokio::sync::mpsc::Receiver<WorkerMetricBatch>`.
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
                    Some(batch) => {
                        writer.ingest_batch(&batch);
                    }
                    None => break,
                }
            }
        }
    }
}
