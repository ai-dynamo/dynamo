// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use dynamo_router_protocol::WorkerType;
use dynamo_router_protocol::columns::WorkerInfo;
use tokio::sync::broadcast;
use tokio::time::Instant;

use super::{ForwardPass, PoolWorker};

/// Cached discovery inputs for one router. Workers appear and disappear as the
/// host processes registration updates; this does not probe worker health.
#[derive(Clone)]
pub struct RequestClassifierContext {
    block_size: Arc<AtomicU32>,
    workers: Arc<dyn Fn() -> Vec<WorkerInfo> + Send + Sync>,
    /// Absent where the host serves no pool view, as in a test that sets none.
    pools: Option<Arc<dyn Fn(WorkerType) -> Vec<PoolWorker> + Send + Sync>>,
    /// Absent where the host has no source of forward passes.
    forward_passes: Option<Arc<dyn Fn() -> broadcast::Receiver<Arc<ForwardPass>> + Send + Sync>>,
    /// Replaces the tokio clock, when the host drives time.
    clock: Option<Arc<dyn Fn() -> Instant + Send + Sync>>,
    metrics: prometheus::Registry,
}

impl RequestClassifierContext {
    /// The callback must return cached state without blocking I/O.
    pub fn new(
        block_size: u32,
        workers: impl Fn() -> Vec<WorkerInfo> + Send + Sync + 'static,
    ) -> Self {
        Self::with_shared_block_size(Arc::new(AtomicU32::new(block_size)), workers)
    }

    /// The host's constructor: see `host::request_classifier_context`.
    pub(crate) fn with_shared_block_size(
        block_size: Arc<AtomicU32>,
        workers: impl Fn() -> Vec<WorkerInfo> + Send + Sync + 'static,
    ) -> Self {
        Self {
            block_size,
            workers: Arc::new(workers),
            pools: None,
            forward_passes: None,
            clock: None,
            metrics: prometheus::Registry::new(),
        }
    }

    /// The host's way to supply [`Self::pool`]: see `host::with_pools`.
    pub(crate) fn with_pools(
        mut self,
        pools: impl Fn(WorkerType) -> Vec<PoolWorker> + Send + Sync + 'static,
    ) -> Self {
        self.pools = Some(Arc::new(pools));
        self
    }

    /// The host's way to supply [`Self::forward_passes`]: see `host::with_forward_passes`.
    pub(crate) fn with_forward_passes(
        mut self,
        subscribe: impl Fn() -> broadcast::Receiver<Arc<ForwardPass>> + Send + Sync + 'static,
    ) -> Self {
        self.forward_passes = Some(Arc::new(subscribe));
        self
    }

    /// The host's way to drive time: see `host::with_clock`.
    pub(crate) fn with_clock(mut self, now: impl Fn() -> Instant + Send + Sync + 'static) -> Self {
        self.clock = Some(Arc::new(now));
        self
    }

    /// The host's way to serve [`Self::metrics`]: see `host::with_metrics`.
    pub(crate) fn with_metrics(mut self, metrics: prometheus::Registry) -> Self {
        self.metrics = metrics;
        self
    }

    /// The registry to register the classifier's own metrics on, once, when it is built. The
    /// router serves them with its own at `/metrics`, for as long as this classifier runs. It
    /// names a metric `dynamo_component_router_plugin_<name>` and adds the `dynamo_namespace`,
    /// `dynamo_component` and `model` labels, so do not declare those. Give every other label a
    /// small, known set of values: never a request, session or tenant ID, nor a worker.
    ///
    /// Where the host serves no metrics, as in a test, it is a registry of its own that a test
    /// reads with `gather`.
    pub fn metrics(&self) -> &prometheus::Registry {
        &self.metrics
    }

    /// The KV block size of the workers this context reports. A host that keeps one
    /// classifier while its worker pool is rebuilt changes it, so read it where it is used,
    /// not once when the classifier is built.
    pub fn block_size(&self) -> u32 {
        self.block_size.load(Ordering::Acquire)
    }

    /// The registered ranks this classifier's router selects from: the prefill pool in
    /// disaggregated serving. [`Self::pool`] has the decode pool and live KV use.
    pub fn workers(&self) -> Vec<WorkerInfo> {
        (self.workers)()
    }

    /// The registered ranks of the model's `role` pool: [`WorkerType::Prefill`] and
    /// [`WorkerType::Decode`] in disaggregated serving, else [`WorkerType::Aggregated`]. Empty
    /// for a role this model does not run, and until its first worker registers.
    ///
    /// Each call reads the host's cached state, without I/O, and builds the rows. Read it once
    /// per decision and keep the result for that decision.
    pub fn pool(&self, role: WorkerType) -> Vec<PoolWorker> {
        self.pools
            .as_ref()
            .map_or_else(Vec::new, |pools| pools(role))
    }

    /// Subscribe to the forward passes that the engines of this model's pools report from now
    /// on, in prefill and decode alike. The router reads them only once a classifier calls
    /// this, so call it once, when the classifier is built, and keep the receiver.
    ///
    /// By default a worker publishes a pass when its load changed, not every pass; with
    /// `DYN_FPM_PUBLISH_MODE=full` it publishes all of them. [`ForwardPass::missed_reports`]
    /// says when some are missing, and the router logs it. The reports are best effort. A
    /// receiver that falls behind reads `Lagged` and goes on with the oldest pass still kept.
    /// Where the host has no source, as in a test that sets none, the receiver reads `Closed`.
    pub fn forward_passes(&self) -> broadcast::Receiver<Arc<ForwardPass>> {
        match &self.forward_passes {
            Some(subscribe) => subscribe(),
            None => broadcast::channel(1).1,
        }
    }

    /// The time the host runs on: the clock of `ClassifyRequest::ingress_at` and of
    /// `ClassifyEvent::at`. A classifier that times its decisions reads it here and not from
    /// `Instant::now`, so that a test or a replay can drive its time.
    pub fn now(&self) -> Instant {
        self.clock.as_ref().map_or_else(Instant::now, |now| now())
    }
}

impl std::fmt::Debug for RequestClassifierContext {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RequestClassifierContext")
            .field("block_size", &self.block_size())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[tokio::test(start_paused = true)]
    async fn time_follows_the_host_clock_and_else_tokio() {
        let context = RequestClassifierContext::new(16, Vec::new);
        let start = context.now();
        tokio::time::advance(Duration::from_secs(1)).await;
        assert_eq!(context.now(), start + Duration::from_secs(1));

        let driven = context.with_clock(move || start + Duration::from_secs(60));
        assert_eq!(driven.clone().now(), start + Duration::from_secs(60));
    }

    #[tokio::test]
    async fn a_host_without_forward_passes_gives_a_closed_receiver() {
        let context = RequestClassifierContext::new(16, Vec::new);
        assert!(matches!(
            context.forward_passes().try_recv(),
            Err(broadcast::error::TryRecvError::Closed)
        ));
    }
}
