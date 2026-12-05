// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shadow taps mirror the live request stream, and optionally the responses,
//! of a frontend to event-plane topics, so that a shadow deployment can be
//! driven with production traffic.
//!
//! The tap is a pipeline operator linked just above migration. There it sees
//! every request as a `PreprocessedRequest`, whichever public API or chat
//! processor produced it, and sees each client request once: migration
//! replays a request below the tap when a worker fails.
//!
//! With `DYN_SHADOW_TAP_CONFIG` unset the operator is not linked, so a
//! frontend without taps pays nothing.

mod config;
mod envelope;
mod filter;
mod publisher;
mod tap;

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, LazyLock, Mutex};

use anyhow::{Context, Result};
use dynamo_runtime::DistributedRuntime;
use dynamo_runtime::config::environment_names::llm::shadow::DYN_SHADOW_TAP_CONFIG;
use dynamo_runtime::metrics::MetricsHierarchy;
use dynamo_runtime::transports::event_plane::EventPublisher;
use tokio_util::sync::CancellationToken;

pub use config::{Capture, ResponseOptions, ShadowConfig, TapSpec};
pub use envelope::{
    ENVELOPE_SCHEMA_VERSION, ShadowChoice, ShadowEnvelope, ShadowOrigin, ShadowOutcome,
    ShadowResponse,
};
pub use tap::{ShadowChunk, ShadowTap};
use tap::{TapCounters, TapQueue};

/// The taps of one runtime, shared by every pipeline built on it.
pub type ShadowTaps = Arc<[Arc<TapQueue>]>;

/// Taps belong to the `DistributedRuntime` that created them: their
/// publishers use its transport and stop on its shutdown token. One process
/// can hold several runtimes, at once or one after another, so a process-wide
/// tap set would hand a second runtime queues that nothing drains.
#[derive(Default)]
struct Registry {
    runtimes: Mutex<HashMap<u64, (ShadowTaps, CancellationToken)>>,
    /// Held across `get_or_init`. Several inputs can share one runtime and
    /// start at the same time; a second start would register the same metrics
    /// again and fail, or open a second set of publishers.
    starting: tokio::sync::Mutex<()>,
}

impl Registry {
    /// Every lookup drops the taps of stopped runtimes. The shutdown task in
    /// [`taps`] does the same, but a runtime can be dropped before its tasks
    /// run again.
    fn live(&self, runtime_id: u64) -> Option<ShadowTaps> {
        let mut runtimes = self.runtimes.lock().expect("shadow tap registry poisoned");
        runtimes.retain(|_, (_, shutdown)| !shutdown.is_cancelled());
        runtimes.get(&runtime_id).map(|(taps, _)| Arc::clone(taps))
    }

    fn forget(&self, runtime_id: u64) {
        let mut runtimes = self.runtimes.lock().expect("shadow tap registry poisoned");
        runtimes.remove(&runtime_id);
    }

    async fn get_or_init<F, Fut>(
        &self,
        runtime_id: u64,
        shutdown: CancellationToken,
        start: F,
    ) -> Result<ShadowTaps>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<ShadowTaps>>,
    {
        let _starting = self.starting.lock().await;
        if let Some(taps) = self.live(runtime_id) {
            return Ok(taps);
        }
        let taps = start().await?;
        self.insert(runtime_id, Arc::clone(&taps), shutdown);
        Ok(taps)
    }

    fn insert(&self, runtime_id: u64, taps: ShadowTaps, shutdown: CancellationToken) {
        let mut runtimes = self.runtimes.lock().expect("shadow tap registry poisoned");
        runtimes.insert(runtime_id, (taps, shutdown));
    }
}

static REGISTRY: LazyLock<Registry> = LazyLock::new(Registry::default);

// Every pipeline build reads `DYN_SHADOW_TAP_CONFIG`, and tests run in
// parallel in one process. A test that set the variable would hand its config
// to every other test, so tests name their config through this task-local.
#[cfg(any(test, feature = "testing"))]
tokio::task_local! {
    pub static TEST_CONFIG_PATH: Option<PathBuf>;
}

fn config_path() -> Option<PathBuf> {
    #[cfg(any(test, feature = "testing"))]
    if let Ok(path) = TEST_CONFIG_PATH.try_with(Clone::clone) {
        return path;
    }
    std::env::var_os(DYN_SHADOW_TAP_CONFIG)
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
}

/// The taps of a runtime, started on first use, or `None` when none are
/// configured and nothing is linked.
///
/// Startup calls this so that a wrong config stops the frontend: a typo in a
/// filter name must not mirror more data than the operator intended. Every
/// pipeline builder calls it too, so an entry point that skips the startup
/// call still gets its taps, and a set config is never silently ignored.
pub async fn taps(drt: &DistributedRuntime) -> Result<Option<ShadowTaps>> {
    if let Some(taps) = REGISTRY.live(drt.connection_id()) {
        return Ok(Some(taps));
    }
    let Some(path) = config_path() else {
        return Ok(None);
    };
    let config = ShadowConfig::from_path(&path)?;
    if config.taps.is_empty() {
        return Ok(None);
    }
    let runtime_id = drt.connection_id();
    let shutdown = drt.child_token();
    REGISTRY
        .get_or_init(runtime_id, shutdown.clone(), || async {
            let taps = start_taps(drt, config).await?;
            // A process can create and stop many runtimes and never look up
            // taps again, so the entry must not wait for the next lookup.
            drt.runtime().secondary().spawn(async move {
                shutdown.cancelled().await;
                REGISTRY.forget(runtime_id);
            });
            Ok(taps)
        })
        .await
        .map(Some)
}

/// Whether `DYN_SHADOW_TAP_CONFIG` names a config, without starting anything.
pub fn is_configured() -> bool {
    config_path().is_some()
}

/// Every step that can fail for a transient reason runs before anything that
/// outlives a failure. A start that fails must leave no metric collectors and
/// no publisher tasks, or a second start on the same runtime could not succeed.
async fn start_taps(drt: &DistributedRuntime, config: ShadowConfig) -> Result<ShadowTaps> {
    let namespace = drt.namespace(config.namespace.clone())?;

    let mut publishers = Vec::with_capacity(config.taps.len());
    for spec in config.taps {
        // `capacity` bounds what the frontend holds for a shadow that has
        // stopped reading. The ZMQ socket queues behind the tap queue, and its
        // default mark of 100,000 messages would let long prompts reach
        // gigabytes, so it gets the same bound.
        let send_hwm = i32::try_from(spec.capacity).unwrap_or(i32::MAX);
        let publisher = EventPublisher::for_namespace_with_zmq_send_hwm(
            &namespace,
            spec.topic.clone(),
            send_hwm,
        )
        .await
        .with_context(|| format!("shadow tap `{}`: creating publisher", spec.name))?;
        publishers.push((spec, publisher));
    }

    let metrics = namespace.metrics();
    let queued = metrics.create_intcountervec(
        "shadow_tap_queued_total",
        "Records a shadow tap queued for publishing",
        &["tap"],
        &[],
    )?;
    // `reason` tells a slow consumer (`full`) from a dead publisher (`closed`).
    let dropped = metrics.create_intcountervec(
        "shadow_tap_dropped_total",
        "Records a shadow tap dropped: the queue was full, or the publisher task was gone",
        &["tap", "reason"],
        &[],
    )?;
    let publish_errors = metrics.create_intcountervec(
        "shadow_tap_publish_errors_total",
        "Records a shadow tap failed to publish",
        &["tap"],
        &[],
    )?;

    let mut taps = Vec::with_capacity(publishers.len());
    for (spec, publisher) in publishers {
        let name = spec.name.to_string();
        tracing::info!(
            tap = name,
            namespace = config.namespace,
            topic = spec.topic,
            capture = ?spec.capture,
            filters = ?spec.filters.names,
            capacity = spec.capacity,
            "shadow tap enabled"
        );
        let counters = TapCounters {
            queued: queued.with_label_values(&[&name]),
            dropped_full: dropped.with_label_values(&[&name, "full"]),
            dropped_closed: dropped.with_label_values(&[&name, "closed"]),
        };
        let (queue, receiver) = TapQueue::new(spec, counters);
        drt.runtime().secondary().spawn(publisher::run(
            name.clone(),
            receiver,
            publisher,
            publish_errors.with_label_values(&[&name]),
            drt.child_token(),
        ));
        taps.push(queue);
    }

    Ok(taps.into())
}

/// The operator that feeds every tap of a set from one pipeline.
pub fn tap_for(taps: &ShadowTaps, origin: ShadowOrigin) -> Arc<ShadowTap> {
    ShadowTap::new(taps.to_vec(), origin)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn queue_set() -> ShadowTaps {
        let config =
            ShadowConfig::from_yaml("schema_version: 1\ntaps:\n  - {name: t, capture: request}\n")
                .unwrap();
        config
            .taps
            .into_iter()
            .map(|spec| TapQueue::new(spec, tap::tests::counters()).0)
            .collect()
    }

    #[test]
    fn taps_belong_to_one_runtime_and_end_with_it() {
        let registry = Registry::default();
        let first = CancellationToken::new();
        registry.insert(1, queue_set(), first.clone());

        assert!(registry.live(1).is_some());
        assert!(
            registry.live(2).is_none(),
            "another runtime has no taps yet"
        );

        first.cancel();
        assert!(
            registry.live(1).is_none(),
            "a stopped runtime has no live taps"
        );

        let second = queue_set();
        registry.insert(2, Arc::clone(&second), CancellationToken::new());
        assert!(Arc::ptr_eq(&registry.live(2).unwrap(), &second));
        assert_eq!(registry.runtimes.lock().unwrap().len(), 1);
    }

    #[test]
    fn a_lookup_drops_the_taps_of_stopped_runtimes() {
        let registry = Registry::default();
        let stopped = CancellationToken::new();
        registry.insert(1, queue_set(), stopped.clone());
        stopped.cancel();

        assert!(registry.live(2).is_none());
        assert!(registry.runtimes.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn runtime_shutdown_drops_its_taps_without_a_later_lookup() {
        let config = config_file("schema_version: 1\ntaps:\n  - {name: t, capture: request}\n");
        TEST_CONFIG_PATH
            .scope(Some(config.path().to_path_buf()), async {
                let drt = process_local_runtime().await;
                let runtime_id = drt.connection_id();
                taps(&drt).await.unwrap().unwrap();
                drt.shutdown();

                let dropped = async {
                    while REGISTRY.runtimes.lock().unwrap().contains_key(&runtime_id) {
                        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                    }
                };
                tokio::time::timeout(std::time::Duration::from_secs(5), dropped)
                    .await
                    .expect("shutdown must remove the runtime's taps from the registry");
            })
            .await;
    }

    #[tokio::test]
    async fn concurrent_starts_for_one_runtime_run_once() {
        let registry = Registry::default();
        let starts = AtomicUsize::new(0);
        let start = || async {
            starts.fetch_add(1, Ordering::SeqCst);
            tokio::task::yield_now().await;
            Ok(queue_set())
        };
        let shutdown = CancellationToken::new();

        let (first, second) = tokio::join!(
            registry.get_or_init(7, shutdown.clone(), start),
            registry.get_or_init(7, shutdown.clone(), start),
        );
        assert_eq!(starts.load(Ordering::SeqCst), 1);
        assert!(Arc::ptr_eq(&first.unwrap(), &second.unwrap()));
    }

    #[tokio::test]
    async fn a_failed_start_registers_nothing() {
        let registry = Registry::default();
        let failed = registry
            .get_or_init(7, CancellationToken::new(), || async {
                anyhow::bail!("no transport")
            })
            .await;
        assert!(failed.is_err());
        assert!(registry.live(7).is_none());
    }

    async fn process_local_runtime() -> DistributedRuntime {
        DistributedRuntime::new(
            dynamo_runtime::Runtime::from_current().unwrap(),
            dynamo_runtime::distributed::DistributedConfig::process_local(),
        )
        .await
        .unwrap()
    }

    fn config_file(yaml: &str) -> tempfile::NamedTempFile {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), yaml).unwrap();
        file
    }

    #[tokio::test]
    async fn lookup_starts_the_taps_without_a_startup_call() {
        let config = config_file("schema_version: 1\ntaps:\n  - {name: t, capture: request}\n");
        TEST_CONFIG_PATH
            .scope(Some(config.path().to_path_buf()), async {
                let drt = process_local_runtime().await;
                let first = taps(&drt).await.unwrap().expect("config names one tap");
                let second = taps(&drt).await.unwrap().unwrap();
                assert!(Arc::ptr_eq(&first, &second), "one tap set per runtime");

                let other = process_local_runtime().await;
                let theirs = taps(&other).await.unwrap().unwrap();
                assert!(!Arc::ptr_eq(&first, &theirs), "each runtime owns its taps");
            })
            .await;
    }

    #[tokio::test]
    async fn no_config_means_no_taps_and_a_bad_config_is_an_error() {
        TEST_CONFIG_PATH
            .scope(None, async {
                let drt = process_local_runtime().await;
                assert!(taps(&drt).await.unwrap().is_none());
            })
            .await;

        let config = config_file(
            "schema_version: 1\ntaps:\n  - {name: t, capture: request, filters: [nope]}\n",
        );
        TEST_CONFIG_PATH
            .scope(Some(config.path().to_path_buf()), async {
                let drt = process_local_runtime().await;
                assert!(taps(&drt).await.is_err());
            })
            .await;
    }
}
