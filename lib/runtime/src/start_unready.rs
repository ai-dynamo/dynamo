// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A worker that starts unready and is marked ready by a controller.
//!
//! A worker that starts unready registers its endpoint instances with `ready: false`. Routers
//! discover them and prepare for them, but only a request that names the worker reaches it.
//! A controller marks the worker ready once it has checked it. The worker then sets `ready`
//! on its own discovery records, which keep their lease.
//!
//! The state lasts for the life of the process: every new process starts unready again, and
//! a worker that was marked ready stays ready.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::config::environment_names::discovery::DYN_START_UNREADY;
use crate::discovery::{Discovery, DiscoveryInstance, DiscoverySpec};

/// Whether one worker process still waits to be marked ready.
#[derive(Debug)]
pub struct StartUnready {
    unready: AtomicBool,
    /// Under Kubernetes discovery the readiness of the worker's Pod decides whether routers
    /// select it. No worker starts unready there and none is marked ready.
    kubernetes_discovery: bool,
    /// Orders the writers of this worker's endpoint records. An endpoint registers under a
    /// read guard and marking the worker ready rewrites the records under the write guard, so
    /// it never misses a record that is being written unready, and two calls never overlap.
    records: tokio::sync::RwLock<()>,
}

/// Kept by an endpoint from reading the state until its discovery record is written.
struct UnreadyRegistration<'a> {
    state: &'a StartUnready,
    _records: tokio::sync::RwLockReadGuard<'a, ()>,
}

impl UnreadyRegistration<'_> {
    /// Whether the endpoint registers unready.
    fn unready(&self) -> bool {
        self.state.is_unready()
    }
}

impl StartUnready {
    pub(crate) fn new(unready: bool) -> Self {
        Self {
            unready: AtomicBool::new(unready),
            kubernetes_discovery: false,
            records: tokio::sync::RwLock::new(()),
        }
    }

    /// The state this worker starts with, from [`DYN_START_UNREADY`]. A value that is not a
    /// boolean is an error: a typo must not start the worker ready.
    pub(crate) fn from_env(
        kubernetes_discovery: bool,
        system_server_enabled: bool,
    ) -> anyhow::Result<Self> {
        let unready = match std::env::var(DYN_START_UNREADY) {
            Ok(value) => Self::parse_setting(&value)?,
            Err(std::env::VarError::NotPresent) => false,
            Err(error) => anyhow::bail!("{DYN_START_UNREADY}: {error}"),
        };
        Self::starting(unready, kubernetes_discovery, system_server_enabled)
    }

    fn parse_setting(value: &str) -> anyhow::Result<bool> {
        crate::config::parse_bool(value).map_err(|error| {
            anyhow::anyhow!("{DYN_START_UNREADY}={value:?} is not a valid boolean: {error}")
        })
    }

    /// A worker that starts unready needs a way to become ready, so it must run where one
    /// exists. Under Kubernetes discovery the readiness of the worker's Pod decides, and
    /// without the system status server no controller could mark the worker ready.
    pub(crate) fn starting(
        unready: bool,
        kubernetes_discovery: bool,
        system_server_enabled: bool,
    ) -> anyhow::Result<Self> {
        if unready {
            anyhow::ensure!(
                !kubernetes_discovery,
                "{DYN_START_UNREADY} is not supported with Kubernetes discovery, where the \
                 readiness of the worker Pod decides"
            );
            anyhow::ensure!(
                system_server_enabled,
                "{DYN_START_UNREADY} needs the system status server to mark the worker ready: \
                 set DYN_SYSTEM_PORT"
            );
            tracing::info!(
                "this worker starts unready and takes no automatic routing until it is marked ready"
            );
        }
        Ok(Self {
            kubernetes_discovery,
            ..Self::new(unready)
        })
    }

    pub fn is_unready(&self) -> bool {
        self.unready.load(Ordering::Acquire)
    }

    /// Whether the readiness of the worker's Pod decides, not this process.
    pub(crate) fn kubernetes_discovery(&self) -> bool {
        self.kubernetes_discovery
    }

    pub(crate) fn set(&self, unready: bool) {
        self.unready.store(unready, Ordering::Release);
    }

    /// Start registering an endpoint. Keep the guard until the discovery record is written.
    async fn registration(&self) -> UnreadyRegistration<'_> {
        UnreadyRegistration {
            state: self,
            _records: self.records.read().await,
        }
    }

    /// The guard an endpoint holds while it registers, for a test that needs a call to wait.
    #[cfg(test)]
    pub(crate) async fn registering(&self) -> tokio::sync::RwLockReadGuard<'_, ()> {
        self.records.read().await
    }

    /// Register an endpoint of this worker: with `ready: false` while the worker waits to be
    /// marked ready, and as `spec` says otherwise. Every writer of this worker's endpoint
    /// records registers through here, so the state is read and the record written under
    /// one guard and marking the worker ready cannot miss the record.
    pub(crate) async fn register_endpoint(
        &self,
        discovery: &dyn Discovery,
        mut spec: DiscoverySpec,
    ) -> anyhow::Result<DiscoveryInstance> {
        let registration = self.registration().await;
        if registration.unready()
            && let DiscoverySpec::Endpoint { ready, .. } = &mut spec
        {
            *ready = false;
        }
        discovery.register(spec).await
    }

    /// Mark the worker ready. `update_records` sets `ready` on this worker's discovery
    /// records as one step and returns how many endpoint records the worker has.
    ///
    /// Nothing is written for a worker that `shutting_down` reports as withdrawing, or one
    /// with no endpoint record yet. The state is cleared only once the records are written,
    /// so a call that fails or is dropped part-way leaves the worker unready and can be
    /// repeated.
    pub(crate) async fn mark_ready(
        &self,
        shutting_down: impl FnOnce() -> bool,
        update_records: impl Future<Output = anyhow::Result<usize>>,
    ) -> Result<MarkReady, MarkReadyError> {
        if self.kubernetes_discovery {
            return Err(MarkReadyError::KubernetesDiscovery);
        }
        let _records = self.records.write().await;
        // Read under the guard: a call that waited for it must not publish a worker that
        // started shutting down meanwhile.
        if shutting_down() {
            return Err(MarkReadyError::ShuttingDown);
        }
        if !self.is_unready() {
            return Ok(MarkReady::AlreadyReady);
        }
        let endpoints = update_records.await.map_err(MarkReadyError::Discovery)?;
        if endpoints == 0 {
            return Err(MarkReadyError::NoEndpoint);
        }
        self.set(false);
        tracing::info!(endpoints, "marked the worker ready");
        Ok(MarkReady::Marked)
    }
}

/// What marking a worker ready did.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MarkReady {
    /// The worker was unready and is now routable.
    Marked,
    /// The worker was already ready. Repeating the call is safe.
    AlreadyReady,
}

#[derive(Debug, thiserror::Error)]
pub enum MarkReadyError {
    /// The request names another worker instance, typically the one this process replaced at
    /// the same address. This worker stays unready.
    #[error("worker {requested} is not this worker, which is worker {current}")]
    OtherWorker { requested: u64, current: u64 },
    /// The worker uses Kubernetes discovery, where the readiness of its Pod decides whether
    /// routers select it. No call changes that.
    #[error("this worker uses Kubernetes discovery, where the readiness of its Pod decides")]
    KubernetesDiscovery,
    /// The worker has started shutting down and is withdrawing from discovery. Nothing was
    /// written.
    #[error("this worker is shutting down")]
    ShuttingDown,
    /// The worker has registered no endpoint yet, so no router lists it and nothing could
    /// have checked it. It stays unready. Repeat the call once the worker is listed.
    #[error("this worker has registered no endpoint yet")]
    NoEndpoint,
    /// The discovery records could not be updated. No record changed, the worker is still
    /// unready, and the call can be repeated.
    #[error("failed to update the worker's discovery records: {0}")]
    Discovery(#[source] anyhow::Error),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starting_unready_is_refused_where_nothing_could_mark_the_worker_ready() {
        assert!(
            StartUnready::starting(true, false, true)
                .unwrap()
                .is_unready()
        );

        let kubernetes = StartUnready::starting(true, true, true)
            .unwrap_err()
            .to_string();
        assert!(kubernetes.contains("Kubernetes discovery"), "{kubernetes}");
        let no_server = StartUnready::starting(true, false, false)
            .unwrap_err()
            .to_string();
        assert!(no_server.contains("DYN_SYSTEM_PORT"), "{no_server}");

        // Without the setting the worker starts ready and nothing is checked.
        assert!(
            !StartUnready::starting(false, true, false)
                .unwrap()
                .is_unready()
        );
    }

    /// `DYN_START_UNREADY=tru` must not start the worker ready.
    #[test]
    fn a_setting_that_is_not_a_boolean_is_refused_by_name() {
        for (value, unready) in [("true", true), ("1", true), ("false", false), ("", false)] {
            assert_eq!(
                StartUnready::parse_setting(value).unwrap(),
                unready,
                "{value:?}"
            );
        }
        let error = StartUnready::parse_setting("tru").unwrap_err().to_string();
        assert!(
            error.starts_with(&format!(
                "{DYN_START_UNREADY}=\"tru\" is not a valid boolean"
            )),
            "{error}"
        );
    }

    /// A worker that is shutting down, has no endpoint record, or leaves readiness to its
    /// Pod is not marked ready, and stays as it was.
    #[tokio::test]
    async fn a_call_that_cannot_apply_writes_nothing_and_leaves_the_worker_unready() {
        let state = StartUnready::new(true);

        let shutting_down = state
            .mark_ready(|| true, async {
                panic!("a worker that is shutting down rewrote its records")
            })
            .await;
        assert!(matches!(shutting_down, Err(MarkReadyError::ShuttingDown)));
        assert!(state.is_unready());

        let no_endpoint = state.mark_ready(|| false, async { Ok(0) }).await;
        assert!(matches!(no_endpoint, Err(MarkReadyError::NoEndpoint)));
        assert!(state.is_unready());

        let pod_decides = StartUnready::starting(false, true, true).unwrap();
        assert!(pod_decides.kubernetes_discovery());
        let kubernetes = pod_decides
            .mark_ready(|| false, async {
                panic!("a worker under Kubernetes discovery rewrote its records")
            })
            .await;
        assert!(matches!(
            kubernetes,
            Err(MarkReadyError::KubernetesDiscovery)
        ));
    }

    #[tokio::test]
    async fn a_failed_call_leaves_the_worker_unready_and_a_retry_completes_it() {
        let state = StartUnready::new(true);

        let failed = state
            .mark_ready(|| false, async {
                Err(anyhow::anyhow!("discovery is down"))
            })
            .await;
        assert!(matches!(failed, Err(MarkReadyError::Discovery(_))));
        assert!(state.is_unready());

        assert_eq!(
            state.mark_ready(|| false, async { Ok(1) }).await.unwrap(),
            MarkReady::Marked
        );
        assert!(!state.is_unready());

        // A repeat does not touch the records again.
        let repeat = state
            .mark_ready(|| false, async {
                panic!("a ready worker rewrote its records")
            })
            .await;
        assert_eq!(repeat.unwrap(), MarkReady::AlreadyReady);
    }

    /// A controller that gives up closes the connection, which drops the call part-way.
    #[tokio::test]
    async fn an_interrupted_call_leaves_the_worker_unready() {
        let state = StartUnready::new(true);

        let mut interrupted = Box::pin(state.mark_ready(|| false, std::future::pending()));
        assert!(futures::poll!(&mut interrupted).is_pending());
        drop(interrupted);
        assert!(state.is_unready());

        assert_eq!(
            state.mark_ready(|| false, async { Ok(1) }).await.unwrap(),
            MarkReady::Marked
        );
    }

    /// An endpoint that read the state before the worker is marked ready must have its record
    /// written before the records are updated, or it would stay unready with nothing left to
    /// mark it ready.
    #[tokio::test]
    async fn marking_ready_waits_for_an_endpoint_that_is_registering() {
        let state = StartUnready::new(true);
        let updated = std::sync::atomic::AtomicBool::new(false);

        let registration = state.registration().await;
        assert!(registration.unready());
        let mut mark_ready = Box::pin(state.mark_ready(|| false, async {
            updated.store(true, Ordering::Release);
            Ok(1)
        }));
        assert!(futures::poll!(&mut mark_ready).is_pending());
        assert!(!updated.load(Ordering::Acquire));

        drop(registration);
        assert_eq!(mark_ready.await.unwrap(), MarkReady::Marked);
        assert!(updated.load(Ordering::Acquire));
        assert!(!state.registration().await.unready());
    }
}
