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

/// Whether one worker process still waits to be marked ready.
#[derive(Debug)]
pub struct StartUnready {
    unready: AtomicBool,
    /// Orders the writers of this worker's endpoint records. An endpoint registers under a
    /// read guard and marking the worker ready rewrites the records under the write guard, so
    /// it never misses a record that is being written unready, and two calls never overlap.
    records: tokio::sync::RwLock<()>,
}

/// Kept by an endpoint from reading the state until its discovery record is written.
pub(crate) struct UnreadyRegistration<'a> {
    state: &'a StartUnready,
    _records: tokio::sync::RwLockReadGuard<'a, ()>,
}

impl UnreadyRegistration<'_> {
    /// Whether the endpoint registers unready.
    pub(crate) fn unready(&self) -> bool {
        self.state.is_unready()
    }
}

impl StartUnready {
    pub(crate) fn new(unready: bool) -> Self {
        Self {
            unready: AtomicBool::new(unready),
            records: tokio::sync::RwLock::new(()),
        }
    }

    /// The state this worker starts with, from [`DYN_START_UNREADY`].
    pub(crate) fn from_env(
        kubernetes_discovery: bool,
        system_server_enabled: bool,
    ) -> anyhow::Result<Self> {
        Self::starting(
            crate::config::env_is_truthy(DYN_START_UNREADY),
            kubernetes_discovery,
            system_server_enabled,
        )
    }

    /// A worker that starts unready needs a way to become ready, so it must run where one
    /// exists. Under Kubernetes discovery the readiness of the worker's Pod decides, and
    /// without the system status server no controller could mark the worker ready.
    fn starting(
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
        Ok(Self::new(unready))
    }

    pub fn is_unready(&self) -> bool {
        self.unready.load(Ordering::Acquire)
    }

    pub(crate) fn set(&self, unready: bool) {
        self.unready.store(unready, Ordering::Release);
    }

    /// Start registering an endpoint. Keep the guard until the discovery record is written.
    pub(crate) async fn registration(&self) -> UnreadyRegistration<'_> {
        UnreadyRegistration {
            state: self,
            _records: self.records.read().await,
        }
    }

    /// Mark the worker ready. `update_records` sets `ready` on this worker's discovery
    /// records and returns how many changed.
    ///
    /// The state is cleared only once the records are written. A call that fails or is
    /// dropped part-way therefore leaves the worker unready, and repeating it completes it:
    /// the records it already updated are left as they are.
    pub(crate) async fn mark_ready(
        &self,
        update_records: impl Future<Output = anyhow::Result<usize>>,
    ) -> Result<MarkReady, MarkReadyError> {
        let _records = self.records.write().await;
        if !self.is_unready() {
            return Ok(MarkReady::AlreadyReady);
        }
        let endpoints = update_records.await.map_err(MarkReadyError::Discovery)?;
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
    /// The discovery records could not all be updated. The worker is still unready, and
    /// repeating the call completes it.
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

    #[tokio::test]
    async fn a_failed_call_leaves_the_worker_unready_and_a_retry_completes_it() {
        let state = StartUnready::new(true);

        let failed = state
            .mark_ready(async { Err(anyhow::anyhow!("discovery is down")) })
            .await;
        assert!(matches!(failed, Err(MarkReadyError::Discovery(_))));
        assert!(state.is_unready());

        assert_eq!(
            state.mark_ready(async { Ok(1) }).await.unwrap(),
            MarkReady::Marked
        );
        assert!(!state.is_unready());

        // A repeat does not touch the records again.
        let repeat = state
            .mark_ready(async { panic!("a ready worker rewrote its records") })
            .await;
        assert_eq!(repeat.unwrap(), MarkReady::AlreadyReady);
    }

    /// A controller that gives up closes the connection, which drops the call part-way.
    #[tokio::test]
    async fn an_interrupted_call_leaves_the_worker_unready() {
        let state = StartUnready::new(true);

        let mut interrupted = Box::pin(state.mark_ready(std::future::pending()));
        assert!(futures::poll!(&mut interrupted).is_pending());
        drop(interrupted);
        assert!(state.is_unready());

        assert_eq!(
            state.mark_ready(async { Ok(1) }).await.unwrap(),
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
        let mut mark_ready = Box::pin(state.mark_ready(async {
            updated.store(true, Ordering::Release);
            Ok(1)
        }));
        assert!(futures::poll!(&mut mark_ready).is_pending());
        assert!(!updated.load(Ordering::Acquire));

        drop(registration);
        assert_eq!(mark_ready.await.unwrap(), MarkReady::Marked);
        assert!(updated.load(Ordering::Acquire));
        // An endpoint that registers from now on is ready.
        assert!(!state.registration().await.unready());
    }
}
