// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opt-in, generation-scoped cancellation and terminal-delivery barriers.

use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, AtomicU8, Ordering},
};
use tokio::sync::Notify;

#[derive(Default)]
struct State {
    cancel: OnceLock<Arc<dyn Fn() + Send + Sync>>,
    cancelled: AtomicBool,
    cancellation_delivered: AtomicBool,
    dispatch_started: AtomicBool,
    terminal: AtomicU8,
    delivered: Notify,
}

/// A handle to one logical request, never to a later reuse of its request ID.
/// Only classifiers opting into request control receive handles. Experimental.
#[derive(Clone, Default)]
pub struct RequestControlHandle(Arc<State>);

impl std::fmt::Debug for RequestControlHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestControlHandle")
            .finish_non_exhaustive()
    }
}

impl RequestControlHandle {
    pub(super) fn is_cancelled(&self) -> bool {
        self.0.cancelled.load(Ordering::Acquire)
    }
    /// Whether the host entered a transmission attempt. Absence of `Sent` alone
    /// cannot prove that a worker received no work when an asynchronous send fails.
    pub fn dispatch_started(&self) -> bool {
        self.0.dispatch_started.load(Ordering::Acquire)
    }
    pub(super) fn mark_dispatch_started(&self) {
        self.0.dispatch_started.store(true, Ordering::Release);
    }
    pub(super) fn bind(&self, cancel: Arc<dyn Fn() + Send + Sync>) {
        let _ = self.0.cancel.set(cancel);
        self.deliver_cancellation();
    }

    pub(super) fn cancel(&self) {
        self.0.cancelled.store(true, Ordering::Release);
        self.deliver_cancellation();
    }

    fn deliver_cancellation(&self) {
        if self.0.cancelled.load(Ordering::Acquire)
            && let Some(cancel) = self.0.cancel.get()
            && !self.0.cancellation_delivered.swap(true, Ordering::AcqRel)
        {
            cancel();
        }
    }

    pub(super) fn delivered(&self, success: bool) {
        self.0
            .terminal
            .store(if success { 1 } else { 2 }, Ordering::Release);
        self.0.delivered.notify_waiters();
    }

    pub(super) async fn wait(&self) -> bool {
        loop {
            let notified = self.0.delivered.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            match self.0.terminal.load(Ordering::Acquire) {
                1 => return true,
                2 => return false,
                _ => notified.await,
            }
        }
    }
}

/// The classifier cannot safely admit work until its dependency recovers.
/// Hosts return a sanitized service-unavailable response, keeping the reason in logs.
#[derive(Debug, thiserror::Error)]
#[error("request classifier unavailable: {0}")]
pub struct RequestClassifierUnavailable(pub String);
