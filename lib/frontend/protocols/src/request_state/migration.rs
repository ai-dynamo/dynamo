// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! State shared by the attempts of one request across migration retries.

use std::sync::{Arc, Mutex, OnceLock};

use dynamo_admission::host::AbortCause;
use dynamo_error::{DynamoError, ErrorType, match_error_chain};
use dynamo_router_protocol::worker::WorkerId;
use dynamo_scheduler::host::RequestLifecycle;

use crate::worker::preprocessor::PreprocessedRequest;

/// Rebuilds a request whose engine-native format owns state the canonical
/// fields do not carry, such as a `/generate` body's own token budget. The
/// service that owns the format implements it; the migration operator calls it.
pub trait RequestContinuation: Send + Sync {
    /// Update the engine-native body for the attempt after `delivered_tokens`
    /// generated tokens, once the canonical fields have been rebased; `Err`
    /// says why the request cannot continue.
    fn next_attempt(
        &self,
        delivered_tokens: usize,
        request: &mut PreprocessedRequest,
    ) -> Result<(), String>;
}

/// One attempt's remote prefill booking, releasable before the attempt that
/// made it completes. The router that made the booking implements this;
/// [`MigrationState`] only parks the handle for a committed retry to run.
pub trait PrefillBookingRelease: std::fmt::Debug + Send + Sync {
    /// Release the booking. The booking is gone when the future resolves.
    fn release(&self) -> futures::future::BoxFuture<'_, ()>;
}

/// Frontend-local state shared by every attempt from one migration manager.
/// The selected router records a failed worker before the error is exposed;
/// later attempts use the accumulated set as an attempt-local exclusion.
#[derive(Debug, Clone, Default)]
pub struct MigrationState {
    inner: Arc<OnceLock<Mutex<MigrationStateInner>>>,
}

#[derive(Debug, Default)]
struct MigrationStateInner {
    excluded_worker_ids: Vec<WorkerId>,
    excluded_prefill_worker_ids: Vec<WorkerId>,
    last_error: Option<DynamoError>,
    request_lifecycle: Option<Box<RequestLifecycle>>,
    prefill_release: Option<Box<dyn PrefillBookingRelease>>,
    stop_for_retry: bool,
}

impl MigrationState {
    fn record_failure_into(
        &self,
        worker_id: WorkerId,
        error: Option<DynamoError>,
        target: impl FnOnce(&mut MigrationStateInner) -> &mut Vec<WorkerId>,
    ) {
        let mut inner = self
            .inner
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let excluded = target(&mut inner);
        if !excluded.contains(&worker_id) {
            excluded.push(worker_id);
        }
        if error.is_some() {
            inner.last_error = error;
        }
    }

    pub fn record_failure(&self, worker_id: WorkerId, error: Option<DynamoError>) {
        self.record_failure_into(worker_id, error, |inner| &mut inner.excluded_worker_ids);
    }

    pub fn record_prefill_failure(&self, worker_id: WorkerId, error: Option<DynamoError>) {
        self.record_failure_into(worker_id, error, |inner| {
            &mut inner.excluded_prefill_worker_ids
        });
    }

    pub fn excluded_worker_ids(&self) -> Vec<WorkerId> {
        let Some(inner) = self.inner.get() else {
            return Vec::new();
        };
        inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .excluded_worker_ids
            .clone()
    }

    pub fn excluded_worker_ids_for_phase(
        &self,
        phase: super::tracker::RequestPhase,
    ) -> Vec<WorkerId> {
        let Some(inner) = self.inner.get() else {
            return Vec::new();
        };
        let guard = inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut excluded = guard.excluded_worker_ids.clone();
        if phase == super::tracker::RequestPhase::Prefill {
            for &worker_id in &guard.excluded_prefill_worker_ids {
                if !excluded.contains(&worker_id) {
                    excluded.push(worker_id);
                }
            }
        }
        excluded
    }

    pub fn exhausted_error(&self) -> Option<DynamoError> {
        let inner = self.inner.get()?;
        let last_error = inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .last_error
            .clone()?;
        let (error_type, message) = if match_error_chain(
            &last_error,
            &[ErrorType::WorkerOverloaded],
            &[ErrorType::ResourceExhausted],
        ) {
            (
                ErrorType::ResourceExhausted,
                "all eligible workers rejected the request as overloaded",
            )
        } else {
            (
                ErrorType::Unavailable,
                "no untried eligible worker remains after migration",
            )
        };
        Some(
            DynamoError::builder()
                .error_type(error_type)
                .message(message)
                .build(),
        )
    }

    pub fn take_request_lifecycle(&self) -> Option<Box<RequestLifecycle>> {
        self.inner
            .get()?
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .request_lifecycle
            .take()
    }

    pub fn store_request_lifecycle(&self, lifecycle: Box<RequestLifecycle>) {
        let replaced = self
            .inner
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .request_lifecycle
            .replace(lifecycle);
        if let Some(replaced) = replaced {
            tracing::warn!(
                replaced = ?replaced,
                "Replacing an unclaimed request-classifier migration lifecycle"
            );
        }
    }

    pub fn abort_request_lifecycle(&self, error: Option<&AbortCause>) {
        let Some(mut lifecycle) = self.take_request_lifecycle() else {
            return;
        };
        lifecycle.abort(error.map(owned_abort_error));
    }

    /// Mark the next stop of this request's decode stream as one Migration
    /// will retry, so decode's routing host parks the classifier lifecycle for
    /// the retry instead of aborting it. The prefill hop marks the stop after a
    /// migratable prefill failure and takes the mark back once decode has ended.
    pub fn mark_stop_for_retry(&self) {
        self.inner
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stop_for_retry = true;
    }

    /// Take the mark set by [`Self::mark_stop_for_retry`], clearing it.
    pub fn take_stop_for_retry(&self) -> bool {
        self.inner.get().is_some_and(|inner| {
            std::mem::take(
                &mut inner
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .stop_for_retry,
            )
        })
    }

    /// Park the latest attempt's remote prefill booking. Its prefill can
    /// outlive a failed decode to serve an in-flight KV transfer, so only a
    /// committed retry, which re-books the same request ID, releases it early.
    pub fn store_prefill_release(&self, release: Box<dyn PrefillBookingRelease>) {
        self.inner
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .prefill_release = Some(release);
    }

    pub fn take_prefill_release(&self) -> Option<Box<dyn PrefillBookingRelease>> {
        self.inner
            .get()?
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .prefill_release
            .take()
    }
}

/// Owned abort payload for classifier lifecycle events: the typed
/// [`DynamoError`] from the chain when one exists, else the whole chain
/// converted so the root cause survives.
pub fn owned_abort_error(error: &AbortCause) -> Arc<AbortCause> {
    let mut cause: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(current) = cause {
        if let Some(dynamo_error) = current.downcast_ref::<DynamoError>() {
            return Arc::new(dynamo_error.clone());
        }
        cause = current.source();
    }
    Arc::new(DynamoError::from(
        error as &(dyn std::error::Error + 'static),
    ))
}

#[cfg(test)]
mod tests {
    use super::super::tracker::RequestPhase;
    use super::*;

    #[test]
    fn prefill_failure_excludes_prefill_phase_without_hiding_decode_worker() {
        let state = MigrationState::default();
        state.record_prefill_failure(7, None);
        assert!(state.excluded_worker_ids().is_empty());
        assert_eq!(
            state.excluded_worker_ids_for_phase(RequestPhase::Decode),
            Vec::<u64>::new()
        );
        assert_eq!(
            state.excluded_worker_ids_for_phase(RequestPhase::Aggregated),
            Vec::<u64>::new()
        );
        assert_eq!(
            state.excluded_worker_ids_for_phase(RequestPhase::Prefill),
            vec![7]
        );

        state.record_failure(9, None);
        assert_eq!(state.excluded_worker_ids(), vec![9]);
        assert_eq!(
            state.excluded_worker_ids_for_phase(RequestPhase::Decode),
            vec![9]
        );
        assert_eq!(
            state.excluded_worker_ids_for_phase(RequestPhase::Prefill),
            vec![9, 7]
        );
    }
}
