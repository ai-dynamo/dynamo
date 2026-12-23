// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! State shared by the attempts of one request across migration retries.

use std::sync::{Arc, Mutex, OnceLock};

use dynamo_admission::host::AbortCause;
use dynamo_error::{DynamoError, ErrorType};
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
    last_error: Option<DynamoError>,
    request_lifecycle: Option<Box<RequestLifecycle>>,
    prefill_release: Option<Box<dyn PrefillBookingRelease>>,
    stop_for_retry: bool,
}

impl MigrationState {
    pub fn record_failure(&self, worker_id: WorkerId, error: Option<DynamoError>) {
        let mut inner = self
            .inner
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !inner.excluded_worker_ids.contains(&worker_id) {
            inner.excluded_worker_ids.push(worker_id);
        }
        if error.is_some() {
            inner.last_error = error;
        }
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

    pub fn exhausted_error(&self) -> Option<DynamoError> {
        let inner = self.inner.get()?;
        let last_error = inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .last_error
            .clone()?;
        let (error_type, message) = if is_worker_overloaded(&last_error) {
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

const WORKER_OVERLOADED_REASON: &str = "capacity.worker_overloaded";

fn is_worker_overloaded(err: &(dyn std::error::Error + 'static)) -> bool {
    let mut current = Some(err);
    let mut found = false;
    while let Some(error) = current {
        if let Some(error) = error.downcast_ref::<DynamoError>() {
            if error.error_type() == ErrorType::ResourceExhausted
                && error.reason().as_str() != WORKER_OVERLOADED_REASON
            {
                return false;
            }
            if error.class() == ErrorType::CapacityExhausted
                && error.reason().as_str() == WORKER_OVERLOADED_REASON
            {
                found = true;
            }
        }
        current = error.source();
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip_pre_stream_overload(error_type: ErrorType) -> DynamoError {
        let worker_err = DynamoError::builder()
            .error_type(error_type)
            .message("Server overloaded: worker at capacity")
            .build();
        let wire = serde_json::to_vec(&worker_err).expect("serialize worker overload");
        let decoded: DynamoError =
            serde_json::from_slice(&wire).expect("deserialize worker overload");
        DynamoError::builder()
            .error_type(ErrorType::CannotConnect)
            .message("Worker generate() failed before response stream")
            .cause(decoded)
            .build()
    }

    #[test]
    fn exhausted_error_preserves_wire_decoded_whole_worker_overload() {
        let state = MigrationState::default();
        state.record_failure(
            1,
            Some(roundtrip_pre_stream_overload(ErrorType::WorkerOverloaded)),
        );
        let err = state.exhausted_error().expect("exhausted error");
        assert_eq!(err.error_type(), ErrorType::ResourceExhausted);
    }

    #[test]
    fn exhausted_error_preserves_wire_decoded_rank_overload() {
        let state = MigrationState::default();
        state.record_failure(
            1,
            Some(roundtrip_pre_stream_overload(
                ErrorType::WorkerRankOverloaded(4),
            )),
        );
        let err = state.exhausted_error().expect("exhausted error");
        assert_eq!(err.error_type(), ErrorType::ResourceExhausted);
    }

    #[test]
    fn exhausted_error_keeps_pool_exhaustion_and_transport_errors_unavailable() {
        let pool_state = MigrationState::default();
        pool_state.record_failure(
            1,
            Some(
                DynamoError::builder()
                    .error_type(ErrorType::ResourceExhausted)
                    .message("pool exhausted")
                    .build(),
            ),
        );
        assert_eq!(
            pool_state
                .exhausted_error()
                .expect("pool error")
                .error_type(),
            ErrorType::Unavailable
        );

        let conn_state = MigrationState::default();
        conn_state.record_failure(
            1,
            Some(
                DynamoError::builder()
                    .error_type(ErrorType::CannotConnect)
                    .message("connection refused")
                    .build(),
            ),
        );
        assert_eq!(
            conn_state
                .exhausted_error()
                .expect("conn error")
                .error_type(),
            ErrorType::Unavailable
        );
    }
}
