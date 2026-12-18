// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! State shared by the attempts of one request across migration retries.

use std::sync::{Arc, Mutex, OnceLock};

use dynamo_admission::host::AbortCause;
use dynamo_error::{DynamoError, ErrorType};
use dynamo_router_protocol::worker::WorkerId;
use dynamo_scheduler::host::RequestLifecycle;

use crate::request_state::tracker::RequestPhase;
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
struct MigrationExclusionBucket {
    excluded_worker_ids: Vec<WorkerId>,
    last_error: Option<DynamoError>,
}

impl MigrationExclusionBucket {
    fn record(&mut self, worker_id: WorkerId, error: Option<DynamoError>) {
        if !self.excluded_worker_ids.contains(&worker_id) {
            self.excluded_worker_ids.push(worker_id);
        }
        if error.is_some() {
            self.last_error = error;
        }
    }

    fn exhausted_error(&self) -> Option<DynamoError> {
        self.last_error.as_ref().map(build_exhausted_error)
    }
}

#[derive(Debug, Default)]
struct MigrationStateInner {
    decode_or_aggregated: MigrationExclusionBucket,
    prefill: MigrationExclusionBucket,
    encoder: MigrationExclusionBucket,
    request_lifecycle: Option<Box<RequestLifecycle>>,
    prefill_release: Option<Box<dyn PrefillBookingRelease>>,
    stop_for_retry: bool,
}

impl MigrationStateInner {
    fn bucket(&self, phase: RequestPhase) -> &MigrationExclusionBucket {
        match phase {
            RequestPhase::Prefill => &self.prefill,
            RequestPhase::Decode | RequestPhase::Aggregated => &self.decode_or_aggregated,
        }
    }

    fn bucket_mut(&mut self, phase: RequestPhase) -> &mut MigrationExclusionBucket {
        match phase {
            RequestPhase::Prefill => &mut self.prefill,
            RequestPhase::Decode | RequestPhase::Aggregated => &mut self.decode_or_aggregated,
        }
    }
}

fn is_worker_overloaded_chain(err: &(dyn std::error::Error + 'static)) -> bool {
    let mut found = false;
    let mut current = Some(err);
    while let Some(cause) = current {
        if let Some(error) = cause.downcast_ref::<DynamoError>()
            && error.class() == ErrorType::CapacityExhausted
        {
            match error.reason().as_str() {
                "capacity.worker_overloaded" => found = true,
                "capacity.pool_exhausted" | "capacity.exhausted" => return false,
                _ => {}
            }
        }
        current = cause.source();
    }
    found
}

fn build_exhausted_error(last_error: &DynamoError) -> DynamoError {
    let (error_type, message) = if is_worker_overloaded_chain(last_error) {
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
    DynamoError::builder()
        .error_type(error_type)
        .message(message)
        .build()
}

impl MigrationState {
    pub fn record_failure_for_phase(
        &self,
        phase: RequestPhase,
        worker_id: WorkerId,
        error: Option<DynamoError>,
    ) {
        let mut inner = self
            .inner
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.bucket_mut(phase).record(worker_id, error);
    }

    pub fn excluded_worker_ids_for_phase(&self, phase: RequestPhase) -> Vec<WorkerId> {
        let Some(inner) = self.inner.get() else {
            return Vec::new();
        };
        inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .bucket(phase)
            .excluded_worker_ids
            .clone()
    }

    pub fn exhausted_error_for_phase(&self, phase: RequestPhase) -> Option<DynamoError> {
        let inner = self.inner.get()?;
        inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .bucket(phase)
            .exhausted_error()
    }

    pub fn record_failure(&self, worker_id: WorkerId, error: Option<DynamoError>) {
        self.record_failure_for_phase(RequestPhase::Aggregated, worker_id, error);
    }

    pub fn excluded_worker_ids(&self) -> Vec<WorkerId> {
        self.excluded_worker_ids_for_phase(RequestPhase::Aggregated)
    }

    pub fn exhausted_error(&self) -> Option<DynamoError> {
        self.exhausted_error_for_phase(RequestPhase::Aggregated)
    }

    pub fn record_encoder_failure(&self, worker_id: WorkerId, error: Option<DynamoError>) {
        let mut inner = self
            .inner
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.encoder.record(worker_id, error);
    }

    pub fn excluded_encoder_worker_ids(&self) -> Vec<WorkerId> {
        let Some(inner) = self.inner.get() else {
            return Vec::new();
        };
        inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .encoder
            .excluded_worker_ids
            .clone()
    }

    pub fn encoder_exhausted_error(&self) -> Option<DynamoError> {
        let inner = self.inner.get()?;
        inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .encoder
            .exhausted_error()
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
    use super::*;
    use dynamo_error::{BackendError, ErrorReason};

    #[test]
    fn exhausted_error_preserves_serialized_worker_overload_semantics() {
        let wire = serde_json::to_vec(
            &DynamoError::builder()
                .error_type(ErrorType::WorkerOverloaded)
                .message("worker queue full")
                .build(),
        )
        .unwrap();
        let decoded: DynamoError = serde_json::from_slice(&wire).unwrap();
        assert_eq!(decoded.error_type(), ErrorType::ResourceExhausted);
        assert_eq!(decoded.reason().as_str(), "capacity.worker_overloaded");

        let state = MigrationState::default();
        state.record_failure(101, Some(decoded));
        let exhausted = state.exhausted_error().unwrap();
        assert_eq!(exhausted.error_type(), ErrorType::ResourceExhausted);

        // Pool-wide exhaustion and dispatch cancellations stay Unavailable.
        let pool = DynamoError::builder()
            .error_type(ErrorType::ResourceExhausted)
            .reason(ErrorReason::new("capacity.pool_exhausted").unwrap())
            .message("pool exhausted")
            .build();
        state.record_failure(202, Some(pool));
        assert_eq!(
            state.exhausted_error().unwrap().error_type(),
            ErrorType::Unavailable
        );

        let cancelled = DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::Cancelled))
            .message("cancelled")
            .build();
        state.record_encoder_failure(303, Some(cancelled));
        assert_eq!(
            state.encoder_exhausted_error().unwrap().error_type(),
            ErrorType::Unavailable
        );
        assert_eq!(state.excluded_encoder_worker_ids(), vec![303]);
        assert_eq!(state.excluded_worker_ids(), vec![101, 202]);

        // Prefill failures stay isolated from decode/aggregated and encoder buckets.
        let prefill_overload = DynamoError::builder()
            .error_type(ErrorType::WorkerOverloaded)
            .message("prefill worker overloaded")
            .build();
        state.record_failure_for_phase(RequestPhase::Prefill, 404, Some(prefill_overload));
        assert_eq!(
            state.excluded_worker_ids_for_phase(RequestPhase::Prefill),
            vec![404]
        );
        assert_eq!(
            state
                .exhausted_error_for_phase(RequestPhase::Prefill)
                .unwrap()
                .error_type(),
            ErrorType::ResourceExhausted
        );
        assert_eq!(
            state.excluded_worker_ids_for_phase(RequestPhase::Decode),
            vec![101, 202]
        );
        assert_eq!(
            state
                .exhausted_error_for_phase(RequestPhase::Decode)
                .unwrap()
                .error_type(),
            ErrorType::Unavailable
        );
        assert_eq!(state.excluded_encoder_worker_ids(), vec![303]);
    }
}
