// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Keep consuming prefill while decode runs, and return failures to the caller.

use std::{
    collections::{HashMap, HashSet},
    future::Future,
    sync::Arc,
    time::Duration,
};

use dynamo_runtime::{
    component::Client,
    error::{DynamoError, ErrorClass},
    pipeline::{AsyncEngineContext, AsyncEngineContextProvider, ManyOut, ResponseStream},
    protocols::{annotated::Annotated, maybe_error::MaybeError},
};
use futures::{StreamExt, stream};
use parking_lot::Mutex;
use tokio::task::JoinHandle;
use tracing::Instrument;

pub(crate) const PREFILL_HANDOFF_CONTEXT_KEY: &str = "prefill_handoff_context";
const HANDOFF_BLAME_THRESHOLD: usize = 2;
const MAX_TRACKED_HANDOFF_WORKERS: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HandoffBlameOutcome {
    /// Fewer than [`HANDOFF_BLAME_THRESHOLD`] decode partners timed out for this
    /// prefill worker, or the prefill worker was quarantined (by corroboration
    /// across multiple decode partners or singleton decode-pool fallback).
    SuspectPrefill { prefill_quarantined: bool },
    /// The decode worker was quarantined (after timing out across
    /// [`HANDOFF_BLAME_THRESHOLD`] distinct prefill workers or via singleton
    /// prefill-pool fallback).
    QuarantinedDecode,
}

#[derive(Default)]
pub(crate) struct HandoffBlameTracker {
    inner: Mutex<HandoffBlameState>,
}

#[derive(Default)]
struct HandoffBlameState {
    prefill_to_decodes: HashMap<u64, HashSet<u64>>,
    decode_to_prefills: HashMap<u64, HashSet<u64>>,
}

impl HandoffBlameTracker {
    pub(crate) fn record_success(&self, prefill_worker_id: u64, decode_worker_id: u64) {
        let mut state = self.inner.lock();
        Self::remove_partner(
            &mut state.prefill_to_decodes,
            prefill_worker_id,
            decode_worker_id,
        );
        Self::remove_partner(
            &mut state.decode_to_prefills,
            decode_worker_id,
            prefill_worker_id,
        );
    }

    pub(crate) fn record_timeout(
        &self,
        prefill_worker_id: u64,
        decode_worker_id: u64,
        prefill_client: &Client,
        decode_client: &Client,
    ) -> HandoffBlameOutcome {
        enum Blame {
            None,
            Prefill { corroborated: bool },
            Decode { corroborated: bool },
        }

        // Read pool sizes before taking `self.inner` so singleton pools never
        // wait indefinitely for a second distinct partner to confirm a fault.
        let prefill_pool_len = prefill_client.instance_ids_avail().len();
        let decode_pool_len = decode_client.instance_ids_avail().len();

        let blame = {
            let mut guard = self.inner.lock();
            let state = &mut *guard;
            if state.prefill_to_decodes.len() >= MAX_TRACKED_HANDOFF_WORKERS
                || state.decode_to_prefills.len() >= MAX_TRACKED_HANDOFF_WORKERS
            {
                state.prefill_to_decodes.clear();
                state.decode_to_prefills.clear();
            }
            let new_pair = state
                .prefill_to_decodes
                .entry(prefill_worker_id)
                .or_default()
                .insert(decode_worker_id);
            state
                .decode_to_prefills
                .entry(decode_worker_id)
                .or_default()
                .insert(prefill_worker_id);

            let prefill_hits = state
                .prefill_to_decodes
                .get(&prefill_worker_id)
                .map_or(0, HashSet::len);
            let decode_hits = state
                .decode_to_prefills
                .get(&decode_worker_id)
                .map_or(0, HashSet::len);

            if prefill_hits >= HANDOFF_BLAME_THRESHOLD {
                Self::clear_blamed_worker(
                    &mut state.prefill_to_decodes,
                    &mut state.decode_to_prefills,
                    prefill_worker_id,
                );
                Blame::Prefill { corroborated: true }
            } else if decode_hits >= HANDOFF_BLAME_THRESHOLD {
                Self::clear_blamed_worker(
                    &mut state.decode_to_prefills,
                    &mut state.prefill_to_decodes,
                    decode_worker_id,
                );
                Blame::Decode { corroborated: true }
            } else if prefill_pool_len < HANDOFF_BLAME_THRESHOLD {
                Self::clear_blamed_worker(
                    &mut state.decode_to_prefills,
                    &mut state.prefill_to_decodes,
                    decode_worker_id,
                );
                Blame::Decode {
                    corroborated: false,
                }
            } else if decode_pool_len < HANDOFF_BLAME_THRESHOLD && !new_pair {
                // Keep the first timeout as evidence against the sole decode worker.
                // A second prefill would implicate decode, a repeat implicates prefill.
                Self::clear_blamed_worker(
                    &mut state.prefill_to_decodes,
                    &mut state.decode_to_prefills,
                    prefill_worker_id,
                );
                Blame::Prefill {
                    corroborated: false,
                }
            } else {
                Blame::None
            }
        };

        match blame {
            Blame::Prefill { corroborated } => {
                if corroborated {
                    tracing::warn!(
                        prefill_worker_id,
                        decode_worker_id,
                        threshold = HANDOFF_BLAME_THRESHOLD,
                        "prefill worker timed out KV handoffs across multiple decode workers — quarantining prefill worker"
                    );
                } else {
                    tracing::warn!(
                        prefill_worker_id,
                        decode_worker_id,
                        decode_pool_len,
                        threshold = HANDOFF_BLAME_THRESHOLD,
                        "prefill worker repeatedly timed out KV handoff with singleton decode pool — falling back to per-worker prefill quarantine"
                    );
                }
                prefill_client.report_instance_down(prefill_worker_id);
                HandoffBlameOutcome::SuspectPrefill {
                    prefill_quarantined: true,
                }
            }
            Blame::Decode { corroborated } => {
                if corroborated {
                    tracing::warn!(
                        prefill_worker_id,
                        decode_worker_id,
                        threshold = HANDOFF_BLAME_THRESHOLD,
                        "decode worker timed out KV handoffs from multiple prefill workers — quarantining decode worker"
                    );
                } else {
                    tracing::warn!(
                        prefill_worker_id,
                        decode_worker_id,
                        prefill_pool_len,
                        threshold = HANDOFF_BLAME_THRESHOLD,
                        "decode worker timed out KV handoff with singleton prefill pool — falling back to per-worker decode quarantine"
                    );
                }
                decode_client.report_instance_down(decode_worker_id);
                HandoffBlameOutcome::QuarantinedDecode
            }
            Blame::None => HandoffBlameOutcome::SuspectPrefill {
                prefill_quarantined: false,
            },
        }
    }

    fn remove_partner(map: &mut HashMap<u64, HashSet<u64>>, worker_id: u64, partner_id: u64) {
        if let Some(partners) = map.get_mut(&worker_id) {
            partners.remove(&partner_id);
            if partners.is_empty() {
                map.remove(&worker_id);
            }
        }
    }

    fn clear_blamed_worker(
        primary: &mut HashMap<u64, HashSet<u64>>,
        secondary: &mut HashMap<u64, HashSet<u64>>,
        worker_id: u64,
    ) {
        primary.remove(&worker_id);
        secondary.retain(|_, partners| {
            partners.remove(&worker_id);
            !partners.is_empty()
        });
    }
}

#[derive(Clone)]
pub(crate) struct PrefillHandoffContext {
    pub(crate) prefill_client: Client,
    pub(crate) blame_tracker: Arc<HandoffBlameTracker>,
}

use super::PrefillError;
use crate::UnknownPolicyClassRefusal;
use dynamo_error::request_deadline_exceeded;
use dynamo_frontend_protocols::{
    request_state::migration::MigrationState,
    response_merge::{PREFILL_OUTPUT_ANNOTATION, PrefillNeed},
    worker::llm_backend::{FinishReason, LLMEngineOutput},
};

/// Prefill's last `engine_data`.
pub(super) type PrefillOutput = Option<Box<serde_json::Value>>;

/// Bounds the wait for stopped decode to end after a prefill failure. The
/// routing host's stream ends as soon as it sees the stop. Past this bound
/// decode's stream is dropped and the failure returned anyway, and a retry may
/// still find decode's booking, whose release the drop only queues.
const DECODE_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

/// Dropping the observer detaches the task: client disconnects must not abort a
/// prefill whose KV transfer may still be needed by the decode worker.
pub(super) struct PrefillTask(JoinHandle<Result<PrefillOutput, PrefillError>>);

/// Prefill's output as a stream item tagged with [`PREFILL_OUTPUT_ANNOTATION`].
fn output_item(output: PrefillOutput) -> Option<Annotated<LLMEngineOutput>> {
    let engine_data = Some(output?);
    Some(Annotated {
        event: Some(PREFILL_OUTPUT_ANNOTATION.to_string()),
        ..Annotated::from_data(LLMEngineOutput {
            engine_data,
            ..Default::default()
        })
    })
}

impl PrefillTask {
    /// Observe completion without dropping staged KV on client disconnect.
    pub(super) fn spawn(
        future: impl Future<Output = Result<PrefillOutput, PrefillError>> + Send + 'static,
        prefill_context: Arc<dyn AsyncEngineContext>,
    ) -> Self {
        Self::spawn_unlogged(async move {
            future
                .await
                .inspect_err(|error| Self::log_failure(error, prefill_context.as_ref()))
        })
    }

    /// Spawn a wrapper that delegates logging to its child, while logging its
    /// own failures explicitly so the same child error is not reported twice.
    pub(super) fn spawn_unlogged(
        future: impl Future<Output = Result<PrefillOutput, PrefillError>> + Send + 'static,
    ) -> Self {
        Self(tokio::spawn(future.instrument(tracing::Span::current())))
    }

    /// Keep intentional cancellation quiet without hiding unsolicited failures.
    pub(super) fn log_failure(error: &PrefillError, prefill_context: &dyn AsyncEngineContext) {
        if matches!(error, PrefillError::Cancelled) && prefill_context.is_stopped() {
            tracing::debug!(%error, "Prefill background task cancelled");
        } else {
            tracing::warn!(%error, "Prefill background task failed");
        }
    }

    /// Return the prefill result, including failures from the observer task.
    pub(super) async fn wait(self) -> Result<PrefillOutput, PrefillError> {
        self.0.await.map_err(|error| {
            tracing::warn!(%error, "Prefill background task did not complete");
            PrefillError::PrefillError(
                format!("Prefill background task did not complete: {error}"),
                Some(Box::new(error)),
            )
        })?
    }

    /// Reject backend failures and cancellation before accepting handoff completion.
    pub(super) fn check_output(output: &Annotated<LLMEngineOutput>) -> Result<(), PrefillError> {
        if let Some(error) = output.err() {
            return Err(PrefillError::PrefillError(
                format!("Prefill router returned error in output stream: {error}"),
                Some(Box::new(error)),
            ));
        }
        match output
            .data
            .as_ref()
            .and_then(|data| data.finish_reason.as_ref())
        {
            Some(FinishReason::Error(message)) => Err(PrefillError::PrefillError(
                format!("Prefill backend failed: {message}"),
                None,
            )),
            Some(FinishReason::Cancelled) => Err(PrefillError::Cancelled),
            _ => Ok(()),
        }
    }

    /// Observe prefill failures both during decode dispatch and while streaming.
    /// A failure while decode streams stops decode, waits up to
    /// `DECODE_DRAIN_TIMEOUT` for it to end, and drops it before returning the
    /// failure.
    /// Successful decode terminals wait only for required prefill metadata.
    /// After success, drain decode and await prefill cleanup; late failures are logged.
    /// `output` sends prefill's output into the stream as soon as prefill
    /// finishes (`BeforeLast`), or before any decode output (`BeforeFirst`).
    /// Omit `prefill_context` while an encoder export still requires consumption.
    /// `migration_state` is present when Migration can retry the request.
    pub(super) async fn forward_decode(
        self,
        decode: impl Future<Output = anyhow::Result<ManyOut<Annotated<LLMEngineOutput>>>>,
        request_context: Arc<dyn AsyncEngineContext>,
        output: PrefillNeed,
        prefill_context: Option<Arc<dyn AsyncEngineContext>>,
        migration_state: Option<MigrationState>,
    ) -> anyhow::Result<ManyOut<Annotated<LLMEngineOutput>>> {
        let emit = output != PrefillNeed::None; // Prefill metadata, not generated tokens.
        let mut completion = Box::pin(self.wait());
        tokio::pin!(decode);
        let mut response = tokio::select! {
            biased;
            result = &mut completion => {
                let prefill = result.inspect_err(|_| request_context.stop_generating())?;
                let response = decode.await?;
                if !emit {
                    return Ok(response);
                }
                let context = response.context();
                let stream = stream::iter(output_item(prefill)).chain(response);
                return Ok(ResponseStream::new(Box::pin(stream), context));
            }
            result = &mut decode => match result {
                Ok(response) => response,
                Err(error) => {
                    cancel_prefill_on_decode_error(&error, prefill_context.as_deref());
                    return Err(error);
                }
            },
        };
        // Move the completion future into the response stream. The task itself
        // keeps running if this stream is dropped during client cancellation.
        let context = response.context();
        let stream = async_stream::stream! {
            if output == PrefillNeed::BeforeFirst {
                // Admission refusals are the first decode stream item on this path.
                // Observe it while prefill is pending; buffer only one ordinary item
                // to preserve BeforeFirst ordering and backpressure.
                let mut first_decode_output = None;
                let mut decode_ended = false;
                let prefill_result = tokio::select! {
                    biased;
                    result = &mut completion => result,
                    item = response.next() => {
                        if let Some(error) = item.as_ref().and_then(|item| item.err())
                            && cancel_prefill_on_decode_rejection(&error, prefill_context.as_deref())
                        {
                            yield item.unwrap();
                            return;
                        }
                        decode_ended = item.is_none();
                        first_decode_output = item;
                        completion.as_mut().await
                    }
                };
                match prefill_result {
                    Ok(output) => {
                        if let Some(item) = output_item(output) {
                            yield item;
                        }
                    }
                    Err(error) => {
                        let failure = stop_decode(
                            error,
                            response,
                            decode_ended,
                            request_context.as_ref(),
                            migration_state.as_ref(),
                        )
                        .await;
                        yield failure;
                        return;
                    }
                }
                if let Some(output) = first_decode_output {
                    yield output;
                }
                // Prefill metadata/errors still need handling after decode EOF,
                // but an ended stream must not be polled again.
                if decode_ended {
                    return;
                }
                while let Some(output) = response.next().await {
                    yield output;
                }
                return;
            }
            loop {
                tokio::select! {
                    biased;
                    result = &mut completion => {
                        match result {
                            Ok(prefill) => if emit && let Some(item) = output_item(prefill) {
                                yield item;
                            },
                            Err(error) => {
                                let failure = stop_decode(
                                    error,
                                    response,
                                    false,
                                    request_context.as_ref(),
                                    migration_state.as_ref(),
                                )
                                .await;
                                yield failure;
                                return;
                            }
                        }
                        while let Some(output) = response.next().await {
                            yield output;
                        }
                        return;
                    }
                    output = response.next() => {
                        if output.as_ref().is_some_and(|output| {
                            output.err().is_some() || matches!(
                                output.data.as_ref().and_then(|data| data.finish_reason.as_ref()),
                                Some(FinishReason::Error(_) | FinishReason::Cancelled)
                            )
                        }) {
                            if let Some(error) = output.as_ref().and_then(|output| output.err()) {
                                cancel_prefill_on_decode_rejection(&error, prefill_context.as_deref());
                            }
                            yield output.unwrap();
                            return;
                        }
                        let terminal = output.as_ref().is_none_or(|output| {
                            output.data.as_ref().is_some_and(|data| data.finish_reason.is_some())
                        });
                        // Metadata must precede the terminal; bare EOF must still surface prefill errors.
                        if terminal && (emit || output.is_none()) {
                            match completion.as_mut().await {
                                Ok(prefill) => if emit && let Some(item) = output_item(prefill) {
                                    yield item;
                                },
                                Err(error) => {
                                    // Bare EOF means decode already ended.
                                    let failure = stop_decode(
                                        error,
                                        response,
                                        output.is_none(),
                                        request_context.as_ref(),
                                        migration_state.as_ref(),
                                    )
                                    .await;
                                    yield failure;
                                    return;
                                }
                            }
                        }
                        match output {
                            Some(output) => yield output,
                            None => return,
                        }
                        if terminal {
                            // Consume the worker's stream completion before closing the response.
                            while let Some(output) = response.next().await {
                                yield output;
                            }
                            if !emit {
                                // Success is delivered; the prefill task logs late failures.
                                let _ = completion.await;
                            }
                            return;
                        }
                    }
                }
            }
        };
        Ok(ResponseStream::new(Box::pin(stream), context))
    }
}

/// Stop decode after a prefill failure, drop its stream, and return the failure
/// as a stream item.
///
/// Unless decode has already ended, this waits up to `DECODE_DRAIN_TIMEOUT` for
/// it to end. When its stream ends, decode's routing host releases decode's
/// booking, keyed by the request ID, and waits until the scheduler has released
/// it; dropping the stream only queues that release. Migration retries a prefill
/// failure under the same request ID and keeps this stream until that retry
/// dispatches, so decode must end first or the retry collides with it. Past the
/// bound, dropping decode's stream here releases what its routing host still
/// holds before Migration sees the failure, rather than after the retry
/// dispatches: a classifier lifecycle it still owns is aborted, and its
/// booking's release is queued.
///
/// When Migration can retry the failure, the stop is marked as one for a retry,
/// so decode's routing host parks the request's classifier lifecycle for the
/// retry to continue, as it does after a migratable decode failure. The mark is
/// taken back before the failure is returned, so the retry's own decode never
/// sees it.
async fn stop_decode(
    error: PrefillError,
    mut response: ManyOut<Annotated<LLMEngineOutput>>,
    decode_ended: bool,
    request_context: &dyn AsyncEngineContext,
    migration_state: Option<&MigrationState>,
) -> Annotated<LLMEngineOutput> {
    let failure = Annotated::from_err(error);
    let retry = migration_state.filter(|_| {
        !decode_ended
            && failure
                .error
                .as_ref()
                .is_some_and(|error| crate::migration::is_migratable(error))
    });
    if let Some(state) = retry {
        state.mark_stop_for_retry();
    }
    request_context.stop_generating();
    response.context().stop_generating();
    if !decode_ended
        && tokio::time::timeout(DECODE_DRAIN_TIMEOUT, async {
            while response.next().await.is_some() {}
        })
        .await
        .is_err()
    {
        tracing::warn!(
            request_id = %response.context().id(),
            timeout_secs = DECODE_DRAIN_TIMEOUT.as_secs(),
            "Stopped decode did not end after a prefill failure; a retry may find its booking"
        );
    }
    if let Some(state) = retry {
        state.take_stop_for_retry();
    }
    drop(response);
    failure
}

/// Cancel prefill when decode dispatch fails with an admission refusal, because the decode
/// router refused the request's unknown policy class at class entry, or because the request's
/// deadline expired in the decode router's queue. None has a receiver waiting for staged KV.
/// Other deadline errors, such as response timeouts, may follow dispatch and keep prefill.
fn cancel_prefill_on_decode_error(
    error: &anyhow::Error,
    prefill_context: Option<&dyn AsyncEngineContext>,
) {
    let Some(prefill_context) = prefill_context else {
        return;
    };
    if error.downcast_ref::<UnknownPolicyClassRefusal>().is_some() {
        tracing::debug!(request_id = %prefill_context.id(), %error,
            "Cancelling remote prefill after decode refused an unknown policy class");
        prefill_context.stop_generating();
    } else if request_deadline_exceeded(error.as_ref()) {
        tracing::debug!(request_id = %prefill_context.id(), %error,
            "Cancelling remote prefill after the decode router's queue deadline expired before dispatch");
        prefill_context.stop_generating();
    } else {
        cancel_prefill_on_decode_rejection(error.as_ref(), Some(prefill_context));
    }
}

/// Recognize an explicit decode admission refusal without waiting for Prefill.
/// Cancel only when the caller permits it; an encoder export may still need consumption.
/// Ambiguous transport errors preserve independent-prefill transfer cleanup.
fn cancel_prefill_on_decode_rejection(
    error: &(dyn std::error::Error + 'static),
    prefill_context: Option<&dyn AsyncEngineContext>,
) -> bool {
    let mut current = Some(error);
    while let Some(cause) = current {
        if let Some(error) = cause.downcast_ref::<DynamoError>()
            && error.class() == ErrorClass::CapacityExhausted
        {
            if let Some(prefill_context) = prefill_context {
                tracing::debug!(request_id = %prefill_context.id(), %error,
                    "Cancelling remote prefill after decode admission rejection");
                prefill_context.stop_generating();
            }
            return true;
        }
        current = cause.source();
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_runtime::{
        error::{BackendError, ErrorType},
        pipeline::context::Controller,
    };
    use futures::{FutureExt, stream};
    use tokio::sync::oneshot;

    fn pending_prefill() -> (
        oneshot::Sender<Result<PrefillOutput, PrefillError>>,
        PrefillTask,
    ) {
        let (tx, rx) = oneshot::channel();
        let task = PrefillTask::spawn(
            async move { rx.await.unwrap() },
            Arc::new(Controller::default()),
        );
        (tx, task)
    }

    fn failure() -> Result<PrefillOutput, PrefillError> {
        Err(PrefillError::PrefillError(
            "prefill connection lost".to_string(),
            None,
        ))
    }

    /// A prefill failure Migration can retry: the prefill worker disconnected.
    fn migratable_failure() -> Result<PrefillOutput, PrefillError> {
        Err(PrefillError::PrefillError(
            "prefill connection lost".to_string(),
            Some(Box::new(
                DynamoError::builder()
                    .error_type(ErrorType::Backend(BackendError::Disconnected))
                    .message("prefill worker disconnected")
                    .build(),
            )),
        ))
    }

    /// Decode as its routing host returns it: the stream yields `items`, then
    /// ends only once stopped, releasing decode's booking (the returned flag).
    fn decode_until_stopped(
        context: Arc<Controller>,
        items: Vec<Annotated<LLMEngineOutput>>,
    ) -> (
        ManyOut<Annotated<LLMEngineOutput>>,
        Arc<std::sync::atomic::AtomicBool>,
    ) {
        let released = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stream_released = released.clone();
        let stream_context = context.clone();
        let decode = async_stream::stream! {
            for item in items {
                yield item;
            }
            stream_context.stopped().await;
            stream_released.store(true, std::sync::atomic::Ordering::SeqCst);
        };
        (ResponseStream::new(Box::pin(decode), context), released)
    }

    /// Decode as its routing host returns it when it owns the request's
    /// classifier lifecycle: the stream yields `items` and ends once stopped,
    /// taking the stop's retry mark from `state` as the routing host does. The
    /// returned slot holds whether the stop was marked, once decode has ended.
    fn decode_taking_retry_mark(
        context: Arc<Controller>,
        items: Vec<Annotated<LLMEngineOutput>>,
        state: MigrationState,
    ) -> (
        ManyOut<Annotated<LLMEngineOutput>>,
        Arc<std::sync::Mutex<Option<bool>>>,
    ) {
        let marked = Arc::new(std::sync::Mutex::new(None));
        let stream_marked = marked.clone();
        let stream_context = context.clone();
        let decode = async_stream::stream! {
            for item in items {
                yield item;
            }
            stream_context.stopped().await;
            *stream_marked.lock().unwrap() = Some(state.take_stop_for_retry());
        };
        (ResponseStream::new(Box::pin(decode), context), marked)
    }

    #[tokio::test]
    async fn failure_interrupts_pending_decode_dispatch() {
        let (tx, task) = pending_prefill();
        let context = Arc::new(Controller::default());
        let mut response = Box::pin(task.forward_decode(
            std::future::pending(),
            context.clone(),
            PrefillNeed::None,
            Some(Arc::new(Controller::default())),
            None,
        ));
        assert!(response.as_mut().now_or_never().is_none());
        tx.send(failure()).unwrap();
        let error = tokio::time::timeout(std::time::Duration::from_secs(1), response)
            .await
            .unwrap()
            .unwrap_err();
        assert!(error.to_string().contains("prefill connection lost"));
        assert!(context.is_stopped());
    }

    #[tokio::test]
    async fn failure_interrupts_wait_for_decode_tokens() {
        let (tx, task) = pending_prefill();
        let context = Arc::new(Controller::default());
        let (decode, _) = decode_until_stopped(context.clone(), Vec::new());
        let mut response = task
            .forward_decode(
                async { Ok(decode) },
                context.clone(),
                PrefillNeed::None,
                Some(Arc::new(Controller::default())),
                None,
            )
            .await
            .unwrap();
        tx.send(failure()).unwrap();
        let output = tokio::time::timeout(std::time::Duration::from_secs(1), response.next())
            .await
            .unwrap()
            .unwrap();
        assert!(
            output
                .err()
                .unwrap()
                .to_string()
                .contains("prefill connection lost")
        );
        assert!(context.is_stopped());
        assert!(response.next().await.is_none());
    }

    /// Decode's output for each point where a prefill failure stops it: the
    /// main loop (`None`), before decode's first item reaches the caller
    /// (`BeforeFirst`), and at decode's terminal frame (`BeforeLast`).
    fn stopping_points() -> [(PrefillNeed, Vec<Annotated<LLMEngineOutput>>); 3] {
        let token = || {
            Annotated::from_data(LLMEngineOutput {
                token_ids: vec![7],
                ..Default::default()
            })
        };
        [
            (PrefillNeed::None, vec![token()]),
            (PrefillNeed::BeforeFirst, vec![token()]),
            (
                PrefillNeed::BeforeLast,
                vec![token(), Annotated::from_data(LLMEngineOutput::length())],
            ),
        ]
    }

    /// A prefill failure surfaces only after stopped decode has ended, so decode's
    /// booking under the request ID is gone before Migration retries under that ID.
    /// Decode without a classifier lifecycle leaves the retry mark alone, and the
    /// mark is gone before the failure surfaces.
    #[tokio::test]
    async fn prefill_failure_ends_decode_before_surfacing() {
        for (output, items) in stopping_points() {
            let (tx, task) = pending_prefill();
            let context = Arc::new(Controller::default());
            let state = MigrationState::default();
            let (decode, released) = decode_until_stopped(context.clone(), items);
            let mut response = task
                .forward_decode(
                    async { Ok(decode) },
                    context.clone(),
                    output,
                    Some(Arc::new(Controller::default())),
                    Some(state.clone()),
                )
                .await
                .unwrap();
            // Take what decode has streamed, until only prefill is awaited.
            while let Some(item) = response.next().now_or_never() {
                assert!(item.is_some_and(|item| item.err().is_none()), "{output:?}");
            }
            tx.send(migratable_failure()).unwrap();
            let item = tokio::time::timeout(Duration::from_secs(1), response.next())
                .await
                .unwrap()
                .unwrap();
            assert!(item.err().is_some(), "{output:?}");
            assert!(
                released.load(std::sync::atomic::Ordering::SeqCst),
                "{output:?}: decode must end before the prefill failure surfaces"
            );
            assert!(
                !state.take_stop_for_retry(),
                "{output:?}: the retry mark must not reach the retry's decode"
            );
            assert!(response.next().await.is_none());
        }
    }

    /// A prefill failure Migration can retry marks decode's stop as one for a
    /// retry, at each point where it stops decode, so decode's routing host
    /// parks the classifier lifecycle for the retry. Any other failure stops
    /// decode as a cancel.
    #[tokio::test]
    async fn prefill_failure_marks_decode_stop_only_when_migration_can_retry() {
        for retry in [true, false] {
            for (output, items) in stopping_points() {
                let (tx, task) = pending_prefill();
                let context = Arc::new(Controller::default());
                let state = MigrationState::default();
                let (decode, marked) =
                    decode_taking_retry_mark(context.clone(), items, state.clone());
                let mut response = task
                    .forward_decode(
                        async { Ok(decode) },
                        context.clone(),
                        output,
                        Some(Arc::new(Controller::default())),
                        Some(state.clone()),
                    )
                    .await
                    .unwrap();
                while let Some(item) = response.next().now_or_never() {
                    assert!(item.is_some_and(|item| item.err().is_none()), "{output:?}");
                }
                tx.send(if retry {
                    migratable_failure()
                } else {
                    failure()
                })
                .unwrap();
                let item = tokio::time::timeout(Duration::from_secs(1), response.next())
                    .await
                    .unwrap()
                    .unwrap();
                assert!(item.err().is_some(), "{output:?}");
                assert_eq!(*marked.lock().unwrap(), Some(retry), "{output:?}");
                assert!(response.next().await.is_none());
            }
        }
    }

    /// Decode whose stream ignores the stop: it yields `items` and then never
    /// ends. The returned flag is set once the stream is dropped, which is when
    /// a routing host's request guard would release what it still holds.
    fn decode_ignoring_stop(
        context: Arc<Controller>,
        items: Vec<Annotated<LLMEngineOutput>>,
    ) -> (
        ManyOut<Annotated<LLMEngineOutput>>,
        Arc<std::sync::atomic::AtomicBool>,
    ) {
        struct SetOnDrop(Arc<std::sync::atomic::AtomicBool>);
        impl Drop for SetOnDrop {
            fn drop(&mut self) {
                self.0.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        }
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let guard = SetOnDrop(dropped.clone());
        let decode = async_stream::stream! {
            let _guard = guard;
            for item in items {
                yield item;
            }
            std::future::pending::<()>().await;
        };
        (ResponseStream::new(Box::pin(decode), context), dropped)
    }

    /// A decode stream that ignores the stop delays a prefill failure by at most
    /// the drain bound, at each point where the failure stops decode. It never
    /// hides the failure: decode's stream is dropped before the failure
    /// surfaces, so Migration's retry does not run beside it, and the retry
    /// mark is gone by then.
    #[tokio::test(start_paused = true)]
    async fn prefill_failure_surfaces_when_decode_ignores_stop() {
        for (output, items) in stopping_points() {
            let (tx, task) = pending_prefill();
            let context = Arc::new(Controller::default());
            let state = MigrationState::default();
            let (decode, dropped) = decode_ignoring_stop(context.clone(), items);
            let mut response = task
                .forward_decode(
                    async { Ok(decode) },
                    context.clone(),
                    output,
                    Some(Arc::new(Controller::default())),
                    Some(state.clone()),
                )
                .await
                .unwrap();
            while let Some(item) = response.next().now_or_never() {
                assert!(item.is_some_and(|item| item.err().is_none()), "{output:?}");
            }
            tx.send(migratable_failure()).unwrap();
            let started = tokio::time::Instant::now();
            let item = response.next().await.unwrap();
            assert!(item.err().is_some(), "{output:?}");
            assert_eq!(started.elapsed(), DECODE_DRAIN_TIMEOUT, "{output:?}");
            assert!(context.is_stopped(), "{output:?}");
            assert!(
                dropped.load(std::sync::atomic::Ordering::SeqCst),
                "{output:?}: decode's stream must be dropped before the failure surfaces"
            );
            assert!(!state.take_stop_for_retry(), "{output:?}");
            assert!(response.next().await.is_none(), "{output:?}");
        }
    }

    #[tokio::test]
    async fn tokens_flow_while_prefill_is_pending_but_close_waits() {
        let (tx, task) = pending_prefill();
        let context = Arc::new(Controller::default());
        let token = LLMEngineOutput {
            token_ids: vec![42],
            ..Default::default()
        };
        let (decode_tx, decode_rx) = futures::channel::mpsc::unbounded();
        let decode: ManyOut<Annotated<LLMEngineOutput>> = ResponseStream::new(
            Box::pin(
                stream::iter([
                    Annotated::from_data(token.clone()),
                    Annotated::from_data(LLMEngineOutput::length()),
                ])
                .chain(decode_rx),
            ),
            context.clone(),
        );
        let mut response = task
            .forward_decode(
                async { Ok(decode) },
                context.clone(),
                PrefillNeed::None,
                Some(Arc::new(Controller::default())),
                None,
            )
            .await
            .unwrap();
        assert_eq!(response.next().await.unwrap().data.unwrap().token_ids, [42]);
        let terminal = response.next().now_or_never().flatten().unwrap();
        assert_eq!(
            terminal.data.unwrap().finish_reason,
            Some(FinishReason::Length)
        );
        assert!(response.next().now_or_never().is_none());
        tx.send(Ok(None)).unwrap();
        decode_tx
            .unbounded_send(Annotated::from_data(token))
            .unwrap();
        assert_eq!(response.next().await.unwrap().data.unwrap().token_ids, [42]);
        assert!(response.next().now_or_never().is_none());
        drop(decode_tx);
        assert!(response.next().await.is_none());
        assert!(!context.is_stopped());
    }

    #[tokio::test]
    async fn late_prefill_failure_does_not_follow_decode_success() {
        let (tx, task) = pending_prefill();
        let context = Arc::new(Controller::default());
        let decode: ManyOut<Annotated<LLMEngineOutput>> = ResponseStream::new(
            Box::pin(stream::iter([Annotated::from_data(
                LLMEngineOutput::length(),
            )])),
            context.clone(),
        );
        let mut response = task
            .forward_decode(
                async { Ok(decode) },
                context,
                PrefillNeed::None,
                Some(Arc::new(Controller::default())),
                None,
            )
            .await
            .unwrap();
        let terminal = response.next().now_or_never().flatten().unwrap();
        assert_eq!(
            terminal.data.unwrap().finish_reason,
            Some(FinishReason::Length)
        );
        assert!(response.next().now_or_never().is_none());
        tx.send(failure()).unwrap();
        assert!(response.next().await.is_none());
    }

    #[tokio::test]
    async fn decode_failure_does_not_wait_for_prefill() {
        let (tx, task) = pending_prefill();
        let context = Arc::new(Controller::default());
        let decode: ManyOut<Annotated<LLMEngineOutput>> = ResponseStream::new(
            Box::pin(stream::iter([Annotated::from_error("decode failed")])),
            context.clone(),
        );
        let mut response = task
            .forward_decode(
                async { Ok(decode) },
                context,
                PrefillNeed::None,
                Some(Arc::new(Controller::default())),
                None,
            )
            .await
            .unwrap();
        assert!(
            response
                .next()
                .now_or_never()
                .unwrap()
                .unwrap()
                .err()
                .unwrap()
                .to_string()
                .contains("decode failed")
        );
        tx.send(Ok(None)).unwrap();
    }

    #[tokio::test]
    async fn completed_prefill_leaves_decode_stream_unchanged() {
        let (tx, task) = pending_prefill();
        tx.send(Ok(None)).unwrap();
        let context = Arc::new(Controller::default());
        let decode: ManyOut<Annotated<LLMEngineOutput>> = ResponseStream::new(
            Box::pin(stream::iter([Annotated::from_data(
                LLMEngineOutput::length(),
            )])),
            context.clone(),
        );
        let mut response = task
            .forward_decode(
                async { Ok(decode) },
                context.clone(),
                PrefillNeed::None,
                Some(Arc::new(Controller::default())),
                None,
            )
            .await
            .unwrap();
        assert_eq!(
            response.next().await.unwrap().data.unwrap().finish_reason,
            Some(FinishReason::Length)
        );
        assert!(response.next().await.is_none());
        assert!(!context.is_stopped());
    }

    #[tokio::test]
    async fn disconnected_client_does_not_drop_prefill_transfer() {
        let (release_tx, release_rx) = oneshot::channel();
        let (finished_tx, finished_rx) = oneshot::channel();
        let task = PrefillTask::spawn(
            async move {
                release_rx.await.unwrap();
                finished_tx.send(()).unwrap();
                Ok(None)
            },
            Arc::new(Controller::default()),
        );
        let context = Arc::new(Controller::default());
        let decode: ManyOut<Annotated<LLMEngineOutput>> =
            ResponseStream::new(Box::pin(stream::pending()), context.clone());
        let response = task
            .forward_decode(
                async { Ok(decode) },
                context.clone(),
                PrefillNeed::None,
                Some(Arc::new(Controller::default())),
                None,
            )
            .await
            .unwrap();
        context.stop_generating();
        drop(response);
        // Even the dropped response observer must leave prefill able to finish.
        release_tx.send(()).unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(1), finished_rx)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn emitted_prefill_output_precedes_ready_decode_tokens() {
        for prefill_first in [false, true] {
            let (tx, task) = pending_prefill();
            let mut tx = Some(tx);
            let output = serde_json::json!({"sglang_response": {}});
            if prefill_first {
                tx.take()
                    .unwrap()
                    .send(Ok(Some(Box::new(output.clone()))))
                    .unwrap();
                tokio::task::yield_now().await;
            }
            let decode: ManyOut<Annotated<LLMEngineOutput>> = ResponseStream::new(
                Box::pin(stream::iter([Annotated::from_data(
                    LLMEngineOutput::length(),
                )])),
                Arc::new(Controller::default()),
            );
            let context = Arc::new(Controller::default());
            let mut response = task
                .forward_decode(
                    async { Ok(decode) },
                    context.clone(),
                    PrefillNeed::BeforeFirst,
                    Some(Arc::new(Controller::default())),
                    None,
                )
                .await
                .unwrap();
            if !prefill_first {
                assert!(response.next().now_or_never().is_none());
                tx.take()
                    .unwrap()
                    .send(Ok(Some(Box::new(output.clone()))))
                    .unwrap();
            }
            let item = response.next().await.unwrap();
            assert_eq!(item.event.as_deref(), Some(PREFILL_OUTPUT_ANNOTATION));
            assert_eq!(item.data.unwrap().engine_data, Some(Box::new(output)));
            assert!(
                response
                    .next()
                    .await
                    .unwrap()
                    .data
                    .unwrap()
                    .finish_reason
                    .is_some()
            );
        }

        let (tx, task) = pending_prefill();
        let context = Arc::new(Controller::default());
        let (decode, _) = decode_until_stopped(context.clone(), Vec::new());
        let response = task.forward_decode(
            async { Ok(decode) },
            context.clone(),
            PrefillNeed::BeforeFirst,
            Some(Arc::new(Controller::default())),
            None,
        );
        let mut response = response.await.unwrap();
        tx.send(failure()).unwrap();
        assert!(response.next().await.unwrap().err().is_some());
        assert!(context.is_stopped());
    }

    #[tokio::test]
    async fn prefill_output_before_last_does_not_hold_decode_tokens() {
        let (tx, task) = pending_prefill();
        let token = Annotated::from_data(LLMEngineOutput {
            token_ids: vec![7],
            ..Default::default()
        });
        let decode: ManyOut<Annotated<LLMEngineOutput>> = ResponseStream::new(
            Box::pin(stream::iter([
                token,
                Annotated::from_data(LLMEngineOutput::length()),
            ])),
            Arc::new(Controller::default()),
        );
        let context = Arc::new(Controller::default());
        let mut response = task
            .forward_decode(
                async { Ok(decode) },
                context,
                PrefillNeed::BeforeLast,
                Some(Arc::new(Controller::default())),
                None,
            )
            .await
            .unwrap();
        assert_eq!(response.next().await.unwrap().data.unwrap().token_ids, [7]);
        let terminal = response.next();
        tokio::pin!(terminal);
        assert!((&mut terminal).now_or_never().is_none());
        let output = serde_json::json!({"sglang_response": {}});
        tx.send(Ok(Some(Box::new(output.clone())))).unwrap();
        let item = terminal.await.unwrap();
        assert_eq!(item.event.as_deref(), Some(PREFILL_OUTPUT_ANNOTATION));
        assert_eq!(item.data.unwrap().engine_data, Some(Box::new(output)));
        assert!(
            response
                .next()
                .await
                .unwrap()
                .data
                .unwrap()
                .finish_reason
                .is_some()
        );
        assert!(response.next().await.is_none());
    }

    /// Preserve prefill metadata and failures without polling an ended decode stream again.
    #[tokio::test]
    async fn before_first_does_not_repoll_ended_decode() {
        for result in [
            Ok(None),
            Ok(Some(Box::new(serde_json::json!({"prefill": true})))),
            failure(),
        ] {
            let expected = result.as_ref().ok().cloned().flatten();
            let failed = result.is_err();
            let (tx, task) = pending_prefill();
            let context = Arc::new(Controller::default());
            let mut ended = false;
            let decode: ManyOut<Annotated<LLMEngineOutput>> = ResponseStream::new(
                Box::pin(stream::poll_fn(move |_| {
                    assert!(!ended, "decode stream polled after returning None");
                    ended = true;
                    std::task::Poll::Ready(None)
                })),
                context.clone(),
            );
            let mut response = task
                .forward_decode(
                    async { Ok(decode) },
                    context.clone(),
                    PrefillNeed::BeforeFirst,
                    Some(Arc::new(Controller::default())),
                    None,
                )
                .await
                .unwrap();
            assert!(response.next().now_or_never().is_none());
            tx.send(result).unwrap();
            let outputs = tokio::time::timeout(
                std::time::Duration::from_secs(1),
                response.collect::<Vec<_>>(),
            )
            .await
            .unwrap();
            if failed {
                assert_eq!(outputs.len(), 1);
                assert!(outputs[0].err().is_some());
                assert!(context.is_stopped());
            } else if let Some(expected) = expected {
                assert_eq!(outputs.len(), 1);
                let output = outputs.into_iter().next().unwrap();
                assert_eq!(output.event.as_deref(), Some(PREFILL_OUTPUT_ANNOTATION));
                assert_eq!(output.data.unwrap().engine_data, Some(expected));
            } else {
                assert!(outputs.is_empty());
            }
        }
    }

    fn decode_admission_rejection(error_type: ErrorType) -> anyhow::Error {
        let error = dynamo_runtime::error::DynamoError::builder()
            .error_type(error_type)
            .message("decode admission rejected")
            .build();
        anyhow::Error::new(error).context("decode admission rejected")
    }

    async fn assert_dispatch_rejection_cancels_prefill(output: PrefillNeed, error: anyhow::Error) {
        let case = format!("output={output:?}, error={error:#}");
        let message = error.to_string();
        let prefill_context = Arc::new(Controller::default());
        let task_context = prefill_context.clone();
        let (cleaned_tx, cleaned_rx) = oneshot::channel();
        let task = PrefillTask::spawn(
            async move {
                task_context.stopped().await;
                let _ = cleaned_tx.send(());
                Ok(None)
            },
            prefill_context.clone(),
        );
        let request_context = Arc::new(Controller::default());
        let result = task
            .forward_decode(
                async { Err(error) },
                request_context,
                output,
                Some(prefill_context.clone()),
                None,
            )
            .await;
        let Err(error) = result else {
            panic!("decode dispatch error was swallowed: {case}");
        };
        assert_eq!(error.to_string(), message);
        assert!(
            prefill_context.is_stopped(),
            "rejected decode left independent prefill running: {case}"
        );
        tokio::time::timeout(std::time::Duration::from_secs(1), cleaned_rx)
            .await
            .unwrap()
            .unwrap();
    }

    async fn assert_stream_rejection_cancels_prefill(output: PrefillNeed, error_type: ErrorType) {
        let case = format!("output={output:?}, error={error_type:?}");
        let prefill_context = Arc::new(Controller::default());
        let task_context = prefill_context.clone();
        let (cleaned_tx, cleaned_rx) = oneshot::channel();
        let task = PrefillTask::spawn(
            async move {
                task_context.stopped().await;
                let _ = cleaned_tx.send(());
                Ok(None)
            },
            prefill_context.clone(),
        );
        let request_context = Arc::new(Controller::default());
        let error = dynamo_runtime::error::DynamoError::builder()
            .error_type(error_type)
            .message("decode stream admission rejected")
            .build();
        let decode: ManyOut<Annotated<LLMEngineOutput>> = ResponseStream::new(
            Box::pin(stream::iter([Annotated::from_err(error)])),
            request_context.clone(),
        );
        let mut response = task
            .forward_decode(
                async { Ok(decode) },
                request_context,
                output,
                Some(prefill_context.clone()),
                None,
            )
            .await
            .unwrap();
        let item = tokio::time::timeout(std::time::Duration::from_secs(1), response.next())
            .await
            .unwrap_or_else(|_| {
                panic!("decode admission error blocked behind prefill output: {case}")
            })
            .unwrap();
        assert!(
            item.err()
                .unwrap()
                .to_string()
                .contains("decode stream admission rejected")
        );
        assert!(
            prefill_context.is_stopped(),
            "stream rejection left independent prefill running: {case}"
        );
        tokio::time::timeout(std::time::Duration::from_secs(1), cleaned_rx)
            .await
            .unwrap()
            .unwrap();
    }

    async fn assert_decode_error_preserves_prefill(output: PrefillNeed, error: anyhow::Error) {
        let (tx, task) = pending_prefill();
        let prefill_context = Arc::new(Controller::default());
        let request_context = Arc::new(Controller::default());
        let case = format!("{output:?}: {error}");
        let result = task
            .forward_decode(
                async { Err(error) },
                request_context,
                output,
                Some(prefill_context.clone()),
                None,
            )
            .await;
        assert!(result.is_err());
        assert!(
            !prefill_context.is_stopped(),
            "failure must preserve KV transfer: {case}"
        );
        tx.send(Ok(None)).unwrap();
    }

    #[tokio::test]
    async fn decode_admission_rejection_cancels_prefill() {
        for output in [
            PrefillNeed::None,
            PrefillNeed::BeforeLast,
            PrefillNeed::BeforeFirst,
        ] {
            for error_type in [
                ErrorType::WorkerOverloaded,
                ErrorType::ResourceExhausted,
                ErrorType::CapacityExhausted,
                ErrorType::Backend(BackendError::WorkerOverloaded),
            ] {
                assert_dispatch_rejection_cancels_prefill(
                    output,
                    decode_admission_rejection(error_type),
                )
                .await;
            }
        }
    }

    #[tokio::test]
    async fn decode_stream_admission_rejection_cancels_prefill() {
        for output in [
            PrefillNeed::None,
            PrefillNeed::BeforeLast,
            PrefillNeed::BeforeFirst,
        ] {
            for error_type in [
                ErrorType::WorkerOverloaded,
                ErrorType::ResourceExhausted,
                ErrorType::CapacityExhausted,
                ErrorType::Backend(BackendError::WorkerOverloaded),
            ] {
                assert_stream_rejection_cancels_prefill(output, error_type).await;
            }
        }
    }

    #[tokio::test]
    async fn ambiguous_decode_dispatch_error_preserves_prefill_transfer() {
        for output in [
            PrefillNeed::None,
            PrefillNeed::BeforeLast,
            PrefillNeed::BeforeFirst,
        ] {
            let error = dynamo_runtime::error::DynamoError::builder()
                .error_type(dynamo_runtime::error::ErrorType::Disconnected)
                .message("decode connection lost after possible dispatch")
                .build();
            assert_decode_error_preserves_prefill(output, error.into()).await;
        }
    }

    /// Only the decode router's own unknown-class refusal stops prefill, not other
    /// invalid-argument errors or a classifier failure that carries the refusal as a cause.
    #[tokio::test]
    async fn other_invalid_argument_decode_errors_preserve_prefill_transfer() {
        use dynamo_scheduler::host::KvSchedulerError;

        let refusal = || {
            crate::map_scheduler_error(KvSchedulerError::UnknownPolicyClass("priority".to_string()))
        };
        let refusal_error = refusal()
            .downcast_ref::<dynamo_runtime::error::DynamoError>()
            .unwrap()
            .clone();
        for output in [
            PrefillNeed::None,
            PrefillNeed::BeforeLast,
            PrefillNeed::BeforeFirst,
        ] {
            let classifier_failure = dynamo_runtime::error::DynamoError::builder()
                .error_type(ErrorType::Unknown)
                .message("request classifier failed")
                .cause(refusal_error.clone())
                .build();
            let worker_rejection = dynamo_runtime::error::DynamoError::builder()
                .error_type(ErrorType::Backend(BackendError::InvalidArgument))
                .message("decode worker rejected the request")
                .build();
            for error in
                [
                    crate::session_affinity::invalid_argument(
                        "nvext.decode_worker_id=7 does not identify a known worker",
                    ),
                    worker_rejection.into(),
                    classifier_failure.into(),
                    anyhow::Error::new(KvSchedulerError::RequestClassifierFailed(Arc::from(
                        Box::<dyn std::error::Error + Send + Sync>::from(refusal()),
                    ))),
                ]
            {
                assert_decode_error_preserves_prefill(output, error).await;
            }
        }
    }

    /// The decode router refuses a request whose deadline expired in its queue before any
    /// decode worker was booked, so no receiver will pull the staged KV.
    #[tokio::test]
    async fn decode_queue_deadline_cancels_prefill() {
        use dynamo_scheduler::host::KvSchedulerError;

        for output in [
            PrefillNeed::None,
            PrefillNeed::BeforeLast,
            PrefillNeed::BeforeFirst,
        ] {
            assert_dispatch_rejection_cancels_prefill(
                output,
                crate::map_scheduler_error(KvSchedulerError::DeadlineExceeded),
            )
            .await;
        }
    }

    /// Other deadline errors may follow dispatch while a decode worker pulls staged KV.
    #[tokio::test]
    async fn other_deadline_decode_errors_preserve_prefill_transfer() {
        for output in [
            PrefillNeed::None,
            PrefillNeed::BeforeLast,
            PrefillNeed::BeforeFirst,
        ] {
            let plain_deadline = dynamo_runtime::error::DynamoError::builder()
                .error_type(ErrorType::DeadlineExceeded)
                .message("decode deadline exceeded")
                .build();
            let request_deadline = dynamo_runtime::error::DynamoError::builder()
                .error_type(ErrorType::DeadlineExceeded)
                .message("request deadline exceeded during migration")
                .reason(
                    dynamo_runtime::error::ErrorReason::new("request.deadline_exceeded").unwrap(),
                )
                .build();
            let response_timeout = dynamo_runtime::error::DynamoError::builder()
                .error_type(ErrorType::ResponseTimeout)
                .message("decode worker stopped responding")
                .build();
            for error in [plain_deadline, request_deadline, response_timeout] {
                assert_decode_error_preserves_prefill(output, error.into()).await;
            }
        }
    }
}
