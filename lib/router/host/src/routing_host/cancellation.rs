// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

// `tokio::time::Instant` rather than the std type so the budget is measured on
// the same clock as the `tokio::time::timeout` that consumes it.
use tokio::time::Instant;
use tracing::Instrument;

use dynamo_runtime::{
    error::{DynamoError, ErrorType},
    pipeline::{AsyncEngineContext, Error},
};

use dynamo_frontend_protocols::request_state::tracker::RequestPhase;
use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;

/// How long a disconnected decode request may keep router state alive while it
/// finishes reaching its worker. On expiry we abandon the operation and release
/// everything it held, which is what every phase did before the decode carve-out.
const CLEANUP_DISPATCH_TIMEOUT: Duration = Duration::from_secs(120);

/// One budget for a disconnected request's whole cleanup route.
///
/// The decode leg passes through several wrapped stages in sequence — worker
/// selection, routing-decision recording, dispatch — and conditional
/// disaggregation can select more than once. Giving each stage its own timeout
/// would let total retention reach a multiple of [`CLEANUP_DISPATCH_TIMEOUT`],
/// so the stages share this budget instead.
///
/// The clock starts the first time a stage actually observes a stopped context,
/// which means a live request never arms it and keeps today's semantics exactly.
#[derive(Debug, Default)]
pub(super) struct CleanupBudget {
    started: Mutex<Option<Instant>>,
}

impl CleanupBudget {
    /// Time left in the budget, starting the clock on first use.
    pub(super) fn remaining(&self) -> Duration {
        let mut started = self.started.lock().unwrap();
        let start = *started.get_or_insert_with(Instant::now);
        CLEANUP_DISPATCH_TIMEOUT.saturating_sub(start.elapsed())
    }
}

/// Per attempt: selection and admission can be abandoned, but once the
/// transport starts, the worker may stage KV before the stream is returned.
#[derive(Clone, Default)]
pub(crate) struct PrefillDispatchStart(Arc<AtomicBool>);

impl PrefillDispatchStart {
    pub(super) fn mark(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    pub(super) fn is_started(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// Poll inline until a disconnected caller drops a dispatched prefill.
/// Keep the same future through the first frame, the drain and decode so
/// crossing a phase boundary never restarts the background timeout.
pub(crate) fn dispatch_staged_decode<F: Future + Send + 'static>(
    context: &dyn AsyncEngineContext,
    run: impl FnOnce(PrefillDispatchStart) -> F,
) -> impl Future<Output = F::Output> {
    let started = PrefillDispatchStart::default();
    let dispatch = Box::pin(run(started.clone()));
    async move {
        let mut pending = PendingDecode {
            context,
            started,
            dispatch: None,
        };
        let result = pending.dispatch.insert(dispatch).await;
        pending.dispatch = None;
        result
    }
}

struct PendingDecode<'a, F: Future + Send + 'static> {
    context: &'a dyn AsyncEngineContext,
    started: PrefillDispatchStart,
    dispatch: Option<Pin<Box<F>>>,
}

impl<F: Future + Send + 'static> Drop for PendingDecode<'_, F> {
    fn drop(&mut self) {
        let Some(dispatch) = self.dispatch.take() else {
            return;
        };
        if !self.started.is_started()
            || std::thread::panicking()
            || !(self.context.is_stopped() || self.context.is_client_disconnected())
        {
            return;
        }
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        // The in-progress route retains its original CleanupBudget. Also bound
        // the transport, first response and any remaining prefill frames.
        let deadline = Instant::now() + CLEANUP_DISPATCH_TIMEOUT;
        let id = self.context.id().to_owned();
        runtime.spawn(
            async move {
                if tokio::time::timeout_at(deadline, dispatch).await.is_err() {
                    let _ = cleanup_budget_exhausted(&id, "decode.handoff");
                }
            }
            .in_current_span(),
        );
    }
}

/// Whether remote prefill left KV blocks that only this request's decode worker
/// can release.
///
/// This, not the phase alone, is the reason a disconnected request is still
/// worth dispatching. `RequestPhase::Decode` is the wider set: the
/// conditional-disaggregation bypass reaches decode without running remote
/// prefill, so it has nothing staged and nothing to clean up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StagedKv {
    /// Blocks are staged on a prefill worker for one specific decode worker.
    Present,
    /// Nothing is staged, so abandoning the request releases everything it holds.
    Absent,
}

impl StagedKv {
    pub(super) fn for_request(request: &PreprocessedRequest) -> Self {
        if request.staged_kv_cleanup {
            Self::Present
        } else {
            Self::Absent
        }
    }
}

/// Whether a disconnected client's request still reaches its worker.
///
/// A decode leg with staged KV must proceed: only its decode worker's
/// KV-transfer-complete path frees those blocks. Everything else keeps
/// cancelling as soon as the client goes away.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DispatchCancellation {
    /// Abandon the operation when the context is already stopped.
    CancelWhenStopped,
    /// Run the operation to completion even when the context is stopped.
    DispatchWhenStopped,
}

impl DispatchCancellation {
    pub(super) fn for_request(phase: RequestPhase, staged_kv: StagedKv) -> Self {
        match (phase, staged_kv) {
            (RequestPhase::Decode, StagedKv::Present) => Self::DispatchWhenStopped,
            (RequestPhase::Decode, StagedKv::Absent)
            | (RequestPhase::Prefill, _)
            | (RequestPhase::Aggregated, _) => Self::CancelWhenStopped,
        }
    }
}

/// Await a routing stage under the cancellation policy the request requires.
///
/// `DispatchWhenStopped` is bounded by the shared [`CleanupBudget`] rather than
/// waiting forever, because the stages this wraps have no deadline of their own.
/// A live request never arms the budget.
///
/// `stage` names the routing stage for the log emitted when the budget runs out,
/// so an exhausted cleanup is distinguishable from an ordinary client disconnect.
pub(super) async fn await_with_cleanup_policy<T>(
    context: &dyn AsyncEngineContext,
    phase: RequestPhase,
    staged_kv: StagedKv,
    stage: &'static str,
    budget: &CleanupBudget,
    operation: impl Future<Output = T>,
) -> Result<T, Error> {
    // Pinned once here and lent to both arms, so the wrapper's state holds the
    // operation a single time rather than once per arm.
    tokio::pin!(operation);
    match DispatchCancellation::for_request(phase, staged_kv) {
        DispatchCancellation::CancelWhenStopped => cancel_on_stop(context, operation).await,
        DispatchCancellation::DispatchWhenStopped => {
            tokio::select! {
                biased;

                result = &mut operation => Ok(result),
                _ = context.stopped() => {
                    match tokio::time::timeout(budget.remaining(), &mut operation).await {
                        Ok(result) => Ok(result),
                        Err(_) => Err(cleanup_budget_exhausted(context.id(), stage)),
                    }
                }
            }
        }
    }
}

/// The decode leg ran out of cleanup budget before reaching its worker, so the
/// KV blocks remote prefill staged for that worker are not released and will sit
/// until they expire. Reported separately from an ordinary client disconnect,
/// which is not a leak, so the two are distinguishable in logs.
///
/// The distinction is carried by the warning and the message, not by a new
/// [`ErrorType`]. `Cancelled` is listed in `migration::NON_MIGRATABLE`, so any
/// other type would make migration retry the request on a second worker for a
/// client that has already gone away — spending a fresh dispatch to fix nothing,
/// since the blocks are staged for the *original* worker and only it can free
/// them.
fn cleanup_budget_exhausted(context_id: &str, stage: &'static str) -> Error {
    tracing::warn!(
        request_id = %context_id,
        stage,
        budget_secs = CLEANUP_DISPATCH_TIMEOUT.as_secs(),
        "decode cleanup budget exhausted before the worker was reached; staged KV \
         blocks will not be released until they expire"
    );
    DynamoError::builder()
        .error_type(ErrorType::Cancelled)
        .message(format!(
            "Request {context_id} exhausted its decode cleanup budget at {stage}"
        ))
        .build()
        .into()
}

pub(crate) fn cancelled_error(context_id: &str) -> Error {
    DynamoError::builder()
        .error_type(ErrorType::Cancelled)
        .message(format!("Request {context_id} was cancelled"))
        .build()
        .into()
}

pub(super) async fn cancel_on_stop<T>(
    context: &dyn AsyncEngineContext,
    mut operation: Pin<&mut impl Future<Output = T>>,
) -> Result<T, Error> {
    tokio::select! {
        biased;

        // Preserve a simultaneously completed ownership-bearing result so its
        // normal cleanup path runs instead of treating it as an unseen result.
        result = &mut operation => Ok(result),
        _ = context.stopped() => Err(cancelled_error(context.id())),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        future::Future,
        pin::Pin,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
        task::{Context, Poll},
        time::Duration,
    };

    use dynamo_runtime::{
        error::{DynamoError, ErrorType},
        pipeline::{AsyncEngineContext, context::Controller},
    };

    use super::{
        CLEANUP_DISPATCH_TIMEOUT, CleanupBudget, StagedKv, await_with_cleanup_policy,
        cancel_on_stop, dispatch_staged_decode,
    };
    use dynamo_frontend_protocols::request_state::tracker::RequestPhase;

    struct PendingUntilDropped(Arc<AtomicBool>);

    impl Future for PendingUntilDropped {
        type Output = ();

        fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
            Poll::Pending
        }
    }

    impl Drop for PendingUntilDropped {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    /// A budget decays with the clock and floors at zero, so a late stage gets
    /// what is left and never a negative or wrapped extension.
    ///
    /// That the stages of a real route share one budget is covered end to end by
    /// `conditional_route_stages_share_one_cleanup_budget` in the parent module.
    #[tokio::test(start_paused = true)]
    async fn cleanup_budget_decays_and_saturates_at_zero() {
        let budget = CleanupBudget::default();

        // First stage starts the clock with the whole budget available.
        assert_eq!(budget.remaining(), CLEANUP_DISPATCH_TIMEOUT);

        tokio::time::advance(Duration::from_secs(90)).await;

        // A later stage inherits what is left, it does not get a fresh budget.
        assert_eq!(
            budget.remaining(),
            CLEANUP_DISPATCH_TIMEOUT - Duration::from_secs(90)
        );

        tokio::time::advance(Duration::from_secs(60)).await;

        // Past the deadline the remaining budget saturates at zero rather than
        // wrapping, so a late stage gets no extension.
        assert_eq!(budget.remaining(), Duration::ZERO);
    }

    #[tokio::test]
    async fn disconnect_before_prefill_dispatch_drops_the_pending_selection() {
        let context = Controller::new("pending-prefill".to_string());
        let dropped = Arc::new(AtomicBool::new(false));
        let mut handoff = Box::pin(dispatch_staged_decode(&context, |_| {
            PendingUntilDropped(dropped.clone())
        }));
        assert!(futures::poll!(&mut handoff).is_pending());
        context.kill();
        drop(handoff);
        assert!(dropped.load(Ordering::SeqCst));
    }

    #[tokio::test(start_paused = true)]
    async fn abandoned_staged_handoff_is_bounded_outside_routing_stages() {
        let context = Controller::new("pending-decode".to_string());
        let (tx, dropped) = tokio::sync::oneshot::channel::<()>();
        let mut handoff = Box::pin(dispatch_staged_decode(&context, |started| async move {
            started.mark();
            let _guard = tx;
            std::future::pending::<()>().await;
        }));
        assert!(futures::poll!(&mut handoff).is_pending());
        context.kill();
        let start = tokio::time::Instant::now();
        drop(handoff);
        // The paused clock advances to the task's deadline. Dropping the sender
        // early or keeping it past the budget both fail this check.
        tokio::time::timeout(CLEANUP_DISPATCH_TIMEOUT + Duration::from_secs(1), dropped)
            .await
            .expect("abandoned handoff outlived its budget")
            .unwrap_err();
        assert!(start.elapsed() >= CLEANUP_DISPATCH_TIMEOUT);
    }

    #[tokio::test]
    async fn drops_pending_operation_when_context_stops() {
        let context = Controller::new("cancelled-request".to_string());
        context.stop();
        let dropped = Arc::new(AtomicBool::new(false));

        // Through the wrapper, which owns the operation: it is gone once the
        // cancellation error is returned.
        let error = await_with_cleanup_policy(
            &context,
            RequestPhase::Aggregated,
            StagedKv::Absent,
            "test",
            &CleanupBudget::default(),
            PendingUntilDropped(dropped.clone()),
        )
        .await
        .unwrap_err();

        let error = error
            .downcast_ref::<DynamoError>()
            .expect("cancellation should return DynamoError");
        assert_eq!(error.error_type(), ErrorType::Cancelled);
        assert!(dropped.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn ready_operation_wins_if_context_is_already_stopped() {
        let context = Controller::new("completed-request".to_string());
        context.stop();

        let ready = std::future::ready(42);
        tokio::pin!(ready);
        let result = cancel_on_stop(&context, ready).await.unwrap();

        assert_eq!(result, 42);
    }
}
