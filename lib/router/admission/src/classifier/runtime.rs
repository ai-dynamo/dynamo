// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use futures_util::FutureExt;
use parking_lot::Mutex;
use tokio::sync::{Mutex as AsyncMutex, Notify, mpsc, watch};
use tokio::task::JoinHandle;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use dynamo_router_protocol::columns::WorkerInputs;
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};
use dynamo_worker_selection::WorkerInputRows;

use super::{
    AbortCause, AbortReason, ClassificationOverrides, ClassifyEvent, ClassifyRequest,
    DispatchRecheck, FinishReason, RequestClassifier, RequestClassifierError, RequestInputs,
    RequestProgress, RequestProgressUpdater,
};

/// Why classification did not produce a classified request. The kernel maps each variant
/// to its own error; the stage never names the kernel's.
#[derive(Debug, thiserror::Error)]
pub enum ClassificationError {
    #[error("request classifier panicked: {0}")]
    Panicked(String),

    #[error("request classifier failed: {0}")]
    Failed(Arc<RequestClassifierError>),

    #[error("request classifier is already tracking request ID {0:?}")]
    DuplicateRequestId(String),

    #[error("invalid request classification metadata: {0}")]
    InvalidMetadata(String),

    #[error("request lifecycle for request ID {0:?} ended before classification completed")]
    LifecycleEnded(String),

    #[error("request classifier runtime shut down")]
    Shutdown,
}

static NEXT_CLASSIFICATION_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_LIFECYCLE_GENERATION: AtomicU64 = AtomicU64::new(1);

/// One live lifecycle's bookkeeping. `generation` fences `classify_with`
/// against a lifecycle that released this request id and a new one that
/// re-registered it mid-classification: only the lifecycle a classification
/// started under may receive its overrides or enter Order.
struct LiveRequest {
    generation: u64,
    overrides: Option<ClassificationOverrides>,
    progress: RequestProgress,
    progress_updater: RequestProgressUpdater,
}

/// Terminal events enqueued for delivery but not yet delivered, per request
/// id. `classify_with` waits on this before invoking the plugin for a reused
/// id, so the plugin never observes a lifecycle's `classify` ahead of the
/// previous lifecycle's terminal event for the same id.
#[derive(Default)]
struct PendingTerminals {
    counts: Mutex<HashMap<String, usize>>,
    delivered: Notify,
}

impl PendingTerminals {
    fn reserve(&self, request_id: &str) {
        *self.counts.lock().entry(request_id.to_owned()).or_insert(0) += 1;
    }

    fn release(&self, request_id: &str) {
        {
            let mut counts = self.counts.lock();
            if let Some(count) = counts.get_mut(request_id) {
                *count -= 1;
                if *count == 0 {
                    counts.remove(request_id);
                }
            }
        }
        self.delivered.notify_waiters();
    }

    fn is_pending(&self, request_id: &str) -> bool {
        self.counts.lock().contains_key(request_id)
    }
}

/// The queues that ask one dispatch gate. A gate keeps the single recheck handle it was
/// attached with, but a runtime shared across router rebuilds is installed on each new queue
/// while requests can still be held in an older one, so that handle wakes every queue that is
/// still alive.
#[derive(Default)]
struct GateQueues(Mutex<Vec<Weak<dyn Fn() + Send + Sync>>>);

impl GateQueues {
    fn add(&self, recheck: &DispatchRecheck) {
        let mut queues = self.0.lock();
        queues.retain(|queue| queue.strong_count() > 0);
        queues.push(recheck.downgrade());
    }

    fn wake(&self) {
        for queue in self.0.lock().iter() {
            if let Some(wake) = queue.upgrade() {
                wake();
            }
        }
    }
}

pub struct RequestClassifierRuntime {
    // Box: the install seam is object-safe and `Mutex::new` needs `Sized`;
    // Arc: the delivery task holds its own handle to the classifier.
    // Panics in `classify` and `on_event` are caught and the same instance
    // keeps serving: one request's failure must not disable classification
    // router-wide, and the plugin owns its own state across an unwind.
    classifier: Arc<AsyncMutex<Box<dyn RequestClassifier>>>,
    // Read once at install so classification never takes the classifier lock to ask.
    worker_inputs: WorkerInputs,
    request_inputs: RequestInputs,
    dispatch_gate: Option<Arc<dyn crate::DispatchGate>>,
    gate_queues: Arc<GateQueues>,
    live_requests: Mutex<HashMap<String, LiveRequest>>,
    // Shared with the delivery task, which releases each terminal event once
    // `on_event` has returned for it.
    pending_terminals: Arc<PendingTerminals>,
    // Deliberately unbounded and lossless: dropping a lifecycle event (above
    // all a terminal one) silently corrupts plugin bookkeeping, and senders —
    // including `Drop` — must not await. The cost is unbounded growth while
    // `on_event` is stuck, backstopped by shutdown cancelling delivery and
    // `Drop` aborting the task.
    events: mpsc::UnboundedSender<ClassifyEvent>,
    shutdown: CancellationToken,
    // Aborted on drop as a backstop for a shutdown token that never fires
    // while `on_event` is stuck.
    delivery: JoinHandle<()>,
    // Set only for a classifier that asks for ticks.
    ticker: Option<Ticker>,
}

/// The task that calls `tick`, and the wake-up time it waits for.
struct Ticker {
    wakeup: Arc<watch::Sender<Option<Instant>>>,
    task: JoinHandle<()>,
}

/// Tell the ticker when the classifier next wants a tick. The caller holds the classifier lock.
fn publish_wakeup(classifier: &dyn RequestClassifier, wakeup: &watch::Sender<Option<Instant>>) {
    match catch_unwind(AssertUnwindSafe(|| classifier.next_wakeup())) {
        Ok(next) => {
            wakeup.send_if_modified(|current| std::mem::replace(current, next) != next);
        }
        Err(panic) => tracing::error!(
            panic = %panic_message(panic),
            "Request classifier panicked while naming its next wake-up"
        ),
    }
}

/// Calls `tick` at the wake-up the classifier asked for, and at least once per `interval`,
/// until shutdown. A panic in `tick` is logged and the ticks go on.
async fn run_ticks(
    classifier: Arc<AsyncMutex<Box<dyn RequestClassifier>>>,
    interval: Duration,
    wakeup: Arc<watch::Sender<Option<Instant>>>,
    shutdown: CancellationToken,
) {
    let mut asked = wakeup.subscribe();
    let mut last = Instant::now();
    loop {
        // A wake-up that is not after the last tick was served by it. Without this, a
        // classifier that keeps naming a past time would tick without pause.
        let wakeup_at = asked.borrow_and_update().filter(|at| *at > last);
        let due = wakeup_at
            .into_iter()
            .chain(last.checked_add(interval))
            .min();
        tokio::select! {
            biased;
            _ = shutdown.cancelled() => return,
            _ = asked.changed() => continue,
            _ = tokio::time::sleep_until(due.unwrap_or(last)), if due.is_some() => {}
        }
        let mut classifier = tokio::select! {
            biased;
            _ = shutdown.cancelled() => return,
            classifier = classifier.lock() => classifier,
        };
        last = Instant::now();
        if let Err(panic) = catch_unwind(AssertUnwindSafe(|| classifier.tick())) {
            tracing::error!(
                panic = %panic_message(panic),
                "Request classifier panicked in a tick"
            );
        }
        publish_wakeup(classifier.as_ref(), &wakeup);
    }
}

impl RequestClassifierRuntime {
    /// Create the runtime and spawn its event-delivery task. Must be called
    /// from within a Tokio runtime.
    pub fn new(classifier: Box<dyn RequestClassifier>, shutdown: CancellationToken) -> Arc<Self> {
        let (events, mut receiver) = mpsc::unbounded_channel();
        let worker_inputs = classifier.required_worker_inputs();
        let request_inputs = classifier.required_request_inputs();
        let dispatch_gate = classifier.dispatch_gate();
        let gate_queues = Arc::new(GateQueues::default());
        if let Some(gate) = &dispatch_gate {
            let queues = Arc::clone(&gate_queues);
            gate.attach(DispatchRecheck::new(Arc::new(move || queues.wake())));
        }
        let tick_interval = classifier
            .tick_interval()
            .filter(|interval| !interval.is_zero());
        let first_wakeup = tick_interval.and_then(|_| classifier.next_wakeup());
        let classifier = Arc::new(AsyncMutex::new(classifier));
        let ticker = tick_interval.map(|interval| {
            let wakeup = Arc::new(watch::Sender::new(first_wakeup));
            Ticker {
                task: tokio::spawn(run_ticks(
                    Arc::clone(&classifier),
                    interval,
                    Arc::clone(&wakeup),
                    shutdown.clone(),
                )),
                wakeup,
            }
        });
        let delivery_wakeup = ticker.as_ref().map(|ticker| Arc::clone(&ticker.wakeup));
        let pending_terminals = Arc::new(PendingTerminals::default());
        let delivery_classifier = Arc::clone(&classifier);
        let delivery_pending = Arc::clone(&pending_terminals);
        let delivery_shutdown = shutdown.clone();
        let delivery = tokio::spawn(async move {
            loop {
                let event = tokio::select! {
                    biased;
                    _ = delivery_shutdown.cancelled() => break,
                    event = receiver.recv() => match event {
                        Some(event) => event,
                        None => break,
                    },
                };
                let terminal_request_id = terminal_request_id(&event);
                // Shutdown must also interrupt a stuck `on_event`, not just
                // fire between events: dropping this branch releases the
                // classifier lock so callers queued on it can observe
                // shutdown instead of hanging.
                let delivered = tokio::select! {
                    biased;
                    _ = delivery_shutdown.cancelled() => break,
                    delivered = async {
                        let mut classifier = delivery_classifier.lock().await;
                        let delivered = AssertUnwindSafe(classifier.on_event(event))
                            .catch_unwind()
                            .await;
                        if let Some(wakeup) = &delivery_wakeup {
                            publish_wakeup(classifier.as_ref(), wakeup);
                        }
                        delivered
                    } => delivered,
                };
                if let Err(panic) = delivered {
                    tracing::error!(
                        panic = %panic_message(panic),
                        "Request classifier panicked while processing a lifecycle event"
                    );
                }
                // Released only after `on_event` returned (or unwound): the
                // plugin has observed the terminal event, so the id's next
                // lifecycle may now be classified.
                if let Some(request_id) = terminal_request_id {
                    delivery_pending.release(&request_id);
                }
            }
        });
        Arc::new(Self {
            classifier,
            worker_inputs,
            request_inputs,
            dispatch_gate,
            gate_queues,
            live_requests: Mutex::new(HashMap::new()),
            pending_terminals,
            events,
            shutdown,
            delivery,
            ticker,
        })
    }

    pub fn worker_inputs(&self) -> WorkerInputs {
        self.worker_inputs
    }

    pub fn dispatch_gate(&self) -> Option<Arc<dyn crate::DispatchGate>> {
        self.dispatch_gate.clone()
    }

    /// Wake the queue behind `recheck` whenever the dispatch gate asks for a recheck. The
    /// queue owns `recheck`: the wake stops when the queue drops it.
    pub fn wake_queue_on_gate_recheck(&self, recheck: &DispatchRecheck) {
        self.gate_queues.add(recheck);
    }
    /// `workers` holds the rows for the classifier's declared inputs. They are lent to
    /// `classify` as the view a worker-selection scorer reads.
    pub async fn classify_with(
        &self,
        mut request: ClassifyRequest,
        workers: &WorkerInputRows,
    ) -> Result<ClassifyRequest, ClassificationError> {
        if self.shutdown.is_cancelled() {
            return Err(ClassificationError::Shutdown);
        }

        // Capture the lifecycle before waiting: an id re-registered while we
        // wait belongs to a different request, even before the plugin runs.
        let generation = if let Some(request_id) = request.info().request_id() {
            let live_requests = self.live_requests.lock();
            let live = live_requests
                .get(request_id)
                .ok_or_else(|| ClassificationError::LifecycleEnded(request_id.to_owned()))?;
            live.progress_updater
                .update_context_tokens(request.info().isl_tokens());
            request.progress = live.progress.clone();
            if let Some(overrides) = live.overrides.clone() {
                request.overrides = overrides;
                return Ok(request);
            }
            Some(live.generation)
        } else {
            None
        };

        let classification_id = NEXT_CLASSIFICATION_ID.fetch_add(1, Ordering::Relaxed);
        request.classification_id = classification_id;
        let classified = {
            let mut classifier = self
                .lock_classifier_for(request.info().request_id())
                .await?;
            // Re-check lifecycle identity under the classifier lock: terminal events
            // are delivered under this same lock after the id leaves the live
            // set, so an id seen live here cannot have had its Aborted
            // delivered yet — the plugin never observes classify-after-abort.
            if let (Some(request_id), Some(generation)) = (request.info().request_id(), generation)
                && self
                    .live_requests
                    .lock()
                    .get(request_id)
                    .is_none_or(|live| live.generation != generation)
            {
                return Err(ClassificationError::LifecycleEnded(request_id.to_owned()));
            }
            // `classify` is synchronous and runs under the lock; a panic fails this request
            // and the same classifier instance keeps serving.
            let classified = catch_unwind(AssertUnwindSafe(|| {
                workers.read(|workers| classifier.classify(request, workers))
            }));
            if let Some(ticker) = &self.ticker {
                publish_wakeup(classifier.as_ref(), &ticker.wakeup);
            }
            classified
                .map_err(|panic| ClassificationError::Panicked(panic_message(panic)))?
                .map_err(|error| ClassificationError::Failed(Arc::from(error)))?
        };

        if classified.classification_id != classification_id {
            return Err(ClassificationError::InvalidMetadata(
                "classifier replaced the logical request".to_string(),
            ));
        }
        // Only the lifecycle the classification started under may enter Order:
        // the id may have been released, and re-registered, while this call
        // waited for the lock. Write the overrides back onto that lifecycle; otherwise reject,
        // so a request whose lifecycle ended can neither reserve capacity nor
        // leak stale overrides onto the id's next lifecycle.
        if let (Some(generation), Some(request_id)) = (generation, classified.info().request_id()) {
            match self.live_requests.lock().get_mut(request_id) {
                Some(live) if live.generation == generation => {
                    live.overrides = Some(classified.overrides.clone());
                }
                _ => {
                    return Err(ClassificationError::LifecycleEnded(request_id.to_owned()));
                }
            }
        }
        Ok(classified)
    }

    pub fn begin_request(
        self: &Arc<Self>,
        request_id: &str,
    ) -> Result<RequestLifecycle, ClassificationError> {
        if self.shutdown.is_cancelled() {
            return Err(ClassificationError::Shutdown);
        }
        let progress_updater = match self.live_requests.lock().entry(request_id.to_owned()) {
            std::collections::hash_map::Entry::Occupied(_) => {
                return Err(ClassificationError::DuplicateRequestId(
                    request_id.to_owned(),
                ));
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                let (progress, progress_updater) =
                    RequestProgress::new_with_inputs(0, self.request_inputs);
                entry.insert(LiveRequest {
                    generation: NEXT_LIFECYCLE_GENERATION.fetch_add(1, Ordering::Relaxed),
                    overrides: None,
                    progress,
                    progress_updater: progress_updater.clone(),
                });
                progress_updater
            }
        };
        Ok(RequestLifecycle {
            runtime: Arc::clone(self),
            request_id: request_id.to_owned(),
            worker: None,
            legs: None,
            context_tokens: None,
            finish_reason: None,
            progress_updater,
            phase: LifecyclePhase::Registered,
        })
    }

    /// Whether `request_id` has a live lifecycle and, if so, whether that lifecycle already
    /// carries classification overrides. `Some(true)` means `classify_with` will return
    /// them without running the plugin, so the caller can skip building its inputs.
    pub fn cached_overrides(&self, request_id: &str) -> Option<bool> {
        self.live_requests
            .lock()
            .get(request_id)
            .map(|live| live.overrides.is_some())
    }

    /// Take the classifier lock for a `classify` call. A reused id must not
    /// reach the plugin ahead of the previous lifecycle's terminal event, so
    /// wait for that id's pending terminals outside the lock (delivery needs
    /// it), then re-check under it: a terminal enqueued in between cannot be
    /// delivered while the lock is held, so release it and wait again.
    async fn lock_classifier_for(
        &self,
        request_id: Option<&str>,
    ) -> Result<tokio::sync::MutexGuard<'_, Box<dyn RequestClassifier>>, ClassificationError> {
        loop {
            if let Some(request_id) = request_id {
                self.await_terminal_delivery(request_id).await?;
            }
            let classifier = self.classifier.lock().await;
            if request_id.is_some_and(|request_id| self.pending_terminals.is_pending(request_id)) {
                continue;
            }
            return Ok(classifier);
        }
    }

    /// Wait until no terminal event for `request_id` is queued undelivered.
    async fn await_terminal_delivery(&self, request_id: &str) -> Result<(), ClassificationError> {
        loop {
            // Register before checking so a release between the check and the
            // await still wakes this waiter.
            let delivered = self.pending_terminals.delivered.notified();
            if !self.pending_terminals.is_pending(request_id) {
                return Ok(());
            }
            tokio::select! {
                biased;
                _ = self.shutdown.cancelled() => return Err(ClassificationError::Shutdown),
                _ = delivered => {}
            }
        }
    }

    fn send_event(&self, event: ClassifyEvent) {
        let _ = self.events.send(event);
    }

    /// Remove the request from the live set and, if it was live, enqueue its
    /// terminal event before releasing the lock (the unbounded send cannot
    /// block). `begin_request` re-registers a reused id under the same lock,
    /// so the terminal event is always ordered ahead of any event from the
    /// id's next lifecycle, and the pending-terminal reservation taken here
    /// holds that lifecycle's `classify` until the event has been delivered.
    fn finish_request_and_send(
        &self,
        request_id: String,
        event: impl FnOnce(String) -> ClassifyEvent,
    ) {
        let mut live_requests = self.live_requests.lock();
        if live_requests.remove(&request_id).is_none() {
            return;
        }
        // Reserve before sending so delivery can never release first. A send
        // only fails once delivery has ended (shutdown or Drop), and waiters
        // observe shutdown rather than the reservation.
        self.pending_terminals.reserve(&request_id);
        let _ = self.events.send(event(request_id));
    }
}

impl Drop for RequestClassifierRuntime {
    fn drop(&mut self) {
        self.delivery.abort();
        if let Some(ticker) = &self.ticker {
            ticker.task.abort();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LifecyclePhase {
    Registered,
    Sent,
    Responding,
    Terminal,
}

/// The two legs of a disaggregated attempt, each reported once.
struct DisaggregatedLegs {
    sent_at: Instant,
    prefill_done: bool,
    decode_sent: bool,
}

pub struct RequestLifecycle {
    runtime: Arc<RequestClassifierRuntime>,
    request_id: String,
    worker: Option<WorkerWithDpRank>,
    /// Set while the attempt is a disaggregated one that was sent.
    legs: Option<DisaggregatedLegs>,
    context_tokens: Option<usize>,
    finish_reason: Option<FinishReason>,
    progress_updater: RequestProgressUpdater,
    phase: LifecyclePhase,
}

impl std::fmt::Debug for RequestLifecycle {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RequestLifecycle")
            .field("request_id", &self.request_id)
            .field("worker", &self.worker)
            .field("phase", &self.phase)
            .finish()
    }
}

impl RequestLifecycle {
    /// The worker last selected for the request, also by an earlier attempt.
    pub fn worker(&self) -> Option<WorkerWithDpRank> {
        self.worker
    }

    pub fn selected(&mut self, worker: WorkerWithDpRank) {
        if self.phase == LifecyclePhase::Registered {
            self.worker = Some(worker);
        }
    }

    /// The request went to `worker`, which runs its prefill and its decode.
    pub fn sent(&mut self, worker: WorkerWithDpRank) {
        self.send(worker, false);
    }

    /// The prefill leg of a disaggregated request went to `worker`. Report the rest of the
    /// attempt with [`Self::prefill_done`] and [`Self::decode_sent`].
    pub fn prefill_sent(&mut self, worker: WorkerWithDpRank) {
        self.send(worker, true);
    }

    fn send(&mut self, worker: WorkerWithDpRank, disaggregated: bool) {
        if self.phase != LifecyclePhase::Registered {
            return;
        }
        let at = Instant::now();
        self.worker = Some(worker);
        self.legs = disaggregated.then_some(DisaggregatedLegs {
            sent_at: at,
            prefill_done: false,
            decode_sent: false,
        });
        self.phase = LifecyclePhase::Sent;
        self.runtime.send_event(ClassifyEvent::Sent {
            request_id: self.request_id.clone(),
            worker,
            disaggregated,
            at,
        });
    }

    /// Whether this attempt has a prefill leg whose end was not reported yet.
    pub fn awaits_prefill_done(&self) -> bool {
        self.legs.as_ref().is_some_and(|legs| !legs.prefill_done)
    }

    /// The prefill leg ended, at `ended_at` when the host recorded it. A time from before this
    /// attempt was sent belongs to an earlier attempt and is replaced by now. Ignored when the
    /// attempt does not await it.
    pub fn prefill_done(&mut self, engine_cached_tokens: Option<usize>, ended_at: Option<Instant>) {
        let (Some(worker), Some(legs)) = (self.worker, self.legs.as_mut()) else {
            return;
        };
        if std::mem::replace(&mut legs.prefill_done, true) {
            return;
        }
        let at = ended_at
            .filter(|ended_at| *ended_at >= legs.sent_at)
            .unwrap_or_else(Instant::now);
        self.runtime.send_event(ClassifyEvent::PrefillDone {
            request_id: self.request_id.clone(),
            worker,
            engine_cached_tokens,
            at,
        });
    }

    /// The decode leg went to `worker_id`, on `dp_rank` when the router chose the rank.
    /// Ignored for an attempt that is not disaggregated, and after the first report.
    pub fn decode_sent(&mut self, worker_id: WorkerId, dp_rank: Option<u32>) {
        let Some(legs) = self.legs.as_mut() else {
            return;
        };
        if std::mem::replace(&mut legs.decode_sent, true) {
            return;
        }
        self.runtime.send_event(ClassifyEvent::DecodeSent {
            request_id: self.request_id.clone(),
            worker_id,
            dp_rank,
            at: Instant::now(),
        });
    }

    pub fn responding(&mut self) {
        if self.phase != LifecyclePhase::Sent {
            return;
        }
        let Some(worker) = self.worker else {
            debug_assert!(false, "phase Sent implies a recorded worker");
            return;
        };
        self.phase = LifecyclePhase::Responding;
        self.runtime.send_event(ClassifyEvent::Responding {
            request_id: self.request_id.clone(),
            worker,
            at: Instant::now(),
        });
    }

    /// Add generated output tokens on top of the current context total.
    ///
    /// Order matters: [`Self::observe_context_tokens`] floors the same total,
    /// so report a context before its outputs or the floor erases them.
    pub fn observe_output_tokens(&mut self, output_tokens: usize) {
        if self.phase == LifecyclePhase::Terminal {
            return;
        }
        let context_tokens = self
            .context_tokens
            .unwrap_or_default()
            .saturating_add(output_tokens);
        self.context_tokens = Some(context_tokens);
        self.progress_updater.update_context_tokens(context_tokens);
    }

    /// Raise the context total to at least `context_tokens` (an
    /// engine-reported absolute count).
    pub fn observe_context_tokens(&mut self, context_tokens: usize) {
        if self.phase == LifecyclePhase::Terminal {
            return;
        }
        self.context_tokens = Some(
            self.context_tokens
                .map_or(context_tokens, |current| current.max(context_tokens)),
        );
        self.progress_updater.update_context_tokens(context_tokens);
    }

    /// Record prompt token IDs before classification when the installed classifier opted into
    /// [`RequestInputs::PROMPT_TOKENS`] or [`RequestInputs::OUTPUT_TOKENS`].
    pub fn observe_prompt_tokens(&mut self, token_ids: &Arc<Vec<u32>>) {
        if self.phase == LifecyclePhase::Terminal || self.runtime.request_inputs.is_empty() {
            return;
        }
        self.progress_updater.observe_prompt_tokens(token_ids);
    }

    /// Record the request's metadata before classification when the installed classifier opted
    /// into [`RequestInputs::METADATA`]. The first attempt's counts.
    pub fn observe_metadata(&self, metadata: &BTreeMap<String, String>) {
        if self.phase != LifecyclePhase::Terminal {
            self.progress_updater.observe_metadata(metadata);
        }
    }

    /// Supply the original unpadded routing prompt and media hashes before classification.
    /// The iterator is consumed only on the first observation by an opted-in classifier.
    pub fn observe_mm_routing_info(
        &mut self,
        routing_tokens: &[u32],
        block_hashes: impl Iterator<Item = Vec<u64>>,
    ) {
        if self.phase != LifecyclePhase::Terminal {
            self.progress_updater
                .observe_mm_routing_info(routing_tokens, block_hashes);
        }
    }

    /// Report the worker's cumulative counts for this attempt separately from the context floor.
    pub fn observe_mm_usage(&self, prompt_tokens: usize, completion_tokens: usize) {
        if self.phase != LifecyclePhase::Terminal {
            self.progress_updater
                .observe_mm_usage(prompt_tokens, completion_tokens);
        }
    }

    /// Append streamed primary-choice output token IDs when the installed classifier opted into
    /// [`RequestInputs::OUTPUT_TOKENS`].
    pub fn observe_output_token_ids(&mut self, token_ids: &[u32]) {
        if self.phase == LifecyclePhase::Terminal
            || !self
                .runtime
                .request_inputs
                .contains(RequestInputs::OUTPUT_TOKENS)
        {
            return;
        }
        self.progress_updater.observe_output_token_ids(token_ids);
    }

    /// Record why the engine stopped; `Completed` carries the last reason seen.
    pub fn observe_finish_reason(&mut self, finish_reason: FinishReason) {
        self.finish_reason = Some(finish_reason);
    }

    /// Write capability for this request's [`RequestProgress`], for what the host observes
    /// after the lifecycle has ended.
    pub fn progress_updater(&self) -> RequestProgressUpdater {
        self.progress_updater.clone()
    }

    pub fn prepare_retry(&mut self) {
        if self.phase != LifecyclePhase::Terminal {
            self.phase = LifecyclePhase::Registered;
            self.legs = None;
            self.context_tokens = None;
            self.finish_reason = None;
        }
    }

    pub fn complete(&mut self) {
        if self.phase == LifecyclePhase::Terminal {
            return;
        }
        let Some(worker) = self.worker else {
            self.abort(None);
            return;
        };
        self.phase = LifecyclePhase::Terminal;
        self.legs = None;
        let context_tokens = self.context_tokens;
        let finish_reason = self.finish_reason;
        let at = Instant::now();
        self.runtime
            .finish_request_and_send(std::mem::take(&mut self.request_id), |request_id| {
                ClassifyEvent::Completed {
                    request_id,
                    worker,
                    context_tokens,
                    finish_reason,
                    at,
                }
            });
    }

    /// End the request without completing it. The event's [`AbortReason`] follows from
    /// `error`: a cancellation, a passed queue deadline, or any other error, and `Dropped`
    /// when there is none. A host that knows the reason but has no error calls
    /// [`Self::abort_without_error`].
    pub fn abort(&mut self, error: Option<Arc<AbortCause>>) {
        let reason = AbortReason::from_error(error.as_deref());
        self.end(error, reason);
    }

    /// End the request for `reason` when the host has no error to report with it.
    pub fn abort_without_error(&mut self, reason: AbortReason) {
        self.end(None, reason);
    }

    fn end(&mut self, error: Option<Arc<AbortCause>>, reason: AbortReason) {
        if self.phase == LifecyclePhase::Terminal {
            return;
        }
        self.phase = LifecyclePhase::Terminal;
        self.legs = None;
        let worker = self.worker;
        let at = Instant::now();
        self.runtime
            .finish_request_and_send(std::mem::take(&mut self.request_id), |request_id| {
                ClassifyEvent::Aborted {
                    request_id,
                    worker,
                    error,
                    reason,
                    at,
                }
            });
    }
}

impl Drop for RequestLifecycle {
    fn drop(&mut self) {
        self.abort(None);
    }
}

fn terminal_request_id(event: &ClassifyEvent) -> Option<String> {
    match event {
        ClassifyEvent::Completed { request_id, .. } | ClassifyEvent::Aborted { request_id, .. } => {
            Some(request_id.clone())
        }
        ClassifyEvent::Sent { .. }
        | ClassifyEvent::PrefillDone { .. }
        | ClassifyEvent::DecodeSent { .. }
        | ClassifyEvent::Responding { .. } => None,
    }
}

fn panic_message(panic: Box<dyn Any + Send>) -> String {
    if let Some(message) = panic.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = panic.downcast_ref::<String>() {
        message.clone()
    } else {
        "request classifier panicked with a non-string payload".to_string()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use async_trait::async_trait;
    use tokio::time::Instant;

    use super::*;
    use crate::host::ClassifyRequestHostExt;
    use dynamo_worker_selection::WorkerCandidates;

    fn request(input_tokens: usize, initial_cached_tokens: usize) -> ClassifyRequest {
        ClassifyRequest::with_timing(input_tokens, initial_cached_tokens, Instant::now())
    }

    struct PassThrough;

    impl RequestClassifier for PassThrough {}

    struct SynchronousPanicOnce {
        calls: Arc<AtomicUsize>,
    }

    impl RequestClassifier for SynchronousPanicOnce {
        fn classify(
            &mut self,
            request: ClassifyRequest,
            _workers: WorkerCandidates<'_>,
        ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
            if self.calls.fetch_add(1, Ordering::Relaxed) == 0 {
                panic!("synchronous classifier panic");
            }
            Ok(request)
        }
    }

    #[tokio::test]
    async fn synchronous_panic_fails_one_request_and_retains_the_classifier() {
        let calls = Arc::new(AtomicUsize::new(0));
        let runtime = RequestClassifierRuntime::new(
            Box::new(SynchronousPanicOnce {
                calls: Arc::clone(&calls),
            }),
            CancellationToken::new(),
        );

        let error = runtime
            .classify_with(request(1, 0), &WorkerInputRows::empty())
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            ClassificationError::Panicked(message)
                if message == "synchronous classifier panic"
        ));
        runtime
            .classify_with(request(2, 0), &WorkerInputRows::empty())
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[derive(Debug, thiserror::Error)]
    #[error("classifier rejected request")]
    struct TestClassifierError;

    struct FailingClassifier;

    impl RequestClassifier for FailingClassifier {
        fn classify(
            &mut self,
            _request: ClassifyRequest,
            _workers: WorkerCandidates<'_>,
        ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
            Err(Box::new(TestClassifierError) as Box<RequestClassifierError>)
        }
    }

    #[tokio::test]
    async fn classifier_error_is_preserved_as_scheduler_error() {
        let runtime =
            RequestClassifierRuntime::new(Box::new(FailingClassifier), CancellationToken::new());

        let error = runtime
            .classify_with(request(1, 0), &WorkerInputRows::empty())
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            ClassificationError::Failed(source)
                if source.to_string() == "classifier rejected request"
        ));
    }

    struct ReplacingClassifier;

    impl RequestClassifier for ReplacingClassifier {
        fn classify(
            &mut self,
            _request: ClassifyRequest,
            _workers: WorkerCandidates<'_>,
        ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
            Ok(request(2, 0))
        }
    }

    #[tokio::test]
    async fn classifier_cannot_replace_the_logical_request() {
        let runtime =
            RequestClassifierRuntime::new(Box::new(ReplacingClassifier), CancellationToken::new());

        let error = runtime
            .classify_with(request(1, 0), &WorkerInputRows::empty())
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            ClassificationError::InvalidMetadata(message)
                if message == "classifier replaced the logical request"
        ));
    }

    #[tokio::test]
    async fn duplicate_live_request_id_is_rejected_until_lifecycle_ends() {
        let runtime =
            RequestClassifierRuntime::new(Box::new(PassThrough), CancellationToken::new());
        let lifecycle = runtime.begin_request("request-1").unwrap();

        let error = runtime.begin_request("request-1").unwrap_err();
        assert!(matches!(
            error,
            ClassificationError::DuplicateRequestId(request_id)
                if request_id == "request-1"
        ));

        drop(lifecycle);
        runtime.begin_request("request-1").unwrap();
    }

    #[tokio::test]
    async fn default_classifier_returns_the_same_request_without_overrides() {
        let request = request(128, 32)
            .with_request_id("request-1")
            .with_initial_policy_class("latency");

        let result = WorkerInputRows::empty()
            .read(|workers| PassThrough.classify(request, workers))
            .unwrap();

        assert_eq!(result.info().request_id(), Some("request-1"));
        assert_eq!(result.policy_class(), Some("latency"));
        assert_eq!(result.scheduling_cost_tokens(), 96);
        let inputs = result.into_queue_inputs();
        assert!(inputs.policy_class.is_none());
        assert!(inputs.due_at.is_none());
        assert!(inputs.scheduling_cost_tokens.is_none());
        assert!(inputs.worker_selection_target.is_none());
    }

    struct AwaitingEventClassifier {
        events: mpsc::UnboundedSender<String>,
    }

    #[async_trait]
    impl RequestClassifier for AwaitingEventClassifier {
        async fn on_event(&mut self, event: ClassifyEvent) {
            let ClassifyEvent::Aborted { request_id, .. } = event else {
                return;
            };
            // Await inside the callback: delivery must tolerate suspension.
            tokio::task::yield_now().await;
            self.events.send(request_id).unwrap();
        }
    }

    #[tokio::test]
    async fn off_runtime_drop_still_delivers_terminal_event() {
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        let runtime = RequestClassifierRuntime::new(
            Box::new(AwaitingEventClassifier { events: event_tx }),
            CancellationToken::new(),
        );
        let lifecycle = runtime.begin_request("off-runtime-drop").unwrap();
        runtime
            .classify_with(
                request(1, 0).with_request_id("off-runtime-drop"),
                &WorkerInputRows::empty(),
            )
            .await
            .unwrap();

        std::thread::spawn(move || drop(lifecycle)).join().unwrap();
        assert_eq!(event_rx.recv().await.as_deref(), Some("off-runtime-drop"));
    }

    struct CountingClassifier {
        calls: Arc<AtomicUsize>,
    }

    impl RequestClassifier for CountingClassifier {
        fn classify(
            &mut self,
            mut request: ClassifyRequest,
            _workers: WorkerCandidates<'_>,
        ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            request.set_scheduling_cost_tokens(7);
            request.set_worker_selection_target(WorkerWithDpRank::new(9, 1));
            Ok(request)
        }
    }

    #[tokio::test]
    async fn cached_overrides_follow_the_lifecycle() {
        let runtime = RequestClassifierRuntime::new(
            Box::new(CountingClassifier {
                calls: Arc::new(AtomicUsize::new(0)),
            }),
            CancellationToken::new(),
        );
        assert_eq!(runtime.cached_overrides("request-1"), None);

        let mut lifecycle = runtime.begin_request("request-1").unwrap();
        assert_eq!(runtime.cached_overrides("request-1"), Some(false));

        runtime
            .classify_with(
                request(10, 10).with_request_id("request-1"),
                &WorkerInputRows::empty(),
            )
            .await
            .unwrap();
        assert_eq!(runtime.cached_overrides("request-1"), Some(true));
        lifecycle.prepare_retry();
        assert_eq!(
            runtime.cached_overrides("request-1"),
            Some(true),
            "a retry reuses the overrides, so its inputs need not be built"
        );

        lifecycle.abort(None);
        assert_eq!(runtime.cached_overrides("request-1"), None);
        let next_lifecycle = runtime.begin_request("request-1").unwrap();
        assert_eq!(runtime.cached_overrides("request-1"), Some(false));
        drop(next_lifecycle);
    }

    struct SetsBackendPriority;

    impl RequestClassifier for SetsBackendPriority {
        fn classify(
            &mut self,
            mut request: ClassifyRequest,
            _workers: WorkerCandidates<'_>,
        ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
            request.set_backend_priority(-250);
            Ok(request)
        }
    }

    #[tokio::test]
    async fn a_retry_keeps_the_backend_priority_its_first_classification_set() {
        let runtime =
            RequestClassifierRuntime::new(Box::new(SetsBackendPriority), CancellationToken::new());
        let mut lifecycle = runtime.begin_request("request-1").unwrap();
        let workers = WorkerInputRows::empty();
        let classify =
            || runtime.classify_with(request(10, 0).with_request_id("request-1"), &workers);

        assert_eq!(classify().await.unwrap().backend_priority(), Some(-250));
        lifecycle.prepare_retry();
        assert_eq!(classify().await.unwrap().backend_priority(), Some(-250));
        lifecycle.abort(None);
    }

    #[tokio::test]
    async fn default_classifier_sets_no_backend_priority() {
        let runtime =
            RequestClassifierRuntime::new(Box::new(PassThrough), CancellationToken::new());
        let _lifecycle = runtime.begin_request("request-1").unwrap();
        let classified = runtime
            .classify_with(
                request(10, 0).with_request_id("request-1"),
                &WorkerInputRows::empty(),
            )
            .await
            .unwrap();
        assert_eq!(classified.backend_priority(), None);
    }

    #[tokio::test]
    async fn retry_reuses_classification_overrides_without_reinvoking_plugin() {
        let calls = Arc::new(AtomicUsize::new(0));
        let runtime = RequestClassifierRuntime::new(
            Box::new(CountingClassifier {
                calls: Arc::clone(&calls),
            }),
            CancellationToken::new(),
        );
        let mut lifecycle = runtime.begin_request("request-1").unwrap();

        let first = runtime
            .classify_with(
                request(10, 10).with_request_id("request-1"),
                &WorkerInputRows::empty(),
            )
            .await
            .unwrap();
        assert_eq!(first.progress().context_tokens(), 10);
        lifecycle.observe_context_tokens(10);
        lifecycle.observe_output_tokens(15);
        assert_eq!(first.progress().context_tokens(), 25);
        lifecycle.prepare_retry();
        let retry = runtime
            .classify_with(
                request(20, 20).with_request_id("request-1"),
                &WorkerInputRows::empty(),
            )
            .await
            .unwrap();

        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(first.info().isl_tokens(), 10);
        assert_eq!(retry.info().isl_tokens(), 20);
        assert_eq!(retry.scheduling_cost_tokens(), 7);
        assert_eq!(retry.progress().context_tokens(), 25);
        assert_eq!(
            retry.overrides.worker_selection_target,
            Some(Some(WorkerWithDpRank::new(9, 1).into()))
        );
        lifecycle.observe_context_tokens(50);
        lifecycle.observe_context_tokens(30);
        assert_eq!(first.progress().context_tokens(), 50);
        assert_eq!(retry.progress().context_tokens(), 50);
        lifecycle.abort(None);

        let mut next_lifecycle = runtime.begin_request("request-1").unwrap();
        let next = runtime
            .classify_with(
                request(3, 0).with_request_id("request-1"),
                &WorkerInputRows::empty(),
            )
            .await
            .unwrap();
        next_lifecycle.observe_context_tokens(3);
        next_lifecycle.observe_output_tokens(4);
        lifecycle.observe_output_tokens(100);
        assert_eq!(next.progress().context_tokens(), 7);
        assert_eq!(first.progress().context_tokens(), 50);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        next_lifecycle.abort(None);
    }

    // `LocalScheduler::classify_request` routes ids with no registered
    // lifecycle to the default path before reaching the runtime, so at this
    // level an unregistered id is indistinguishable from one whose lifecycle
    // ended: neither may enter Order, and the plugin is never invoked.
    #[tokio::test]
    async fn unregistered_request_id_is_rejected_without_calling_the_plugin() {
        let calls = Arc::new(AtomicUsize::new(0));
        let runtime = RequestClassifierRuntime::new(
            Box::new(CountingClassifier {
                calls: Arc::clone(&calls),
            }),
            CancellationToken::new(),
        );

        let result = runtime
            .classify_with(
                request(4, 0).with_request_id("ghost"),
                &WorkerInputRows::empty(),
            )
            .await;

        assert!(matches!(
            result,
            Err(ClassificationError::LifecycleEnded(_))
        ));
        assert_eq!(calls.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn reused_id_while_waiting_for_classifier_lock_rejects_stale_classification() {
        let calls = Arc::new(AtomicUsize::new(0));
        let runtime = RequestClassifierRuntime::new(
            Box::new(CountingClassifier {
                calls: Arc::clone(&calls),
            }),
            CancellationToken::new(),
        );
        let lifecycle = runtime.begin_request("reused").unwrap();
        let guard = runtime.classifier.lock().await;
        let workers = WorkerInputRows::empty();
        let mut stale =
            Box::pin(runtime.classify_with(request(1, 0).with_request_id("reused"), &workers));

        // Poll once to guarantee the old call is waiting for the lock, then
        // replace its lifecycle before the plugin can be invoked.
        assert!(futures_util::poll!(stale.as_mut()).is_pending());
        drop(lifecycle);
        let _replacement = runtime.begin_request("reused").unwrap();
        drop(guard);

        assert!(matches!(
            stale.await,
            Err(ClassificationError::LifecycleEnded(_))
        ));
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        // The replacement must reach the plugin, without stale overrides.
        let replacement = runtime
            .classify_with(
                request(100, 0).with_request_id("reused"),
                &WorkerInputRows::empty(),
            )
            .await
            .unwrap();
        assert_eq!(replacement.info().isl_tokens(), 100);
        assert_eq!(replacement.scheduling_cost_tokens(), 7);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn lifecycle_ended_while_waiting_for_the_classifier_lock_is_rejected() {
        let calls = Arc::new(AtomicUsize::new(0));
        let runtime = RequestClassifierRuntime::new(
            Box::new(CountingClassifier {
                calls: Arc::clone(&calls),
            }),
            CancellationToken::new(),
        );
        let lifecycle = runtime.begin_request("ended").unwrap();

        // Hold the classifier lock so the classification parks ahead of the
        // plugin call, then end the lifecycle while it waits.
        let guard = runtime.classifier.lock().await;
        let ended_runtime = Arc::clone(&runtime);
        let ended = tokio::spawn(async move {
            ended_runtime
                .classify_with(
                    request(1, 0).with_request_id("ended"),
                    &WorkerInputRows::empty(),
                )
                .await
        });
        tokio::task::yield_now().await;
        drop(lifecycle);
        drop(guard);

        assert!(matches!(
            ended.await.unwrap(),
            Err(ClassificationError::LifecycleEnded(_))
        ));
        assert_eq!(calls.load(Ordering::Relaxed), 0);
    }

    #[derive(Debug, PartialEq, Eq)]
    enum RecordedEvent {
        Sent(String, WorkerWithDpRank),
        Completed(String, WorkerWithDpRank, Option<usize>),
        Aborted(String, Option<WorkerWithDpRank>),
    }

    struct RecordingClassifier {
        events: mpsc::UnboundedSender<RecordedEvent>,
    }

    #[async_trait]
    impl RequestClassifier for RecordingClassifier {
        async fn on_event(&mut self, event: ClassifyEvent) {
            let event = match event {
                ClassifyEvent::Sent {
                    request_id, worker, ..
                } => Some(RecordedEvent::Sent(request_id, worker)),
                ClassifyEvent::Completed {
                    request_id,
                    worker,
                    context_tokens,
                    ..
                } => Some(RecordedEvent::Completed(request_id, worker, context_tokens)),
                ClassifyEvent::Aborted {
                    request_id, worker, ..
                } => Some(RecordedEvent::Aborted(request_id, worker)),
                ClassifyEvent::PrefillDone { .. }
                | ClassifyEvent::DecodeSent { .. }
                | ClassifyEvent::Responding { .. } => None,
            };
            if let Some(event) = event {
                let _ = self.events.send(event);
            }
        }
    }

    #[tokio::test]
    async fn lifecycle_delivers_one_terminal_event() {
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        let runtime = RequestClassifierRuntime::new(
            Box::new(RecordingClassifier { events: event_tx }),
            CancellationToken::new(),
        );
        let worker = WorkerWithDpRank::new(7, 2);
        let mut lifecycle = runtime.begin_request("request-1").unwrap();
        runtime
            .classify_with(
                request(40, 0).with_request_id("request-1"),
                &WorkerInputRows::empty(),
            )
            .await
            .unwrap();

        lifecycle.sent(worker);
        lifecycle.observe_context_tokens(40);
        lifecycle.observe_output_tokens(2);
        lifecycle.complete();
        lifecycle.abort(None);

        assert_eq!(
            event_rx.recv().await,
            Some(RecordedEvent::Sent("request-1".to_string(), worker))
        );
        assert_eq!(
            event_rx.recv().await,
            Some(RecordedEvent::Completed(
                "request-1".to_string(),
                worker,
                Some(42)
            ))
        );
        assert!(event_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn terminal_event_is_ordered_before_events_from_a_reused_request_id() {
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        let runtime = RequestClassifierRuntime::new(
            Box::new(RecordingClassifier { events: event_tx }),
            CancellationToken::new(),
        );
        let worker = WorkerWithDpRank::new(1, 0);

        for _ in 0..4096 {
            let mut lifecycle = runtime.begin_request("reused").unwrap();
            lifecycle.sent(worker);

            // Race a re-registration of the client-controlled id against
            // `complete`, grabbing it the instant it is released.
            let attempts = Arc::new(AtomicUsize::new(0));
            let reuse_attempts = Arc::clone(&attempts);
            let reuse_runtime = Arc::clone(&runtime);
            let reuse = std::thread::spawn(move || {
                let mut reused = loop {
                    reuse_attempts.fetch_add(1, Ordering::Relaxed);
                    match reuse_runtime.begin_request("reused") {
                        Ok(lifecycle) => break lifecycle,
                        Err(_) => std::hint::spin_loop(),
                    }
                };
                reused.sent(worker);
                reused
            });
            while attempts.load(Ordering::Relaxed) == 0 {
                std::thread::yield_now();
            }
            lifecycle.complete();
            let reused = reuse.join().unwrap();

            assert_eq!(
                event_rx.recv().await,
                Some(RecordedEvent::Sent("reused".to_string(), worker))
            );
            assert_eq!(
                event_rx.recv().await,
                Some(RecordedEvent::Completed("reused".to_string(), worker, None)),
                "terminal event for the released id must precede the reused id's Sent"
            );
            assert_eq!(
                event_rx.recv().await,
                Some(RecordedEvent::Sent("reused".to_string(), worker))
            );
            drop(reused);
            assert_eq!(
                event_rx.recv().await,
                Some(RecordedEvent::Aborted("reused".to_string(), Some(worker)))
            );
        }
    }

    /// Records what the plugin observes, in order, and holds the `Sent`
    /// callback open so a terminal event can queue behind it undelivered.
    struct OrderingClassifier {
        observed: mpsc::UnboundedSender<String>,
        entered_sent: Arc<Notify>,
        release_sent: Arc<Notify>,
    }

    #[async_trait]
    impl RequestClassifier for OrderingClassifier {
        fn classify(
            &mut self,
            request: ClassifyRequest,
            _workers: WorkerCandidates<'_>,
        ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
            let _ = self.observed.send(format!(
                "classify:{}",
                request.info().request_id().unwrap_or("")
            ));
            Ok(request)
        }

        async fn on_event(&mut self, event: ClassifyEvent) {
            match event {
                ClassifyEvent::Sent { request_id, .. } => {
                    self.entered_sent.notify_one();
                    self.release_sent.notified().await;
                    let _ = self.observed.send(format!("sent:{request_id}"));
                }
                ClassifyEvent::Completed { request_id, .. } => {
                    let _ = self.observed.send(format!("completed:{request_id}"));
                }
                ClassifyEvent::Aborted { request_id, .. } => {
                    let _ = self.observed.send(format!("aborted:{request_id}"));
                }
                ClassifyEvent::PrefillDone { .. }
                | ClassifyEvent::DecodeSent { .. }
                | ClassifyEvent::Responding { .. } => {}
            }
        }
    }

    #[tokio::test]
    async fn reused_id_is_not_classified_before_the_prior_terminal_is_delivered() {
        let (observed_tx, mut observed) = mpsc::unbounded_channel();
        let entered_sent = Arc::new(Notify::new());
        let release_sent = Arc::new(Notify::new());
        let runtime = RequestClassifierRuntime::new(
            Box::new(OrderingClassifier {
                observed: observed_tx,
                entered_sent: Arc::clone(&entered_sent),
                release_sent: Arc::clone(&release_sent),
            }),
            CancellationToken::new(),
        );
        let worker = WorkerWithDpRank::new(1, 0);

        // Park delivery inside the first lifecycle's `Sent` callback, then end
        // that lifecycle: its `Completed` is queued but undelivered.
        let mut first = runtime.begin_request("reused").unwrap();
        first.sent(worker);
        entered_sent.notified().await;
        first.complete();

        // Re-register the id and start classifying it while the terminal
        // event is still queued. The classification is parked before delivery
        // resumes, so without the gate the lock's FIFO hand-off would run it
        // ahead of the queued `Completed`.
        let _second = runtime.begin_request("reused").unwrap();
        let classify_runtime = Arc::clone(&runtime);
        let classify = tokio::spawn(async move {
            classify_runtime
                .classify_with(
                    request(1, 0).with_request_id("reused"),
                    &WorkerInputRows::empty(),
                )
                .await
        });
        tokio::task::yield_now().await;

        release_sent.notify_one();
        classify.await.unwrap().unwrap();

        let mut order = Vec::new();
        for _ in 0..3 {
            order.push(observed.recv().await.unwrap());
        }
        assert_eq!(
            order,
            vec![
                "sent:reused".to_string(),
                "completed:reused".to_string(),
                "classify:reused".to_string(),
            ],
            "the prior lifecycle's terminal event must reach the plugin before the reused id's classify"
        );
    }

    struct StuckOnEventClassifier {
        entered: Arc<Notify>,
    }

    #[async_trait]
    impl RequestClassifier for StuckOnEventClassifier {
        async fn on_event(&mut self, _event: ClassifyEvent) {
            self.entered.notify_one();
            std::future::pending::<()>().await;
        }
    }

    #[tokio::test]
    async fn shutdown_interrupts_stuck_on_event_and_releases_classifier_lock() {
        let entered = Arc::new(Notify::new());
        let shutdown = CancellationToken::new();
        let runtime = RequestClassifierRuntime::new(
            Box::new(StuckOnEventClassifier {
                entered: Arc::clone(&entered),
            }),
            shutdown.clone(),
        );
        let mut lifecycle = runtime.begin_request("stuck").unwrap();
        lifecycle.sent(WorkerWithDpRank::new(1, 0));
        // The callback now holds the classifier lock and never returns.
        entered.notified().await;

        shutdown.cancel();
        let _guard =
            tokio::time::timeout(std::time::Duration::from_secs(5), runtime.classifier.lock())
                .await
                .expect("shutdown did not release the classifier lock held by on_event");
    }

    struct TokenInputClassifier {
        inputs: RequestInputs,
        events: Option<mpsc::UnboundedSender<RecordedEvent>>,
    }

    #[async_trait]
    impl RequestClassifier for TokenInputClassifier {
        fn required_request_inputs(&self) -> RequestInputs {
            self.inputs
        }

        async fn on_event(&mut self, event: ClassifyEvent) {
            let Some(events) = self.events.as_ref() else {
                return;
            };
            let recorded = match event {
                ClassifyEvent::Sent {
                    request_id, worker, ..
                } => RecordedEvent::Sent(request_id, worker),
                ClassifyEvent::PrefillDone { .. }
                | ClassifyEvent::DecodeSent { .. }
                | ClassifyEvent::Responding { .. } => return,
                ClassifyEvent::Completed {
                    request_id,
                    worker,
                    context_tokens,
                    ..
                } => RecordedEvent::Completed(request_id, worker, context_tokens),
                ClassifyEvent::Aborted {
                    request_id, worker, ..
                } => RecordedEvent::Aborted(request_id, worker),
            };
            let _ = events.send(recorded);
        }
    }

    #[tokio::test]
    async fn token_inputs_are_opt_in_and_reconcile_migration_retries() {
        let none_rt = RequestClassifierRuntime::new(
            Box::new(TokenInputClassifier {
                inputs: RequestInputs::NONE,
                events: None,
            }),
            CancellationToken::new(),
        );
        let mut lc = none_rt.begin_request("none").unwrap();
        lc.observe_prompt_tokens(&Arc::new(vec![1, 2, 3]));
        lc.observe_output_token_ids(&[4, 5]);
        lc.observe_metadata(&BTreeMap::from([("tenant".into(), "acme".into())]));
        let classified = none_rt
            .classify_with(
                request(3, 0).with_request_id("none"),
                &WorkerInputRows::empty(),
            )
            .await
            .unwrap();
        assert_eq!(classified.progress().prompt_tokens(), None);
        assert!(classified.progress().metadata().is_empty());
        assert!(classified.progress().output_tokens().is_empty());
        assert_eq!(classified.progress().output_token_count(), 0);

        let prompt_only_rt = RequestClassifierRuntime::new(
            Box::new(TokenInputClassifier {
                inputs: RequestInputs::PROMPT_TOKENS,
                events: None,
            }),
            CancellationToken::new(),
        );
        let mut lc = prompt_only_rt.begin_request("prompt-only").unwrap();
        lc.observe_prompt_tokens(&Arc::new(vec![10, 20, 30]));
        lc.observe_output_token_ids(&[40]);
        lc.observe_prompt_tokens(&Arc::new(vec![10, 20, 30, 40, 50]));
        let classified = prompt_only_rt
            .classify_with(
                request(3, 0).with_request_id("prompt-only"),
                &WorkerInputRows::empty(),
            )
            .await
            .unwrap();
        assert_eq!(
            classified.progress().prompt_tokens(),
            Some(&[10, 20, 30][..])
        );
        assert!(classified.progress().output_tokens().is_empty());

        let output_only_rt = RequestClassifierRuntime::new(
            Box::new(TokenInputClassifier {
                inputs: RequestInputs::OUTPUT_TOKENS,
                events: None,
            }),
            CancellationToken::new(),
        );
        let mut lc = output_only_rt.begin_request("output-only").unwrap();
        lc.observe_prompt_tokens(&Arc::new(vec![1, 2, 3, 4]));
        lc.observe_output_token_ids(&[5, 6]);
        // Retry carries original prompt + already-streamed tokens + one missed token.
        lc.observe_prompt_tokens(&Arc::new(vec![1, 2, 3, 4, 5, 6, 7]));
        let classified = output_only_rt
            .classify_with(
                request(4, 0).with_request_id("output-only"),
                &WorkerInputRows::empty(),
            )
            .await
            .unwrap();
        assert_eq!(classified.progress().prompt_tokens(), None);
        assert_eq!(classified.progress().output_tokens(), vec![5, 6, 7]);

        let both_rt = RequestClassifierRuntime::new(
            Box::new(TokenInputClassifier {
                inputs: RequestInputs::PROMPT_TOKENS | RequestInputs::OUTPUT_TOKENS,
                events: None,
            }),
            CancellationToken::new(),
        );
        let mut lc = both_rt.begin_request("both").unwrap();
        lc.observe_prompt_tokens(&Arc::new(vec![1, 2, 3]));
        let classified = both_rt
            .classify_with(
                request(3, 0).with_request_id("both"),
                &WorkerInputRows::empty(),
            )
            .await
            .unwrap();
        let progress = classified.progress().clone();
        assert_eq!(progress.prompt_tokens(), Some(&[1, 2, 3][..]));

        lc.sent(WorkerWithDpRank::new(1, 0));
        lc.observe_output_token_ids(&[4, 5]);
        // Retry with exact already-observed suffix does not duplicate tokens.
        lc.prepare_retry();
        lc.observe_prompt_tokens(&Arc::new(vec![1, 2, 3, 4, 5]));
        assert_eq!(progress.prompt_tokens(), Some(&[1, 2, 3][..]));
        assert_eq!(progress.output_tokens(), vec![4, 5]);

        // Retry with one extra token reconciles only the missing suffix.
        lc.observe_prompt_tokens(&Arc::new(vec![1, 2, 3, 4, 5, 6]));
        assert_eq!(progress.output_tokens(), vec![4, 5, 6]);

        lc.sent(WorkerWithDpRank::new(2, 0));
        lc.observe_output_token_ids(&[7]);
        lc.complete();
        // Post-terminal updates are ignored.
        lc.observe_output_token_ids(&[8]);
        lc.observe_prompt_tokens(&Arc::new(vec![1, 2, 3, 4, 5, 6, 7, 8]));
        assert_eq!(progress.output_tokens(), vec![4, 5, 6, 7]);
    }

    #[tokio::test]
    async fn retry_with_fewer_replayed_tokens_discards_unforwarded_output() {
        for (id, inputs, expect_prompt) in [
            ("output-only-discard", RequestInputs::OUTPUT_TOKENS, false),
            (
                "combined-discard",
                RequestInputs::PROMPT_TOKENS | RequestInputs::OUTPUT_TOKENS,
                true,
            ),
        ] {
            let (event_tx, mut event_rx) = mpsc::unbounded_channel();
            let rt = RequestClassifierRuntime::new(
                Box::new(TokenInputClassifier {
                    inputs,
                    events: Some(event_tx),
                }),
                CancellationToken::new(),
            );
            let prompt = Arc::new(vec![10, 20, 30]);
            let worker1 = WorkerWithDpRank::new(1, 0);
            let worker2 = WorkerWithDpRank::new(2, 0);
            let mut lc = rt.begin_request(id).unwrap();
            lc.observe_prompt_tokens(&prompt);
            let classified = rt
                .classify_with(
                    request(prompt.len(), 0).with_request_id(id),
                    &WorkerInputRows::empty(),
                )
                .await
                .unwrap();
            let progress = classified.progress().clone();

            // First attempt sets initial context to 3, dispatches, and observes four
            // tokens before a prefill failure discards them and parks the lifecycle.
            lc.observe_context_tokens(prompt.len());
            lc.sent(worker1);
            lc.observe_output_tokens(4);
            lc.observe_output_token_ids(&[101, 102, 103, 104]);
            assert_eq!(progress.output_tokens(), vec![101, 102, 103, 104]);
            assert_eq!(progress.output_token_count(), 4);
            assert_eq!(progress.context_tokens(), 7);

            lc.prepare_retry();

            // Second attempt replays only the original 3-token prompt P, then generates B.
            lc.observe_prompt_tokens(&prompt);
            lc.observe_context_tokens(prompt.len());
            assert!(progress.output_tokens().is_empty());
            assert_eq!(progress.output_token_count(), 0);
            lc.sent(worker2);
            lc.observe_output_tokens(1);
            lc.observe_output_token_ids(&[202]);
            lc.complete();

            assert_eq!(progress.output_tokens(), vec![202]);
            assert_eq!(progress.output_token_count(), 1);
            assert_eq!(
                progress.prompt_tokens(),
                expect_prompt.then_some(prompt.as_slice())
            );
            // Shared high-water mark stays at 7 while Completed reports the winning
            // attempt's 4 tokens.
            assert_eq!(progress.context_tokens(), 7);

            assert_eq!(
                event_rx.recv().await,
                Some(RecordedEvent::Sent(id.to_string(), worker1))
            );
            assert_eq!(
                event_rx.recv().await,
                Some(RecordedEvent::Sent(id.to_string(), worker2))
            );
            assert_eq!(
                event_rx.recv().await,
                Some(RecordedEvent::Completed(id.to_string(), worker2, Some(4)))
            );
            assert!(event_rx.try_recv().is_err());
        }
    }

    #[tokio::test]
    async fn mm_routing_is_opt_in_and_keeps_the_initial_prompt_on_retry() {
        for enabled in [false, true] {
            let inputs = if enabled {
                RequestInputs::MM_ROUTING_INFO
            } else {
                RequestInputs::PROMPT_TOKENS
            };
            let rt = RequestClassifierRuntime::new(
                Box::new(TokenInputClassifier {
                    inputs,
                    events: None,
                }),
                CancellationToken::new(),
            );
            let mut lc = rt.begin_request("mm").unwrap();
            lc.observe_mm_routing_info(
                &[999_001, 2],
                std::iter::once_with(|| {
                    assert!(enabled);
                    vec![999_002]
                }),
            );
            let classified = rt
                .classify_with(
                    request(4, 0).with_request_id("mm"),
                    &WorkerInputRows::empty(),
                )
                .await
                .unwrap();
            let progress = classified.progress();
            lc.prepare_retry();
            lc.observe_mm_routing_info(
                &[1, 2, 3],
                std::iter::once_with(|| panic!("duplicated routing data")),
            );
            assert_eq!(
                progress.mm_routing_tokens(),
                enabled.then_some(&[999_001, 2][..])
            );
            assert_eq!(
                progress.mm_block_hashes(0),
                if enabled { &[999_002][..] } else { &[] }
            );
            assert!(progress.mm_block_hashes(1).is_empty());
            assert_eq!(progress.context_tokens(), 4);
            assert!(!format!("{progress:?}").contains("99900"));
        }
    }

    #[tokio::test]
    async fn mm_usage_counts_replayed_output_once() {
        let rt = RequestClassifierRuntime::new(
            Box::new(TokenInputClassifier {
                inputs: RequestInputs::MM_ROUTING_INFO | RequestInputs::OUTPUT_TOKENS,
                events: None,
            }),
            CancellationToken::new(),
        );
        let mut lc = rt.begin_request("mm").unwrap();
        lc.observe_prompt_tokens(&Arc::new(vec![1, 2]));
        lc.observe_mm_routing_info(&[], std::iter::empty());
        let classified = rt
            .classify_with(
                request(2, 0).with_request_id("mm"),
                &WorkerInputRows::empty(),
            )
            .await
            .unwrap();
        let progress = classified.progress();
        lc.observe_output_token_ids(&[3, 4]);
        assert_eq!(progress.mm_token_counts(), Some((None, 2)));
        lc.observe_mm_usage(1000, 2);
        lc.prepare_retry();
        lc.observe_prompt_tokens(&Arc::new(vec![1, 2, 3]));
        assert_eq!(progress.mm_token_counts(), Some((Some(1000), 1)));
        lc.observe_mm_usage(1001, 2);
        assert_eq!(progress.mm_token_counts(), Some((Some(1000), 3)));
    }

    #[tokio::test]
    async fn request_progress_debug_redacts_token_buffers() {
        let rt = RequestClassifierRuntime::new(
            Box::new(TokenInputClassifier {
                inputs: RequestInputs::PROMPT_TOKENS | RequestInputs::OUTPUT_TOKENS,
                events: None,
            }),
            CancellationToken::new(),
        );
        let mut lc = rt.begin_request("redact-debug").unwrap();
        lc.observe_prompt_tokens(&Arc::new(vec![999_001, 999_002]));
        let classified = rt
            .classify_with(
                request(2, 0).with_request_id("redact-debug"),
                &WorkerInputRows::empty(),
            )
            .await
            .unwrap();
        lc.observe_output_token_ids(&[999_003, 999_004]);

        let debug = format!("{:?}", classified.progress());
        assert!(!debug.contains("999001"), "prompt token leaked: {debug}");
        assert!(!debug.contains("999002"), "prompt token leaked: {debug}");
        assert!(!debug.contains("999003"), "output token leaked: {debug}");
        assert!(!debug.contains("999004"), "output token leaked: {debug}");
    }

    struct RawEvents(mpsc::UnboundedSender<ClassifyEvent>);

    #[async_trait]
    impl RequestClassifier for RawEvents {
        async fn on_event(&mut self, event: ClassifyEvent) {
            let _ = self.0.send(event);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn each_attempt_reports_its_own_legs_once() {
        let step = std::time::Duration::from_millis(10);
        let (events, mut received) = mpsc::unbounded_channel();
        let runtime =
            RequestClassifierRuntime::new(Box::new(RawEvents(events)), CancellationToken::new());
        let mut lifecycle = runtime.begin_request("r").unwrap();
        let prefill = WorkerWithDpRank::new(1, 0);

        lifecycle.prefill_sent(prefill);
        assert!(lifecycle.awaits_prefill_done());
        tokio::time::advance(step).await;
        let first_prefill_end = Instant::now();
        tokio::time::advance(step).await;
        lifecycle.decode_sent(2, Some(1));
        lifecycle.decode_sent(3, None);
        lifecycle.prefill_done(Some(4), Some(first_prefill_end));
        lifecycle.prefill_done(None, None);
        assert!(!lifecycle.awaits_prefill_done());
        lifecycle.observe_finish_reason(FinishReason::Length);

        // The retry's prefill end was not recorded: the recorded one is the first attempt's.
        lifecycle.prepare_retry();
        tokio::time::advance(step).await;
        lifecycle.prefill_sent(prefill);
        tokio::time::advance(step).await;
        let retry_prefill_end = Instant::now();
        lifecycle.prefill_done(None, Some(first_prefill_end));
        lifecycle.prepare_retry();

        // An attempt that is not disaggregated has no legs.
        lifecycle.sent(prefill);
        assert!(!lifecycle.awaits_prefill_done());
        lifecycle.prefill_done(None, None);
        lifecycle.decode_sent(2, None);
        lifecycle.complete();

        let mut seen = Vec::new();
        while !matches!(seen.last(), Some(ClassifyEvent::Completed { .. })) {
            seen.push(received.recv().await.unwrap());
        }
        assert!(
            matches!(
                seen.as_slice(),
                [
                    ClassifyEvent::Sent {
                        disaggregated: true,
                        ..
                    },
                    ClassifyEvent::DecodeSent {
                        worker_id: 2,
                        dp_rank: Some(1),
                        ..
                    },
                    ClassifyEvent::PrefillDone {
                        engine_cached_tokens: Some(4),
                        ..
                    },
                    ClassifyEvent::Sent {
                        disaggregated: true,
                        ..
                    },
                    ClassifyEvent::PrefillDone { .. },
                    ClassifyEvent::Sent {
                        disaggregated: false,
                        ..
                    },
                    ClassifyEvent::Completed {
                        finish_reason: None,
                        ..
                    },
                ]
            ),
            "{seen:?}"
        );
        assert_eq!(seen[2].at(), first_prefill_end);
        assert_eq!(seen[4].at(), retry_prefill_end);
    }

    #[tokio::test]
    async fn the_abort_reason_follows_the_error() {
        use dynamo_error::{DynamoError, ErrorClass, ErrorReason};

        let error = |class, reason: Option<&'static str>| {
            let mut error = DynamoError::builder().class(class).message("ended");
            if let Some(reason) = reason {
                error = error.reason(ErrorReason::new(reason).unwrap());
            }
            Some(Arc::new(error.build()) as Arc<AbortCause>)
        };
        let (events, mut received) = mpsc::unbounded_channel();
        let runtime =
            RequestClassifierRuntime::new(Box::new(RawEvents(events)), CancellationToken::new());
        for (error, expected) in [
            (None, AbortReason::Dropped),
            (error(ErrorClass::Cancelled, None), AbortReason::Cancelled),
            (
                error(
                    ErrorClass::DeadlineExceeded,
                    Some("router.queue_deadline_exceeded"),
                ),
                AbortReason::QueueDeadline,
            ),
            // Another deadline, such as a worker's, is an error.
            (
                error(ErrorClass::DeadlineExceeded, None),
                AbortReason::Error,
            ),
            (
                error(ErrorClass::WorkerUnavailable, None),
                AbortReason::Error,
            ),
        ] {
            runtime.begin_request("r").unwrap().abort(error);
            let event = received.recv().await.unwrap();
            assert!(
                matches!(event, ClassifyEvent::Aborted { reason, .. } if reason == expected),
                "expected {expected:?}, got {event:?}"
            );
        }
    }

    /// Records its ticks, and names the wake-up the test set. The tick at that time panics.
    struct Ticking {
        interval: Option<Duration>,
        ticks: mpsc::UnboundedSender<Instant>,
        wakeup: Arc<Mutex<Option<Instant>>>,
        wakeup_reads: Arc<AtomicU64>,
    }

    #[async_trait]
    impl RequestClassifier for Ticking {
        fn tick_interval(&self) -> Option<Duration> {
            self.interval
        }

        fn tick(&mut self) {
            let now = Instant::now();
            let _ = self.ticks.send(now);
            assert!(*self.wakeup.lock() != Some(now), "a tick may fail");
        }

        fn next_wakeup(&self) -> Option<Instant> {
            self.wakeup_reads.fetch_add(1, Ordering::Relaxed);
            *self.wakeup.lock()
        }
    }

    #[tokio::test(start_paused = true)]
    async fn ticks_run_at_the_wakeup_asked_for_and_once_per_interval() {
        let ms = Duration::from_millis;
        let start = Instant::now();
        let (ticks, mut ticked) = mpsc::unbounded_channel();
        let wakeup = Arc::new(Mutex::new(Some(start + ms(300))));
        let shutdown = CancellationToken::new();
        let runtime = RequestClassifierRuntime::new(
            Box::new(Ticking {
                interval: Some(ms(1_000)),
                ticks,
                wakeup: Arc::clone(&wakeup),
                wakeup_reads: Arc::default(),
            }),
            shutdown.clone(),
        );

        // The wake-up named at install. Its tick panics and keeps naming the same time, which
        // must neither stop the ticks nor repeat them: the next is one interval later.
        assert_eq!(ticked.recv().await.unwrap() - start, ms(300));
        assert_eq!(ticked.recv().await.unwrap() - start, ms(1_300));

        // A classification and an event each move the wake-up.
        *wakeup.lock() = Some(start + ms(1_500));
        let mut lifecycle = runtime.begin_request("r").unwrap();
        runtime
            .classify_with(
                request(1, 0).with_request_id("r"),
                &WorkerInputRows::empty(),
            )
            .await
            .unwrap();
        assert_eq!(ticked.recv().await.unwrap() - start, ms(1_500));
        *wakeup.lock() = Some(start + ms(1_600));
        lifecycle.sent(WorkerWithDpRank::new(1, 0));
        assert_eq!(ticked.recv().await.unwrap() - start, ms(1_600));

        shutdown.cancel();
        tokio::time::sleep(ms(5_000)).await;
        assert!(ticked.try_recv().is_err());
    }

    #[tokio::test(start_paused = true)]
    async fn a_classifier_without_an_interval_is_never_ticked_or_asked() {
        let (ticks, mut ticked) = mpsc::unbounded_channel();
        let wakeup_reads = Arc::new(AtomicU64::new(0));
        let runtime = RequestClassifierRuntime::new(
            Box::new(Ticking {
                interval: None,
                ticks,
                wakeup: Arc::new(Mutex::new(Some(Instant::now()))),
                wakeup_reads: Arc::clone(&wakeup_reads),
            }),
            CancellationToken::new(),
        );
        assert!(runtime.ticker.is_none());
        let _lifecycle = runtime.begin_request("r").unwrap();
        runtime
            .classify_with(
                request(1, 0).with_request_id("r"),
                &WorkerInputRows::empty(),
            )
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_secs(60)).await;
        assert!(ticked.try_recv().is_err());
        assert_eq!(wakeup_reads.load(Ordering::Relaxed), 0);
    }
}
