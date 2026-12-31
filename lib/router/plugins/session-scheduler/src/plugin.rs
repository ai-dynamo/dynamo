// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The scheduler on Dynamo's request-classifier and dispatch-gate interfaces, modelled on
//! the built-in ThunderAgent: `classify` records the turn and returns at once with its lane
//! (session id) and due time; the gate answers per queue head from the state; lifecycle
//! events settle it; every change a held turn may wait on wakes the router queue.

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use async_trait::async_trait;
use dynamo_kv_router::plugins::experimental::dispatch_gate::*;
use dynamo_kv_router::plugins::request_classifier::ForwardPass as CoreForwardPass;
use dynamo_kv_router::plugins::request_classifier::*;
use parking_lot::Mutex;
use thiserror::Error;
use tokio::sync::broadcast;
use tokio::time::Instant;

use crate::classify;
use crate::clock::Clock;
use crate::config::SessionSchedulerConfig;
use crate::decode_ledger::DecodeLedger;
use crate::inputs::{
    ClassifierWorkers, HeaderHints, Identity, MetadataIdentity, PoolView, RouterPool, TurnHints,
};
use crate::scheduler::{Offer, Queueing, SWEEP_EVERY, State, all_tier_cached_tokens, hbm_resident};

pub const SESSION_SCHEDULER_TYPE: &str = "session-scheduler";

#[derive(Debug, Error)]
pub enum SessionSchedulerError {
    #[error("session scheduling requires a request ID")]
    MissingRequestId,
}

/// The client's error when the turn table is full of waiting and in-flight turns: a
/// 429 (`RateLimited`, reason `request.rate_limited`) whose message starts with
/// `turn_table_full`. Nothing about the session changes: its retry is judged as any turn.
pub fn turn_table_full() -> dynamo_error::DynamoError {
    let message = "turn_table_full: the session scheduler tracks as many turns as it may; \
                   retry later"
        .to_owned();
    rate_limited(message)
}

/// The 429 `no_capacity` with `message` (the rotation gate).
pub fn no_capacity_message(message: String) -> dynamo_error::DynamoError {
    rate_limited(message)
}

/// A 429 (`RateLimited`, reason `request.rate_limited`) with `message`.
fn rate_limited(message: String) -> dynamo_error::DynamoError {
    dynamo_error::DynamoError::builder()
        .error_type(dynamo_error::ErrorClass::RateLimited)
        .reason(dynamo_error::ErrorReason::new("request.rate_limited").expect("a catalog reason"))
        .public_message(message.clone())
        .message(message)
        .build()
}

/// The inputs a scheduler is built with (see [`crate::inputs`]).
#[derive(Clone)]
pub struct Inputs {
    pub identity: Arc<dyn Identity>,
    pub hints: Arc<dyn TurnHints>,
    pub pool: Arc<dyn PoolView>,
    /// The turns on each decode worker, which the scheduler, the pool and the decode picker share.
    pub decode: Arc<DecodeLedger>,
    /// The engines' forward passes, drained into the forecast on each classify and
    /// sweep. `None` when the host delivers none.
    pub forward_passes: Option<ForwardPasses>,
    /// The scheduler's one source of time (see [`crate::clock`]).
    pub clock: Clock,
    /// Tokens per KV block, to count the overlap blocks a worker row reports in tokens.
    pub block_size: u32,
}

/// How much of a request's prompt one worker already has, in blocks, by where it sits.
struct Overlap {
    worker: WorkerWithDpRank,
    device: f64,
    host: f64,
    disk: f64,
    /// The shared pool's run beyond the worker's own prefix. It is loaded, not computed, and
    /// counts in the worker's lower tier. 0 without `shared_pool`.
    shared: f64,
}

/// One figure per worker.
fn rows(overlaps: &[Overlap], tokens: impl Fn(&Overlap) -> u64) -> Vec<(WorkerWithDpRank, u64)> {
    overlaps.iter().map(|o| (o.worker, tokens(o))).collect()
}

/// A subscription to the router's forward passes, shared so [`Inputs`] stays `Clone`.
pub type ForwardPasses = Arc<Mutex<broadcast::Receiver<Arc<CoreForwardPass>>>>;

impl Inputs {
    /// The inputs a live router delivers: identity from the request's metadata, hints from its
    /// headers, the pools and forward passes from the classifier's context.
    pub fn live(context: &RequestClassifierContext) -> Self {
        let workers = context.clone();
        let passes = context.forward_passes();
        let decode = Arc::new(DecodeLedger::default());
        Self {
            identity: Arc::new(MetadataIdentity),
            hints: Arc::new(HeaderHints),
            pool: Arc::new(RouterPool::new(
                context,
                passes.resubscribe(),
                Arc::clone(&decode),
                ClassifierWorkers::new(context.block_size(), Arc::new(move || workers.workers())),
            )),
            decode,
            forward_passes: Some(Arc::new(Mutex::new(passes))),
            clock: Clock::from_context(context),
            block_size: context.block_size(),
        }
    }
}

pub(crate) struct Inner {
    pub(crate) state: Mutex<State>,
    recheck: OnceLock<DispatchRecheck>,
    clock: Clock,
    decode: Arc<DecodeLedger>,
    forward_passes: Option<ForwardPasses>,
}

impl Inner {
    fn notify(&self) {
        if let Some(recheck) = self.recheck.get() {
            recheck.notify();
        }
    }

    fn now(&self) -> Instant {
        self.clock.now()
    }

    /// Run the sweep at the clock's time, whenever the last one was, and wake the queue if it
    /// changed anything.
    pub(crate) fn tick(&self) {
        let now = self.now();
        let changed = {
            let mut state = self.state.lock();
            self.drain_forward_passes(&mut state, now);
            state.sweep_now(now)
        };
        if changed {
            self.notify();
        }
    }

    /// Feed the forward passes delivered since the last drain to the forecast. Heartbeats
    /// carry no step time and are skipped; a subscriber that fell behind skips what it lost.
    fn drain_forward_passes(&self, state: &mut State, now: Instant) {
        let Some(passes) = &self.forward_passes else {
            return;
        };
        let mut passes = passes.lock();
        loop {
            match passes.try_recv() {
                Ok(pass) => {
                    if !pass.is_heartbeat() {
                        state.on_forward_pass(&forecast_pass(&pass), now);
                    }
                    if let Some(detail) = &pass.request_detail {
                        state.on_pass_detail(pass.worker, detail, now);
                    }
                }
                Err(broadcast::error::TryRecvError::Lagged(_)) => {}
                Err(_) => return,
            }
        }
    }
}

/// The session scheduler: a request classifier with a dispatch gate.
pub struct SessionScheduler {
    inner: Arc<Inner>,
    config: Arc<SessionSchedulerConfig>,
    identity: Arc<dyn Identity>,
    hints: Arc<dyn TurnHints>,
    block_size: u64,
}

impl SessionScheduler {
    pub fn new(config: SessionSchedulerConfig, inputs: Inputs) -> Self {
        let config = Arc::new(config);
        let mut state = State::new(Arc::clone(&config), inputs.pool, inputs.clock.now());
        state.decode = Arc::clone(&inputs.decode);
        Self {
            inner: Arc::new(Inner {
                state: Mutex::new(state),
                recheck: OnceLock::new(),
                clock: inputs.clock,
                decode: inputs.decode,
                forward_passes: inputs.forward_passes,
            }),
            config,
            identity: inputs.identity,
            hints: inputs.hints,
            block_size: u64::from(inputs.block_size),
        }
    }

    /// Write decision logs (see [`crate::decision_log`]).
    pub fn with_log(self, log: crate::decision_log::DecisionLog) -> Self {
        self.inner.state.lock().log = log;
        self
    }

    /// Count the decode picker's picks in the fire counters (it shares the pool slot).
    pub fn with_decode_counts(self, counts: Arc<crate::decode::DecodeCounts>) -> Self {
        self.inner.state.lock().set_decode_counts(counts);
        self
    }

    /// Send reports to `sink` instead of the log. A live router exports them.
    pub fn with_metrics_sink(self, sink: Arc<dyn crate::metrics::MetricsSink>) -> Self {
        self.inner.state.lock().sink = sink;
        self
    }

    /// Give the scheduler a new turn: refused at once when the turn table is full or its tier
    /// takes no new family now, else queued.
    fn enqueue(
        &self,
        offer: Offer,
        workers: &WorkerCandidates<'_>,
    ) -> Result<Queueing, dynamo_error::DynamoError> {
        let now = self.inner.now();
        let mut state = self.inner.state.lock();
        self.inner.drain_forward_passes(&mut state, now);
        let mut live = Vec::with_capacity(workers.len());
        for w in workers.iter() {
            live.push(w.worker());
            if let Some(load) = w.load() {
                state.note_backlog(w.worker(), load.active_prefill_tokens() as u64);
            }
        }
        if !live.is_empty() {
            state.retain_backlog(&live);
        }
        // A full turn table refuses the turn before any session changes.
        if !state.turn_room(now) {
            return Err(turn_table_full());
        }
        // A new family, or a lapsed one back, joins its tier's rotation only while
        // the projected cycle-back wait stays under the bound.
        if let Some(refusal) = state.rotation_gate(&offer) {
            return Err(no_capacity_message(refusal.message()));
        }
        let q = state.offer(offer);
        // A group that joined or a root that changed state: its members' held turns
        // are asked again at once (a member rides as soon as its root seats).
        if state.sweep(now) | q.wake {
            self.inner.notify();
        }
        Ok(q)
    }

    /// Each worker's cached blocks for one request, as the router reports them.
    fn worker_overlaps(&self, workers: &WorkerCandidates<'_>) -> Vec<Overlap> {
        let pool = self.config.admission.checks.kv_aware.shared_pool.is_some();
        workers
            .iter()
            .filter_map(|w| {
                let c = w.cache()?;
                let (device, host, disk) = (
                    c.device_overlap_blocks(),
                    c.host_overlap_blocks(),
                    c.disk_overlap_blocks(),
                );
                let local = (device + host + disk).max(0.0).round() as u32;
                let shared = match c.shared_hits() {
                    Some(hits) if pool => f64::from(hits.loadable_beyond(local)),
                    _ => 0.0,
                };
                Some(Overlap {
                    worker: w.worker(),
                    device,
                    host,
                    disk,
                    shared,
                })
            })
            .collect()
    }

    /// The fire counters now (see [`crate::stats`]).
    pub fn stats(&self) -> crate::stats::Counters {
        self.inner.state.lock().stats()
    }

    /// Every knob with its fire count.
    pub fn knobs(&self) -> Vec<crate::stats::Knob> {
        self.inner.state.lock().knobs()
    }

    /// The report now: four attainment views, throughput and goodput per (tier, class).
    pub fn report(&self) -> crate::metrics::Report {
        let now = self.inner.now();
        self.inner.state.lock().report(now)
    }

    /// Feed one engine forward pass to the forecast. A live router delivers them through
    /// [`Inputs::forward_passes`]; a host without that feed may call this.
    pub fn on_forward_pass(&self, pass: &crate::inputs::ForwardPass) {
        self.inner
            .state
            .lock()
            .on_forward_pass(pass, self.inner.now());
    }

    /// Run the periodic sweep now, at the clock's time: idle end, overdue ends, rotation,
    /// steering steps and the minute report. The router calls it through
    /// [`RequestClassifier::tick`], live and in replay, at [`RequestClassifier::next_wakeup`]
    /// and every [`SWEEP_EVERY`].
    pub fn tick(&self) {
        self.inner.tick();
    }

    #[cfg(test)]
    pub(crate) fn inner(&self) -> &Arc<Inner> {
        &self.inner
    }
}

/// The agent header that names the turn, so a retry of it is told from the session's next turn.
pub const TURN_ID_HEADER: &str = "x-dynamo-turn-id";

fn turn_id(session: &SessionContext) -> Option<String> {
    let id = session.agent_headers().get(TURN_ID_HEADER)?.first()?;
    (!id.is_empty()).then(|| id.clone())
}

/// The forecast's view of one engine pass: new prefill tokens and the cached prefix they read,
/// decodes in the batch, their mean context and the step time.
fn forecast_pass(pass: &CoreForwardPass) -> crate::inputs::ForwardPass {
    let decode_batch = pass.scheduled_decode_requests;
    crate::inputs::ForwardPass {
        worker: pass.worker,
        prefill_requests: pass.scheduled_prefill_requests,
        prefill_tokens: pass.scheduled_prefill_tokens,
        prefill_prefix_tokens: pass.scheduled_prefill_kv_tokens,
        decode_batch,
        mean_context_tokens: pass
            .scheduled_decode_kv_tokens
            .checked_div(u64::from(decode_batch))
            .unwrap_or(0),
        queued_prefill_tokens: pass.queued_prefill_tokens,
        step_s: pass.wall_time.as_secs_f64(),
    }
}

#[async_trait]
impl RequestClassifier for SessionScheduler {
    fn required_worker_inputs(&self) -> WorkerInputs {
        // LOAD: the prefill backlog; CACHE: each worker's cached prefix, to price a dispatch
        // for the rate rule and the forecast.
        WorkerInputs::LOAD | WorkerInputs::CACHE
    }

    fn required_request_inputs(&self) -> RequestInputs {
        // The tenant and the tier.
        RequestInputs::METADATA
    }

    /// The host's periodic call (live: the router's tick task; replay: replay time).
    fn tick(&mut self) {
        SessionScheduler::tick(self);
    }

    /// The next sweep while any session lives; `None` once all have ended.
    fn next_wakeup(&self) -> Option<Instant> {
        let now = self.inner.now();
        self.inner.state.lock().next_sweep_at(now)
    }

    fn tick_interval(&self) -> Option<Duration> {
        Some(SWEEP_EVERY)
    }

    fn classify(
        &mut self,
        mut request: ClassifyRequest,
        workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        let info = request.info();
        let session = info.session_context();
        let Some(request_id) = info.request_id().map(str::to_owned) else {
            if session.is_none() {
                // Neither id: nothing to track it by.
                return Ok(request);
            }
            return Err(Box::new(SessionSchedulerError::MissingRequestId));
        };
        // No session id: a one-request session of its own, gated like any
        // other (see `classify`).
        let sessionless = session.is_none();
        let session_id = session.map_or_else(
            || classify::sessionless_id(&request_id),
            |s| s.session_id().to_owned(),
        );
        let identity = self.identity.identify(&request);
        let key = |id: &str| classify::session_key(identity.tenant.as_deref(), id);
        let session_key = key(&session_id);
        let parent = session.and_then(|s| s.parent_session_id()).map(key);
        let class_from_gateway = identity.class.clone();
        if let Some(tier) = &identity.tier
            && self.config.tier(tier).is_none()
        {
            self.inner.state.lock().count_unknown_tier(tier);
        }
        let who = classify::resolve(&self.config, identity, request.policy_class(), &session_id);
        let level = self.config.service_level(&who.class);
        let first_token_target = level.and_then(|level| level.ttft());
        let overlaps = self.worker_overlaps(&workers);
        let block = self.block_size;
        let offer = Offer {
            request_id,
            session: session_key.clone(),
            parent,
            session_final: sessionless || session.and_then(|s| s.session_final()) == Some(true),
            sessionless,
            who,
            isl: info.isl_tokens() as u64,
            hints: self.hints.hints(&info),
            ingress: request.ingress_at(),
            progress: request.progress().clone(),
            cached: rows(&overlaps, |o| {
                all_tier_cached_tokens(o.device, o.host + o.shared, o.disk, block)
            }),
            cached_lower: rows(&overlaps, |o| {
                all_tier_cached_tokens(0.0, o.host + o.shared, o.disk, block)
            }),
            pooled: if self.config.admission.checks.kv_aware.shared_pool.is_some() {
                rows(&overlaps, |o| {
                    all_tier_cached_tokens(0.0, o.shared, 0.0, block)
                })
            } else {
                Vec::new()
            },
            hbm_resident: hbm_resident(overlaps.iter().map(|o| (o.device, o.host, o.disk))),
            turn_id: session.and_then(turn_id),
        };
        let queueing = self
            .enqueue(offer, &workers)
            .map_err(|e| -> Box<RequestClassifierError> { Box::new(e) })?;
        if let Some(class) = class_from_gateway {
            request.set_policy_class(class);
        }
        // A session's turns wait in their own lane: a held session blocks only itself.
        request.set_lane_key(&session_key);
        // A member riding its seated family's seat is refused at its wait limit but ordered by its
        // class's first-token target: behind neither the turns of its class that arrive within
        // the limit nor, in a class not ordered by due time, every waiting family's.
        match queueing.due_at {
            Some(limit) if queueing.due_unordered => {
                request.set_expiry_at(limit);
                if let Some(ttft) = first_token_target {
                    request.set_due_at(request.ingress_at() + ttft);
                }
            }
            Some(due_at) => request.set_due_at(due_at),
            None => {}
        }
        Ok(request)
    }

    async fn on_event(&mut self, event: ClassifyEvent) {
        let now = self.inner.now();
        // `at` is the router's time of the transition, on the clock of `ingress_at` (the
        // virtual clock in replay). Delivery lags under load, so the turn is timed (TTFT, ITL,
        // dispatch, finish) from `at`, never from when the event arrives. Capped at `now` so a
        // host on another clock cannot date an event in the future.
        let at = event.at().min(now);
        let notify = {
            let mut state = self.inner.state.lock();
            let changed = match event {
                ClassifyEvent::Sent {
                    request_id,
                    worker,
                    disaggregated,
                    ..
                } => {
                    state.sent(&request_id, worker, at);
                    if disaggregated {
                        self.inner.decode.prefill_sent(&request_id, at);
                    } else {
                        let rank = Some(worker.dp_rank);
                        self.inner
                            .decode
                            .sent(&request_id, worker.worker_id, rank, at);
                    }
                    false
                }
                ClassifyEvent::DecodeSent {
                    request_id,
                    worker_id,
                    dp_rank,
                    ..
                } => {
                    self.inner.decode.sent(&request_id, worker_id, dp_rank, at);
                    false
                }
                ClassifyEvent::PrefillDone {
                    request_id,
                    engine_cached_tokens,
                    ..
                } => {
                    state.prefill_done(&request_id, engine_cached_tokens, at);
                    false
                }
                ClassifyEvent::Responding { request_id, .. } => {
                    state.responding(&request_id, at);
                    false
                }
                // A turn that ends frees its decode slot, which held turns wait for.
                ClassifyEvent::Completed {
                    request_id,
                    context_tokens,
                    ..
                } => {
                    let freed = self.inner.decode.end(&request_id);
                    let turn = state.completed(&request_id, context_tokens, at);
                    turn.is_some() || freed
                }
                // Only the queue deadline is a refusal (the session keeps its place); a
                // client cancel or any other end is not, whenever it comes.
                ClassifyEvent::Aborted {
                    request_id, reason, ..
                } => {
                    self.inner.decode.end(&request_id);
                    state.aborted(&request_id, reason == AbortReason::QueueDeadline, at);
                    true
                }
                _ => false,
            };
            state.sweep(now) || changed
        };
        if notify {
            self.inner.notify();
        }
    }

    fn dispatch_gate(&self) -> Option<Arc<dyn DispatchGate>> {
        Some(Arc::new(SessionGate {
            inner: Arc::clone(&self.inner),
        }))
    }
}

/// The gate the router asks about each queue head.
pub struct SessionGate {
    inner: Arc<Inner>,
}

impl DispatchGate for SessionGate {
    fn check(&self, head: &DispatchHead<'_>) -> DispatchDecision {
        let info = head.info();
        // A sessionless request has a turn too (its one-request session): no session context
        // is no reason to let it through.
        let Some(request_id) = info.request_id() else {
            return DispatchDecision::go(None);
        };
        // The one-request session without a session id. A head does not tell its tenant.
        let session: std::borrow::Cow<'_, str> = info.session_context().map_or_else(
            || classify::sessionless_id(request_id).into(),
            |s| s.session_id().into(),
        );
        let now = self.inner.now();
        self.inner
            .state
            .lock()
            .gate_check(request_id, &session, now)
    }

    fn dispatched(&self, head: &DispatchHead<'_>, _target: Option<WorkerWithDpRank>) {
        let info = head.info();
        let Some(request_id) = info.request_id() else {
            return;
        };
        let now = self.inner.now();
        let changed = {
            let mut state = self.inner.state.lock();
            state.dispatched(request_id, now) | state.sweep(now)
        };
        if changed {
            self.inner.notify();
        }
    }

    fn attach(&self, recheck: DispatchRecheck) {
        let _ = self.inner.recheck.set(recheck);
    }
}

fn classifier_provider(
    parameters: &RequestClassifierParameters,
    slot: &crate::decode::PoolSlot,
) -> Result<RequestClassifierFactory, RequestClassifierProviderError> {
    let slot = slot.clone();
    let to_error =
        |error: crate::config::ConfigError| RequestClassifierProviderError::new(error.to_string());
    let policy: crate::policy::PolicyParameters = parameters.deserialize()?;
    let config = policy
        .resolve(parameters.policy_classes())
        .map_err(to_error)?;
    let resolved = serde_json::to_string(&config)
        .map_err(|error| RequestClassifierProviderError::new(error.to_string()))?;
    Ok(Arc::new(move |context| {
        // The decode picker places by the scheduler's limits.
        let limits = crate::worker_limits::SharedLimits::default();
        let inputs = Inputs::live(&context);
        slot.fill(&inputs.decode, Arc::clone(&limits), inputs.clock.clone());
        tracing::info!(
            target: "session_scheduler",
            settings = %resolved,
            "session scheduler enabled with these settings"
        );
        let mut scheduler = SessionScheduler::new(config.clone(), inputs)
            .with_log(crate::decision_log::DecisionLog::from_env())
            .with_decode_counts(slot.counts());
        scheduler.inner.state.lock().share_limits(limits);
        // The rotation gate's live metrics (cycle-back waits are recorded with the gate
        // off too).
        match crate::rotation::RotationExport::new(context.metrics(), &config) {
            Ok(export) => scheduler
                .inner
                .state
                .lock()
                .set_rotation_export(Arc::new(export)),
            Err(error) => tracing::warn!(
                target: "session_scheduler",
                %error,
                "rotation admission metrics not exported"
            ),
        }
        match crate::metrics::ExportSink::new(context.metrics(), &config) {
            Ok(sink) => scheduler = scheduler.with_metrics_sink(Arc::new(sink)),
            Err(error) => tracing::warn!(
                target: "session_scheduler",
                %error,
                "session scheduler metrics not exported; reports go to the log only"
            ),
        }
        match crate::telemetry::Telemetry::new(context.metrics(), &config) {
            Ok(telemetry) => scheduler.inner.state.lock().telemetry = telemetry,
            Err(error) => tracing::warn!(
                target: "session_scheduler",
                %error,
                "session scheduler live metrics not exported"
            ),
        }
        Box::new(scheduler)
    }))
}

pub(crate) fn register_classifier(
    registry: &mut RouterPluginRegistry,
    slot: crate::decode::PoolSlot,
) -> Result<(), RequestClassifierRegistryError> {
    registry.register_request_classifier(
        SESSION_SCHEDULER_TYPE,
        Arc::new(move |parameters: &RequestClassifierParameters| {
            classifier_provider(parameters, &slot)
        }),
    )
}

#[cfg(test)]
pub(crate) mod tests;
