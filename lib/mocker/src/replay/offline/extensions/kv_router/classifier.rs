// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A request classifier inside offline replay.
//!
//! The live router runs a classifier beside its queue and delivers events and ticks from tasks.
//! Replay runs the same plugin on the replay thread, in replay order, so one input gives one
//! run:
//!
//! - The context's clock is the replay's. A classifier that reads `Instant::now` instead sees
//!   wall time, which has no meaning here.
//! - `tick` runs at the wake-up the classifier names and once per interval while requests are
//!   open. An idle replay asks for no interval ticks, so that it can end.
//! - The pool view and the forward passes come from the simulated engines. A decode worker's id
//!   is offset by `DECODE_POOL_WORKER_BASE`, since prefill and decode workers are both
//!   numbered from 0. The decode placement selects among the same ids. Every pass is reported,
//!   so none are missed.
//! - A request's context stays at its prompt length; `Completed` has its final context.
//! - A classifier that declares output tokens reads how many the reply has so far, one per
//!   decode pass of its worker. Their ids are placeholders, since a trace has none.
//!
//! A backend priority the classifier or its gate sets is not used: the simulated engines admit
//! in arrival order.

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use aisim_core::replay::{ForwardPassSnapshot, ReplaySchedulerMetricsSnapshot};
use anyhow::Result;
use dynamo_admission::host::{RequestProgressUpdater, with_clock, with_forward_passes, with_pools};
use dynamo_admission::{
    AbortReason, ClassifyEvent, ClassifyRequest, DispatchGate, DispatchRecheck, ForwardPass,
    KvLoad, PoolWorker, PrefillProgress, RequestClassifier, RequestDetail, RequestInputs,
};
use dynamo_kv_router::plugins::request_classifier::{
    RequestClassifierContext, RequestClassifierFactory,
};
use dynamo_router_protocol::WorkerType;
use dynamo_router_protocol::columns::{WorkerInfo, WorkerInputs};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_worker_selection::WorkerInputRows;
use futures::executor::block_on;
use parking_lot::{Mutex, RwLock};
use rustc_hash::FxHashMap;
use tokio::sync::broadcast;
use tokio::time::Instant;
use uuid::Uuid;

/// Passes kept for a classifier that has not read them yet, as in the live router.
const BUFFERED_PASSES: usize = 4096;

/// The replay's time, readable from the classifier's context.
#[derive(Clone)]
struct ReplayClock {
    epoch: Instant,
    nanos: Arc<AtomicU64>,
}

impl ReplayClock {
    /// Moves to `now`. Time does not go back.
    fn advance(&self, now: Instant) {
        let nanos = now.saturating_duration_since(self.epoch).as_nanos();
        self.nanos
            .fetch_max(u64::try_from(nanos).unwrap_or(u64::MAX), Ordering::Relaxed);
    }

    fn now(&self) -> Instant {
        self.epoch + Duration::from_nanos(self.nanos.load(Ordering::Relaxed))
    }
}

/// One pool as the classifier reads it.
struct Pool {
    role: WorkerType,
    block_size: u32,
    workers: Vec<WorkerInfo>,
    used_kv_blocks: HashMap<WorkerWithDpRank, u64>,
}

impl Pool {
    fn rows(&self) -> Vec<PoolWorker> {
        self.workers
            .iter()
            .map(|info| {
                PoolWorker::new(*info)
                    .with_block_size(Some(self.block_size))
                    .with_used_kv_blocks(self.used_kv_blocks.get(&info.worker()).copied())
            })
            .collect()
    }
}

/// The pools of the replayed model: the one that classifies first, then the decode pool.
type Pools = Arc<RwLock<Vec<Pool>>>;

/// One request between `classify` and its last event.
struct Lifecycle {
    worker: Option<WorkerWithDpRank>,
    decode_worker: Option<WorkerWithDpRank>,
    sent: bool,
    prefill_done: bool,
    responded: bool,
    engine_cached_tokens: Option<usize>,
    /// Prompt and reply: the context it leaves when it completes.
    context_tokens: usize,
    reply: Option<Reply>,
}

/// The reply of a request whose classifier reads its output tokens.
struct Reply {
    progress: RequestProgressUpdater,
    tokens: usize,
    emitted: usize,
}

impl Reply {
    fn emit(&mut self, tokens: usize) {
        let tokens = tokens.min(self.tokens - self.emitted);
        self.emitted += tokens;
        self.progress.observe_output_token_ids(&vec![0; tokens]);
    }
}

/// The classifier of an offline replay. In a disaggregated replay the prefill placement
/// classifies with it, and the decode placement shares it to report the rest of each request.
pub(super) struct ReplayClassifier {
    classifier: Box<dyn RequestClassifier>,
    worker_inputs: WorkerInputs,
    request_inputs: RequestInputs,
    tick_interval: Option<Duration>,
    last_tick: Instant,
    clock: ReplayClock,
    pools: Pools,
    /// Set by the first `RequestClassifierContext::forward_passes`.
    passes: Arc<OnceLock<broadcast::Sender<Arc<ForwardPass>>>>,
    lifecycles: FxHashMap<Uuid, Lifecycle>,
}

pub(super) type SharedReplayClassifier = Arc<Mutex<ReplayClassifier>>;

/// The dispatch gate of a replayed classifier, and whether it asked for a recheck.
#[derive(Clone)]
pub(super) struct ReplayGate {
    pub(super) gate: Arc<dyn DispatchGate>,
    recheck: Arc<AtomicBool>,
}

impl ReplayGate {
    /// Whether the gate asked for its held heads to be asked again.
    pub(super) fn wants_recheck(&self) -> bool {
        self.recheck.load(Ordering::Relaxed)
    }

    pub(super) fn take_recheck(&self) -> bool {
        self.recheck.swap(false, Ordering::Relaxed)
    }
}

fn is_disaggregated(pools: &[Pool]) -> bool {
    pools.len() > 1
}

impl ReplayClassifier {
    /// Builds the plugin for the `role` pool of `workers`. Replay time starts at `epoch`.
    pub(super) fn new(
        factory: &RequestClassifierFactory,
        epoch: Instant,
        role: WorkerType,
        block_size: u32,
        workers: Vec<WorkerInfo>,
    ) -> Result<(Self, Option<ReplayGate>)> {
        let clock = ReplayClock {
            epoch,
            nanos: Arc::default(),
        };
        let pools: Pools = Arc::new(RwLock::new(vec![Pool {
            role,
            block_size,
            workers,
            used_kv_blocks: HashMap::new(),
        }]));
        let passes: Arc<OnceLock<broadcast::Sender<Arc<ForwardPass>>>> = Arc::default();

        let registered = Arc::clone(&pools);
        let context =
            RequestClassifierContext::new(block_size, move || registered.read()[0].workers.clone());
        let now = clock.clone();
        let context = with_clock(context, move || now.now());
        let view = Arc::clone(&pools);
        let context = with_pools(context, move |role| {
            let pools = view.read();
            pools
                .iter()
                .find(|pool| pool.role == role)
                .map_or_else(Vec::new, Pool::rows)
        });
        let subscribed = Arc::clone(&passes);
        let context = with_forward_passes(context, move || {
            subscribed
                .get_or_init(|| broadcast::channel(BUFFERED_PASSES).0)
                .subscribe()
        });

        let classifier = factory(context);
        let request_inputs = classifier.required_request_inputs();
        let gate = classifier.dispatch_gate().map(|gate| {
            let recheck = Arc::new(AtomicBool::new(false));
            let asked = Arc::clone(&recheck);
            gate.attach(DispatchRecheck::new(Arc::new(move || {
                asked.store(true, Ordering::Relaxed);
            })));
            ReplayGate { gate, recheck }
        });
        let replay = Self {
            worker_inputs: classifier.required_worker_inputs(),
            request_inputs,
            tick_interval: classifier
                .tick_interval()
                .filter(|interval| !interval.is_zero()),
            classifier,
            last_tick: epoch,
            clock,
            pools,
            passes,
            lifecycles: FxHashMap::default(),
        };
        Ok((replay, gate))
    }

    pub(super) fn advance_clock(&self, now: Instant) {
        self.clock.advance(now);
    }

    pub(super) fn worker_inputs(&self) -> WorkerInputs {
        self.worker_inputs
    }

    pub(super) fn request_inputs(&self) -> RequestInputs {
        self.request_inputs
    }

    /// The decode pool joins, or either pool's registered workers changed.
    pub(super) fn set_workers(&self, role: WorkerType, block_size: u32, workers: Vec<WorkerInfo>) {
        let mut pools = self.pools.write();
        match pools.iter_mut().find(|pool| pool.role == role) {
            Some(pool) => {
                pool.workers = workers;
                let Pool {
                    workers,
                    used_kv_blocks,
                    ..
                } = pool;
                used_kv_blocks
                    .retain(|worker, _| workers.iter().any(|info| info.worker() == *worker));
            }
            None => pools.push(Pool {
                role,
                block_size,
                workers,
                used_kv_blocks: HashMap::new(),
            }),
        }
    }

    /// The simulated engines' KV use, for the pool view.
    pub(super) fn record_kv_use(&self, gauges: &[ReplaySchedulerMetricsSnapshot]) {
        let mut pools = self.pools.write();
        for gauge in gauges {
            let worker = WorkerWithDpRank::new(gauge.worker_id as u64, gauge.dp_rank);
            for pool in pools.iter_mut() {
                if pool.workers.iter().any(|info| info.worker() == worker) {
                    pool.used_kv_blocks.insert(worker, gauge.active_blocks);
                }
            }
        }
    }

    /// One engine pass, which ended at the clock's time. A worker that is draining has left the
    /// pools, so its passes are not reported.
    pub(super) fn record_pass(&mut self, worker: WorkerWithDpRank, pass: &ForwardPassSnapshot) {
        if self.request_inputs.contains(RequestInputs::OUTPUT_TOKENS)
            && pass.num_decode_requests > 0
        {
            for request in self.lifecycles.values_mut() {
                if request.responded
                    && request.decode_worker.or(request.worker) == Some(worker)
                    && let Some(reply) = &mut request.reply
                {
                    reply.emit(1);
                }
            }
        }
        let Some(passes) = self.passes.get() else {
            return;
        };
        let registered = |pool: &Pool| pool.workers.iter().any(|info| info.worker() == worker);
        if !self.pools.read().iter().any(registered) {
            return;
        }
        let now = self.clock.now();
        let wall_time = Duration::try_from_secs_f64(pass.wall_time_secs).unwrap_or_default();
        let mut report = ForwardPass::new(worker, wall_time, now);
        report.scheduled_prefill_requests = pass.num_prefill_requests;
        report.scheduled_prefill_tokens = pass.sum_prefill_tokens;
        report.scheduled_prefill_kv_tokens = pass.sum_prefill_kv_tokens;
        report.scheduled_decode_requests = pass.num_decode_requests;
        report.scheduled_decode_kv_tokens = pass.sum_decode_kv_tokens;
        report.queued_prefill_requests = pass.num_queued_prefill;
        report.queued_prefill_tokens = pass.sum_queued_prefill_tokens;
        report.queued_decode_requests = pass.num_queued_decode;
        report.queued_decode_kv_tokens = pass.sum_queued_decode_kv_tokens;
        report.request_detail = pass.detail.as_deref().map(|detail| RequestDetail {
            prefills: detail
                .requests
                .iter()
                .map(|request| PrefillProgress {
                    request_id: request.request_id.clone(),
                    tokens: request.tokens,
                    computed_before: request.computed_before,
                })
                .collect(),
            kv_loads: detail
                .kv_loads
                .iter()
                .map(|load| KvLoad {
                    request_id: load.request_id.clone(),
                    tokens: load.tokens,
                    start_time: load.start_s,
                    finish_time: load.finish_s,
                })
                .collect(),
            end_time: now
                .saturating_duration_since(self.clock.epoch)
                .as_secs_f64(),
        });
        // No receiver is left once the classifier drops its own.
        let _ = passes.send(Arc::new(report));
    }

    /// When the classifier next wants `tick`. `queued` is whether the router holds requests.
    pub(super) fn next_tick(&self, queued: bool) -> Option<Instant> {
        let interval = self.tick_interval?;
        let asked = catch_unwind(AssertUnwindSafe(|| self.classifier.next_wakeup()))
            .unwrap_or_else(|panic| {
                log_panic("naming its next wake-up", &*panic);
                None
            })
            // As in the live router, the last tick served a wake-up that is not after it.
            .filter(|at| *at > self.last_tick);
        let periodic = (queued || !self.lifecycles.is_empty()).then(|| self.last_tick + interval);
        asked.into_iter().chain(periodic).min()
    }

    /// Calls `tick` if it is due at the clock's time.
    pub(super) fn tick_if_due(&mut self, queued: bool) {
        let now = self.clock.now();
        if self.next_tick(queued).is_none_or(|due| due > now) {
            return;
        }
        self.last_tick = now;
        if let Err(panic) = catch_unwind(AssertUnwindSafe(|| self.classifier.tick())) {
            log_panic("in a tick", &*panic);
        }
    }

    /// Runs `classify` for `uuid`, whose context is `context_tokens` once it completes. `None`
    /// is a refusal: an error or a panic, as in the live router. `progress` fills what the
    /// classifier reads of the request.
    pub(super) fn classify(
        &mut self,
        uuid: Uuid,
        context_tokens: usize,
        progress: RequestProgressUpdater,
        request: ClassifyRequest,
        rows: &WorkerInputRows,
    ) -> Option<ClassifyRequest> {
        let reply = self
            .request_inputs
            .contains(RequestInputs::OUTPUT_TOKENS)
            .then(|| Reply {
                progress,
                tokens: context_tokens.saturating_sub(request.info().isl_tokens()),
                emitted: 0,
            });
        self.lifecycles.insert(
            uuid,
            Lifecycle {
                worker: None,
                decode_worker: None,
                sent: false,
                prefill_done: false,
                responded: false,
                engine_cached_tokens: None,
                context_tokens,
                reply,
            },
        );
        let classified = catch_unwind(AssertUnwindSafe(|| {
            rows.read(|workers| self.classifier.classify(request, workers))
        }));
        match classified {
            Ok(Ok(request)) => return Some(request),
            Ok(Err(error)) => {
                tracing::trace!(request_id = %uuid, %error, "request classifier refused a request");
            }
            Err(panic) => log_panic("in classify", &*panic),
        }
        self.aborted(uuid, AbortReason::Error);
        None
    }

    /// The router selected `worker`, which the next event names.
    pub(super) fn selected(&mut self, uuid: Uuid, worker: WorkerWithDpRank) {
        if let Some(request) = self.lifecycles.get_mut(&uuid) {
            request.worker = Some(worker);
        }
    }

    pub(super) fn decode_selected(&mut self, uuid: Uuid, worker: WorkerWithDpRank) {
        if let Some(request) = self.lifecycles.get_mut(&uuid) {
            request.decode_worker = Some(worker);
        }
    }

    pub(super) fn sent(&mut self, uuid: Uuid) {
        let Some(request) = self.lifecycles.get_mut(&uuid) else {
            return;
        };
        let Some(worker) = request.worker.filter(|_| !request.sent) else {
            return;
        };
        request.sent = true;
        let disaggregated = is_disaggregated(&self.pools.read());
        self.deliver(ClassifyEvent::Sent {
            request_id: uuid.to_string(),
            worker,
            disaggregated,
            at: self.clock.now(),
        });
    }

    /// The prefill engine first scheduled the request and reused `cached` tokens of its prompt.
    pub(super) fn prefill_started(&mut self, uuid: Uuid, cached: usize) {
        if let Some(request) = self.lifecycles.get_mut(&uuid) {
            request.engine_cached_tokens = Some(cached);
        }
    }

    /// The prompt is computed. An aggregated worker emits the first token with it.
    pub(super) fn prefill_completed(&mut self, uuid: Uuid) {
        if !is_disaggregated(&self.pools.read()) {
            self.responding(uuid);
            return;
        }
        let Some(request) = self.lifecycles.get_mut(&uuid) else {
            return;
        };
        let Some(worker) = request
            .worker
            .filter(|_| request.sent && !request.prefill_done)
        else {
            return;
        };
        request.prefill_done = true;
        let engine_cached_tokens = request.engine_cached_tokens;
        self.deliver(ClassifyEvent::PrefillDone {
            request_id: uuid.to_string(),
            worker,
            engine_cached_tokens,
            at: self.clock.now(),
        });
    }

    pub(super) fn decode_sent(&mut self, uuid: Uuid) {
        let Some(worker) = self
            .lifecycles
            .get(&uuid)
            .and_then(|request| request.decode_worker)
        else {
            return;
        };
        self.deliver(ClassifyEvent::DecodeSent {
            request_id: uuid.to_string(),
            worker_id: worker.worker_id,
            dp_rank: Some(worker.dp_rank),
            at: self.clock.now(),
        });
    }

    /// The first token reached the client.
    pub(super) fn responding(&mut self, uuid: Uuid) {
        let Some(request) = self.lifecycles.get_mut(&uuid) else {
            return;
        };
        let Some(worker) = request
            .worker
            .filter(|_| request.sent && !request.responded)
        else {
            return;
        };
        request.responded = true;
        if let Some(reply) = &mut request.reply {
            reply.emit(1);
        }
        self.deliver(ClassifyEvent::Responding {
            request_id: uuid.to_string(),
            worker,
            at: self.clock.now(),
        });
    }

    /// The request left its last engine.
    pub(super) fn completed(&mut self, uuid: Uuid) {
        // A reply of one token ends in the pass that emits it.
        self.responding(uuid);
        let Some(worker) = self
            .lifecycles
            .get(&uuid)
            .and_then(|request| request.worker)
        else {
            self.aborted(uuid, AbortReason::Dropped);
            return;
        };
        let Some(mut request) = self.lifecycles.remove(&uuid) else {
            return;
        };
        if let Some(reply) = &mut request.reply {
            reply.emit(reply.tokens);
        }
        self.deliver(ClassifyEvent::Completed {
            request_id: uuid.to_string(),
            worker,
            context_tokens: Some(request.context_tokens),
            finish_reason: None,
            at: self.clock.now(),
        });
    }

    pub(super) fn aborted(&mut self, uuid: Uuid, reason: AbortReason) {
        let Some(request) = self.lifecycles.remove(&uuid) else {
            return;
        };
        self.deliver(ClassifyEvent::Aborted {
            request_id: uuid.to_string(),
            worker: request.worker,
            error: None,
            reason,
            at: self.clock.now(),
        });
    }

    fn deliver(&mut self, event: ClassifyEvent) {
        let delivered = catch_unwind(AssertUnwindSafe(|| {
            block_on(self.classifier.on_event(event));
        }));
        if let Err(panic) = delivered {
            log_panic("in an event", &*panic);
        }
    }
}

/// As in the live router, a panic is logged and the same classifier keeps serving.
fn log_panic(doing: &str, panic: &(dyn std::any::Any + Send)) {
    let message = panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("unknown");
    tracing::error!(panic = message, "request classifier panicked {doing}");
}
