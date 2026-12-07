// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Replays a corpus against a [`BenchHost`].
//!
//! Each request goes through the frontend's call sequence: `run_selection` with a
//! lease and the prompt's tokens, `commit`, the worker-origin and frontend
//! prefill-complete marks at its first output, and the acknowledged release at
//! completion. Its KV events come from the worker the router booked: the prompt's
//! new blocks at first output, one block per `block_size` output tokens during
//! decode, and evictions as the worker's cache fills (see `kv_cache`). They reach
//! the index through `try_apply_event`, the frontend's ingestion call.
//!
//! Fixed mode maps trace time to wall time with a scale. Saturation mode instead
//! advances trace time only as fast as the router takes requests in: a request is
//! issued only while fewer than `admission_window` admissions are with the router,
//! which are those issued, not yet answered, and not in its queue. A queued
//! admission waits on capacity that only trace time frees, so it holds no slot and
//! the requests behind it keep arriving, as in fixed mode. The window gates what
//! the bench issues, not what the router has in hand: admissions it takes back out
//! of its queue count again until answered. Nor is a request issued while the index
//! is more than half of `Limits::index_backlog` events behind. A router that routes
//! on a stale index picks workers that no longer hold the prefix, so their caches
//! churn, the events grow, and the index never catches up: a state no deployment
//! runs in. The booked rate is therefore set by whichever the router runs out of
//! first, admission slots or event application, and `RunResult::bottleneck` says
//! which. Engine actions may trail a request's
//! arrival by `Limits::engine_lag_us`, as a real router hears of them late, so a
//! turn's release can race the next turn's arrival as it does in a frontend.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel, sync_channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use dynamo_bench::kv_router_common::clock::BenchmarkClock;
use dynamo_bench::kv_router_common::issuer::pin_current_thread;
use dynamo_bench::kv_router_common::results::PercentileStats;
use dynamo_kv_events::event::{KvCacheEvent, RouterEvent};
use dynamo_kv_events::residency::StorageTier;
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_scheduler::host::{
    KvSchedulerError, PromptRequest, SelectionAdmission, SelectionError, SelectionOperation,
    SelectionOutcome, SessionBinding,
};
use dynamo_slot_tracker::host::{
    ActiveSequenceEvent, ActiveSequenceEventData, ActiveSequenceEventOrigin, BusyThresholds,
    SchedulerBookingDescriptor,
};
use futures_util::FutureExt;
use serde::Serialize;

use super::corpus::Corpus;
use super::host::BenchHost;
use super::kv_cache::{CacheStats, KvCaches, PromptBlocks};

#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Wall time = trace time / scale.
    Fixed { scale: f64 },
    /// Trace time advances as fast as the router takes requests in: a request is
    /// issued only while fewer than `admission_window` are unanswered and not in the
    /// router's queue.
    Saturation { admission_window: usize },
}

impl Mode {
    pub fn validate(&self) -> Result<()> {
        match *self {
            Mode::Fixed { scale } => ensure!(
                scale.is_finite() && scale > 0.0,
                "the time scale must be finite and positive, not {scale}"
            ),
            Mode::Saturation { admission_window } => {
                ensure!(
                    admission_window > 0,
                    "the admission window must be positive"
                )
            }
        }
        Ok(())
    }
}

/// When a run counts as keeping up.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Limits {
    /// Fixed mode: the issue lag p99 allowed for requests, in µs.
    pub request_lag_us: u64,
    /// How far engine actions may trail their trace time, in µs: the issue lag p99
    /// allowed in fixed mode, and how far saturation lets requests run ahead of them.
    /// A real router hears of engine actions a scheduler step late.
    pub engine_lag_us: u64,
    /// KV events the index may fall behind during the window. Saturation issues no
    /// request while it is more than half of this behind.
    pub index_backlog: u64,
    /// Fixed mode: the admission latency p99 allowed, in ms.
    pub admission_p99_ms: f64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            request_lag_us: 50,
            engine_lag_us: 10_000,
            index_backlog: 20_000,
            admission_p99_ms: 20.0,
        }
    }
}

/// What set a saturation run's booked rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Bottleneck {
    /// Nothing but the admission window held requests back: the selection path's
    /// ceiling.
    AdmissionSlots,
    /// The index kept reaching its backlog limit: event application's ceiling.
    EventApplication,
    /// The bench's own threads held the router back, so neither was reached.
    Bench,
}

impl Bottleneck {
    /// From the shares of the window the request issuer waited on the bench's own
    /// threads and on the index. The wait for an admission slot does not tell them
    /// apart: each time the index lets requests through again, the window refills
    /// faster than the router empties it, so a run the index paces still waits on
    /// slots for much of the window. That refill is paced by the bench's threads and
    /// counts as their wait, though the index stays busy through it; so the bench is
    /// the bottleneck only where it held more of the window than the index did.
    pub fn of(harness_wait_share: f64, index_wait_share: f64) -> Self {
        if harness_wait_share.max(index_wait_share) <= MAX_HARNESS_WAIT_SHARE {
            Self::AdmissionSlots
        } else if index_wait_share >= harness_wait_share {
            Self::EventApplication
        } else {
            Self::Bench
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::AdmissionSlots => "admission slots",
            Self::EventApplication => "event application",
            Self::Bench => "the bench's own threads",
        }
    }
}

#[derive(Clone, Debug)]
pub struct RunConfig {
    pub mode: Mode,
    pub limits: Limits,
    /// The router under test, and the busy thresholds its frontend would report.
    pub router: KvRouterConfig,
    pub busy: BusyThresholds,
    /// Worker threads of the router's runtime.
    pub runtime_threads: usize,
    /// One CPU per bench thread, in order: the request issuer, the sampler, the
    /// engine issuers, prompt preparation. Empty leaves them unpinned.
    pub issuer_cpus: Vec<usize>,
    pub engine_issuers: usize,
    pub prep_threads: usize,
    pub perf_ctl_fifo: Option<PathBuf>,
    pub perf_ack_fifo: Option<PathBuf>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RunResult {
    pub mode: Mode,
    /// Requests that arrived in the measured window, and those the router booked.
    pub window_requests: usize,
    pub admitted: usize,
    /// Window requests the router rejected (a full queue, or every eligible worker
    /// over its busy thresholds): a policy outcome, not a failure to keep up.
    pub rejected: usize,
    pub failed: usize,
    pub failure_samples: Vec<String>,
    /// Booked window requests per second of `window_wall_ns`.
    pub achieved_rps: f64,
    pub kept_up: bool,
    /// Why the run did not keep up; empty when it did.
    pub failure_reasons: Vec<String>,
    /// Deadline (fixed) or issue (saturation) to booking, in ns.
    pub admission_latency_ns: Option<PercentileStats<u64>>,
    /// Fixed mode: how late window requests and engine actions were issued, in ns.
    pub request_issue_lag_ns: Option<PercentileStats<u64>>,
    pub engine_issue_lag_ns: Option<PercentileStats<u64>>,
    /// Saturation: the request issuer's waits on prompt preparation and engine actions,
    /// each weighted by the larger share of admission slots free at its start or its
    /// end, over the window.
    pub harness_wait_share: Option<f64>,
    /// Saturation: the shares of the window the request issuer waited on the router:
    /// for an admission slot, and, with a slot free, for the index to come back
    /// within its backlog limit.
    pub admission_wait_share: Option<f64>,
    pub index_wait_share: Option<f64>,
    /// Saturation: what set the booked rate.
    pub bottleneck: Option<Bottleneck>,
    /// Worker-origin prefill marks dropped because the router's replica channel was
    /// full, as the frontend's ingress drops them: the router did not keep up.
    pub dropped_worker_marks: u64,
    /// Bookings in flight through the window, and at the end of the run.
    pub booked_in_flight: Option<PercentileStats<u64>>,
    /// Admissions waiting in the router through the window: queued, or not yet
    /// selected.
    pub admissions_waiting: Option<PercentileStats<u64>>,
    /// Admissions in the router's queue as each window request was issued. In
    /// saturation they hold no admission slot, and a busy router with nothing parked
    /// reads up to 1: an arrival entering the queue frees the slot the next request
    /// was waiting for.
    pub admissions_queued: Option<PercentileStats<u64>>,
    pub booked_at_end: u64,
    /// The index's applied events by `type/outcome` at the end of the run.
    pub index_events_applied: BTreeMap<String, u64>,
    /// The largest gap during the window between events handed to the index and
    /// events it had applied, and the gap as the window closed. Beyond
    /// `Limits::index_backlog`, the router routed on a stale index: it could not
    /// take this load.
    pub max_index_backlog: u64,
    pub index_backlog_at_window_end: u64,
    /// The workers' caches over the whole run.
    pub cache: CacheStats,
    /// Prompt blocks found cached on the booked worker, over all prompt blocks of
    /// the whole run.
    pub prompt_hit_rate: f64,
    /// What the counters gained over the measured window, which leaves out the
    /// warmup; none if the sampler never saw it open.
    pub window: Option<Counters>,
    /// For window requests: the cached prompt blocks the router predicted on its
    /// pick, those the worker's cache held at first output, and their mean gap: the
    /// index's lag plus any cache changes between the pick and the first output.
    pub mean_predicted_cached_blocks: f64,
    pub mean_cached_blocks: f64,
    pub mean_cached_blocks_error: f64,
    /// The measured interval. Fixed mode: the window's deadlines, or until the last
    /// window request's answer if later. Saturation: from the first window request
    /// issued to the last answered, booked or not.
    pub window_wall_ns: u64,
}

/// The run's event and cache counters: a reading, or what they gained between two.
#[derive(Clone, Debug, Serialize)]
pub struct Counters {
    /// KV events the workers handed to the index.
    pub events_issued: u64,
    /// Events the index applied, by `type/outcome`: fewer than it was handed while
    /// it fell behind.
    pub index_events_applied: BTreeMap<String, u64>,
    pub cache: CacheStats,
}

impl Counters {
    fn read(shared: &Shared) -> Self {
        Self {
            events_issued: shared.events_issued.load(Ordering::Relaxed),
            index_events_applied: shared.host.index_events_applied(),
            cache: shared.caches.stats(),
        }
    }

    /// What the counters gained since `earlier`.
    fn since(mut self, earlier: &Self) -> Self {
        self.events_issued -= earlier.events_issued;
        for (outcome, applied) in &mut self.index_events_applied {
            *applied -= earlier.index_events_applied.get(outcome).unwrap_or(&0);
        }
        self.cache = self.cache.since(&earlier.cache);
        self
    }
}

const UNSET: u64 = u64::MAX;
/// Requests issue this long after engine actions due at the same trace time.
const TIE_NS: u64 = 1_000;
/// Saturation results are invalid if the bench's own threads, not the router, held
/// back more of the window than this.
const MAX_HARNESS_WAIT_SHARE: f64 = 0.05;
/// Prompts prepared ahead of their arrival.
const PREP_AHEAD: usize = 256;
/// Fixed mode: threads sleep until this close to a deadline, then spin.
const SPIN_NS: u64 = 75_000;
/// How often an idle engine issuer takes in finished admissions (fixed mode).
const ADMISSION_POLL_NS: u64 = 100_000;
/// Saturation: a request that waits this long on the router, for an admission slot
/// or for its index, fails the run.
const ADMISSION_TIMEOUT_NS: u64 = 30_000_000_000;
/// Saturation: how often the sampler reads the index's backlog for the request issuer.
const BACKLOG_POLL: Duration = Duration::from_micros(500);
/// How long the end of a run waits for admissions and lifecycle tasks.
const DRAIN_TIMEOUT: Duration = Duration::from_secs(60);

struct Slot {
    /// Set when the router booked the request.
    booking: OnceLock<SchedulerBookingDescriptor>,
    issued_ns: AtomicU64,
    /// When the router answered, booked or not.
    answered_ns: AtomicU64,
    rejected: AtomicBool,
    /// Prompt blocks the router predicted cached on its pick, and those the cache held.
    predicted_cached_blocks: AtomicU64,
    cached_blocks: AtomicU64,
    /// The request's place in its worker's cache, from booking to release.
    held: Mutex<Option<Held>>,
}

impl Default for Slot {
    fn default() -> Self {
        Self {
            booking: OnceLock::new(),
            issued_ns: AtomicU64::new(UNSET),
            answered_ns: AtomicU64::new(UNSET),
            rejected: AtomicBool::new(false),
            predicted_cached_blocks: AtomicU64::new(UNSET),
            cached_blocks: AtomicU64::new(UNSET),
            held: Mutex::new(None),
        }
    }
}

struct Held {
    worker_id: u64,
    dp_rank: u32,
    /// The prompt's block hashes, until prefill.
    prompt: Option<PromptBlocks>,
    /// The cache entries the request pins, prompt first.
    entries: Vec<u32>,
    /// The last block of the request's sequence so far, after prefill: its next
    /// output block chains after it.
    tail: Option<u64>,
}

struct Shared {
    corpus: Arc<Corpus>,
    host: Arc<BenchHost>,
    handle: tokio::runtime::Handle,
    clock: BenchmarkClock,
    mode: Mode,
    start_ns: u64,
    slots: Vec<Slot>,
    /// Trace time the issuers may advance to (saturation mode), in µs.
    virtual_us: AtomicU64,
    /// Each engine issuer's next unprocessed trace time; `UNSET` when done.
    issuer_next_us: Vec<AtomicU64>,
    /// Each engine issuer's finished admissions: the request, and whether it was booked.
    admissions: Vec<Sender<(usize, bool)>>,
    /// Saturation: trace µs requests may run ahead of engine actions.
    engine_slack_us: u64,
    /// The request issuer has stopped issuing.
    requests_stopped: AtomicBool,
    /// The run is over, or failed: every wait gives up.
    stop: AtomicBool,
    /// Admissions issued and not yet answered.
    outstanding: AtomicUsize,
    booked_in_flight: AtomicU64,
    pending_tasks: AtomicUsize,
    failed: AtomicUsize,
    events_issued: AtomicU64,
    /// Saturation: events issued and not yet applied, as the sampler last read it,
    /// and the backlog past which no request is issued.
    index_backlog: AtomicU64,
    index_gate: u64,
    dropped_worker_marks: AtomicU64,
    caches: KvCaches,
    failure_samples: Mutex<Vec<String>>,
    window_start_us: u64,
    window_end_us: u64,
}

impl Shared {
    fn deadline_ns(&self, trace_us: u64) -> u64 {
        match self.mode {
            Mode::Fixed { scale } => self.start_ns + (trace_us as f64 * 1_000.0 / scale) as u64,
            Mode::Saturation { .. } => 0,
        }
    }

    fn in_window(&self, trace_us: u64) -> bool {
        (self.window_start_us..self.window_end_us).contains(&trace_us)
    }

    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    /// Every request is issued and answered.
    fn settled(&self) -> bool {
        self.requests_stopped.load(Ordering::Acquire)
            && self.outstanding.load(Ordering::Acquire) == 0
    }

    /// Saturation: admissions issued, not yet answered, and not in the scheduler's queue.
    fn admissions_with_router(&self) -> usize {
        let outstanding = self.outstanding.load(Ordering::Acquire);
        outstanding.saturating_sub(self.host.partition.scheduler().pending_count())
    }

    /// Saturation: the index is too far behind to issue a request.
    fn index_behind(&self) -> bool {
        self.index_backlog.load(Ordering::Acquire) > self.index_gate
    }

    fn fail(&self, message: String) {
        self.failed.fetch_add(1, Ordering::Relaxed);
        let mut samples = self.failure_samples.lock().unwrap();
        if samples.len() < 16 {
            samples.push(message);
        }
    }
}

/// Runs `on_exit` when dropped, including while a panic unwinds, so one bench
/// thread failing releases every other thread's wait instead of hanging the run.
struct OnExit<F: FnMut()>(F);

impl<F: FnMut()> Drop for OnExit<F> {
    fn drop(&mut self) {
        (self.0)();
    }
}

fn backoff(spins: &mut u32) {
    *spins += 1;
    if *spins < 64 {
        std::hint::spin_loop();
    } else {
        std::thread::yield_now();
    }
}

fn pin(cpu: Option<usize>) -> Result<()> {
    pin_current_thread(cpu).with_context(|| format!("pin a bench thread to CPU {cpu:?}"))
}

/// Replay `corpus` through a fresh runtime and selection service, so nothing carries
/// over from setup or an earlier run. The runtime's threads inherit the caller's CPUs.
pub fn run(corpus: &Arc<Corpus>, config: &RunConfig) -> Result<RunResult> {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(config.runtime_threads)
        .enable_all()
        .build()?;
    let host = runtime.block_on(BenchHost::start(
        &config.router,
        config.busy,
        &corpus.params,
    ))?;
    let host = Arc::new(host);
    let result = replay(corpus, &host, runtime.handle(), config);
    runtime.block_on(host.shutdown());
    result
}

fn replay(
    corpus: &Arc<Corpus>,
    host: &Arc<BenchHost>,
    handle: &tokio::runtime::Handle,
    config: &RunConfig,
) -> Result<RunResult> {
    let params = &corpus.params;
    let engine_issuers = config.engine_issuers.max(1);
    let prep_threads = config.prep_threads.max(1);
    let threads = 2 + engine_issuers + prep_threads;
    ensure!(
        config.issuer_cpus.is_empty() || config.issuer_cpus.len() >= threads,
        "--issuer-cpus needs {threads} CPUs: the request issuer, the sampler, \
         {engine_issuers} engine issuers and {prep_threads} prep threads"
    );
    config.mode.validate()?;
    // Before any thread starts, so a bad path fails here and not after the run.
    let perf = PerfControl::open(config)?;
    let clock = BenchmarkClock::new(SPIN_NS)?;
    // Blocks per trace block, when trace blocks hold whole blocks.
    let block_size = params.block_size as usize;
    let run_blocks = if corpus.trace_block_size.is_multiple_of(block_size) {
        corpus.trace_block_size / block_size
    } else {
        1
    };
    let (admission_senders, admission_receivers): (Vec<_>, Vec<_>) =
        (0..engine_issuers).map(|_| channel()).unzip();
    let shared = Arc::new(Shared {
        corpus: Arc::clone(corpus),
        host: Arc::clone(host),
        handle: handle.clone(),
        start_ns: clock.now_ns() + 50_000_000,
        clock,
        mode: config.mode,
        slots: (0..corpus.requests.len())
            .map(|_| Slot::default())
            .collect(),
        virtual_us: AtomicU64::new(0),
        issuer_next_us: (0..engine_issuers).map(|_| AtomicU64::new(0)).collect(),
        admissions: admission_senders,
        engine_slack_us: config.limits.engine_lag_us,
        requests_stopped: AtomicBool::new(false),
        stop: AtomicBool::new(false),
        outstanding: AtomicUsize::new(0),
        booked_in_flight: AtomicU64::new(0),
        pending_tasks: AtomicUsize::new(0),
        failed: AtomicUsize::new(0),
        events_issued: AtomicU64::new(0),
        index_backlog: AtomicU64::new(0),
        // Half, so the events already on their way do not carry it past the limit.
        index_gate: config.limits.index_backlog / 2,
        dropped_worker_marks: AtomicU64::new(0),
        caches: KvCaches::new(
            params.workers,
            params.dp_size,
            params.num_gpu_blocks,
            run_blocks,
        ),
        failure_samples: Mutex::new(Vec::new()),
        window_start_us: params.warmup_ms * 1_000,
        window_end_us: (params.warmup_ms + params.window_ms) * 1_000,
    });

    let mut cpus = config.issuer_cpus.iter().copied();
    let request_cpu = cpus.next();
    let sampler_cpu = cpus.next();
    let engine_cpus: Vec<_> = (0..engine_issuers).map(|_| cpus.next()).collect();
    let prep_cpus: Vec<_> = (0..prep_threads).map(|_| cpus.next()).collect();
    let (prep_senders, prep_receivers): (Vec<_>, Vec<_>) = (0..prep_threads)
        .map(|_| sync_channel::<PreparedPrompt>((PREP_AHEAD / prep_threads).max(1)))
        .unzip();

    let mut engine_lags = Vec::new();
    let mut issued = Issued::default();
    let mut sampled = Sampled::default();
    std::thread::scope(|scope| -> Result<()> {
        let shared = &shared;
        // However this body exits, every bench thread's wait ends.
        let _stop = OnExit(|| shared.stop.store(true, Ordering::Release));
        // Named, so profiles tell the bench's threads from the router's.
        let thread = |name: String| std::thread::Builder::new().name(name);
        for (index, (sender, cpu)) in prep_senders.into_iter().zip(prep_cpus).enumerate() {
            thread(format!("bench-prep-{index}")).spawn_scoped(scope, move || {
                if let Err(error) = pin(cpu) {
                    let _ = sender.send(Err(error));
                    return;
                }
                for request in shared
                    .corpus
                    .requests
                    .iter()
                    .skip(index)
                    .step_by(prep_threads)
                {
                    let block_size = shared.corpus.params.block_size;
                    let prepared = shared.corpus.prompt_tokens(request).map(|tokens| {
                        let prompt = PromptBlocks::from_tokens(&tokens, block_size);
                        (tokens, prompt)
                    });
                    if sender.send(prepared).is_err() {
                        return;
                    }
                }
            })?;
        }
        let engines = engine_cpus
            .into_iter()
            .zip(admission_receivers)
            .enumerate()
            .map(|(issuer, (cpu, admissions))| {
                thread(format!("bench-engine-{issuer}")).spawn_scoped(scope, move || {
                    let _done = OnExit(|| {
                        shared.issuer_next_us[issuer].store(UNSET, Ordering::Release);
                        if std::thread::panicking() {
                            shared.stop.store(true, Ordering::Release);
                        }
                    });
                    pin(cpu)?;
                    Ok::<_, anyhow::Error>(issue_engine(shared, issuer, engine_issuers, admissions))
                })
            })
            .collect::<std::io::Result<Vec<_>>>()?;
        let sampler = thread("bench-sampler".into()).spawn_scoped(scope, move || {
            pin(sampler_cpu)?;
            sample(shared, perf)
        })?;
        let requests = thread("bench-requests".into()).spawn_scoped(scope, move || {
            // Let the engine issuers run out the timeline.
            let _done = OnExit(|| {
                shared.requests_stopped.store(true, Ordering::Release);
                shared.virtual_us.store(u64::MAX, Ordering::Release);
            });
            pin(request_cpu)?;
            issue_requests(shared, prep_receivers)
        })?;

        issued = requests.join().expect("request issuer panicked")?;
        for issuer in engines {
            engine_lags.extend(issuer.join().expect("engine issuer panicked")?);
        }
        let deadline = Instant::now() + DRAIN_TIMEOUT;
        while shared.outstanding.load(Ordering::Acquire) > 0
            || shared.pending_tasks.load(Ordering::Acquire) > 0
        {
            if Instant::now() >= deadline {
                shared.fail("admissions or lifecycle tasks still running after the drain".into());
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        shared.stop.store(true, Ordering::Release);
        sampled = sampler.join().expect("sampler panicked")?;
        Ok(())
    })?;

    Ok(analyze(&shared, config, issued, engine_lags, sampled))
}

/// A request's prompt tokens and their block hashes, prepared off the router's CPUs.
type PreparedPrompt = Result<(Vec<u32>, PromptBlocks)>;

/// What the request issuer measured over the window's requests.
#[derive(Default)]
struct Issued {
    /// Fixed mode: how late each was issued, in ns.
    lags: Vec<u64>,
    /// Saturation: the waits on the bench's own threads, each weighted by the larger
    /// share of admission slots free at its start or its end.
    harness_wait_ns: u64,
    /// Saturation: the waits on the router, for an admission slot and for its index.
    router_waits: RouterWaits,
    /// Admissions in the router's queue as each was issued.
    queued: Vec<u64>,
}

/// Issues each request at its arrival.
fn issue_requests(shared: &Arc<Shared>, prep: Vec<Receiver<PreparedPrompt>>) -> Result<Issued> {
    let mut issued = Issued::default();
    let saturation = matches!(shared.mode, Mode::Saturation { .. });
    for (index, request) in shared.corpus.requests.iter().enumerate() {
        let waited_from = shared.clock.now_ns();
        let taken_at_start = (saturation && shared.in_window(request.arrival_us))
            .then(|| (shared.admissions_with_router(), shared.index_behind()));
        let (tokens, prompt) = prep[index % prep.len()]
            .recv()
            .context("prompt preparation stopped")??;
        match shared.mode {
            Mode::Fixed { .. } => {
                // A turn arrives as the previous one completes; let that release go first.
                let deadline = shared.deadline_ns(request.arrival_us) + TIE_NS;
                shared.clock.wait_until(deadline);
                if shared.in_window(request.arrival_us) {
                    issued
                        .lags
                        .push(shared.clock.now_ns().saturating_sub(deadline));
                }
            }
            Mode::Saturation { admission_window } => {
                shared
                    .virtual_us
                    .fetch_max(request.arrival_us, Ordering::AcqRel);
                wait_for_engines(shared, request.arrival_us)?;
                // A wait that began and ended with the index behind held nothing back:
                // the router would not have been given the request either way.
                if let Some((taken_at_start, behind_at_start)) = taken_at_start
                    && !(behind_at_start && shared.index_behind())
                {
                    // The count falls as the router answers and rises as it takes queued
                    // admissions back in, so weight the wait by the fewer taken at either end.
                    let waited_ns = u128::from(shared.clock.now_ns() - waited_from);
                    let taken = taken_at_start.min(shared.admissions_with_router());
                    let free = admission_window.saturating_sub(taken) as u128;
                    issued.harness_wait_ns += (waited_ns * free / admission_window as u128) as u64;
                }
                let waits = wait_for_router(shared, admission_window)?;
                if shared.in_window(request.arrival_us) {
                    issued.router_waits.slot_ns += waits.slot_ns;
                    issued.router_waits.index_ns += waits.index_ns;
                }
            }
        }
        if shared.stopped() {
            bail!("the run stopped");
        }
        if shared.in_window(request.arrival_us) {
            let queued = shared.host.partition.scheduler().pending_count();
            issued.queued.push(queued as u64);
        }
        shared.slots[index]
            .issued_ns
            .store(shared.clock.now_ns(), Ordering::Release);
        shared.outstanding.fetch_add(1, Ordering::AcqRel);
        shared
            .handle
            .spawn(admit(Arc::clone(shared), index, tokens, prompt));
    }
    Ok(issued)
}

/// Saturation: wait until the engine issuers have applied everything due more than
/// the slack before `arrival_us`.
fn wait_for_engines(shared: &Shared, arrival_us: u64) -> Result<()> {
    let due_by = arrival_us.saturating_sub(shared.engine_slack_us);
    let mut spins = 0u32;
    while shared
        .issuer_next_us
        .iter()
        .any(|next| next.load(Ordering::Acquire) <= due_by)
    {
        if shared.stopped() {
            bail!("the run stopped");
        }
        backoff(&mut spins);
    }
    Ok(())
}

/// Saturation: how long a request waited on the router before it was issued.
#[derive(Default)]
struct RouterWaits {
    /// With every admission slot taken.
    slot_ns: u64,
    /// With a slot free and the index behind.
    index_ns: u64,
}

/// Saturation: wait for room in the admission window and for the index to be close
/// enough. Only admissions with the router take room and only the index's own work
/// shrinks its backlog, so the wait ends on the router's work and never needs trace
/// time to move.
fn wait_for_router(shared: &Shared, admission_window: usize) -> Result<RouterWaits> {
    let mut waits = RouterWaits::default();
    let mut spins = 0u32;
    let since = shared.clock.now_ns();
    let mut last = since;
    loop {
        let slots_taken = shared.admissions_with_router() >= admission_window;
        if !slots_taken && !shared.index_behind() {
            return Ok(waits);
        }
        if shared.stopped() {
            bail!("the run stopped");
        }
        backoff(&mut spins);
        let now = shared.clock.now_ns();
        if slots_taken {
            waits.slot_ns += now - last;
        } else {
            waits.index_ns += now - last;
        }
        last = now;
        if now - since > ADMISSION_TIMEOUT_NS {
            bail!(
                "the router made no room for a request in {} s: {} unanswered, {} of them \
                 queued, the index {} events behind",
                ADMISSION_TIMEOUT_NS / 1_000_000_000,
                shared.outstanding.load(Ordering::Acquire),
                shared.host.partition.scheduler().pending_count(),
                shared.index_backlog.load(Ordering::Acquire)
            );
        }
    }
}

/// What an engine does for a request, in the order it happens at equal trace times.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Action {
    FirstOutput,
    OutputBlock(u32),
    Completion,
}

/// One request on its engine issuer: the actions due so far, and whether the
/// router has booked it. A booked request's actions apply as they come due; a late
/// booking applies the ones already due, in order.
#[derive(Default)]
pub struct Lifecycle {
    booked: bool,
    first_output: bool,
    output_blocks: u32,
    completion: bool,
    /// The frontend's prefill marks, which its release waits for.
    marks: Option<tokio::task::JoinHandle<()>>,
}

impl Lifecycle {
    /// Record that `action` is due; returns whether to apply it now.
    pub fn due(&mut self, action: Action) -> bool {
        match action {
            Action::FirstOutput => self.first_output = true,
            Action::OutputBlock(k) => self.output_blocks = k + 1,
            Action::Completion => self.completion = true,
        }
        self.booked
    }

    /// Record the booking; returns the actions already due, to apply in order.
    pub fn book(&mut self) -> Vec<Action> {
        self.booked = true;
        let first = self.first_output.then_some(Action::FirstOutput);
        let blocks = (0..self.output_blocks).map(Action::OutputBlock);
        let completion = self.completion.then_some(Action::Completion);
        first.into_iter().chain(blocks).chain(completion).collect()
    }
}

/// What the booked workers do, in trace order: prefill at a request's first output,
/// one output block per `block_size` output tokens spread evenly until completion,
/// and release at completion. Requests are split across issuers, so each request's
/// actions stay in order.
fn issue_engine(
    shared: &Arc<Shared>,
    issuer: usize,
    issuers: usize,
    admissions: Receiver<(usize, bool)>,
) -> Vec<u64> {
    let block_size = u64::from(shared.corpus.params.block_size);
    let output_block_due = |index: usize, k: u32| {
        let request = &shared.corpus.requests[index];
        let (Some(first), Some(done)) = (request.first_output_us, request.completed_us) else {
            return None;
        };
        let blocks = u64::from(request.output_length) / block_size;
        let k = u64::from(k);
        (k < blocks).then(|| first + (done - first) * (k + 1) / (blocks + 1))
    };
    let requests = (issuer..shared.corpus.requests.len()).step_by(issuers);
    let mut engine = Engine {
        shared,
        issuer,
        issuers,
        admissions,
        requests: (0..requests.len()).map(|_| Lifecycle::default()).collect(),
    };
    let mut timeline = BinaryHeap::new();
    for index in requests {
        let request = &shared.corpus.requests[index];
        if let Some(at) = request.first_output_us {
            timeline.push(Reverse((at, Action::FirstOutput, index)));
        }
        if let Some(at) = output_block_due(index, 0) {
            timeline.push(Reverse((at, Action::OutputBlock(0), index)));
        }
        if let Some(at) = request.completed_us {
            timeline.push(Reverse((at, Action::Completion, index)));
        }
    }
    let mut lags = Vec::new();
    // Actions past the window run only until every request has its answer: a
    // queueing router may need them to free capacity.
    while let Some(Reverse((at, action, index))) = timeline.pop() {
        if shared.settled() {
            break;
        }
        let Some(lag) = engine.wait_until(at) else {
            return lags;
        };
        if shared.in_window(at) {
            lags.extend(lag);
        }
        engine.due(index, action);
        if let Action::OutputBlock(k) = action
            && let Some(next) = output_block_due(index, k + 1)
        {
            timeline.push(Reverse((next, Action::OutputBlock(k + 1), index)));
        }
    }
    shared.issuer_next_us[issuer].store(UNSET, Ordering::Release);
    engine.finish();
    lags
}

/// One engine issuer's requests. Admission tasks only report bookings here, so all
/// cache work runs on this thread, off the router's runtime, and in each request's
/// order.
struct Engine<'a> {
    shared: &'a Arc<Shared>,
    issuer: usize,
    issuers: usize,
    admissions: Receiver<(usize, bool)>,
    /// By request / issuers.
    requests: Vec<Lifecycle>,
}

impl Engine<'_> {
    /// `action` is due for request `index`; apply it if the request is booked.
    fn due(&mut self, index: usize, action: Action) {
        if self.requests[index / self.issuers].due(action) {
            self.apply(index, action);
        }
    }

    /// Take in finished admissions, and apply what each booking already has due.
    fn take_admissions(&mut self) {
        while let Ok((index, booked)) = self.admissions.try_recv() {
            if booked {
                for action in self.requests[index / self.issuers].book() {
                    self.apply(index, action);
                }
            }
        }
    }

    /// Update the worker's cache, then send the frontend's marks or release. The
    /// release waits for the marks, as the frontend's request task does.
    fn apply(&mut self, index: usize, action: Action) {
        let shared = self.shared;
        let lifecycle = &mut self.requests[index / self.issuers];
        match action {
            Action::FirstOutput => {
                prefill_cache(shared, index);
                let task_shared = Arc::clone(shared);
                lifecycle.marks = Some(spawn_lifecycle_task(shared, async move {
                    mark_prefill_complete(&task_shared, index).await;
                }));
            }
            Action::OutputBlock(k) => output_block(shared, index, k),
            Action::Completion => {
                release_cache(shared, index);
                let marks = lifecycle.marks.take();
                let task_shared = Arc::clone(shared);
                spawn_lifecycle_task(shared, async move {
                    if let Some(marks) = marks {
                        let _ = marks.await;
                    }
                    release(&task_shared, index).await;
                });
            }
        }
    }

    /// Wait until `trace_us` is due, taking in admissions meanwhile. Returns the
    /// issue lag in ns (fixed mode), or `None` once the run has stopped.
    fn wait_until(&mut self, trace_us: u64) -> Option<Option<u64>> {
        let shared = self.shared;
        shared.issuer_next_us[self.issuer].store(trace_us, Ordering::Release);
        self.take_admissions();
        match shared.mode {
            Mode::Fixed { .. } => {
                let deadline = shared.deadline_ns(trace_us);
                while shared.clock.now_ns() + ADMISSION_POLL_NS < deadline {
                    if shared.stopped() {
                        return None;
                    }
                    std::thread::sleep(Duration::from_nanos(ADMISSION_POLL_NS));
                    self.take_admissions();
                }
                shared.clock.wait_until(deadline);
                Some(Some(shared.clock.now_ns().saturating_sub(deadline)))
            }
            Mode::Saturation { .. } => {
                let mut spins = 0u32;
                while shared.virtual_us.load(Ordering::Acquire) < trace_us {
                    if shared.stopped() {
                        return None;
                    }
                    backoff(&mut spins);
                    self.take_admissions();
                }
                Some(None)
            }
        }
    }

    /// After the timeline, requests booked after their completion still release.
    fn finish(&mut self) {
        let mut spins = 0u32;
        // Admissions report here before they stop counting as outstanding.
        let shared = self.shared;
        while !shared.settled() && !shared.stopped() {
            self.take_admissions();
            backoff(&mut spins);
        }
        self.take_admissions();
    }
}

/// Run a request's frontend calls on the router's runtime, counted until done.
fn spawn_lifecycle_task(
    shared: &Arc<Shared>,
    task: impl Future<Output = ()> + Send + 'static,
) -> tokio::task::JoinHandle<()> {
    shared.pending_tasks.fetch_add(1, Ordering::AcqRel);
    let task_shared = Arc::clone(shared);
    shared.handle.spawn(async move {
        task.await;
        task_shared.pending_tasks.fetch_sub(1, Ordering::AcqRel);
    })
}

/// Store a booked request's prompt on its worker's cache, once.
fn prefill_cache(shared: &Shared, index: usize) {
    let slot = &shared.slots[index];
    let mut held = slot.held.lock().unwrap();
    let Some(held) = held.as_mut() else {
        return;
    };
    let Some(prompt) = held.prompt.take() else {
        return;
    };
    let worker_id = held.worker_id;
    let cached = shared.caches.prefill(
        shared.caches.index(worker_id, held.dp_rank),
        &prompt,
        &mut held.entries,
        |events| publish(shared, worker_id, events),
    );
    held.tail = prompt.sequence.last().copied();
    slot.cached_blocks.store(cached as u64, Ordering::Release);
}

/// Store output block `k` of a request on its worker's cache, once its prompt is there.
fn output_block(shared: &Shared, index: usize, k: u32) {
    let mut held = shared.slots[index].held.lock().unwrap();
    let Some(held) = held.as_mut().filter(|held| held.prompt.is_none()) else {
        return;
    };
    let worker_id = held.worker_id;
    let tail = shared.caches.decode_block(
        shared.caches.index(worker_id, held.dp_rank),
        held.tail,
        (index as u64, k),
        &mut held.entries,
        |events| publish(shared, worker_id, events),
    );
    held.tail = Some(tail);
}

/// Unpin a finished request's blocks in its worker's cache.
fn release_cache(shared: &Shared, index: usize) {
    if let Some(held) = shared.slots[index].held.lock().unwrap().take() {
        let cache = shared.caches.index(held.worker_id, held.dp_rank);
        shared.caches.release(cache, &held.entries);
    }
}

/// Hand a worker's events to the index. The concurrent indexer enqueues device
/// events without waiting, so this runs under the worker's cache lock and keeps
/// the index in the order the cache changed.
fn publish(shared: &Shared, worker_id: u64, events: Vec<KvCacheEvent>) {
    for event in events {
        let event = RouterEvent::with_storage_tier(worker_id, event, StorageTier::Device);
        match shared.host.indexer.try_apply_event(event).now_or_never() {
            Some(Ok(())) => {}
            Some(Err(error)) => shared.fail(format!("apply event on worker {worker_id}: {error}")),
            None => shared.fail(format!(
                "event on worker {worker_id} was not enqueued at once"
            )),
        }
        shared.events_issued.fetch_add(1, Ordering::Relaxed);
    }
}

struct Sample {
    trace_us: u64,
    booked_in_flight: u64,
    outstanding: u64,
    /// KV events handed to the index, and those it has applied: the gap is its backlog.
    events_issued: u64,
    events_applied: u64,
}

/// What the sampler saw of a run.
#[derive(Default)]
struct Sampled {
    samples: Vec<Sample>,
    /// What the counters gained over the window; none if it never saw the window open.
    window: Option<Counters>,
    /// Saturation: the index's largest backlog in the window, read every `BACKLOG_POLL`.
    max_backlog: u64,
}

/// Samples the run every 100 ms and brackets the measured window for
/// `perf record --control`. In saturation it also reads the index's backlog for the
/// request issuer.
fn sample(shared: &Shared, mut perf: PerfControl) -> Result<Sampled> {
    let saturation = matches!(shared.mode, Mode::Saturation { .. });
    let period = if saturation {
        BACKLOG_POLL
    } else {
        Duration::from_millis(5)
    };
    let mut samples = Vec::new();
    let (mut at_open, mut window) = (None, None);
    let mut max_backlog = 0;
    let mut next_sample = shared.clock.now_ns();
    loop {
        let stopped = shared.stopped();
        let now = shared.clock.now_ns();
        let trace_us = match shared.mode {
            Mode::Fixed { scale } => {
                ((now.saturating_sub(shared.start_ns)) as f64 * scale / 1_000.0) as u64
            }
            Mode::Saturation { .. } => shared.virtual_us.load(Ordering::Acquire),
        };
        if at_open.is_none() && shared.in_window(trace_us) {
            perf.send("enable")?;
            at_open = Some(Counters::read(shared));
        }
        if let (Some(at_open), None) = (&at_open, &window)
            && (stopped || trace_us >= shared.window_end_us)
        {
            window = Some(Counters::read(shared).since(at_open));
            perf.send("disable")?;
        }
        if saturation {
            // Applied first, so the backlog is never read as smaller than it is.
            let applied: u64 = shared.host.index_events_applied().values().sum();
            let backlog = shared
                .events_issued
                .load(Ordering::Relaxed)
                .saturating_sub(applied);
            shared.index_backlog.store(backlog, Ordering::Release);
            if at_open.is_some() && window.is_none() {
                max_backlog = max_backlog.max(backlog);
            }
        }
        if now >= next_sample {
            next_sample = now + 100_000_000;
            samples.push(Sample {
                trace_us,
                booked_in_flight: shared.booked_in_flight.load(Ordering::Relaxed),
                outstanding: shared.outstanding.load(Ordering::Relaxed) as u64,
                events_issued: shared.events_issued.load(Ordering::Relaxed),
                events_applied: shared.host.index_events_applied().values().sum(),
            });
        }
        if stopped {
            return Ok(Sampled {
                samples,
                window,
                max_backlog,
            });
        }
        std::thread::sleep(period);
    }
}

/// `perf record --control fifo:CTL,ACK`.
struct PerfControl {
    control: Option<std::fs::File>,
    ack: Option<std::io::BufReader<std::fs::File>>,
}

impl PerfControl {
    fn open(config: &RunConfig) -> Result<Self> {
        let control = config
            .perf_ctl_fifo
            .as_ref()
            .map(|path| std::fs::OpenOptions::new().write(true).open(path))
            .transpose()
            .context("open perf control fifo")?;
        let ack = config
            .perf_ack_fifo
            .as_ref()
            .map(std::fs::File::open)
            .transpose()
            .context("open perf ack fifo")?
            .map(std::io::BufReader::new);
        Ok(Self { control, ack })
    }

    fn send(&mut self, command: &str) -> Result<()> {
        use std::io::{BufRead, Write};
        if let Some(control) = &mut self.control {
            writeln!(control, "{command}")?;
            control.flush()?;
            if let Some(ack) = &mut self.ack {
                let mut line = String::new();
                ack.read_line(&mut line)?;
            }
        }
        Ok(())
    }
}

async fn admit(shared: Arc<Shared>, index: usize, tokens: Vec<u32>, prompt: PromptBlocks) {
    let slot = &shared.slots[index];
    let request_id = format!("req-{index}");
    let request = PromptRequest {
        token_ids: Some(tokens),
        is_eagle: Some(false),
        ..PromptRequest::default()
    };
    let run = Box::pin(
        shared
            .host
            .service
            .core()
            .run_selection(SelectionOperation {
                key: shared.host.partition.key().clone(),
                prompt: request.view(),
                router_config_override: None,
                expected_output_tokens: None,
                priority_jump: 0.0,
                strict_priority: 0,
                policy_class: None,
                session_context: None,
                session: SessionBinding::None,
                affinity_target: None,
                pinned_worker: None,
                allowed_worker_ids: None,
                routing_constraints: Default::default(),
                admission: SelectionAdmission::Lease { request_id },
                track_active_blocks: shared.host.track_active_blocks,
                return_routing_hashes: false,
                replay_id: None,
            }),
    )
    .await;
    slot.answered_ns
        .store(shared.clock.now_ns(), Ordering::Release);
    let mut booked = false;
    match run.result {
        Ok(SelectionOutcome::Selected(selected)) => match selected.booking {
            Some(booking) => {
                let worker = selected.response.best_worker;
                let _ = slot.booking.set(booking.commit());
                slot.predicted_cached_blocks.store(
                    (selected.response.cached_tokens / shared.corpus.params.block_size as usize)
                        as u64,
                    Ordering::Release,
                );
                *slot.held.lock().unwrap() = Some(Held {
                    worker_id: worker.worker_id,
                    dp_rank: worker.dp_rank,
                    prompt: Some(prompt),
                    entries: Vec::new(),
                    tail: None,
                });
                shared.booked_in_flight.fetch_add(1, Ordering::Relaxed);
                booked = true;
            }
            None => shared.fail(format!(
                "request {index}: lease admission returned no booking"
            )),
        },
        // The frontend answers both with a 503.
        Ok(SelectionOutcome::QueueRejected { .. })
        | Err(SelectionError::Scheduler(KvSchedulerError::AllEligibleWorkersOverloaded)) => {
            slot.rejected.store(true, Ordering::Release);
        }
        Err(error) => shared.fail(format!("request {index}: {error}")),
    }
    // The request's engine issuer does its cache work and lifecycle actions.
    let engines = &shared.admissions;
    let _ = engines[index % engines.len()].send((index, booked));
    shared.outstanding.fetch_sub(1, Ordering::AcqRel);
}

/// The worker's completion mark arrives on the replica channel, then the frontend
/// marks the booking itself on the first output tokens.
async fn mark_prefill_complete(shared: &Shared, index: usize) {
    let booking = shared.slots[index].booking.get().expect("booked");
    let mark = ActiveSequenceEvent {
        request_id: booking.request_id.clone(),
        worker: booking.worker,
        data: ActiveSequenceEventData::MarkPrefillCompleted,
        router_id: booking.worker.worker_id,
        origin: ActiveSequenceEventOrigin::Worker,
    };
    // A full channel drops the mark, as the frontend's ingress does; it counts them too.
    if shared.host.inbound.try_send(mark).is_err() {
        shared.dropped_worker_marks.fetch_add(1, Ordering::Relaxed);
    }
    if let Err(error) = shared
        .host
        .partition
        .scheduler()
        .mark_prefill_completed_if_booking(booking)
        .await
    {
        shared.fail(format!(
            "mark prefill complete {}: {error}",
            booking.request_id
        ));
    }
}

/// The frontend's lease `finish`: an acknowledged release of the booking.
async fn release(shared: &Shared, index: usize) {
    let booking = shared.slots[index].booking.get().expect("booked").clone();
    let request_id = booking.request_id.clone();
    if let Err(error) = shared
        .host
        .partition
        .scheduler()
        .booking_cleanup()
        .enqueue_acknowledged(booking)
        .wait()
        .await
    {
        shared.fail(format!("release {request_id}: {error}"));
    }
    shared.booked_in_flight.fetch_sub(1, Ordering::Relaxed);
}

fn percentiles(values: Vec<u64>) -> Option<PercentileStats<u64>> {
    PercentileStats::from_values(values, |value| value as f64)
}

fn analyze(
    shared: &Shared,
    config: &RunConfig,
    issued: Issued,
    engine_lags: Vec<u64>,
    sampled: Sampled,
) -> RunResult {
    let Sampled {
        samples,
        window,
        max_backlog,
    } = sampled;
    let limits = &config.limits;
    let mut admission = Vec::new();
    let (mut window_requests, mut admitted, mut rejected) = (0, 0, 0);
    let (mut compared, mut predicted_sum, mut cached_sum, mut error_sum) =
        (0usize, 0u64, 0u64, 0u64);
    let (mut first_issued, mut last_answered) = (u64::MAX, 0u64);
    for (request, slot) in shared.corpus.requests.iter().zip(&shared.slots) {
        if !shared.in_window(request.arrival_us) {
            continue;
        }
        window_requests += 1;
        let answered = slot.answered_ns.load(Ordering::Acquire);
        if answered == UNSET {
            continue;
        }
        let issued = slot.issued_ns.load(Ordering::Acquire);
        first_issued = first_issued.min(issued);
        last_answered = last_answered.max(answered);
        if slot.booking.get().is_none() {
            rejected += usize::from(slot.rejected.load(Ordering::Acquire));
            continue;
        }
        admitted += 1;
        let reference = match shared.mode {
            Mode::Fixed { .. } => shared.deadline_ns(request.arrival_us),
            Mode::Saturation { .. } => issued,
        };
        admission.push(answered.saturating_sub(reference));
        let predicted = slot.predicted_cached_blocks.load(Ordering::Acquire);
        let cached = slot.cached_blocks.load(Ordering::Acquire);
        if predicted != UNSET && cached != UNSET {
            compared += 1;
            predicted_sum += predicted;
            cached_sum += cached;
            error_sum += predicted.abs_diff(cached);
        }
    }

    // The window's deadlines (fixed mode).
    let window_start_ns = shared.deadline_ns(shared.window_start_us);
    let window_span_ns = shared.deadline_ns(shared.window_end_us) - window_start_ns;
    let window_wall_ns = match shared.mode {
        Mode::Fixed { .. } => last_answered
            .saturating_sub(window_start_ns)
            .max(window_span_ns),
        Mode::Saturation { .. } => last_answered.saturating_sub(first_issued),
    };
    let achieved_rps = admitted as f64 * 1e9 / window_wall_ns.max(1) as f64;

    let failed = shared.failed.load(Ordering::Relaxed);
    let request_issue_lag_ns = percentiles(issued.lags);
    let engine_issue_lag_ns = percentiles(engine_lags);
    let admission_latency_ns = percentiles(admission);
    let share = |ns: u64| ns as f64 / window_wall_ns.max(1) as f64;
    let saturation = matches!(shared.mode, Mode::Saturation { .. });
    let harness_wait_share = saturation.then(|| share(issued.harness_wait_ns));
    let admission_wait_share = saturation.then(|| share(issued.router_waits.slot_ns));
    let index_wait_share = saturation.then(|| share(issued.router_waits.index_ns));
    let bottleneck = saturation.then(|| {
        Bottleneck::of(
            share(issued.harness_wait_ns),
            share(issued.router_waits.index_ns),
        )
    });
    let p99 = |stats: Option<PercentileStats<u64>>| stats.map_or(0, |stats| stats.p99);

    let mut failure_reasons = Vec::new();
    if failed > 0 {
        failure_reasons.push(format!("{failed} failures"));
    }
    if admitted + rejected < window_requests {
        failure_reasons.push(format!(
            "{} of {window_requests} window requests neither booked nor rejected",
            window_requests - admitted - rejected
        ));
    }
    if let Mode::Fixed { .. } = shared.mode {
        for (name, lag, limit_us) in [
            ("request", request_issue_lag_ns, limits.request_lag_us),
            ("engine", engine_issue_lag_ns, limits.engine_lag_us),
        ] {
            if p99(lag) > limit_us * 1_000 {
                failure_reasons.push(format!("{name} issue lag p99 {} ns", p99(lag)));
            }
        }
        let admission_p99_ms = p99(admission_latency_ns) as f64 / 1e6;
        if admission_p99_ms > limits.admission_p99_ms {
            failure_reasons.push(format!("admission p99 {admission_p99_ms:.2} ms"));
        }
        if last_answered > window_start_ns + window_span_ns + window_span_ns / 10 {
            failure_reasons.push("window answers ran past 1.1x the window".to_string());
        }
    }
    if let Some(share) = harness_wait_share
        && bottleneck == Some(Bottleneck::Bench)
    {
        failure_reasons.push(format!(
            "the bench's own threads held back {:.0}% of the window",
            share * 100.0
        ));
    }

    let dropped_worker_marks = shared.dropped_worker_marks.load(Ordering::Relaxed);
    if dropped_worker_marks > 0 {
        failure_reasons.push(format!(
            "{dropped_worker_marks} worker prefill marks dropped: the replica channel was full"
        ));
    }

    let window_samples: Vec<&Sample> = samples
        .iter()
        .filter(|sample| shared.in_window(sample.trace_us))
        .collect();
    let backlog = |sample: &&Sample| sample.events_issued.saturating_sub(sample.events_applied);
    let max_index_backlog = window_samples
        .iter()
        .map(backlog)
        .max()
        .unwrap_or(0)
        .max(max_backlog);
    if max_index_backlog > limits.index_backlog {
        failure_reasons.push(format!("the index fell {max_index_backlog} events behind"));
    }
    let over_window = |value: fn(&Sample) -> u64| {
        percentiles(window_samples.iter().map(|sample| value(sample)).collect())
    };

    let cache = shared.caches.stats();
    RunResult {
        mode: shared.mode,
        window_requests,
        admitted,
        rejected,
        failed,
        failure_samples: shared.failure_samples.lock().unwrap().clone(),
        achieved_rps,
        kept_up: failure_reasons.is_empty(),
        failure_reasons,
        admission_latency_ns,
        request_issue_lag_ns,
        engine_issue_lag_ns,
        harness_wait_share,
        admission_wait_share,
        index_wait_share,
        bottleneck,
        dropped_worker_marks,
        booked_in_flight: over_window(|sample| sample.booked_in_flight),
        admissions_waiting: over_window(|sample| sample.outstanding),
        admissions_queued: percentiles(issued.queued),
        booked_at_end: shared.booked_in_flight.load(Ordering::Acquire),
        index_events_applied: shared.host.index_events_applied(),
        max_index_backlog,
        index_backlog_at_window_end: window_samples.last().map_or(0, backlog),
        cache,
        prompt_hit_rate: cache.prompt_hits as f64 / cache.prompt_blocks.max(1) as f64,
        window,
        mean_predicted_cached_blocks: predicted_sum as f64 / compared.max(1) as f64,
        mean_cached_blocks: cached_sum as f64 / compared.max(1) as f64,
        mean_cached_blocks_error: error_sum as f64 / compared.max(1) as f64,
        window_wall_ns,
    }
}
