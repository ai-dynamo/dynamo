// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The scheduler's state and its four entry points: classify a turn, check a queue head,
//! record a dispatch, and take a lifecycle event; plus the sweep that runs the timed work.
//!
//! The gate is per turn on the prefill router. A turn of a seated session goes (after a
//! short hold while its HOT booking does not fit). A turn of a waiting session goes when the
//! session may seat: nothing ahead of it in service order ([`crate::fairness`]) and the seat
//! checks pass ([`crate::admission`]); the session seats when the router dispatches the turn.
//! A held turn is asked again when the scheduler calls the router's recheck (a seat freed, a
//! turn finished, a sweep changed something) or at its due time, when the router refuses it:
//! never a bare Hold.
//!
//! [`State::check`] reads only. Everything time-driven (idle end, rotation, the KV-blocked
//! marks, steering, reports) runs in [`State::sweep`], called from the mutating entry points
//! at most once per [`SWEEP_EVERY`], and in [`State::sweep_now`] from the host's tick.

mod arrive;
mod gate;
mod limits;
mod passes;
mod progress;
mod report;
mod rotation_gate;
mod seats;
#[cfg(test)]
mod test_access;

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use dynamo_kv_router::plugins::request_classifier::{
    RequestProgress, WorkerWithDpRank, prometheus,
};
use tokio::time::Instant;

use crate::admission::{PrefillMeter, RATE_WINDOW_S};
use crate::classify::Who;
use crate::config::{Preset, SessionSchedulerConfig};
use crate::decision_log::DecisionLog;
use crate::decode::DecodeCounts;
use crate::decode_ledger::DecodeLedger;
use crate::forecast::Forecast;
use crate::inputs::{Hints, PoolView};
use crate::metrics::{KvDrift, LogSink, Metrics, MetricsSink};
use crate::rotation::{RotationExport, TierRotation};
use crate::session::{PassRule, SessionTable};
use crate::stats::Stats;
use crate::steering::Steering;
use crate::telemetry::Telemetry;
use crate::turnover::TurnoverMeter;
use crate::wait_error::{Expected, WaitErrors};
use crate::{IdMap, IdSet, fairness};

/// How often the sweep runs at most.
pub const SWEEP_EVERY: Duration = Duration::from_secs(1);

/// Sessions the table holds before it evicts.
pub const MAX_SESSIONS: usize = 200_000;

/// Turns tracked at once. At the cap only ended or long-overdue turns are evicted
/// ([`State::turn_evictable`]); with none, a new turn is refused ([`State::turn_room`]).
pub const MAX_TURNS: usize = 200_000;

/// The turn table warns once it holds this share of its cap, and warns again only after it
/// fell below [`TURN_TABLE_REARM`].
pub const TURN_TABLE_WARN: f64 = 0.8;

pub const TURN_TABLE_REARM: f64 = 0.7;

/// How often the no-DRAM error repeats while the seated-context pool has no host tier.
pub const NO_DRAM_LOG_EVERY_S: f64 = 600.0;

/// How long the seated-context pool may report HBM without DRAM before that is an error.
/// Workers register their tiers one at a time (a prefill worker's HBM can land a sweep before
/// its DRAM), so a fleet coming up or a worker rejoining shows a few seconds of HBM alone.
/// A pool still without DRAM after this long has no host tier.
pub const NO_DRAM_GRACE_S: f64 = 60.0;

/// How long before its due time a `fit_at_limit` session is asked its last time.
pub const FIT_AT_LIMIT_LEAD: Duration = Duration::from_millis(500);

/// How often a report goes to the metrics sink.
pub const REPORT_EVERY: Duration = Duration::from_secs(60);

/// Earlier waiters a seating looks back over to count the passes it made (fire counters).
const PASS_LOOKBACK: usize = 256;

/// One turn the scheduler tracks, by request id.
#[derive(Clone, Debug)]
pub struct Turn {
    pub session: String,
    /// Its session's fairness unit at offer (see [`Outcome::unit`]).
    pub unit: String,
    pub tier: String,
    pub class: String,
    pub isl: u64,
    /// The turn's first offer, as the scheduling rules read it.
    pub first_offer: Instant,
    /// The clock of the offered views: [`Self::first_offer`], or its first early refusal
    /// ([`State::rotation_gate`]), which no scheduling rule reads.
    pub offered_at: Instant,
    /// This attempt's router ingress.
    pub ingress: Instant,
    /// When it is refused if still waiting for a seat (`None`: never).
    pub due_at: Option<Instant>,
    /// When the gate first let this attempt go: from then until dispatch it waited in
    /// the router queue, not on the gate.
    pub go_at: Cell<Option<Instant>>,
    /// When the gate let this attempt go for good: unlike [`Self::go_at`], a later hold clears it.
    pub passed_at: Cell<Option<Instant>>,
    /// When its family was let in ([`Session::let_in_at`]), as of its dispatch or refusal.
    pub let_in_at: Option<Instant>,
    /// The decode cap has held this attempt at least once (`decode_cap_turns_held`).
    pub decode_cap_held: Cell<bool>,
    /// Why the gate's last answer held this turn of a family with a seat, one of
    /// [`crate::stats::TURN_HOLD_REASONS`] (`held_turns`). `None`: it was let go, or waits for a seat.
    pub held_by: Cell<Option<&'static str>>,
    pub dispatched_at: Option<Instant>,
    pub worker: Option<WorkerWithDpRank>,
    pub first_token_at: Option<Instant>,
    pub session_final: bool,
    /// A one-request session for a request with no session id (see [`Offer::sessionless`]).
    pub sessionless: bool,
    /// The request's own hints (the stopping-point rule reads them when it finishes).
    pub hints: Hints,
    /// The client's stable turn id, kept for its retry if this attempt is refused.
    pub turn_id: Option<String>,
    /// The TTFT forecast the gate reads, at dispatch, for the forecast
    /// accuracy metric (`ttft_forecast_ratio`).
    pub gate_ttft_s: Option<f64>,
    pub progress: RequestProgress,
    /// Each candidate worker's cached prefix (all tiers) at classify, tokens.
    pub cached: Vec<(WorkerWithDpRank, u64)>,
    /// Of each worker's `cached`, the host and disk tiers' part (the price log).
    pub cached_lower: Vec<(WorkerWithDpRank, u64)>,
    /// Of each worker's `cached`, the shared pool's part ([`Offer::pooled`]).
    pub pooled: Vec<(WorkerWithDpRank, u64)>,
    /// Counted in the rate rule's meter already.
    pub priced: bool,
    /// Its entries in the class and tier meters, for the true-up at prefill done.
    pub meter_ids: (Option<u64>, Option<u64>),
    /// What the forecast said at dispatch, for the forecast audit log (only with
    /// `DYN_SESSION_SCHEDULER_FORECAST_LOG=1`).
    pub audit: Option<Box<TurnAudit>>,
    /// When the router sent it to its (prefill) worker: `Sent.at` (also the forecast
    /// audit's turn line).
    pub sent_at: Option<Instant>,
    /// When its prefill ended (`PrefillDone`), for the forecast audit's turn line.
    pub prefill_done_at: Option<Instant>,
}

impl Turn {
    /// The start of its admitted clock, its family let in at `let_in`: when it was sent, or let
    /// in if that is later.
    fn admitted_from(&self, let_in: Option<Instant>) -> Instant {
        let_in.map_or(self.offered_at, |at| at.max(self.offered_at))
    }
}

/// The cached prefix a turn of `isl` tokens is priced at on `worker`: the worker's own, over
/// all its tiers, at most the prompt less one token.
pub fn placed_cached(
    isl: u64,
    cached: &[(WorkerWithDpRank, u64)],
    worker: WorkerWithDpRank,
) -> u64 {
    cached
        .iter()
        .find(|(w, _)| *w == worker)
        .map_or(0, |(_, c)| *c)
        .min(isl.saturating_sub(1))
}

/// What the forecast said for one turn at dispatch (read only).
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct TurnAudit {
    /// Prefill backlog on the least loaded prefill worker, tokens.
    pub backlog: u64,
    /// The best cached prefix at dispatch, tokens (the placed worker's replaces it at send).
    pub cached: u64,
    /// Decode batch per decode worker with this turn, and the mean context it is priced at.
    pub batch_pw: u64,
    pub ctx: u64,
    pub own_fit: f64,
    pub step_fit: f64,
    /// The engine's decode batch (pool view) at dispatch, when it reports one.
    pub engine_batch: Option<u64>,
    /// The least prefill backlog at dispatch by the engine's queue, and by its queue
    /// plus its scheduled prefills' remaining tokens (when reported), for the FPM study.
    pub bl_queue: u64,
    /// The queue model's TTFT and the requests it models across workers at dispatch.
    pub ttft_qm: f64,
    pub qm_n: usize,
}

/// What a finished turn was, for steering and metrics.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    pub session: String,
    /// Its fairness unit: the family key. The family views count units.
    pub unit: String,
    pub tier: String,
    pub class: String,
    pub at_s: f64,
    /// Seated and served (false: refused at its wait limit).
    pub served: bool,
    /// On time from its first offer.
    pub offered_on_time: bool,
    /// On time from its first offer, or from when its family was let in if that is later. A
    /// refused turn of an admitted family is late; `None` when its family was never let in.
    pub admitted_on_time: Option<bool>,
    pub output_tokens: u64,
    /// The turn's first offer (nanoseconds on the scheduler's clock): a refusal and its retry
    /// share it.
    pub first_offer_ns: u64,
    /// TTFT from the first offer, and mean ITL, of a served turn (reporting).
    pub ttft_s: Option<f64>,
    pub itl_s: Option<f64>,
    /// Of a sessionless request's one-request session: the session views leave it out.
    pub sessionless: bool,
    /// A served turn that is not its session's first: its wait from first offer to dispatch
    /// (the `wait_between_turns_seconds` metric).
    pub wait_between_s: Option<f64>,
}

/// A served turn's verdicts.
struct Judged {
    offered: bool,
    admitted: bool,
    /// On time from [`Turn::first_offer`], which the scheduling rules read.
    from_first_offer: bool,
    itl_ok: bool,
}

/// The facts a classify call hands the state.
#[derive(Clone, Debug)]
pub struct Offer {
    pub request_id: String,
    pub session: String,
    pub parent: Option<String>,
    pub session_final: bool,
    /// The request had no session id: `session` is its own one-request session
    /// ([`classify::sessionless_id`]), which ends when the request does.
    pub sessionless: bool,
    pub who: Who,
    pub isl: u64,
    pub hints: Hints,
    pub ingress: Instant,
    pub progress: RequestProgress,
    /// Each candidate worker's cached prefix (all tiers), tokens.
    pub cached: Vec<(WorkerWithDpRank, u64)>,
    /// Of each worker's `cached`, the host and disk tiers' part, tokens (the price log).
    pub cached_lower: Vec<(WorkerWithDpRank, u64)>,
    /// `shared_pool`: of each worker's `cached`, the shared pool's part (in
    /// `cached_lower` too), tokens; a load priced at `shared_pool.load_tokens_per_s`. Empty
    /// without credit.
    pub pooled: Vec<(WorkerWithDpRank, u64)>,
    /// Most of the turn's cached prefix is on a worker's device tier (HBM): see
    /// [`hbm_resident`]. False when the router reported no per-tier overlap.
    pub hbm_resident: bool,
    /// The client's stable turn id, the same on every attempt of one turn.
    pub turn_id: Option<String>,
}

/// Whether a request's KV is already in HBM, from each candidate worker's prefix overlap per
/// tier in blocks (device, host, disk), as the KV router reports it to a classifier that asks
/// for `WorkerInputs::CACHE`: on the worker with the longest matched prefix, the device tier
/// holds at least half of it. No match on any worker, or no per-tier data, is not resident.
pub fn hbm_resident(overlaps: impl IntoIterator<Item = (f64, f64, f64)>) -> bool {
    let best = overlaps
        .into_iter()
        .map(|(device, host, disk)| (device + host + disk, device))
        .max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    matches!(best, Some((matched, device)) if matched > 0.0 && device * 2.0 >= matched)
}

/// The time `worker` spends loading its part of the shared pool (`pooled`, tokens) at
/// `rate` tokens per second; zero without a pool part or a rate.
pub fn pool_load_s(pooled: &[(WorkerWithDpRank, u64)], worker: WorkerWithDpRank, rate: f64) -> f64 {
    match pooled.iter().find(|(w, _)| *w == worker) {
        Some((_, tokens)) if *tokens > 0 && rate > 0.0 => *tokens as f64 / rate,
        _ => 0.0,
    }
}

/// A worker's cached prefix in tokens over all its tiers (device + host + disk overlap
/// blocks, unweighted), the count the rate rule's meter and the TTFT
/// forecast price a turn at. Not the router's cache-hit estimate: that weights host and disk
/// hits down (0.75 and 0.25 by default) for its worker choice, and priced at it the meter
/// reads the same prefill as more work than the engine does.
pub fn all_tier_cached_tokens(device: f64, host: f64, disk: f64, block_size: u64) -> u64 {
    let blocks = device.max(0.0) + host.max(0.0) + disk.max(0.0);
    (blocks.round() as u64).saturating_mul(block_size)
}

impl Offer {
    /// The most any worker has cached of the turn's input (the KV-aware router's best case),
    /// leaving at least one token to prefill.
    pub fn max_cached(&self) -> u64 {
        let best = self.cached.iter().map(|(_, c)| *c).max().unwrap_or(0);
        best.min(self.isl.saturating_sub(1))
    }
}

/// What classify tells the router about a turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Queueing {
    /// When the router refuses the turn if it is still queued: its wait limit (or admission
    /// wait target).
    pub due_at: Option<Instant>,
    /// `due_at` only refuses the turn and does not order it in the router queue
    /// (`ClassifyRequest::set_expiry_at`): its class due
    /// time orders it instead.
    pub due_unordered: bool,
    /// The offer changed what held turns wait on (a group joined or its root changed
    /// state): the caller must wake the dispatch gate so they are asked again at once.
    pub wake: bool,
}

pub struct State {
    pub config: Arc<SessionSchedulerConfig>,
    pub table: SessionTable,
    pub turns: IdMap<String, Turn>,
    /// The turn table's cap: [`MAX_TURNS`], smaller in tests.
    pub max_turns: usize,
    /// The turn table warned at [`TURN_TABLE_WARN`] of its cap, and has not yet fallen below
    /// [`TURN_TABLE_REARM`]; it refused a turn at its cap and has not had room since.
    pub(crate) turn_table_warned: bool,
    turn_table_full: bool,
    /// When a full turn table last found nothing to evict: no new scan within
    /// [`SWEEP_EVERY`] of it.
    pub(crate) turn_scan_empty_at: Option<Instant>,
    pub forecast: Option<Forecast>,
    pub steering: Steering,
    pub metrics: Metrics,
    pub sink: Arc<dyn MetricsSink>,
    /// Live counters, histograms and state gauges; a no-op until the host hands a sink.
    pub telemetry: Telemetry,
    last_report: Option<Instant>,
    /// The latest drift check: engine-reported KV use against the TOTAL booking.
    kv_drift: Option<KvDrift>,
    /// Since when the TOTAL pool has had HBM but no DRAM, while it has none.
    kv_no_dram_since_s: Option<f64>,
    /// When the TOTAL pool was last logged as having no DRAM, once past the grace and while
    /// it has none.
    kv_no_dram_logged_s: Option<f64>,
    pool: Arc<dyn PoolView>,
    /// The turns on each decode worker: a turn enters when the router sends it.
    pub(crate) decode: Arc<DecodeLedger>,
    /// Latest active prefill tokens per prefill worker, from the classify rows.
    backlog: BTreeMap<WorkerWithDpRank, u64>,
    /// The workers the router offers turns to, from the classify rows (the prefill pool in
    /// disagg, every worker aggregated). A forward pass from any other worker is a decode
    /// worker's, whose joining requests' prompts arrive as KV ([`ForwardPass::joins_as_decode`]).
    /// Empty until the first classify row: no pass is read as a decode worker's.
    routed: Vec<WorkerWithDpRank>,
    /// Per worker, the prompt tokens queued at its latest forward pass.
    engine_backlog: BTreeMap<WorkerWithDpRank, u64>,
    /// Measured share of seat time with a turn in flight, per class.
    duty: BTreeMap<String, f64>,
    duty_at_s: Option<f64>,
    epoch: Instant,
    last_sweep: Option<Instant>,
    /// When rotation last looked, and per waiting tier how many seats may change hands.
    last_rotate_check: Option<Instant>,
    paces: BTreeMap<String, fairness::Pace>,
    /// The prefill work let go (the rate rule's meter).
    meter: PrefillMeter,
    /// The pair at risk, refreshed at each sweep (so a gate check reads it, not the outcome
    /// windows).
    at_risk: Option<(usize, String, String)>,
    /// The promised pairs at risk on their seated turns, (tier shed rank, class), refreshed at
    /// each sweep (the need-driven rate rule).
    seated_at_risk: Vec<(usize, String)>,
    /// Per tier, the judged turns (when, on time) of sessions back after their seat ended on a
    /// long think, over [`LONG_THINK_WINDOW_S`].
    returning_turns: BTreeMap<String, VecDeque<(f64, bool)>>,
    /// Per tier, what the last gate verdict on the front of its line needs from the seated
    /// families ([`HoldReason::seat_need`]). Only a waiter's own verdict writes it: not a seated
    /// family's turn, nor a `behind_earlier` verdict. Kept until the next one, since a held
    /// waiter may not be asked again before its due time. Written by the gate check, which reads
    /// `&self`.
    seat_needs: RefCell<BTreeMap<String, crate::admission::SeatNeed>>,
    /// The prefill work let go per tier (index: shed rank), for protect sizing.
    tier_meter: PrefillMeter,
    /// Each `protect` tier's own seat cap ([`fairness::ProtectCap`]), stepped with the capacity
    /// loop's cadence, and the caps the seat check reads.
    protect: BTreeMap<String, fairness::ProtectCap>,
    protect_caps: BTreeMap<String, f64>,
    next_protect_s: f64,
    /// The batch-yield level (`fairness.batch_yield`) and its last step.
    yield_level: f64,
    /// The last yield step's target parts `(kv, guard)` (logged with `mode` set).
    pub(crate) yield_parts: (f64, f64),
    /// Decayed mean of a turn's decode time (first token to finish), s; 0 until one ends.
    decode_turn_s: f64,
    /// Each decode rank's running-request limit (`max_num_seqs`) and its turns in flight,
    /// refreshed at each sweep, whether or not the decode cap holds at it.
    decode_limits: crate::decode_limit::DecodeLimits,
    /// Each decode worker's predicted limit, stepped at each sweep
    /// (`None`: off), and the copy the decode picker reads.
    worker_limits: Option<crate::worker_limits::WorkerLimits>,
    shared_limits: Option<crate::worker_limits::SharedLimits>,
    /// The decode cap's current hold episode, (start s, gate answers held), from the
    /// first held ask until a turn passes it again; logged at both ends.
    pub(crate) decode_cap_episode: Cell<Option<(f64, u64)>>,
    yield_at_s: Option<f64>,
    pub log: DecisionLog,
    /// Fire counters ([`crate::stats`]). The gate check reads `&self`; the state lives under
    /// the scheduler's lock, so a `RefCell` is enough.
    stats: RefCell<Stats>,
    /// Sessions the gate let go at their wait limit on KV fit alone, until they seat.
    fit_go: RefCell<IdSet<String>>,
    /// The last gate check's verdict on a waiting session's own turn, (session, let go),
    /// for [`Self::gate_check`] to set [`Session::gate_passed`] ([`Self::check`] reads only).
    gate_mark: Cell<Option<(String, bool)>>,
    /// The decode picker's counts, when it shares this scheduler's slot.
    decode_counts: Option<Arc<DecodeCounts>>,
    /// The last time the state was swept (for the final stats line).
    last_now: Option<Instant>,
    /// Decode-only passes seen per worker, for the audit log's sampling.
    audit_decode_seen: BTreeMap<WorkerWithDpRank, u64>,
    /// A worker has sent the optional per-pass FPM detail.
    saw_pass_detail: bool,
    /// `admission.rotation_admission`: each gated tier's seat turnover while
    /// backlogged, its rotation as the latest sweep measured it, the families the gate
    /// admitted since that sweep, and the tier's recent member return gaps (sorted at use).
    rotation_meters: BTreeMap<String, TurnoverMeter>,
    rotation: BTreeMap<String, TierRotation>,
    /// Sessions whose idle seat was ended: members of their tier's rotation until they return or
    /// their lease ends. Checked at each sweep ([`Self::step_rotation`]).
    idle_ended_members: BTreeSet<String>,
    rotation_admitted: BTreeMap<String, f64>,
    /// New families in line whose wait was forecast, by root id, with their tier.
    expected: BTreeMap<String, (String, Expected)>,
    /// Per gated tier, how wrong the recent forecasts were.
    wait_errors: BTreeMap<String, WaitErrors>,
    return_gaps: BTreeMap<String, VecDeque<f64>>,
    /// Live rotation metrics, when the router exports plugin metrics.
    pub rotation_export: Option<Arc<RotationExport>>,
}

/// Why a session's booked context shrank ([`State::context_to_book`]).
const SHRINK_HINT: &str = "hint";

const SHRINK_HALVED: &str = "halved";

pub const SHRINK_REASONS: [&str; 2] = [SHRINK_HINT, SHRINK_HALVED];

impl State {
    pub fn new(
        config: Arc<SessionSchedulerConfig>,
        pool: Arc<dyn PoolView>,
        epoch: Instant,
    ) -> Self {
        let cb = &config.admission.checks.compute_budget;
        let forecast = cb
            .step_table
            .clone()
            .map(|table| Forecast::new(table, cb.queue_model.clone()));
        let mut table = SessionTable::new(MAX_SESSIONS);
        table.set_pass_rule(PassRule::from_config(&config));
        Self {
            table,
            turns: IdMap::default(),
            max_turns: MAX_TURNS,
            turn_table_warned: false,
            turn_table_full: false,
            turn_scan_empty_at: None,
            forecast,
            steering: Steering::new(&config),
            metrics: Metrics::default(),
            sink: Arc::new(LogSink),
            telemetry: Telemetry::new(
                // Read by nobody: a live router's replaces it.
                &prometheus::Registry::new(),
                &config,
            )
            .expect("the scheduler's metric names and labels are valid"),
            last_report: None,
            kv_drift: None,
            kv_no_dram_since_s: None,
            kv_no_dram_logged_s: None,
            pool,
            backlog: BTreeMap::new(),
            routed: Vec::new(),
            decode: Arc::default(),
            engine_backlog: BTreeMap::new(),
            duty: BTreeMap::new(),
            duty_at_s: None,
            epoch,
            last_sweep: None,
            last_rotate_check: None,
            paces: BTreeMap::new(),
            meter: PrefillMeter::default(),
            at_risk: None,
            seated_at_risk: Vec::new(),
            returning_turns: BTreeMap::new(),
            seat_needs: RefCell::new(BTreeMap::new()),
            tier_meter: PrefillMeter::default(),
            protect: config
                .admission
                .fairness
                .within_tier
                .iter()
                .filter(|(_, w)| w.preset == Preset::Protect)
                .map(|(t, _)| (t.clone(), fairness::ProtectCap::default()))
                .collect(),
            protect_caps: BTreeMap::new(),
            next_protect_s: f64::NEG_INFINITY,
            yield_level: 0.0,
            yield_parts: (0.0, 0.0),
            decode_turn_s: 0.0,
            decode_limits: Default::default(),
            worker_limits: config.filler_class().map(|filler| {
                crate::worker_limits::WorkerLimits::new(
                    filler.to_owned(),
                    config.default_class.clone(),
                )
            }),
            shared_limits: None,
            decode_cap_episode: Cell::new(None),
            yield_at_s: None,
            log: DecisionLog::default(),
            stats: RefCell::new(Stats::default()),
            fit_go: RefCell::new(IdSet::default()),
            gate_mark: Cell::new(None),
            decode_counts: None,
            last_now: None,
            audit_decode_seen: BTreeMap::new(),
            saw_pass_detail: false,
            rotation_meters: BTreeMap::new(),
            rotation: BTreeMap::new(),
            idle_ended_members: BTreeSet::new(),
            rotation_admitted: BTreeMap::new(),
            expected: BTreeMap::new(),
            wait_errors: BTreeMap::new(),
            return_gaps: BTreeMap::new(),
            rotation_export: None,
            config,
        }
    }

    /// Read the decode picker's counts into the fire counters.
    pub fn set_decode_counts(&mut self, counts: Arc<DecodeCounts>) {
        self.decode_counts = Some(counts);
    }

    /// The fairness unit key of session `id`: its family's key.
    fn unit_of(&self, id: &str) -> String {
        self.table
            .get(id)
            .map_or_else(|| id.to_owned(), |s| self.table.family_key(s))
    }

    pub fn secs(&self, at: Instant) -> f64 {
        at.saturating_duration_since(self.epoch).as_secs_f64()
    }

    /// Timed work, at most once per [`SWEEP_EVERY`]: the mutating entry points call it.
    /// Returns whether anything a held turn waits on changed.
    pub fn sweep(&mut self, now: Instant) -> bool {
        if self
            .last_sweep
            .is_some_and(|at| now.saturating_duration_since(at) < SWEEP_EVERY)
        {
            return false;
        }
        self.sweep_now(now)
    }

    /// When the sweep next has timed work: [`SWEEP_EVERY`] after the last sweep while any
    /// session has not ended (idle end, overdue ends, rotation and steering all act on live
    /// sessions), `None` once every session has ended, so a host that drives time can stop.
    pub fn next_sweep_at(&self, now: Instant) -> Option<Instant> {
        self.table
            .has_live()
            .then(|| self.last_sweep.map_or(now, |at| at + SWEEP_EVERY))
    }

    /// Timed work now, whenever the last sweep was: the host's tick calls it. Rotation,
    /// steering and the report keep their own pace. Returns whether anything a held turn waits
    /// on changed.
    pub fn sweep_now(&mut self, now: Instant) -> bool {
        self.last_sweep = Some(now);
        // A head the gate let go turned passable: wake the turns held behind it.
        let mut changed = self.table.advance(now);
        changed |= self.end_idle(now);
        changed |= self.end_overdue(now);
        changed |= self.log_promotions(now);
        changed |= self.rotate(now);
        changed |= self.free_idle_headroom(now);
        changed |= self.yield_idle_seats(now);
        self.step_rotation(now);
        changed |= self.mark_blocked(now);
        self.check_drift(now);
        self.check_dram(now);
        self.step_decode_limits(now);
        changed |= self.step_worker_limits(now);
        self.update_duty(now);
        let now_s = self.secs(now);
        let window = RATE_WINDOW_S;
        self.meter.expire(now_s, window);
        self.tier_meter.expire(now_s, window);
        self.steering.step_guards(now_s);
        changed |= self.refresh_at_risk(now);
        changed |= self.step_yield(now, now_s);
        let protect_moved = self.step_protect(now_s);
        self.stats.get_mut().c.protect_cap_moves += u64::from(protect_moved);
        changed |= protect_moved;
        self.last_now = Some(now);
        self.log_seats(now, now_s);
        self.export_telemetry(now, now_s);
        self.log.flush_all();
        if self
            .last_report
            .is_none_or(|at| now.saturating_duration_since(at) >= REPORT_EVERY)
        {
            self.last_report = Some(now);
            self.sink.report(&self.report(now));
            self.emit_stats(now_s, false);
        }
        changed
    }
}

impl Drop for State {
    /// The final stats line, at the last sweep's time.
    fn drop(&mut self) {
        let at_s = self.last_now.map_or(0.0, |at| self.secs(at));
        self.emit_stats(at_s, true);
    }
}

fn nanos_since(epoch: Instant, at: Instant) -> u64 {
    at.saturating_duration_since(epoch).as_nanos() as u64
}

/// A newer hint replaces an older one; a missing one keeps the older.
fn merge_hints(old: Hints, new: Hints) -> Hints {
    Hints {
        stopping_point: new.stopping_point,
        compacted: new.compacted,
        next_think_s: new.next_think_s.or(old.next_think_s),
        next_turn_tokens: new.next_turn_tokens.or(old.next_turn_tokens),
        osl_tokens: new.osl_tokens.or(old.osl_tokens),
    }
}

#[cfg(test)]
mod tests {
    use super::hbm_resident;

    /// Resident means the worker holding the longest prefix match holds at least half of it in
    /// HBM; ties on match length go to the worker with more on device.
    #[test]
    fn hbm_resident_reads_the_best_matching_worker() {
        assert!(!hbm_resident([]));
        assert!(!hbm_resident([(0.0, 0.0, 0.0)]));
        assert!(hbm_resident([(10.0, 0.0, 0.0)]));
        assert!(hbm_resident([(5.0, 5.0, 0.0)]));
        assert!(!hbm_resident([(4.0, 6.0, 0.0)]));
        assert!(!hbm_resident([(2.0, 0.0, 9.0)]));
        // The longer match lives mostly in DRAM: not resident, even though another worker holds
        // a shorter match on device.
        assert!(!hbm_resident([(10.0, 0.0, 0.0), (2.0, 30.0, 0.0)]));
        assert!(hbm_resident([(4.0, 6.0, 0.0), (10.0, 0.0, 0.0)]));
    }
}
