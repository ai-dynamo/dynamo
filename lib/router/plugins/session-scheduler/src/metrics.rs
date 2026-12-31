// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reporting: on-time share four ways, throughput and goodput, per (tier, class).
//!
//! The unit is the turn or the family (a root session and its sub-agents, keyed as
//! [`crate::session::SessionTable::family_key`]; a session with no sub-agents is a family of one):
//!
//! - **Offered turns** (`offered_turns`): on-time share of every turn sent, clocked from when it
//!   was first sent. A refused turn and its retries are one turn, late if none is served.
//! - **Admitted turns** (`admitted_turns`): on-time share of the turns of admitted families,
//!   clocked from when the turn was sent, or from when its family was let in if that is later. A
//!   family is let in when the gate decides it may go, not when the router sends its turn. A family
//!   moved out by a rotation stays admitted, so its wait to come back counts. A refused turn of an
//!   admitted family is late.
//! - **Offered families** (`offered_families`): share of families whose own offered turns meet
//!   the pair's target.
//! - **Admitted families** (`admitted_families`): share of admitted families whose own admitted
//!   turns meet it.
//! - **Throughput**: output tokens per second, every tier.
//! - **Goodput**: output tokens per second of on-time offered turns, promised pairs only.
//!
//! A pair with no target reports both turn views against its service level and no family views
//! (there is no target to meet).

use std::collections::{BTreeMap, HashMap};
use std::time::Duration;

use dynamo_kv_router::plugins::request_classifier::prometheus::{
    self, CounterVec, Gauge, GaugeVec, HistogramOpts, HistogramVec, Opts, Registry, core::Collector,
};

use crate::config::SessionSchedulerConfig;
use crate::scheduler::Outcome;
use crate::telemetry::{Labels, POLICY_CLASS, TIER};
use tokio::time::Instant;

/// Where the scheduler's reports go. A live router uses [`ExportSink`]; [`LogSink`] only
/// writes log lines.
pub trait MetricsSink: Send + Sync {
    fn report(&self, report: &Report);
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LogSink;

impl MetricsSink for LogSink {
    fn report(&self, report: &Report) {
        for line in report.lines() {
            tracing::info!(target: "session_scheduler::metrics", "{line}");
        }
    }
}

/// Exports each report's run-to-date figures that PromQL cannot derive from the live counters
/// ([`crate::telemetry::Telemetry`]) through the router's plugin metrics handle, and still
/// writes the log lines. Gauges, named `router_plugin_session_scheduler_<metric>` (exported
/// with the host's `dynamo_component_` prefix), labelled by tier and policy class:
///
/// - `session_attainment_ratio{view}`: the family views since the scheduler
///   started. A family's share is judged over all its turns, so there is no per-event
///   counter to window; the turn views are windowed from the turn counters.
/// - `attainment_target_ratio`: the pair's promise, for comparisons in PromQL.
/// - `never_served_families{tier}`: fairness units with a refused turn and no served turn.
/// - The KV drift check: `kv_drift_engine_tokens`, `kv_drift_booked_tokens`,
///   `kv_drift_ratio` and `kv_drift_alarm`. Not exported with a shared pool.
/// - `kv_no_dram`: the seated-context pool reports no DRAM.
/// - `turn_table_usage_ratio`: turns tracked as a share of the turn table's cap.
///
/// A value a report does not have yet (a view with no sessions) is left unset.
pub struct ExportSink {
    labels: Labels,
    session_attainment: GaugeVec,
    target: GaugeVec,
    never_served: GaugeVec,
    /// `None` with a shared pool, where the drift check does not run.
    kv_drift: Option<DriftGauges>,
    kv_no_dram: Gauge,
    turn_table_usage: Gauge,
}

struct DriftGauges {
    engine_used: Gauge,
    booked: Gauge,
    ratio: Gauge,
    alarm: Gauge,
}

/// The prefix of every metric the scheduler exports, after the host's `router_plugin_`.
pub const METRIC_PREFIX: &str = "session_scheduler_";

/// A metric's options, `name` without [`METRIC_PREFIX`].
pub(crate) fn opts(name: &str, help: &str) -> Opts {
    Opts::new(format!("{METRIC_PREFIX}{name}"), help)
}

/// Register `metric` and keep a handle to it.
pub(crate) fn registered<T: Collector + Clone + 'static>(
    metrics: &Registry,
    metric: T,
) -> prometheus::Result<T> {
    metrics.register(Box::new(metric.clone()))?;
    Ok(metric)
}

/// Register a counter, `name` without [`METRIC_PREFIX`].
pub(crate) fn counter(
    metrics: &Registry,
    name: &str,
    help: &str,
    labels: &[&str],
) -> prometheus::Result<CounterVec> {
    registered(metrics, CounterVec::new(opts(name, help), labels)?)
}

/// Register a gauge, `name` without [`METRIC_PREFIX`].
pub(crate) fn gauge(
    metrics: &Registry,
    name: &str,
    help: &str,
    labels: &[&str],
) -> prometheus::Result<GaugeVec> {
    registered(metrics, GaugeVec::new(opts(name, help), labels)?)
}

/// Register a histogram, `name` without [`METRIC_PREFIX`].
pub(crate) fn histogram(
    metrics: &Registry,
    name: &str,
    help: &str,
    labels: &[&str],
    buckets: &[f64],
) -> prometheus::Result<HistogramVec> {
    let opts = HistogramOpts::from(opts(name, help)).buckets(buckets.to_vec());
    registered(metrics, HistogramVec::new(opts, labels)?)
}

/// The label holding the attainment view on the session attainment gauge.
pub const VIEW_LABEL: &str = "view";

impl ExportSink {
    /// Register the gauges on `metrics`, once, when the scheduler is built, and set the
    /// configured pairs' targets (L6).
    pub fn new(
        metrics: &Registry,
        config: &SessionSchedulerConfig,
    ) -> Result<Self, prometheus::Error> {
        let pair = [TIER, POLICY_CLASS];
        let gauge = |name: &str, help: &str, labels: &[&str]| gauge(metrics, name, help, labels);
        let gauge_one =
            |name: &str, help: &str| registered(metrics, Gauge::with_opts(opts(name, help))?);
        let drift_gauges = || -> prometheus::Result<DriftGauges> {
            Ok(DriftGauges {
                engine_used: gauge_one(
                    "kv_drift_engine_tokens",
                    "KV in use in the seated-context pool, as the engines report it to the drift check; not exported with a shared pool",
                )?,
                booked: gauge_one(
                    "kv_drift_booked_tokens",
                    "What the drift check compares it with: the TOTAL booking; not exported with a shared pool",
                )?,
                ratio: gauge_one(
                    "kv_drift_ratio",
                    "(engine KV - booking) / pool KV; positive when the engines hold more; not exported with a shared pool, whose KV the engines do not report",
                )?,
                alarm: gauge_one(
                    "kv_drift_alarm",
                    "1 while the KV drift is past its threshold; not exported with a shared pool, whose KV the engines do not report",
                )?,
            })
        };
        let shared_pool = config.admission.checks.kv_aware.shared_pool.is_some();
        let sink = Self {
            labels: Labels::new(config),
            session_attainment: gauge(
                "session_attainment_ratio",
                "Share of families meeting the pair's target since the scheduler started, by view (offered_families, admitted_families)",
                &[TIER, POLICY_CLASS, VIEW_LABEL],
            )?,
            target: gauge(
                "attainment_target_ratio",
                "The pair's attainment target",
                &pair,
            )?,
            never_served: gauge(
                "never_served_families",
                "Fairness units with a refused turn and no served turn, since the scheduler started",
                &[TIER],
            )?,
            kv_drift: (!shared_pool).then(drift_gauges).transpose()?,
            kv_no_dram: gauge_one(
                "kv_no_dram",
                "1 while the seated-context (TOTAL) pool reports HBM but no DRAM: seats book HBM alone",
            )?,
            turn_table_usage: gauge_one(
                "turn_table_usage_ratio",
                "Turns tracked as a share of the turn table's cap; at 1 new turns are refused",
            )?,
        };
        for (tier, by_class) in &config.admission.targets {
            for (class, target) in by_class {
                sink.target
                    .with_label_values(&[sink.labels.tier(tier), sink.labels.class(class)])
                    .set(*target);
            }
        }
        for tier in sink.labels.tiers() {
            sink.never_served.with_label_values(&[tier]).set(0.0);
        }
        Ok(sink)
    }
}

impl MetricsSink for ExportSink {
    fn report(&self, report: &Report) {
        LogSink.report(report);
        for r in &report.rows {
            let pair = [self.labels.tier(&r.tier), self.labels.class(&r.class)];
            for (name, value) in [
                ("offered_families", r.offered_families),
                ("admitted_families", r.admitted_families),
            ] {
                if let Some(value) = value {
                    self.session_attainment
                        .with_label_values(&[pair[0], pair[1], name])
                        .set(value);
                }
            }
            if let Some(target) = r.target {
                self.target.with_label_values(&pair).set(target);
            }
        }
        for (tier, n) in &report.never_served {
            self.never_served
                .with_label_values(&[self.labels.tier(tier)])
                .set(*n as f64);
        }
        if let (Some(d), Some(gauges)) = (report.kv_drift, &self.kv_drift) {
            gauges.engine_used.set(d.engine_used as f64);
            gauges.booked.set(d.booked as f64);
            gauges.ratio.set(d.drift);
            gauges.alarm.set(f64::from(u8::from(d.alarm)));
        }
        self.kv_no_dram.set(f64::from(u8::from(report.kv_no_dram)));
        if let Some(usage) = report.turn_table_usage {
            self.turn_table_usage.set(usage);
        }
    }
}

/// What [`Metrics::record`] counted: a new offered turn (served with no earlier refusal, or
/// refused for the first time), whether it is new in the admitted view, and a family first seen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Recorded {
    pub new_turn: bool,
    pub new_admitted: bool,
    pub new_unit: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Tally {
    n: u64,
    met: u64,
}

impl Tally {
    fn add(&mut self, met: bool) {
        self.n += 1;
        self.met += u64::from(met);
    }

    fn share(self) -> Option<f64> {
        (self.n > 0).then(|| self.met as f64 / self.n as f64)
    }
}

#[derive(Clone, Debug, Default)]
struct PairStats {
    offered: Tally,
    admitted: Tally,
    refusals: u64,
    output_tokens: u64,
    good_tokens: u64,
    ttft: Mean,
    itl: Mean,
}

#[derive(Clone, Copy, Debug, Default)]
struct Mean {
    n: u64,
    sum: f64,
}

impl Mean {
    fn add(&mut self, v: Option<f64>) {
        if let Some(v) = v {
            self.n += 1;
            self.sum += v;
        }
    }

    fn get(self) -> Option<f64> {
        (self.n > 0).then(|| self.sum / self.n as f64)
    }
}

#[derive(Clone, Debug, Default)]
struct SessionStats {
    tier: String,
    class: String,
    offered: Tally,
    admitted: Tally,
}

/// Seat waits per tier.
#[derive(Clone, Copy, Debug, Default)]
struct Waits {
    seats: u64,
    sum_s: f64,
    max_s: f64,
    place_kept: u64,
}

/// Sessions the per-session views remember; beyond it the oldest are dropped (the turn views
/// are unaffected). Also the refused turns that may still be served by a retry; beyond it the
/// oldest count as missed for good.
const MAX_SESSIONS: usize = 500_000;

/// A refused turn not (yet) served.
#[derive(Clone, Debug)]
struct Pending {
    tier: String,
    class: String,
    unit: String,
    /// Its family was let in, so the turn is late in the admitted views too.
    admitted: bool,
}

/// A turn in the system with no first token yet.
#[derive(Clone, Debug)]
pub struct Unfinished {
    pub session: String,
    /// The start of its offered clock ([`Outcome::first_offer_ns`]).
    pub first_offer_ns: u64,
    pub unit: String,
    pub tier: String,
    pub class: String,
    /// Past its TTFT target on the offered and on the admitted clock.
    pub offered_late: bool,
    pub admitted_late: bool,
    pub sessionless: bool,
}

/// A turn refused at the door, whose session keeps no place.
#[derive(Clone, Debug)]
struct EarlyRefusal {
    /// The first refusal: when its offered clock started.
    at: Instant,
    turn_id: Option<String>,
    tier: String,
    /// Its family.
    unit: String,
    /// The latest refusal, and how long after the one before it came.
    last: Instant,
    gap: Duration,
}

impl EarlyRefusal {
    /// Whether its client still seems to retry: the next try is not overdue by
    /// [`RETRY_GAPS`] of its own gaps.
    fn retrying(&self, now: Instant) -> bool {
        let wait = (self.gap * RETRY_GAPS).clamp(RETRY_WAIT_MIN, RETRY_WAIT_MAX);
        now.saturating_duration_since(self.last) <= wait
    }
}

/// A refused client that has not retried for this many times its latest gap has given up, but not
/// before [`RETRY_WAIT_MIN`] and always after [`RETRY_WAIT_MAX`].
const RETRY_GAPS: u32 = 3;
const RETRY_WAIT_MIN: Duration = Duration::from_secs(120);
const RETRY_WAIT_MAX: Duration = Duration::from_secs(600);

/// A family refused at the door whose client still retries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RefusedFamily<'a> {
    pub unit: &'a str,
    pub tier: &'a str,
    /// Its earliest turn's first refusal.
    pub since: Instant,
}

#[derive(Debug, Default)]
pub struct Metrics {
    pairs: BTreeMap<(String, String), PairStats>,
    /// Refused turns by (session, first offer), until a retry of them is served.
    pending: HashMap<(String, u64), Pending>,
    /// Keys of `pending`, oldest first. A key stays here after its turn is served.
    pending_order: std::collections::VecDeque<(String, u64)>,
    /// Per fairness unit (family or session).
    sessions: HashMap<String, SessionStats>,
    session_order: std::collections::VecDeque<String>,
    waits: BTreeMap<String, Waits>,
    /// By session, until one of its turns is served; and the sessions, oldest first.
    early: HashMap<String, EarlyRefusal>,
    early_order: std::collections::VecDeque<String>,
    start_s: Option<f64>,
}

/// One (tier, class) row of a report.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub tier: String,
    pub class: String,
    pub target: Option<f64>,
    pub offered_turns: Option<f64>,
    pub admitted_turns: Option<f64>,
    pub offered_families: Option<f64>,
    pub admitted_families: Option<f64>,
    pub turns: u64,
    pub sessions: u64,
    pub refusals: u64,
    pub throughput_tok_s: f64,
    pub goodput_tok_s: f64,
    pub seats_now: u64,
    pub wait_for_seat_mean_s: Option<f64>,
    pub wait_for_seat_max_s: f64,
    pub retry_place_kept: u64,
    /// Mean TTFT from the first offer and mean ITL of served turns.
    pub ttft_mean_s: Option<f64>,
    pub itl_mean_s: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    pub at_s: f64,
    pub rows: Vec<Row>,
    pub throughput_tok_s: f64,
    pub goodput_tok_s: f64,
    /// The latest drift check, when the pool reports KV use and is not shared.
    pub kv_drift: Option<KvDrift>,
    /// The seated-context (TOTAL) pool reports HBM but no DRAM: seats book HBM alone.
    pub kv_no_dram: bool,
    /// Turns tracked as a share of the turn table's cap; `None` outside the scheduler.
    pub turn_table_usage: Option<f64>,
    /// Per tier, fairness units with a refused turn and no served turn.
    pub never_served: BTreeMap<String, u64>,
}

/// Engine-reported KV use against the plugin's TOTAL booking, tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KvDrift {
    /// HBM plus DRAM in use, as the TOTAL pool's engines report it (prefill in disagg).
    pub engine_used: u64,
    /// The TOTAL booking (the plugin's own projection; seats are booked on it).
    pub booked: u64,
    /// `(engine_used - booked) / (HBM + DRAM)`: positive when the engines hold more.
    pub drift: f64,
    /// Past the drift check's threshold.
    pub alarm: bool,
}

fn fmt(v: Option<f64>) -> String {
    v.map_or_else(|| "na".to_owned(), |x| format!("{x:.4}"))
}

impl Report {
    pub fn lines(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .rows
            .iter()
            .map(|r| {
                let mut f = vec![
                    format!("t={:.0}", self.at_s),
                    format!("tier={}", r.tier),
                    format!("class={}", r.class),
                    format!("target={}", fmt(r.target)),
                ];
                for (name, x) in [
                    ("offered_turns", r.offered_turns),
                    ("admitted_turns", r.admitted_turns),
                    ("offered_families", r.offered_families),
                    ("admitted_families", r.admitted_families),
                ] {
                    f.push(format!("{name}={}", fmt(x)));
                }
                f.push(format!("turns={} sessions={}", r.turns, r.sessions));
                f.push(format!("ttft_mean_s={}", fmt(r.ttft_mean_s)));
                f.push(format!("itl_mean_s={}", fmt(r.itl_mean_s)));
                f.push(format!("refusals={}", r.refusals));
                f.push(format!("seats={}", r.seats_now));
                f.push(format!(
                    "wait_for_seat_mean_s={} wait_for_seat_max_s={:.1}",
                    fmt(r.wait_for_seat_mean_s),
                    r.wait_for_seat_max_s
                ));
                f.push(format!("retry_place_kept={}", r.retry_place_kept));
                f.push(format!(
                    "throughput_tok_s={:.1} goodput_tok_s={:.1}",
                    r.throughput_tok_s, r.goodput_tok_s
                ));
                f.join(" ")
            })
            .collect();
        out.push(format!(
            "t={:.0} total throughput_tok_s={:.1} goodput_tok_s={:.1}",
            self.at_s, self.throughput_tok_s, self.goodput_tok_s
        ));
        if let Some(d) = self.kv_drift {
            out.push(format!(
                "t={:.0} kv engine_used={} booked={} drift={:.4} alarm={}",
                self.at_s, d.engine_used, d.booked, d.drift, d.alarm
            ));
        }
        out
    }

    pub fn row(&self, tier: &str, class: &str) -> Option<&Row> {
        self.rows
            .iter()
            .find(|r| r.tier == tier && r.class == class)
    }
}

impl Metrics {
    /// Record a finished or refused attempt of a turn. `promised`: its pair has a target. A
    /// refused attempt only counts as a 429 until the turn is settled: served by a retry (then
    /// it is that one turn), or never (then it is one missed turn).
    pub fn record(&mut self, o: &Outcome, promised: bool) -> Recorded {
        self.start_s.get_or_insert(o.at_s);
        let key = (o.session.clone(), o.first_offer_ns);
        let new_unit = !o.sessionless && !self.sessions.contains_key(&o.unit);
        if !o.served {
            self.pairs
                .entry((o.tier.clone(), o.class.clone()))
                .or_default()
                .refusals += 1;
            if !o.sessionless {
                self.note_session(o);
            }
            let admitted = o.admitted_on_time.is_some();
            let was = self.pending.get_mut(&key);
            let new_turn = was.is_none();
            let new_admitted = admitted && !was.as_ref().is_some_and(|p| p.admitted);
            if let Some(p) = was {
                p.admitted |= admitted;
            } else {
                self.pending_order.push_back(key.clone());
                let (tier, class) = (o.tier.clone(), o.class.clone());
                let unit = o.unit.clone();
                let turn = Pending {
                    tier,
                    class,
                    unit,
                    admitted,
                };
                self.pending.insert(key, turn);
                self.settle_oldest(MAX_SESSIONS);
            }
            return Recorded {
                new_turn,
                new_admitted,
                new_unit,
            };
        }
        self.early.remove(&o.session);
        let was = self.pending.remove(&key);
        let recorded = Recorded {
            new_turn: was.is_none(),
            new_admitted: o.admitted_on_time.is_some() && !was.is_some_and(|p| p.admitted),
            new_unit,
        };
        let p = self
            .pairs
            .entry((o.tier.clone(), o.class.clone()))
            .or_default();
        p.offered.add(o.offered_on_time);
        if let Some(met) = o.admitted_on_time {
            p.admitted.add(met);
        }
        p.output_tokens += o.output_tokens;
        p.ttft.add(o.ttft_s);
        p.itl.add(o.itl_s);
        if promised && o.offered_on_time {
            p.good_tokens += o.output_tokens;
        }
        // A sessionless request's one-request session is not a session: the turn views
        // count it, the family views and `sessions` do not.
        if o.sessionless {
            return recorded;
        }
        let s = self.note_session(o);
        s.offered.add(o.offered_on_time);
        if let Some(met) = o.admitted_on_time {
            s.admitted.add(met);
        }
        recorded
    }

    /// A turn of `session` was refused at `at` with no place kept. Returns when it was first
    /// offered: at the turn's first such refusal. A retry names the same turn id, or none. `unit`:
    /// its family.
    pub fn refused_early(
        &mut self,
        session: &str,
        turn_id: Option<&str>,
        at: Instant,
        tier: &str,
        unit: &str,
    ) -> Instant {
        if let Some(first) = self.offered_at(session, turn_id) {
            if let Some(e) = self.early.get_mut(session) {
                e.gap = at.saturating_duration_since(e.last);
                e.last = at;
            }
            return first;
        }
        let new = EarlyRefusal {
            at,
            turn_id: turn_id.map(str::to_owned),
            tier: tier.to_owned(),
            unit: unit.to_owned(),
            last: at,
            gap: Duration::ZERO,
        };
        if self.early.insert(session.to_owned(), new).is_none() {
            self.early_order.push_back(session.to_owned());
        }
        while self.early_order.len() > MAX_SESSIONS {
            if let Some(old) = self.early_order.pop_front() {
                self.early.remove(&old);
            }
        }
        at
    }

    /// When the turn was first offered, if it was refused early before.
    pub fn offered_at(&self, session: &str, turn_id: Option<&str>) -> Option<Instant> {
        let e = self.early.get(session)?;
        let other = matches!((&e.turn_id, turn_id), (Some(a), Some(b)) if a != b);
        (!other).then_some(e.at)
    }

    /// The families refused at the door whose clients still retry, one entry each.
    pub fn refused_families(&self, now: Instant) -> Vec<RefusedFamily<'_>> {
        let mut by: HashMap<&str, RefusedFamily<'_>> = HashMap::new();
        for e in self.early.values().filter(|e| e.retrying(now)) {
            let f = by.entry(&e.unit).or_insert(RefusedFamily {
                unit: &e.unit,
                tier: &e.tier,
                since: e.at,
            });
            f.since = f.since.min(e.at);
        }
        by.into_values().collect()
    }

    /// Keep at most `max` refused turns waiting for a retry: the oldest become missed turns.
    fn settle_oldest(&mut self, max: usize) {
        while self.pending_order.len() > max {
            let Some(key) = self.pending_order.pop_front() else {
                return;
            };
            let Some(turn) = self.pending.remove(&key) else {
                continue;
            };
            let pair = self.pairs.entry((turn.tier, turn.class)).or_default();
            pair.offered.add(false);
            let mut unit = self.sessions.get_mut(&turn.unit);
            if let Some(s) = &mut unit {
                s.offered.add(false);
            }
            if turn.admitted {
                pair.admitted.add(false);
                if let Some(s) = unit {
                    s.admitted.add(false);
                }
            }
        }
    }

    /// The per-unit stats of `o`'s fairness unit (its family).
    fn note_session(&mut self, o: &Outcome) -> &mut SessionStats {
        if !self.sessions.contains_key(&o.unit) {
            if self.sessions.len() >= MAX_SESSIONS
                && let Some(old) = self.session_order.pop_front()
            {
                self.sessions.remove(&old);
            }
            self.session_order.push_back(o.unit.clone());
        }
        self.sessions
            .entry(o.unit.clone())
            .or_insert_with(|| SessionStats {
                tier: o.tier.clone(),
                class: o.class.clone(),
                ..SessionStats::default()
            })
    }

    /// A session seated after waiting `waited_s`; `place_kept` when a retry kept its place.
    pub fn record_seat(&mut self, tier: &str, at_s: f64, waited_s: f64, place_kept: bool) {
        self.start_s.get_or_insert(at_s);
        let w = self.waits.entry(tier.to_owned()).or_default();
        w.seats += 1;
        w.sum_s += waited_s;
        w.max_s = w.max_s.max(waited_s);
        w.place_kept += u64::from(place_kept);
    }

    pub fn report(
        &self,
        config: &SessionSchedulerConfig,
        at_s: f64,
        seats: &dyn Fn(&str) -> u64,
        unfinished: &[Unfinished],
    ) -> Report {
        let elapsed = (at_s - self.start_s.unwrap_or(at_s)).max(1e-9);
        // A refused turn never served is a late one, per pair and per family: offered, and
        // admitted when its family was let in.
        let mut pairs = self.pairs.clone();
        let mut missed: HashMap<&str, (u64, u64)> = HashMap::new();
        for turn in self.pending.values() {
            let pair = pairs
                .entry((turn.tier.clone(), turn.class.clone()))
                .or_default();
            let missed = missed.entry(turn.unit.as_str()).or_default();
            pair.offered.add(false);
            missed.0 += 1;
            if turn.admitted {
                pair.admitted.add(false);
                missed.1 += 1;
            }
        }
        // A turn past its target with no first token is late already. One refused before is
        // counted above.
        for t in unfinished {
            let key = (t.session.clone(), t.first_offer_ns);
            let was = self.pending.get(&key);
            let offered = t.offered_late && was.is_none();
            let admitted = t.admitted_late && !was.is_some_and(|p| p.admitted);
            if !offered && !admitted {
                continue;
            }
            let pair = pairs.entry((t.tier.clone(), t.class.clone())).or_default();
            let mut unit = (0, 0);
            if offered {
                pair.offered.add(false);
                unit.0 = 1;
            }
            if admitted {
                pair.admitted.add(false);
                unit.1 = 1;
            }
            if !t.sessionless {
                let missed = missed.entry(t.unit.as_str()).or_default();
                *missed = (missed.0 + unit.0, missed.1 + unit.1);
            }
        }
        let mut rows = Vec::new();
        for ((tier, class), p) in &pairs {
            let target = config.target(tier, class);
            let mut offered_families = Tally::default();
            let mut admitted_families = Tally::default();
            let mut sessions = 0;
            for (id, s) in self
                .sessions
                .iter()
                .filter(|(_, s)| s.tier == *tier && s.class == *class)
            {
                sessions += 1;
                let (mut offered, mut admitted) = (s.offered, s.admitted);
                let (late, late_admitted) = missed.get(id.as_str()).copied().unwrap_or_default();
                offered.n += late;
                admitted.n += late_admitted;
                if let Some(t) = target {
                    if let Some(a) = offered.share() {
                        offered_families.add(a >= t);
                    }
                    if let Some(a) = admitted.share() {
                        admitted_families.add(a >= t);
                    }
                }
            }
            let w = self.waits.get(tier).copied().unwrap_or_default();
            rows.push(Row {
                tier: tier.clone(),
                class: class.clone(),
                target,
                offered_turns: p.offered.share(),
                admitted_turns: p.admitted.share(),
                offered_families: offered_families.share(),
                admitted_families: admitted_families.share(),
                turns: p.offered.n,
                sessions,
                refusals: p.refusals,
                throughput_tok_s: p.output_tokens as f64 / elapsed,
                goodput_tok_s: p.good_tokens as f64 / elapsed,
                seats_now: seats(tier),
                wait_for_seat_mean_s: (w.seats > 0).then(|| w.sum_s / w.seats as f64),
                wait_for_seat_max_s: w.max_s,
                retry_place_kept: w.place_kept,
                ttft_mean_s: p.ttft.get(),
                itl_mean_s: p.itl.get(),
            });
        }
        // Units with a refused turn still pending and no served turn.
        let mut never_served: BTreeMap<String, u64> = BTreeMap::new();
        let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
        for Pending { tier, unit, .. } in self.pending.values() {
            let served = self.sessions.get(unit).is_some_and(|s| s.offered.n > 0);
            if !served && seen.insert(unit.as_str()) {
                *never_served.entry(tier.clone()).or_default() += 1;
            }
        }
        Report {
            at_s,
            throughput_tok_s: rows.iter().map(|r| r.throughput_tok_s).sum(),
            goodput_tok_s: rows.iter().map(|r| r.goodput_tok_s).sum(),
            rows,
            kv_drift: None,
            kv_no_dram: false,
            turn_table_usage: None,
            never_served,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::telemetry::UNKNOWN;

    /// The series of metric `name` (without [`METRIC_PREFIX`]) on `registry`: the value of each
    /// set of labels, for a histogram the sum of what it observed.
    pub(crate) fn series(
        registry: &Registry,
        name: &str,
    ) -> BTreeMap<BTreeMap<String, String>, f64> {
        let name = format!("{METRIC_PREFIX}{name}");
        let families = registry.gather();
        let Some(family) = families.iter().find(|family| family.name() == name) else {
            return BTreeMap::new();
        };
        let value = |metric: &prometheus::proto::Metric| match family.get_field_type() {
            prometheus::proto::MetricType::COUNTER => metric.get_counter().value(),
            prometheus::proto::MetricType::HISTOGRAM => metric.get_histogram().get_sample_sum(),
            _ => metric.get_gauge().value(),
        };
        let labels = |metric: &prometheus::proto::Metric| {
            let pairs = metric.get_label().iter();
            pairs
                .map(|label| (label.name().to_owned(), label.value().to_owned()))
                .collect()
        };
        let metrics = family.get_metric().iter();
        metrics
            .map(|metric| (labels(metric), value(metric)))
            .collect()
    }

    /// Labels as [`series`] returns them.
    pub(crate) fn labels(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        let owned = |(name, value): &(&str, &str)| ((*name).to_owned(), (*value).to_owned());
        pairs.iter().map(owned).collect()
    }

    /// With a shared pool the drift check does not run, so its gauges are not there: a gauge
    /// left at 0 would read as "no drift".
    #[test]
    fn a_shared_pool_exports_no_drift_gauges() {
        for shared in [false, true] {
            let mut config = m1();
            config.admission.checks.kv_aware.shared_pool =
                shared.then_some(crate::config::SharedPool {
                    capacity_tokens: 1_000_000,
                    load_tokens_per_s: 50_000.0,
                });
            let metrics = Registry::new();
            let _sink = ExportSink::new(&metrics, &config).unwrap();
            for m in [
                "kv_drift_engine_tokens",
                "kv_drift_booked_tokens",
                "kv_drift_ratio",
                "kv_drift_alarm",
            ] {
                assert_eq!(series(&metrics, m).is_empty(), shared, "{m}");
            }
            assert_eq!(series(&metrics, "kv_no_dram").len(), 1);
        }
    }

    /// The run-to-date gauges, labelled (tier, policy_class) and by view for the session
    /// views, with unset values left out, the report's views honoured and an unknown class
    /// folded into `unknown` (L3).
    #[test]
    fn export_sink_sets_session_views_targets_and_kv() {
        let metrics = Registry::new();
        let sink = ExportSink::new(&metrics, &m1()).unwrap();
        let pair = labels(&[(TIER, "gold"), (POLICY_CLASS, "standard")]);
        assert_eq!(
            series(&metrics, "attainment_target_ratio").get(&pair),
            Some(&0.9),
            "targets are set at startup from the policy"
        );
        let row = |class: &str| Row {
            tier: "gold".to_owned(),
            class: class.to_owned(),
            target: Some(0.9),
            offered_turns: Some(0.95),
            admitted_turns: None,
            offered_families: Some(0.8),
            admitted_families: None,
            turns: 20,
            sessions: 4,
            refusals: 1,
            throughput_tok_s: 12.0,
            goodput_tok_s: 10.0,
            seats_now: 3,
            wait_for_seat_mean_s: None,
            wait_for_seat_max_s: 0.0,
            retry_place_kept: 1,
            ttft_mean_s: Some(1.5),
            itl_mean_s: Some(0.03),
        };
        let report = Report {
            at_s: 60.0,
            rows: vec![row("standard"), row("made-up")],
            throughput_tok_s: 12.0,
            goodput_tok_s: 10.0,
            kv_drift: Some(KvDrift {
                engine_used: 900,
                booked: 500,
                drift: 0.25,
                alarm: true,
            }),
            kv_no_dram: true,
            turn_table_usage: Some(0.5),
            never_served: [("gold".to_owned(), 2)].into(),
        };
        sink.report(&report);
        for (m, v) in [
            ("kv_drift_engine_tokens", 900.0),
            ("kv_drift_booked_tokens", 500.0),
            ("kv_drift_ratio", 0.25),
            ("kv_drift_alarm", 1.0),
            ("kv_no_dram", 1.0),
            // C12: the turn table's size against its cap.
            ("turn_table_usage_ratio", 0.5),
        ] {
            assert_eq!(series(&metrics, m), [(labels(&[]), v)].into(), "{m}");
        }
        let view = |class: &str| {
            labels(&[
                (TIER, "gold"),
                (POLICY_CLASS, class),
                (VIEW_LABEL, "offered_families"),
            ])
        };
        assert_eq!(
            series(&metrics, "session_attainment_ratio"),
            [(view("standard"), 0.8), (view(UNKNOWN), 0.8)].into(),
            "admitted_families has no value; the unknown class is folded"
        );
        assert_eq!(
            series(&metrics, "never_served_families").get(&labels(&[(TIER, "gold")])),
            Some(&2.0)
        );
    }

    use crate::config::tests::m1;

    /// A served turn (on time or not, from its first offer `first`) or a refused attempt.
    fn outcome(
        session: &str,
        tier: &str,
        class: &str,
        first: u64,
        served: Option<bool>,
        tokens: u64,
    ) -> Outcome {
        Outcome {
            session: session.into(),
            unit: session.into(),
            tier: tier.into(),
            class: class.into(),
            at_s: first as f64,
            served: served.is_some(),
            offered_on_time: served == Some(true),
            admitted_on_time: served,
            output_tokens: tokens,
            first_offer_ns: first * 1_000_000_000,
            ttft_s: served.map(|_| 2.0),
            itl_s: served.map(|_| 0.03),
            sessionless: false,
            wait_between_s: None,
        }
    }

    /// A turn with no first token is late once it is past its target, on each clock; a turn
    /// refused before is not counted twice.
    #[test]
    fn a_turn_past_its_target_with_no_first_token_is_late() {
        let c = m1();
        let mut m = Metrics::default();
        for (n, id) in ["a", "b"].iter().enumerate() {
            m.record(
                &outcome(id, "gold", "standard", n as u64, Some(true), 10),
                true,
            );
        }
        m.record(&outcome("r", "gold", "standard", 2, None, 0), true);
        let waiting = |id: &str, n: u64, offered_late, admitted_late| Unfinished {
            session: id.into(),
            first_offer_ns: outcome(id, "gold", "standard", n, None, 0).first_offer_ns,
            unit: id.into(),
            tier: "gold".into(),
            class: "standard".into(),
            offered_late,
            admitted_late,
            sessionless: false,
        };
        let views = |open: &[Unfinished]| {
            let r = m.report(&c, 20.0, &|_| 0, open);
            let g = r.row("gold", "standard").unwrap();
            (
                g.offered_turns.unwrap(),
                g.admitted_turns.unwrap(),
                g.admitted_families,
            )
        };
        assert_eq!(
            views(&[waiting("a", 5, false, false)]),
            (2.0 / 3.0, 1.0, Some(1.0))
        );
        // Late to the user, but its family was not let in long ago.
        assert_eq!(
            views(&[waiting("a", 5, true, false)]),
            (0.5, 1.0, Some(1.0))
        );
        assert_eq!(
            views(&[waiting("a", 5, true, true)]),
            (0.5, 2.0 / 3.0, Some(0.5))
        );
        // The retry of the refused turn, waiting again.
        assert_eq!(
            views(&[waiting("r", 2, true, false)]),
            (2.0 / 3.0, 1.0, Some(1.0))
        );
    }

    /// Early refusals of one turn are one offered turn, clocked from the first, until a turn of
    /// its session is served; another turn id is another turn.
    #[test]
    fn early_refusals_of_one_turn_keep_its_first_offer() {
        let mut m = Metrics::default();
        let at = |s| Instant::now() + std::time::Duration::from_secs(s);
        let (t0, t1, t2) = (at(0), at(10), at(20));
        assert_eq!(m.refused_early("a", None, t0, "gold", "a"), t0);
        assert_eq!(m.refused_early("a", None, t1, "gold", "a"), t0);
        assert_eq!(m.offered_at("a", Some("x")), Some(t0));
        m.record(&outcome("a", "gold", "standard", 0, Some(true), 10), true);
        assert_eq!(m.offered_at("a", None), None);
        assert_eq!(m.refused_early("a", Some("x"), t1, "gold", "a"), t1);
        assert_eq!(m.refused_early("a", Some("y"), t2, "gold", "a"), t2);
        assert_eq!(
            m.early_order.len(),
            2,
            "one entry a refused session, and the served one"
        );
    }

    /// A refused family counts while its client retries: for three of its own gaps after the last
    /// try, 2 to 10 minutes. Its members' turns are one family, from the first refusal.
    #[test]
    fn a_refused_family_counts_until_its_client_stops_retrying() {
        let start = Instant::now();
        let at = |s| start + Duration::from_secs(s);
        for (gap, gone_after) in [(10, 120), (100, 300), (400, 600)] {
            let mut m = Metrics::default();
            m.refused_early("a", None, at(0), "gold", "a");
            assert_eq!(m.refused_families(at(120)).len(), 1, "one try yet");
            assert_eq!(m.refused_families(at(121)).len(), 0);
            m.refused_early("a:s1", None, at(5), "gold", "a");
            m.refused_early("a", None, at(gap), "gold", "a");
            let last = gap + gone_after;
            let seen = m.refused_families(at(last));
            let family = RefusedFamily {
                unit: "a",
                tier: "gold",
                since: at(0),
            };
            assert_eq!(seen, [family], "retried after {gap} s");
            assert!(m.refused_families(at(last + 1)).is_empty(), "{gap}");
        }
    }

    #[test]
    fn the_report_line_shows_every_view_and_metric() {
        let c = m1();
        let mut m = Metrics::default();
        m.record(&outcome("a", "gold", "standard", 0, Some(true), 10), true);
        m.record(&outcome("b", "gold", "standard", 1, None, 0), true);
        let all = m.report(&c, 60.0, &|_| 1, &[]).lines().join("\n");
        for k in [
            "offered_turns=",
            "admitted_families=",
            "ttft_mean_s=2.0000",
            "itl_mean_s=0.0300",
            "refusals=1",
            "seats=1",
            "wait_for_seat_mean_s=",
            "retry_place_kept=",
            "throughput_tok_s=",
        ] {
            assert!(all.contains(k), "{k} in {all}");
        }
    }

    /// Refused turns are kept for a retry up to a limit. Past it the oldest is a missed turn for
    /// good, which changes no reported share.
    #[test]
    fn refused_turns_past_the_limit_settle_as_missed() {
        let c = m1();
        let mut m = Metrics::default();
        for i in 0..4 {
            m.record(&outcome("a", "gold", "standard", i, None, 0), true);
        }
        // Turn 0 is served by its retry, so only three are still open.
        m.record(&outcome("a", "gold", "standard", 0, Some(true), 100), true);
        let before = m.report(&c, 20.0, &|_| 1, &[]);
        m.settle_oldest(1);
        assert_eq!(m.pending.len(), 1);
        assert_eq!(m.pending_order.len(), 1);
        let after = m.report(&c, 20.0, &|_| 1, &[]);
        assert_eq!(after, before);
        assert_eq!(after.row("gold", "standard").unwrap().turns, 4);
    }

    #[test]
    fn four_views_throughput_and_goodput_as_the_scorer_counts_them() {
        let c = m1();
        let mut m = Metrics::default();
        // Gold session a: 10 turns served, 9 on time.
        for i in 0..10 {
            m.record(
                &outcome("a", "gold", "standard", i, Some(i != 0), 100),
                true,
            );
        }
        // Gold session b: its first turn refused twice, then its retry served late: one turn.
        m.record(&outcome("b", "gold", "standard", 10, None, 0), true);
        m.record(&outcome("b", "gold", "standard", 10, None, 0), true);
        m.record(
            &outcome("b", "gold", "standard", 10, Some(false), 100),
            true,
        );
        // Its second turn served late.
        m.record(
            &outcome("b", "gold", "standard", 20, Some(false), 100),
            true,
        );
        // Gold session c: refused once and never served: one missed offered turn.
        m.record(&outcome("c", "gold", "standard", 15, None, 0), true);
        // Bronze: no promise.
        m.record(
            &outcome("z", "bronze", "best_effort", 0, Some(true), 1000),
            false,
        );
        m.record_seat("gold", 0.0, 30.0, false);
        m.record_seat("gold", 0.0, 90.0, true);
        let r = m.report(&c, 20.0, &|t| u64::from(t == "gold"), &[]);
        let g = r.row("gold", "standard").unwrap();
        assert_eq!(g.target, Some(0.9));
        assert_eq!(g.turns, 13, "a 10, b 2 (refusals and retry one turn), c 1");
        assert!((g.offered_turns.unwrap() - 9.0 / 13.0).abs() < 1e-12);
        assert!(
            (g.admitted_turns.unwrap() - 9.0 / 12.0).abs() < 1e-12,
            "served turns, clocked from the first offer"
        );
        assert_eq!(
            g.offered_families,
            Some(1.0 / 3.0),
            "a at .9 meets; b and c do not"
        );
        assert_eq!(g.admitted_families, Some(0.5), "a meets, b does not");
        assert_eq!(g.refusals, 3);
        assert_eq!(g.sessions, 3);
        assert_eq!(g.wait_for_seat_max_s, 90.0);
        assert_eq!(g.retry_place_kept, 1);
        assert!((g.throughput_tok_s - 1200.0 / 20.0).abs() < 1e-9);
        assert!((g.goodput_tok_s - 900.0 / 20.0).abs() < 1e-9);
        let b = r.row("bronze", "best_effort").unwrap();
        assert_eq!(b.target, None);
        assert_eq!(b.offered_families, None);
        assert_eq!(b.goodput_tok_s, 0.0, "bronze counts in throughput only");
        assert!((r.throughput_tok_s - 2200.0 / 20.0).abs() < 1e-9);
    }
}
