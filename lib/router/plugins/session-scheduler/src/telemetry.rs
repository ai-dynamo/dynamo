// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live metrics: counters and histograms recorded as things happen, and gauges of the
//! scheduler's current state, so Prometheus can window any of them.
//!
//! Every name is exported as `dynamo_component_router_plugin_session_scheduler_<name>`. The
//! rules of `.ai/metrics-guidelines.md` hold:
//!
//! - Labels take bounded values only (L1, L2): `tier` is a configured tier, `policy_class` a
//!   policy class of the router policy, anything else `unknown` ([`Labels`]); reasons, events
//!   and stops are fixed names from the code. No tenant, session or family id is a label: the
//!   decision logs carry those.
//! - Counters end in `_total` and are charted with `rate()` or `increase()`; gauges are
//!   current state only; units are `seconds`, `tokens` or `ratio` (N2-N4). Anything PromQL
//!   can derive from these (attainment over a window, means, throughput) is not exported
//!   again.
//! - Series for the configured tiers and classes are created at startup (L6).
//!
//! These are the router's view: the TTFT and wait clocks start at the turn's first offer to the
//! router, and the router sees only the turns that reach it. A client-side scorer (`m1score`)
//! also counts demand the client never sent while blocked, so its offered view can be lower.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use dynamo_kv_router::plugins::request_classifier::prometheus::{
    self, Counter, CounterVec, Gauge, GaugeVec, HistogramVec, Registry,
};
use serde::Serialize;

use crate::config::SessionSchedulerConfig;
use crate::metrics::{self, Recorded};
use crate::scheduler::Outcome;
use crate::stats::{Counters, HOLD_REASONS, TURN_HOLD_REASONS};

/// The label value for a tier or class the configuration does not name (L3).
pub const UNKNOWN: &str = "unknown";

/// Label names.
pub const TIER: &str = "tier";
pub const POLICY_CLASS: &str = "policy_class";
pub const REASON_LABEL: &str = "reason";
pub const EVENT_LABEL: &str = "event";
pub const STOP_LABEL: &str = "stop";
pub const STATE_LABEL: &str = "state";
pub const SCOPE_LABEL: &str = "scope";

/// `decode_turns{state}`: on a worker tiers share, or on one set aside for the class that gives
/// way.
pub const SHARED: &str = "shared";
pub const SET_ASIDE: &str = "set_aside";
/// `kv_budget_tokens{state}`: for turns in flight (decode GPU KV), and for seated families.
pub const HOT: &str = "hot";
pub const TOTAL: &str = "total";
/// `waits_over_limit_total{state}`.
const FOR_SEAT: &str = "for_seat";
const BETWEEN_TURNS: &str = "between_turns";
/// `unfinished_turns{state}`: not yet past the TTFT target, and past it.
const UNFINISHED: [&str; 2] = ["on_time", "late"];
/// The `wait_limit` refusal reason.
pub const WAIT_LIMIT: &str = "wait_limit";

/// Refusal reasons (`refusals_total{reason}`). `wait_limit`: a waiting turn refused at its
/// tier's wait limit.
pub const REFUSAL_REASONS: [&str; 1] = [WAIT_LIMIT];

/// `refusals_total{reason}` of a family the rotation gate refuses at once with a 429
/// `no_capacity`. Its series exist only for the tiers `rotation_admission` lists.
pub const NO_CAPACITY: &str = "no_capacity";

/// Histogram buckets (L7: about 10 each, plus an edge at each configured threshold, which is
/// what a dashboard or alert compares with).
const TTFT_BUCKETS_S: [f64; 12] = [
    0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0,
];
const ITL_BUCKETS_S: [f64; 10] = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5];
const WAIT_BUCKETS_S: [f64; 11] = [
    1.0, 5.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1200.0, 1800.0, 3600.0,
];
/// Actual TTFT over the forecast the gate read: 1 is exact, above 1 the forecast was low.
const FORECAST_BUCKETS: [f64; 11] = [0.25, 0.5, 0.67, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 4.0];

/// How often the state gauges are refreshed (they walk the session table).
pub const STATE_EVERY_S: f64 = 10.0;

/// `base` with every edge of `extra` added, sorted, near-duplicates (within 1%) dropped.
pub fn buckets_with(base: &[f64], extra: impl IntoIterator<Item = f64>) -> Vec<f64> {
    let mut all: Vec<f64> = base
        .iter()
        .copied()
        .chain(extra)
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    all.sort_by(f64::total_cmp);
    let mut out: Vec<f64> = Vec::with_capacity(all.len());
    for v in all {
        if out.last().is_none_or(|last| v > last * 1.01) {
            out.push(v);
        }
    }
    out
}

/// The bounded label values: the configured tiers and policy classes (L1, L3).
#[derive(Clone, Debug, Default)]
pub struct Labels {
    tiers: BTreeSet<String>,
    classes: BTreeSet<String>,
}

impl Labels {
    pub fn new(config: &SessionSchedulerConfig) -> Self {
        Self {
            tiers: config.admission.tenant_tiers.keys().cloned().collect(),
            classes: config.service_levels.keys().cloned().collect(),
        }
    }

    pub fn tier<'a>(&self, tier: &'a str) -> &'a str {
        if self.tiers.contains(tier) {
            tier
        } else {
            UNKNOWN
        }
    }

    pub fn class<'a>(&self, class: &'a str) -> &'a str {
        if self.classes.contains(class) {
            class
        } else {
            UNKNOWN
        }
    }

    pub fn tiers(&self) -> impl Iterator<Item = &str> {
        self.tiers.iter().map(String::as_str)
    }

    pub fn classes(&self) -> impl Iterator<Item = &str> {
        self.classes.iter().map(String::as_str)
    }
}

/// The families of a tier refused at the door whose clients still retry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Refused {
    pub families: u64,
    /// The longest since a family's first refusal, s.
    pub oldest_wait_s: f64,
}

impl Refused {
    /// Count a family first refused `waited` ago.
    pub fn add(&mut self, waited: Duration) {
        self.families += 1;
        self.oldest_wait_s = self.oldest_wait_s.max(waited.as_secs_f64());
    }
}

/// The scheduler's state at one refresh, per tier (what [`Telemetry::state`] exports).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TierState {
    /// Family seats (top-level seated sessions).
    pub seated: u64,
    /// Top-level sessions waiting in the lobby.
    pub waiting: u64,
    /// Top-level sessions paused after a rotation, but those in `refused`.
    pub parked: u64,
    /// Families refused at the door, not in line.
    pub refused: Refused,
    /// The longest current wait of a top-level waiter, s.
    pub oldest_wait_s: f64,
    /// Top-level waiters whose wait (kept across refused retries) passed the tier's wait limit.
    pub starved: u64,
    /// TOTAL KV booked by seated sessions, tokens.
    pub booked_seated: u64,
    /// Waiting sessions by the reason of their latest hold.
    pub held: BTreeMap<&'static str, u64>,
}

/// What [`Telemetry::load`] exports at one refresh.
#[derive(Clone, Debug, Default)]
pub struct LoadState {
    /// Turns with no first token by (tier, class): within their TTFT target, and past it.
    pub unfinished: BTreeMap<(String, String), [u64; 2]>,
    /// Turns of families with a seat that the gate holds now, by (tier, class, reason).
    pub held_turns: BTreeMap<(String, String, &'static str), u64>,
    /// The HOT and TOTAL budgets, tokens.
    pub kv_budget: [(&'static str, u64); 2],
    /// The shared pool's size as the policy gives it, tokens.
    pub kv_pool: Option<u64>,
    /// Turns on decode workers by tier, on [`SHARED`] and [`SET_ASIDE`] workers.
    pub decode_turns: BTreeMap<(String, &'static str), u64>,
    pub by_class: BTreeMap<String, ClassLoad>,
}

/// What a class's turns meet in prefill and decode, in [`LoadState`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ClassLoad {
    /// The share of prefill time the class and those above it took in the rate rule's window.
    pub prefill_use: f64,
    /// The turns on decode up to which a turn of the class may join; `None`: not limited.
    pub decode_limit: Option<u64>,
    /// The forecast wait for a decode slot, s.
    pub slot_wait_s: f64,
}

/// The event counters, histograms and state gauges. Registered once, when the scheduler is
/// built; a no-op handle (replay without a sink, unit tests) drops every record.
pub struct Telemetry {
    labels: Labels,
    turns_offered: CounterVec,
    turns_served: CounterVec,
    turns_on_time: CounterVec,
    turns_admitted: CounterVec,
    turns_admitted_on_time: CounterVec,
    sessions: CounterVec,
    refusals: CounterVec,
    output_tokens: CounterVec,
    goodput_tokens: CounterVec,
    seat_events: CounterVec,
    retry_place_kept: CounterVec,
    holds: CounterVec,
    rotations: CounterVec,
    parked_returns: CounterVec,
    booking_shrinks: CounterVec,
    decode_over_limit: Counter,
    ttft: HistogramVec,
    itl: HistogramVec,
    wait_for_seat: HistogramVec,
    wait_between_turns: HistogramVec,
    ttft_forecast: HistogramVec,
    seated: GaugeVec,
    waiting: GaugeVec,
    parked: GaugeVec,
    refused: GaugeVec,
    refused_oldest_wait: GaugeVec,
    oldest_wait: GaugeVec,
    starved: GaugeVec,
    kv_booked: GaugeVec,
    held: GaugeVec,
    on_time_tokens: CounterVec,
    refused_with_room: CounterVec,
    waits_over_limit: CounterVec,
    wait_limit: GaugeVec,
    unfinished: GaugeVec,
    held_turns: GaugeVec,
    kv_budget: GaugeVec,
    kv_pool: Gauge,
    decode_turns: GaugeVec,
    decode_slot_wait: GaugeVec,
    decode_limit: GaugeVec,
    prefill_use: GaugeVec,
    prefill_use_limit: GaugeVec,
    /// Each configured tier's wait limit, s.
    limits_s: BTreeMap<String, f64>,
    /// The fire counters at the last export, to export their growth as counters.
    last: Counters,
    /// When the state gauges were last refreshed, s.
    state_at_s: Option<f64>,
}

impl Telemetry {
    /// Register every metric on `registry` and create the configured tiers' and classes' series.
    pub fn new(
        registry: &Registry,
        config: &SessionSchedulerConfig,
    ) -> Result<Self, prometheus::Error> {
        let labels = Labels::new(config);
        let counter =
            |name: &str, help: &str, l: &[&str]| metrics::counter(registry, name, help, l);
        let gauge = |name: &str, help: &str, l: &[&str]| metrics::gauge(registry, name, help, l);
        let histogram = |name: &str, help: &str, l: &[&str], b: &[f64]| {
            metrics::histogram(registry, name, help, l, b)
        };
        let pair = [TIER, POLICY_CLASS];
        let slos = config.service_levels.values();
        let ttft_b = buckets_with(
            &TTFT_BUCKETS_S,
            slos.clone()
                .filter_map(|l| l.ttft())
                .map(|d| d.as_secs_f64()),
        );
        let itl_b = buckets_with(&ITL_BUCKETS_S, slos.filter_map(|l| l.itl_s()));
        let wait_b = buckets_with(
            &WAIT_BUCKETS_S,
            config.admission.fairness.wait_limit_s.values().copied(),
        );
        let t = Self {
            turns_offered: counter(
                "turns_offered_total",
                "Turns offered to the router: counted when served, or at their first refusal if refused first (a refusal and its served retry are one turn)",
                &pair,
            )?,
            turns_served: counter("turns_served_total", "Turns served (finished)", &pair)?,
            turns_on_time: counter(
                "turns_on_time_total",
                "Served turns on time from their first offer (TTFT and ITL within the class's service level)",
                &pair,
            )?,
            turns_admitted: counter(
                "turns_admitted_total",
                "Turns of admitted families: counted when served, or at their first refusal once the family was let in",
                &pair,
            )?,
            turns_admitted_on_time: counter(
                "turns_admitted_on_time_total",
                "Admitted turns on time from when they were sent, or from when the family was let in if that is later",
                &pair,
            )?,
            sessions: counter(
                "sessions_total",
                "Fairness units (families, or sessions) first seen",
                &pair,
            )?,
            refusals: counter(
                "refusals_total",
                "Turn attempts refused, by reason",
                &[TIER, POLICY_CLASS, REASON_LABEL],
            )?,
            output_tokens: counter(
                "output_tokens_total",
                "Output tokens of served turns",
                &pair,
            )?,
            goodput_tokens: counter(
                "goodput_tokens_total",
                "Output tokens of on-time turns of promised (tier, class) pairs",
                &pair,
            )?,
            seat_events: counter(
                "seat_events_total",
                "Seat events: seat (granted), unseat (released) and leave (left the lobby), by reason",
                &[TIER, EVENT_LABEL, REASON_LABEL],
            )?,
            retry_place_kept: counter(
                "retry_place_kept_total",
                "Seats taken by a retry that kept its queue place",
                &[TIER],
            )?,
            holds: counter(
                "holds_total",
                "New holds of waiting sessions (a session's verdict changed to this reason)",
                &[TIER, REASON_LABEL],
            )?,
            rotations: counter(
                "rotations_total",
                "Rotations, by why and by the stopping point they came at",
                &[REASON_LABEL, STOP_LABEL],
            )?,
            parked_returns: counter(
                "parked_returns_total",
                "Parked sessions whose next turn came back",
                &[TIER],
            )?,
            booking_shrinks: counter(
                "booking_shrinks_total",
                "Sessions whose booked context shrank to a shorter prompt, by why (hint, halved)",
                &[REASON_LABEL],
            )?,
            decode_over_limit: metrics::registered(
                registry,
                Counter::with_opts(metrics::opts(
                    "decode_over_limit_total",
                    "Times a decode rank's turns in flight went over its engine running-request limit (max_num_seqs)",
                ))?,
            )?,
            ttft: histogram(
                "ttft_seconds",
                "Router-side TTFT of served turns, from the turn's first offer to its first token",
                &pair,
                &ttft_b,
            )?,
            itl: histogram(
                "itl_seconds",
                "Router-side mean ITL of each served turn with more than one output token",
                &pair,
                &itl_b,
            )?,
            wait_for_seat: histogram(
                "wait_for_seat_seconds",
                "Wait of a top-level session for its seat, from the start of its wait (kept across refused retries)",
                &[TIER],
                &wait_b,
            )?,
            wait_between_turns: histogram(
                "wait_between_turns_seconds",
                "Wait of a session's later turns (not its first), from first offer to dispatch",
                &pair,
                &wait_b,
            )?,
            ttft_forecast: histogram(
                "ttft_forecast_ratio",
                "Actual TTFT from dispatch over the TTFT forecast the gate read at dispatch",
                &pair,
                &FORECAST_BUCKETS,
            )?,
            seated: gauge("seated_sessions", "Family seats now", &[TIER])?,
            waiting: gauge("lobby_sessions", "Top-level sessions waiting now", &[TIER])?,
            parked: gauge(
                "parked_sessions",
                "Top-level sessions paused after a rotation now",
                &[TIER],
            )?,
            refused: gauge(
                "refused_families",
                "Families refused at the door now, whose clients still retry",
                &[TIER],
            )?,
            refused_oldest_wait: gauge(
                "refused_oldest_wait_seconds",
                "The longest time since the first refusal of a family in refused_families",
                &[TIER],
            )?,
            oldest_wait: gauge(
                "lobby_oldest_wait_seconds",
                "The longest current wait of a top-level waiter",
                &[TIER],
            )?,
            starved: gauge(
                "starved_families",
                "Top-level waiters whose wait, kept across refused retries, passed the tier's wait limit",
                &[TIER],
            )?,
            kv_booked: gauge(
                "kv_booked_tokens",
                "TOTAL KV booked now by seated sessions",
                &[TIER, STATE_LABEL],
            )?,
            held: gauge(
                "held_sessions",
                "Waiting sessions by the reason of their latest hold",
                &[TIER, REASON_LABEL],
            )?,
            on_time_tokens: counter(
                "on_time_tokens_total",
                "Output tokens of turns on time from their first offer, every tier",
                &pair,
            )?,
            refused_with_room: counter(
                "refused_with_room_total",
                "Turn attempts refused while their KV fitted in the KV budgets",
                &[TIER, REASON_LABEL],
            )?,
            waits_over_limit: counter(
                "waits_over_limit_total",
                "Waits that ended in service past the tier's wait limit: for a seat, and between turns",
                &[TIER, STATE_LABEL],
            )?,
            wait_limit: gauge(
                "wait_limit_seconds",
                "The tier's wait limit from the policy",
                &[TIER],
            )?,
            unfinished: gauge(
                "unfinished_turns",
                "Turns with no first token yet, within their TTFT target or past it",
                &[TIER, POLICY_CLASS, STATE_LABEL],
            )?,
            held_turns: gauge(
                "held_turns",
                "Turns of families with a seat that the gate holds now, by reason",
                &[TIER, POLICY_CLASS, REASON_LABEL],
            )?,
            kv_budget: gauge(
                "kv_budget_tokens",
                "KV the scheduler may book: hot for turns in flight, total for seated families",
                &[STATE_LABEL],
            )?,
            kv_pool: metrics::registered(
                registry,
                Gauge::with_opts(metrics::opts(
                    "kv_pool_tokens",
                    "The shared KV pool's size as the policy gives it (0 without one)",
                ))?,
            )?,
            decode_turns: gauge(
                "decode_turns",
                "Turns on decode workers, on shared ones and on those set aside for the class that gives way",
                &[TIER, STATE_LABEL],
            )?,
            decode_slot_wait: gauge(
                "decode_slot_wait_seconds",
                "The forecast wait of a new turn for a decode slot",
                &[POLICY_CLASS],
            )?,
            decode_limit: gauge(
                "decode_limit_turns",
                "Turns on decode up to which a turn of the class may join (0: no limit known)",
                &[POLICY_CLASS],
            )?,
            prefill_use: gauge(
                "prefill_use_ratio",
                "Share of prefill time the class and those above it took in the last 2 minutes",
                &[POLICY_CLASS],
            )?,
            prefill_use_limit: gauge(
                "prefill_use_limit_ratio",
                "The prefill use over which a new session of the class waits",
                &[POLICY_CLASS],
            )?,
            limits_s: config
                .admission
                .tenant_tiers
                .keys()
                .map(|t| (t.clone(), config.wait_limit(t).as_secs_f64()))
                .collect(),
            labels,
            last: Counters::default(),
            state_at_s: None,
        };
        t.seed();
        t.seed_options(config);
        Ok(t)
    }

    /// Create the series of the configured tiers and classes (L6).
    fn seed(&self) {
        for tier in self.labels.tiers() {
            for class in self.labels.classes() {
                let pair = [tier, class];
                for c in [
                    &self.turns_offered,
                    &self.turns_served,
                    &self.turns_on_time,
                    &self.turns_admitted,
                    &self.turns_admitted_on_time,
                    &self.sessions,
                    &self.output_tokens,
                    &self.goodput_tokens,
                    &self.on_time_tokens,
                ] {
                    c.with_label_values(&pair);
                }
                for h in [
                    &self.ttft,
                    &self.itl,
                    &self.wait_between_turns,
                    &self.ttft_forecast,
                ] {
                    h.with_label_values(&pair);
                }
                for reason in REFUSAL_REASONS {
                    self.refusals.with_label_values(&[tier, class, reason]);
                }
                for state in UNFINISHED {
                    self.unfinished
                        .with_label_values(&[tier, class, state])
                        .set(0.0);
                }
                for reason in TURN_HOLD_REASONS {
                    self.held_turns
                        .with_label_values(&[tier, class, reason])
                        .set(0.0);
                }
            }
            for reason in REFUSAL_REASONS {
                self.refused_with_room.with_label_values(&[tier, reason]);
            }
            for state in [FOR_SEAT, BETWEEN_TURNS] {
                self.waits_over_limit.with_label_values(&[tier, state]);
            }
            for state in [SHARED, SET_ASIDE] {
                self.decode_turns.with_label_values(&[tier, state]).set(0.0);
            }
            if let Some(limit) = self.limits_s.get(tier) {
                self.wait_limit.with_label_values(&[tier]).set(*limit);
            }
            self.wait_for_seat.with_label_values(&[tier]);
            self.retry_place_kept.with_label_values(&[tier]);
            self.seat_events.with_label_values(&[tier, "seat", "admit"]);
            for g in [
                &self.seated,
                &self.waiting,
                &self.parked,
                &self.refused,
                &self.refused_oldest_wait,
                &self.oldest_wait,
                &self.starved,
            ] {
                g.with_label_values(&[tier]).set(0.0);
            }
            self.kv_booked.with_label_values(&[tier, "seated"]).set(0.0);
            for reason in HOLD_REASONS {
                self.holds.with_label_values(&[tier, reason]);
                self.held.with_label_values(&[tier, reason]).set(0.0);
            }
            self.parked_returns.with_label_values(&[tier]);
        }
        for class in self.labels.classes() {
            for g in [
                &self.decode_slot_wait,
                &self.decode_limit,
                &self.prefill_use,
            ] {
                g.with_label_values(&[class]).set(0.0);
            }
        }
        for state in [HOT, TOTAL] {
            self.kv_budget.with_label_values(&[state]).set(0.0);
        }
        self.kv_pool.set(0.0);
        for why in crate::scheduler::SHRINK_REASONS {
            self.booking_shrinks.with_label_values(&[why]);
        }
        for why in crate::fairness::RotateWhy::NAMES {
            for stop in crate::fairness::StopBy::NAMES {
                self.rotations.with_label_values(&[why, stop]);
            }
        }
    }

    /// Create the series of the options that are on (so a default policy exports exactly
    /// what it did before them): `no_capacity` refusals for the tiers
    /// `rotation_admission` lists.
    fn seed_options(&self, config: &SessionSchedulerConfig) {
        let a = &config.admission;
        let ra = &a.rotation_admission;
        for tier in a.tenant_tiers.keys() {
            let t = self.labels.tier(tier);
            if ra.bound(tier).is_some() {
                self.refused_with_room.with_label_values(&[t, NO_CAPACITY]);
                for class in self.labels.classes() {
                    self.refusals.with_label_values(&[t, class, NO_CAPACITY]);
                }
            }
        }
        for (class, limit) in &a.checks.compute_budget.rate_rule.thresholds {
            self.prefill_use_limit
                .with_label_values(&[self.labels.class(class)])
                .set(*limit);
        }
    }

    fn offered<'a>(&self, o: &'a Outcome, new: Recorded) -> [&'a str; 2] {
        let pair = [self.labels.tier(&o.tier), self.labels.class(&o.class)];
        if new.new_turn {
            self.turns_offered.with_label_values(&pair).inc();
        }
        if new.new_admitted {
            self.turns_admitted.with_label_values(&pair).inc();
        }
        if new.new_unit {
            self.sessions.with_label_values(&pair).inc();
        }
        pair
    }

    /// A turn attempt refused with a 429 for `reason`; `room`: its KV fitted.
    pub fn refused(&self, o: &Outcome, new: Recorded, reason: &'static str, room: bool) {
        let [tier, class] = self.offered(o, new);
        self.refusals
            .with_label_values(&[tier, class, reason])
            .inc();
        if room {
            self.refused_with_room
                .with_label_values(&[tier, reason])
                .inc();
        }
    }

    /// A served turn. `new`: what it added to the counts ([`crate::metrics::Metrics::record`]);
    /// `promised`: its pair has a target.
    pub fn served(&self, o: &Outcome, new: Recorded, promised: bool) {
        let pair = self.offered(o, new);
        self.turns_served.with_label_values(&pair).inc();
        self.output_tokens
            .with_label_values(&pair)
            .inc_by(o.output_tokens as f64);
        if o.admitted_on_time == Some(true) {
            self.turns_admitted_on_time.with_label_values(&pair).inc();
        }
        if o.offered_on_time {
            self.turns_on_time.with_label_values(&pair).inc();
            self.on_time_tokens
                .with_label_values(&pair)
                .inc_by(o.output_tokens as f64);
            if promised {
                self.goodput_tokens
                    .with_label_values(&pair)
                    .inc_by(o.output_tokens as f64);
            }
        }
        if let Some(ttft) = o.ttft_s {
            self.ttft.with_label_values(&pair).observe(ttft);
        }
        if let Some(itl) = o.itl_s {
            self.itl.with_label_values(&pair).observe(itl);
        }
        if let Some(wait) = o.wait_between_s {
            self.wait_between_turns
                .with_label_values(&pair)
                .observe(wait);
            self.over_limit(&o.tier, BETWEEN_TURNS, wait);
        }
    }

    /// Count a wait of `waited_s` past `tier`'s limit.
    fn over_limit(&self, tier: &str, state: &'static str, waited_s: f64) {
        if self
            .limits_s
            .get(tier)
            .is_some_and(|limit| waited_s > *limit)
        {
            self.waits_over_limit
                .with_label_values(&[self.labels.tier(tier), state])
                .inc();
        }
    }

    /// Set the load gauges, with [`Self::state`]'s cadence.
    pub fn load(&self, l: &LoadState) {
        for tier in self.labels.tiers() {
            for class in self.labels.classes() {
                let key = (tier.to_owned(), class.to_owned());
                let n = l.unfinished.get(&key).copied().unwrap_or_default();
                for (state, n) in UNFINISHED.iter().zip(n) {
                    self.unfinished
                        .with_label_values(&[tier, class, state])
                        .set(n as f64);
                }
                for reason in TURN_HOLD_REASONS {
                    let n = l
                        .held_turns
                        .get(&(tier.to_owned(), class.to_owned(), reason));
                    self.held_turns
                        .with_label_values(&[tier, class, reason])
                        .set(n.copied().unwrap_or(0) as f64);
                }
            }
            for state in [SHARED, SET_ASIDE] {
                let n = l.decode_turns.get(&(tier.to_owned(), state));
                self.decode_turns
                    .with_label_values(&[tier, state])
                    .set(n.copied().unwrap_or(0) as f64);
            }
        }
        for (state, tokens) in l.kv_budget {
            self.kv_budget
                .with_label_values(&[state])
                .set(tokens as f64);
        }
        self.kv_pool.set(l.kv_pool.unwrap_or(0) as f64);
        for (class, load) in &l.by_class {
            let class = [class.as_str()];
            // Without any turn yet the sum is -0.
            self.prefill_use
                .with_label_values(&class)
                .set(load.prefill_use.abs());
            self.decode_limit
                .with_label_values(&class)
                .set(load.decode_limit.unwrap_or(0) as f64);
            self.decode_slot_wait
                .with_label_values(&class)
                .set(load.slot_wait_s);
        }
    }

    /// A top-level session seated after waiting `waited_s`; `place_kept` when a retry kept its
    /// place.
    pub fn seat_wait(&self, tier: &str, waited_s: f64, place_kept: bool) {
        let tier = [self.labels.tier(tier)];
        self.wait_for_seat
            .with_label_values(&tier)
            .observe(waited_s);
        self.over_limit(tier[0], FOR_SEAT, waited_s);
        if place_kept {
            self.retry_place_kept.with_label_values(&tier).inc();
        }
    }

    /// A seat event of the seat log (`event` and `why` are fixed names from the code).
    pub fn seat_event(&self, tier: &str, event: &'static str, why: &'static str) {
        self.seat_events
            .with_label_values(&[self.labels.tier(tier), event, why])
            .inc();
    }

    /// A turn's first token: actual TTFT from dispatch over the gate's forecast at dispatch.
    pub fn forecast(&self, tier: &str, class: &str, forecast_s: f64, actual_s: f64) {
        if forecast_s > 0.0 && actual_s.is_finite() {
            self.ttft_forecast
                .with_label_values(&[self.labels.tier(tier), self.labels.class(class)])
                .observe(actual_s / forecast_s);
        }
    }

    /// Export the fire counters' growth since the last call as counters.
    pub fn counters(&mut self, c: &Counters) {
        let last = &self.last;
        for (reason, h) in &c.holds {
            let before = last.holds.get(reason);
            for (tier, n) in &h.by_tier {
                let was = before
                    .and_then(|b| b.by_tier.get(tier))
                    .copied()
                    .unwrap_or(0);
                if *n > was {
                    self.holds
                        .with_label_values(&[self.labels.tier(tier), reason])
                        .inc_by((*n - was) as f64);
                }
            }
        }
        for ((why, stop), n) in &c.rotations_joint {
            let was = last
                .rotations_joint
                .get(&(*why, *stop))
                .copied()
                .unwrap_or(0);
            if *n > was {
                self.rotations
                    .with_label_values(&[why, stop])
                    .inc_by((*n - was) as f64);
            }
        }
        for (tier, n) in &c.parked_returns {
            let was = last.parked_returns.get(tier).copied().unwrap_or(0);
            if *n > was {
                self.parked_returns
                    .with_label_values(&[self.labels.tier(tier)])
                    .inc_by((*n - was) as f64);
            }
        }
        for (why, n) in &c.booking_shrinks {
            let was = last.booking_shrinks.get(why).copied().unwrap_or(0);
            if *n > was {
                self.booking_shrinks
                    .with_label_values(&[why])
                    .inc_by((*n - was) as f64);
            }
        }
        if c.decode_over_limit > last.decode_over_limit {
            self.decode_over_limit
                .inc_by((c.decode_over_limit - last.decode_over_limit) as f64);
        }
        self.last = c.clone();
    }

    /// Whether the state gauges are due at `now_s` ([`STATE_EVERY_S`]).
    pub fn state_due(&self, now_s: f64) -> bool {
        self.state_at_s.is_none_or(|at| now_s - at >= STATE_EVERY_S)
    }

    /// Set the state gauges. Tiers the configuration names but `state` leaves out are zero.
    pub fn state(&mut self, now_s: f64, state: &BTreeMap<String, TierState>) {
        self.state_at_s = Some(now_s);
        let zero = TierState::default();
        let tiers: BTreeSet<&str> = self
            .labels
            .tiers()
            .chain(state.keys().map(|t| self.labels.tier(t)))
            .collect();
        // Fold unknown tiers into `unknown`.
        let mut by: BTreeMap<&str, TierState> = BTreeMap::new();
        for (tier, s) in state {
            let e = by.entry(self.labels.tier(tier)).or_default();
            e.seated += s.seated;
            e.waiting += s.waiting;
            e.parked += s.parked;
            e.refused.families += s.refused.families;
            e.refused.oldest_wait_s = e.refused.oldest_wait_s.max(s.refused.oldest_wait_s);
            e.oldest_wait_s = e.oldest_wait_s.max(s.oldest_wait_s);
            e.starved += s.starved;
            e.booked_seated += s.booked_seated;
            for (r, n) in &s.held {
                *e.held.entry(r).or_default() += n;
            }
        }
        for tier in tiers {
            let s = by.get(tier).unwrap_or(&zero);
            let t = [tier];
            self.seated.with_label_values(&t).set(s.seated as f64);
            self.waiting.with_label_values(&t).set(s.waiting as f64);
            self.parked.with_label_values(&t).set(s.parked as f64);
            self.refused
                .with_label_values(&t)
                .set(s.refused.families as f64);
            self.refused_oldest_wait
                .with_label_values(&t)
                .set(s.refused.oldest_wait_s);
            self.oldest_wait.with_label_values(&t).set(s.oldest_wait_s);
            self.starved.with_label_values(&t).set(s.starved as f64);
            self.kv_booked
                .with_label_values(&[tier, "seated"])
                .set(s.booked_seated as f64);
            for reason in HOLD_REASONS {
                self.held
                    .with_label_values(&[tier, reason])
                    .set(s.held.get(reason).copied().unwrap_or(0) as f64);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use dynamo_kv_router::plugins::request_classifier::prometheus::proto::MetricType;

    use super::*;
    use crate::config::tests::m1;
    use crate::metrics::tests::{labels, series};

    /// An attempt of a standard turn of `tier`, refused.
    fn refused(tier: &str) -> Outcome {
        Outcome {
            session: "a".into(),
            unit: "a".into(),
            tier: tier.into(),
            class: "standard".into(),
            at_s: 0.0,
            served: false,
            offered_on_time: false,
            admitted_on_time: None,
            output_tokens: 0,
            first_offer_ns: 0,
            ttft_s: None,
            itl_s: None,
            sessionless: false,
            wait_between_s: None,
        }
    }

    /// Every metric the scheduler registers, with a value in the ones that have no series until
    /// something happens: a registry shows only metrics that have one.
    fn everything_registered(config: &SessionSchedulerConfig) -> Registry {
        use crate::rotation::{RotationExport, TierRotation};
        let registry = Registry::new();
        Telemetry::new(&registry, config).unwrap();
        let sink = crate::metrics::ExportSink::new(&registry, config).unwrap();
        let mut turns = crate::metrics::Metrics::default();
        let mut served = refused("gold");
        served.served = true;
        served.offered_on_time = true;
        served.admitted_on_time = Some(true);
        turns.record(&served, true);
        let report = turns.report(config, 20.0, &|_| 0, &[]);
        crate::metrics::MetricsSink::report(&sink, &report);
        let rotation = RotationExport::new(&registry, config).unwrap();
        rotation.precreate("silver");
        let sweep = TierRotation {
            slice_s: Some(1.0),
            ..TierRotation::empty(600.0)
        };
        rotation.set("silver", &sweep);
        rotation.cycle_back_wait.with_label_values(&["silver"]);
        rotation.new_wait.with_label_values(&["silver"]);
        rotation
            .returning_wait
            .with_label_values(&["silver", "within"]);
        registry
    }

    /// The shipped dashboard and alert rules ask only for metrics the scheduler registers, and
    /// group them only by labels those metrics have, or that Prometheus adds when it scrapes a pod.
    #[test]
    fn dashboard_and_alert_metrics_are_registered() {
        let mut names = BTreeSet::new();
        let mut labels = BTreeSet::from(["le", "namespace", "pod"].map(str::to_owned));
        for family in everything_registered(&m1()).gather() {
            let name = family.name();
            names.insert(name.to_owned());
            if family.get_field_type() == MetricType::HISTOGRAM {
                names.extend(["_bucket", "_sum", "_count"].map(|s| format!("{name}{s}")));
            }
            for metric in family.get_metric() {
                labels.extend(metric.get_label().iter().map(|l| l.name().to_owned()));
            }
        }
        for (file, text) in [
            (
                "dashboard",
                include_str!(
                    "../../../../../dev/observability/grafana_dashboards/session-scheduler.json"
                ),
            ),
            (
                "alert rules",
                include_str!("../../../../../dev/observability/session-scheduler-alert-rules.yml"),
            ),
        ] {
            let mut asked = 0;
            for rest in text
                .split("dynamo_component_router_plugin_session_scheduler_")
                .skip(1)
            {
                let end = rest
                    .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .unwrap_or(rest.len());
                let name = format!("{}{}", metrics::METRIC_PREFIX, &rest[..end]);
                assert!(names.contains(&name), "{file}: {name} is not registered");
                asked += 1;
            }
            assert!(asked > 10, "{file}: {asked} metrics found");
            for list in text.split("by (").skip(1) {
                for label in list.split(')').next().unwrap_or_default().split(',') {
                    let label = label.trim();
                    assert!(
                        labels.contains(label),
                        "{file}: no metric has label {label}"
                    );
                }
            }
        }
    }

    /// Every metric the scheduler registers follows `.ai/metrics-guidelines.md` as far as a test
    /// can check it: the prefix (N1), a counter's `_total` (N3, N4), a base unit or a count noun
    /// (N2), bounded and allowed labels (L1, L5), about 10 histogram buckets (L7), a
    /// label-combination count under 100 at the M1 policy, and an entry in the Metrics Catalog.
    #[test]
    fn metric_names_and_labels_follow_the_guidelines() {
        let catalog = include_str!(
            "../../../../../docs/fern/pages/reference/observability/metrics-catalog.mdx"
        );
        let allowed_labels = [
            TIER,
            POLICY_CLASS,
            crate::metrics::VIEW_LABEL,
            REASON_LABEL,
            EVENT_LABEL,
            STOP_LABEL,
            STATE_LABEL,
            SCOPE_LABEL,
            "kind",
            "lease",
            "outcome",
        ];
        // Gauges that count things (no unit, N2's count nouns) or are 0/1 flags.
        let counts = [
            "sessions",
            "families",
            "turns",
            "members",
            "alarm",
            "kv_no_dram",
            "closed",
            "broken",
        ];
        let units = ["_seconds", "_tokens", "_ratio"];
        let registered = everything_registered(&m1()).gather();
        assert!(registered.len() >= 40, "{}", registered.len());
        for family in &registered {
            let name = family.name();
            let short = name
                .strip_prefix(metrics::METRIC_PREFIX)
                .unwrap_or_else(|| panic!("{name}: N1 prefix"));
            assert!(
                short
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'),
                "{name}: snake_case"
            );
            let counter = family.get_field_type() == MetricType::COUNTER;
            assert_eq!(name.ends_with("_total"), counter, "{name}: N3, N4");
            let base = short.strip_suffix("_total").unwrap_or(short);
            assert!(
                units.iter().any(|u| base.ends_with(u))
                    || counts.iter().any(|c| base.ends_with(c))
                    || counter,
                "{name}: N2 unit"
            );
            // By word, so `turn_table_usage_ratio` is not read as `_us`.
            assert!(
                !base
                    .split('_')
                    .any(|word| ["ms", "us", "percent"].contains(&word))
                    && !base.contains("_per_second"),
                "{name}: N2 base unit"
            );
            assert!(!family.help().is_empty(), "{name}: N6 help");
            let is_histogram = family.get_field_type() == MetricType::HISTOGRAM;
            let seen = family.get_metric();
            assert!(seen.len() < 100, "{name}: A6 {} combinations", seen.len());
            for metric in seen {
                let labels = metric.get_label();
                let most = if is_histogram { 2 } else { 3 };
                assert!(labels.len() <= most, "{name}: L7 labels");
                for label in labels {
                    assert!(
                        allowed_labels.contains(&label.name()),
                        "{name}: label {} (L1)",
                        label.name()
                    );
                    assert!(
                        label
                            .value()
                            .chars()
                            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'),
                        "{name}: label value {}",
                        label.value()
                    );
                }
                if is_histogram {
                    // A registry may count the bucket above the last bound too.
                    let buckets = metric.get_histogram().get_bucket().len();
                    assert!((8..=17).contains(&buckets), "{name}: L7 {buckets} buckets");
                }
            }
            assert!(
                catalog.contains(&format!("dynamo_component_router_plugin_{name}")),
                "{name}: Metrics Catalog entry"
            );
        }
    }

    /// The options' series exist only while the option is on, so the
    /// default policy exports what it did before them; `refused` records `no_capacity`.
    #[test]
    fn option_series_exist_only_when_their_option_is_on() {
        let refusals = |config: &SessionSchedulerConfig| {
            let registry = Registry::new();
            let t = Telemetry::new(&registry, config).unwrap();
            t.refused(&refused("silver"), Recorded::default(), NO_CAPACITY, false);
            series(&registry, "refusals_total")
        };
        let row = |tier: &str, class: &str| {
            labels(&[
                (TIER, tier),
                (POLICY_CLASS, class),
                (REASON_LABEL, NO_CAPACITY),
            ])
        };
        let off = refusals(&m1());
        let no_capacity = |l: &&BTreeMap<String, String>| l[REASON_LABEL] == NO_CAPACITY;
        assert_eq!(
            off.keys().filter(no_capacity).count(),
            1,
            "only the recorded one"
        );
        let mut on = m1();
        on.admission.rotation_admission.tiers.insert(
            "silver".to_owned(),
            crate::config::RotationTier {
                max_cycle_wait_s: 600.0,
                keep_place_s: None,
            },
        );
        let on = refusals(&on);
        assert!(on.contains_key(&row("silver", "best_effort")));
        assert!(!on.contains_key(&row("gold", "standard")));
    }

    /// The `tier` label takes the names the operator gave the tiers, and no other.
    #[tokio::test(start_paused = true)]
    async fn metrics_carry_the_operators_tier_names() {
        let names = ["zulu", "alpha", "mid"];
        let traffic = [
            (names[0], "standard"),
            (names[1], "standard"),
            (names[2], "best_effort"),
        ];
        let config = crate::tier_tests::tests::three_tiers(names);
        let registry = Registry::new();
        let telemetry = Telemetry::new(&registry, &config).unwrap();
        crate::tier_tests::tests::run(config, &traffic, Some(telemetry)).await;
        let mut seen = BTreeSet::new();
        for family in registry.gather() {
            for metric in family.get_metric() {
                let Some(tier) = metric.get_label().iter().find(|l| l.name() == TIER) else {
                    continue;
                };
                assert!(
                    names.contains(&tier.value()),
                    "{}: {}",
                    family.name(),
                    tier.value()
                );
                seen.insert(tier.value().to_owned());
            }
        }
        assert_eq!(seen, names.map(str::to_owned).into());
    }

    /// Every wait histogram of a gated tier has its limit as a bucket edge, so a quantile compared
    /// with the limit is not a guess inside a wide bucket.
    #[test]
    fn wait_histograms_have_the_tiers_limit_as_an_edge() {
        let mut config = m1();
        config
            .admission
            .fairness
            .wait_limit_s
            .insert("silver".into(), 170.0);
        config.admission.rotation_admission.tiers.insert(
            "silver".into(),
            crate::config::RotationTier {
                max_cycle_wait_s: 170.0,
                keep_place_s: None,
            },
        );
        let families = everything_registered(&config).gather();
        for name in [
            "wait_for_seat_seconds",
            "wait_between_turns_seconds",
            "cycle_back_wait_seconds",
            "returning_member_wait_seconds",
            "new_family_wait_seconds",
        ] {
            let family = families.iter().find(|f| f.name().ends_with(name)).unwrap();
            let buckets: Vec<f64> = family.get_metric()[0]
                .get_histogram()
                .get_bucket()
                .iter()
                .map(|b| b.upper_bound())
                .collect();
            assert!(buckets.contains(&170.0), "{name}: {buckets:?}");
        }
    }

    /// The live counters reproduce the report's turn views: a refusal and its served retry are
    /// one turn, and a refused turn never served is one late turn.
    #[test]
    fn turn_counters_reproduce_the_reports_turn_views() {
        let metrics = Registry::new();
        let config = m1();
        let telemetry = Telemetry::new(&metrics, &config).unwrap();
        let mut m = crate::metrics::Metrics::default();
        let o = |session: &str, first: u64, served: Option<bool>| Outcome {
            session: session.into(),
            unit: session.into(),
            tier: "gold".into(),
            class: "standard".into(),
            at_s: first as f64,
            served: served.is_some(),
            offered_on_time: served == Some(true),
            admitted_on_time: served,
            output_tokens: if served.is_some() { 100 } else { 0 },
            first_offer_ns: first * 1_000_000_000,
            ttft_s: served.map(|_| 2.0),
            itl_s: served.map(|_| 0.03),
            sessionless: false,
            wait_between_s: None,
        };
        let mut feed = |o: Outcome| {
            let r = m.record(&o, true);
            if o.served {
                telemetry.served(&o, r, true);
            } else {
                telemetry.refused(&o, r, WAIT_LIMIT, false);
            }
        };
        for i in 0..10 {
            feed(o("a", i, Some(i != 0)));
        }
        feed(o("b", 10, None));
        feed(o("b", 10, None));
        feed(o("b", 10, Some(false)));
        feed(o("c", 15, None));
        let sum = |n: &str| -> f64 {
            series(&metrics, n)
                .iter()
                .filter(|(l, _)| l[TIER] == "gold" && l[POLICY_CLASS] == "standard")
                .map(|(_, v)| v)
                .sum()
        };
        let r = m.report(&config, 20.0, &|_| 0, &[]);
        let g = r.row("gold", "standard").unwrap();
        let admitted = sum("turns_admitted_on_time_total") / sum("turns_admitted_total");
        assert!((admitted - g.admitted_turns.unwrap()).abs() < 1e-12);
        let (offered, served, on_time) = (
            sum("turns_offered_total"),
            sum("turns_served_total"),
            sum("turns_on_time_total"),
        );
        assert_eq!((offered, served, on_time), (12.0, 11.0, 9.0));
        assert!((on_time / offered - g.offered_turns.unwrap()).abs() < 1e-12);
        assert_eq!(sum("sessions_total"), 3.0);
        assert_eq!(sum("refusals_total"), 3.0);
        assert_eq!(sum("goodput_tokens_total"), 900.0);
        assert_eq!(sum("output_tokens_total"), 1100.0);
    }

    #[test]
    fn buckets_add_thresholds_sorted_without_near_duplicates() {
        assert_eq!(
            buckets_with(&[1.0, 2.0, 4.0], [8.0, 2.01, 3.0, f64::NAN, -1.0]),
            vec![1.0, 2.0, 3.0, 4.0, 8.0]
        );
    }
}
