// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic discrete-event simulator illustrating KV-capacity-driven metastability
//! in multi-turn agentic LLM serving and comparing three new-session admission policies:
//!
//! 1. **No admission control**: new sessions enter immediately regardless of KV pressure.
//! 2. **Occupancy-threshold admission**: holds new sessions while *active* (pinned in-flight)
//!    KV occupancy exceeds a fraction of KV pool capacity.
//! 3. **RampMeter expected-demand gate**: uses [`RampMeterGateCore`] from `dynamo-admission`
//!    to estimate expected KV demand across both active and idle open sessions and hold new
//!    sessions when projected demand exceeds capacity.
//!
//! Run with:
//! ```bash
//! cargo run -p dynamo-admission --example ramp_meter_sim
//! ```

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::time::Duration;

use dynamo_admission::{RampMeterConfig, RampMeterDecision, RampMeterGateCore};

/// Fixed KV cache pool capacity in tokens.
const KV_CAPACITY_TOKENS: u64 = 300_000;
/// Shared GPU prefill compute throughput (tokens / second).
const PREFILL_TOKENS_PER_SEC: f64 = 13_000.0;
/// Per-request decode throughput (tokens / second).
const DECODE_TOKENS_PER_SEC: f64 = 55.0;
/// Maximum time any admission controller may hold a new session before admitting it.
const MAX_NEW_SESSION_WAIT_SECS: f64 = 120.0;
/// Active-occupancy fraction threshold for policy (b).
const OCCUPANCY_THRESHOLD_FRAC: f64 = 0.40;
/// Polling interval for re-checking held new sessions in policy (b).
const OCCUPANCY_RETRY_SECS: f64 = 0.5;
/// TTFT-SLO attainment bound for returning-session calls (queue wait + prefill/recompute).
const RETURNING_TTFT_SLO_SECS: f64 = 1.0;

/// Simulation phases (seconds):
/// - `[0, BURST_START)`: steady warmup
/// - `[BURST_START, BURST_END)`: temporary burst of new sessions
/// - `[BURST_END, SIM_HORIZON)`: post-burst steady-rate measurement window
const BURST_START_SECS: f64 = 200.0;
const BURST_END_SECS: f64 = 235.0;
const SIM_HORIZON_SECS: f64 = 900.0;
/// Stop generating new sessions before horizon so sessions arriving inside the window are observed.
const ARRIVAL_STOP_SECS: f64 = 860.0;

const STEADY_ARRIVAL_RATE: f64 = 0.13; // new sessions / sec
const BURST_ARRIVAL_RATE: f64 = 0.50; // temporary burst (~3.8x steady rate for 35s)

const RNG_SEED: u64 = 0x5EED_CAFE_2153_7001;

/// Simple deterministic 64-bit LCG (Knuth / MMIX constants).
#[derive(Clone)]
struct Lcg {
    state: u64,
}

impl Lcg {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.state
    }

    /// Uniform float in `(0, 1)`.
    fn next_f64(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) as f64;
        (bits + 0.5) / ((1u64 << 53) as f64)
    }

    fn uniform_range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    fn uniform_u64(&mut self, lo: u64, hi_inclusive: u64) -> u64 {
        let span = hi_inclusive - lo + 1;
        lo + (self.next_u64() % span)
    }

    fn exp_interarrival(&mut self, rate_per_sec: f64) -> f64 {
        -self.next_f64().ln() / rate_per_sec
    }
}

#[derive(Clone, Debug)]
struct TurnSpec {
    /// New prompt tokens added on this turn (initial prompt for turn 0).
    delta_tokens: u64,
    /// Output tokens generated on this turn (appended to session KV prefix).
    output_tokens: u64,
    /// Idle gap after this turn completes before the next turn arrives (`0.0` on final turn).
    idle_after_secs: f64,
}

#[derive(Clone, Debug)]
struct SessionTrace {
    id: usize,
    name: String,
    arrival_secs: f64,
    turns: Vec<TurnSpec>,
}

fn generate_trace(seed: u64) -> Vec<SessionTrace> {
    let mut rng = Lcg::new(seed);
    let mut sessions = Vec::new();
    let mut t = 0.0;
    let mut id = 0usize;

    while t < ARRIVAL_STOP_SECS {
        let rate = if (BURST_START_SECS..BURST_END_SECS).contains(&t) {
            BURST_ARRIVAL_RATE
        } else {
            STEADY_ARRIVAL_RATE
        };
        let dt = rng.exp_interarrival(rate);
        t += dt;
        if t >= ARRIVAL_STOP_SECS {
            break;
        }

        let num_turns = rng.uniform_u64(8, 10) as usize;
        let mut turns = Vec::with_capacity(num_turns);
        for turn_idx in 0..num_turns {
            let delta_tokens = if turn_idx == 0 {
                rng.uniform_u64(5_000, 7_000)
            } else {
                rng.uniform_u64(900, 1_300)
            };
            let output_tokens = rng.uniform_u64(220, 340);
            let idle_after_secs = if turn_idx + 1 < num_turns {
                rng.uniform_range(6.0, 14.0)
            } else {
                0.0
            };
            turns.push(TurnSpec {
                delta_tokens,
                output_tokens,
                idle_after_secs,
            });
        }

        sessions.push(SessionTrace {
            id,
            name: format!("s{id}"),
            arrival_secs: t,
            turns,
        });
        id += 1;
    }
    sessions
}

/// LRU-managed KV cache pool with pinned (in-flight) and evictable (idle) session prefixes.
struct KvPool {
    capacity: u64,
    pinned_tokens: u64,
    total_tokens: u64,
    lru_clock: u64,
    entries: HashMap<usize, KvEntry>,
}

struct KvEntry {
    tokens: u64,
    pinned: bool,
    last_used: u64,
}

impl KvPool {
    fn new(capacity: u64) -> Self {
        Self {
            capacity,
            pinned_tokens: 0,
            total_tokens: 0,
            lru_clock: 0,
            entries: HashMap::new(),
        }
    }

    fn pinned_tokens(&self) -> u64 {
        self.pinned_tokens
    }

    fn cached_tokens(&self, session_id: usize) -> u64 {
        self.entries
            .get(&session_id)
            .map_or(0, |entry| entry.tokens)
    }

    /// Returns whether `session_id` can be pinned at `target_tokens` after evicting unpinned
    /// LRU entries if necessary.
    fn can_pin(&self, session_id: usize, target_tokens: u64) -> bool {
        let already_pinned = self
            .entries
            .get(&session_id)
            .filter(|e| e.pinned)
            .map_or(0, |e| e.tokens);
        self.pinned_tokens
            .saturating_sub(already_pinned)
            .saturating_add(target_tokens)
            <= self.capacity
    }

    /// Pins `session_id` with `target_tokens`, evicting least-recently-used unpinned entries
    /// until total cached + pinned tokens fit within `capacity`.
    fn pin(&mut self, session_id: usize, target_tokens: u64) {
        debug_assert!(self.can_pin(session_id, target_tokens));
        self.lru_clock += 1;
        let now_tick = self.lru_clock;

        if let Some(existing) = self.entries.remove(&session_id) {
            self.total_tokens = self.total_tokens.saturating_sub(existing.tokens);
            if existing.pinned {
                self.pinned_tokens = self.pinned_tokens.saturating_sub(existing.tokens);
            }
        }

        while self.total_tokens + target_tokens > self.capacity {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| !e.pinned)
                .min_by_key(|(_, e)| e.last_used)
                .map(|(&sid, _)| sid);
            let Some(victim_id) = victim else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&victim_id) {
                self.total_tokens = self.total_tokens.saturating_sub(evicted.tokens);
            }
        }

        self.entries.insert(
            session_id,
            KvEntry {
                tokens: target_tokens,
                pinned: true,
                last_used: now_tick,
            },
        );
        self.total_tokens += target_tokens;
        self.pinned_tokens += target_tokens;
    }

    /// Marks `session_id`'s KV prefix as unpinned (evictable LRU) upon decode completion.
    fn unpin(&mut self, session_id: usize) {
        self.lru_clock += 1;
        let now_tick = self.lru_clock;
        if let Some(entry) = self.entries.get_mut(&session_id)
            && entry.pinned
        {
            entry.pinned = false;
            entry.last_used = now_tick;
            self.pinned_tokens = self.pinned_tokens.saturating_sub(entry.tokens);
        }
    }
}

enum Policy {
    NoAdmission,
    OccupancyThreshold {
        threshold_frac: f64,
        max_wait_secs: f64,
    },
    RampMeter(Box<RampMeterGateCore>),
}

impl Policy {
    fn name(&self) -> &'static str {
        match self {
            Self::NoAdmission => "no-admission",
            Self::OccupancyThreshold { .. } => "occupancy-threshold",
            Self::RampMeter(_) => "ramp-meter",
        }
    }

    fn check_new_session(
        &mut self,
        session_name: &str,
        prompt_tokens: u64,
        queued_for_secs: f64,
        now_secs: f64,
        pinned_tokens: u64,
    ) -> Option<f64> {
        match self {
            Self::NoAdmission => None,
            Self::OccupancyThreshold {
                threshold_frac,
                max_wait_secs,
            } => {
                if queued_for_secs >= *max_wait_secs {
                    return None;
                }
                let limit = KV_CAPACITY_TOKENS as f64 * *threshold_frac;
                if (pinned_tokens as f64) > limit {
                    let remaining = (*max_wait_secs - queued_for_secs).max(0.0);
                    Some(OCCUPANCY_RETRY_SECS.min(remaining))
                } else {
                    None
                }
            }
            Self::RampMeter(gate) => {
                let queued_for = Duration::from_secs_f64(queued_for_secs.max(0.0));
                let now = Duration::from_secs_f64(now_secs.max(0.0));
                match gate.check_session(Some(session_name), prompt_tokens, queued_for, now) {
                    RampMeterDecision::Admit => None,
                    RampMeterDecision::Hold { retry_after } => Some(retry_after.as_secs_f64()),
                }
            }
        }
    }

    fn on_dispatched(&mut self, session_name: &str, prompt_tokens: u64, now_secs: f64) {
        if let Self::RampMeter(gate) = self {
            gate.observe_call(
                session_name,
                prompt_tokens,
                Duration::from_secs_f64(now_secs.max(0.0)),
            );
        }
    }
}

#[derive(Clone, Debug)]
enum EventKind {
    /// New session arrives or retries new-session admission.
    NewSessionCheck { session_id: usize },
    /// Existing session finishes idle gap and enters the execution queue.
    TurnReady { session_id: usize, turn_idx: usize },
    /// Shared prefill engine becomes free.
    PrefillFree,
    /// In-flight turn finishes decode and unpins its KV prefix.
    TurnComplete { session_id: usize, turn_idx: usize },
}

#[derive(Clone, Debug)]
struct Event {
    time_secs: f64,
    seq: u64,
    kind: EventKind,
}

impl PartialEq for Event {
    fn eq(&self, other: &Self) -> bool {
        self.time_secs.to_bits() == other.time_secs.to_bits() && self.seq == other.seq
    }
}

impl Eq for Event {}

impl PartialOrd for Event {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Event {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by earliest time, then insertion sequence.
        other
            .time_secs
            .total_cmp(&self.time_secs)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

struct ReadyTurn {
    session_id: usize,
    turn_idx: usize,
    ready_at: f64,
}

struct SimSummary {
    policy_name: &'static str,
    pre_burst_hit_rate: f64,
    prefix_hit_rate: f64,
    total_recompute_tokens: u64,
    ttft_slo_attainment: f64,
    returning_calls_post_burst: usize,
    new_wait_p50: f64,
    new_wait_p95: f64,
    new_wait_max: f64,
    new_sessions_post_burst: usize,
    burst_wait_p50: f64,
    burst_wait_p95: f64,
}

fn percentile(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn run_simulation(trace: &[SessionTrace], mut policy: Policy) -> SimSummary {
    let mut events: BinaryHeap<Event> = BinaryHeap::new();
    let mut seq = 0u64;
    let mut push_event = |heap: &mut BinaryHeap<Event>, time_secs: f64, kind: EventKind| {
        seq += 1;
        heap.push(Event {
            time_secs,
            seq,
            kind,
        });
    };

    for s in trace {
        push_event(
            &mut events,
            s.arrival_secs,
            EventKind::NewSessionCheck { session_id: s.id },
        );
    }

    let mut kv = KvPool::new(KV_CAPACITY_TOKENS);
    let mut ready_queue: VecDeque<ReadyTurn> = VecDeque::new();
    let mut prefill_busy = false;
    // Cumulative prefix tokens already built by each session (prompt + output of completed turns).
    let mut session_prefix: Vec<u64> = vec![0; trace.len()];

    // Pre-burst sanity metrics (`0 <= t < BURST_START_SECS`).
    let mut pre_expected_prefix_tokens: u64 = 0;
    let mut pre_hit_tokens: u64 = 0;

    // Post-burst metrics (`BURST_END_SECS <= t <= SIM_HORIZON_SECS`).
    let mut post_expected_prefix_tokens: u64 = 0;
    let mut post_hit_tokens: u64 = 0;
    let mut post_recompute_tokens: u64 = 0;
    let mut post_returning_calls: usize = 0;
    let mut post_returning_within_slo: usize = 0;
    let mut post_new_waits: Vec<f64> = Vec::new();
    let mut burst_new_waits: Vec<f64> = Vec::new();
    let mut pending_new_sessions: usize = trace.len();

    while let Some(ev) = events.pop() {
        if ev.time_secs > SIM_HORIZON_SECS && pending_new_sessions == 0 {
            break;
        }
        let now = ev.time_secs;

        match ev.kind {
            EventKind::NewSessionCheck { session_id } => {
                let sess = &trace[session_id];
                let queued_for = (now - sess.arrival_secs).max(0.0);
                let init_tokens = sess.turns[0].delta_tokens;

                if let Some(retry_after) = policy.check_new_session(
                    &sess.name,
                    init_tokens,
                    queued_for,
                    now,
                    kv.pinned_tokens(),
                ) {
                    push_event(
                        &mut events,
                        now + retry_after.max(1e-3),
                        EventKind::NewSessionCheck { session_id },
                    );
                } else {
                    pending_new_sessions -= 1;
                    if (BURST_END_SECS..=SIM_HORIZON_SECS).contains(&sess.arrival_secs) {
                        post_new_waits.push(queued_for);
                    } else if (BURST_START_SECS..BURST_END_SECS).contains(&sess.arrival_secs) {
                        burst_new_waits.push(queued_for);
                    }
                    policy.on_dispatched(&sess.name, init_tokens, now);
                    ready_queue.push_back(ReadyTurn {
                        session_id,
                        turn_idx: 0,
                        ready_at: now,
                    });
                }
            }
            EventKind::TurnReady {
                session_id,
                turn_idx,
            } => {
                let sess = &trace[session_id];
                let prompt_tokens = session_prefix[session_id] + sess.turns[turn_idx].delta_tokens;
                policy.on_dispatched(&sess.name, prompt_tokens, now);
                ready_queue.push_back(ReadyTurn {
                    session_id,
                    turn_idx,
                    ready_at: now,
                });
            }
            EventKind::PrefillFree => {
                prefill_busy = false;
            }
            EventKind::TurnComplete {
                session_id,
                turn_idx,
            } => {
                kv.unpin(session_id);
                let sess = &trace[session_id];
                let turn = &sess.turns[turn_idx];
                session_prefix[session_id] += turn.delta_tokens + turn.output_tokens;
                if turn_idx + 1 < sess.turns.len() {
                    push_event(
                        &mut events,
                        now + turn.idle_after_secs,
                        EventKind::TurnReady {
                            session_id,
                            turn_idx: turn_idx + 1,
                        },
                    );
                }
            }
        }

        if !prefill_busy
            && let Some(pos) = ready_queue.iter().position(|item| {
                let turn = &trace[item.session_id].turns[item.turn_idx];
                let target_kv =
                    session_prefix[item.session_id] + turn.delta_tokens + turn.output_tokens;
                kv.can_pin(item.session_id, target_kv)
            })
        {
            let item = ready_queue.remove(pos).expect("index came from position()");
            let sess = &trace[item.session_id];
            let turn = &sess.turns[item.turn_idx];
            let prev_prefix = session_prefix[item.session_id];
            let prompt_tokens = prev_prefix + turn.delta_tokens;
            let target_kv = prompt_tokens + turn.output_tokens;

            let cached = kv.cached_tokens(item.session_id);
            let hit_tokens = if item.turn_idx > 0 {
                cached.min(prev_prefix)
            } else {
                0
            };
            let recompute_tokens = if item.turn_idx > 0 {
                prev_prefix.saturating_sub(hit_tokens)
            } else {
                0
            };
            let prefill_tokens = prompt_tokens.saturating_sub(hit_tokens);

            kv.pin(item.session_id, target_kv);

            let queue_wait = (now - item.ready_at).max(0.0);
            let prefill_time = prefill_tokens as f64 / PREFILL_TOKENS_PER_SEC;
            let ttft_delay = queue_wait + prefill_time;
            let decode_time = turn.output_tokens as f64 / DECODE_TOKENS_PER_SEC;

            if item.turn_idx > 0 && item.ready_at < BURST_START_SECS {
                pre_expected_prefix_tokens += prev_prefix;
                pre_hit_tokens += hit_tokens;
            }
            if now <= SIM_HORIZON_SECS
                && item.turn_idx > 0
                && (BURST_END_SECS..=SIM_HORIZON_SECS).contains(&item.ready_at)
            {
                post_returning_calls += 1;
                post_expected_prefix_tokens += prev_prefix;
                post_hit_tokens += hit_tokens;
                post_recompute_tokens += recompute_tokens;
                if ttft_delay <= RETURNING_TTFT_SLO_SECS {
                    post_returning_within_slo += 1;
                }
            }

            prefill_busy = true;
            let prefill_done = now + prefill_time;
            push_event(&mut events, prefill_done, EventKind::PrefillFree);
            push_event(
                &mut events,
                prefill_done + decode_time,
                EventKind::TurnComplete {
                    session_id: item.session_id,
                    turn_idx: item.turn_idx,
                },
            );
        }
    }

    debug_assert_eq!(pending_new_sessions, 0);

    post_new_waits.sort_by(f64::total_cmp);
    burst_new_waits.sort_by(f64::total_cmp);

    let pre_burst_hit_rate = if pre_expected_prefix_tokens > 0 {
        pre_hit_tokens as f64 / pre_expected_prefix_tokens as f64
    } else {
        1.0
    };
    let prefix_hit_rate = if post_expected_prefix_tokens > 0 {
        post_hit_tokens as f64 / post_expected_prefix_tokens as f64
    } else {
        1.0
    };
    let ttft_slo_attainment = if post_returning_calls > 0 {
        post_returning_within_slo as f64 / post_returning_calls as f64
    } else {
        1.0
    };

    SimSummary {
        policy_name: policy.name(),
        pre_burst_hit_rate,
        prefix_hit_rate,
        total_recompute_tokens: post_recompute_tokens,
        ttft_slo_attainment,
        returning_calls_post_burst: post_returning_calls,
        new_wait_p50: percentile(&post_new_waits, 0.50),
        new_wait_p95: percentile(&post_new_waits, 0.95),
        new_wait_max: post_new_waits.last().copied().unwrap_or(0.0),
        new_sessions_post_burst: post_new_waits.len(),
        burst_wait_p50: percentile(&burst_new_waits, 0.50),
        burst_wait_p95: percentile(&burst_new_waits, 0.95),
    }
}

fn main() {
    let trace = generate_trace(RNG_SEED);

    let ramp_cfg = RampMeterConfig {
        enabled: true,
        capacity_tokens: KV_CAPACITY_TOKENS,
        threshold: 0.85,
        // Bin edges matched to agentic tool-call idle gaps (6s..14s) so completed sessions age
        // into the upper bins and expire cleanly without explicit end_session signals.
        idle_bin_edges: [
            Duration::from_secs(4),
            Duration::from_secs(8),
            Duration::from_secs(12),
            Duration::from_secs(16),
            Duration::from_secs(22),
        ],
        max_new_session_wait: Duration::from_secs_f64(MAX_NEW_SESSION_WAIT_SECS),
        return_probability_priors: [0.95, 0.90, 0.75, 0.25, 0.05, 0.02],
        prior_weight: 6.0,
        observation_decay: 0.98,
        retry_interval: Duration::from_millis(500),
        session_expiry: Some(Duration::from_secs(30)),
    };
    let ramp_gate = RampMeterGateCore::new(ramp_cfg).expect("valid RampMeterConfig");

    let results = [
        run_simulation(&trace, Policy::NoAdmission),
        run_simulation(
            &trace,
            Policy::OccupancyThreshold {
                threshold_frac: OCCUPANCY_THRESHOLD_FRAC,
                max_wait_secs: MAX_NEW_SESSION_WAIT_SECS,
            },
        ),
        run_simulation(&trace, Policy::RampMeter(Box::new(ramp_gate))),
    ];

    println!("RampMeter KV-Metastability Discrete-Event Simulator (seed=0x{RNG_SEED:016x})");
    println!(
        "Trace: {} sessions | KV cap: {} tok | Prefill: {:.0} tok/s | Steady: {:.3}/s | Burst [{:.0}s..{:.0}s]: {:.2}/s",
        trace.len(),
        KV_CAPACITY_TOKENS,
        PREFILL_TOKENS_PER_SEC,
        STEADY_ARRIVAL_RATE,
        BURST_START_SECS,
        BURST_END_SECS,
        BURST_ARRIVAL_RATE,
    );
    println!(
        "Post-burst window: [{:.0}s..{:.0}s] (pending new-session admissions drained past horizon) | Returning-call TTFT-SLO proxy: (queue_wait + prefill_with_recompute) <= {:.2}s",
        BURST_END_SECS, SIM_HORIZON_SECS, RETURNING_TTFT_SLO_SECS,
    );
    println!();
    println!(
        "{:<21} | {:>10} | {:>13} | {:>10} | {:>10} | {:>10} | {:>10} | {:>15}",
        "Policy",
        "Prefix Hit",
        "Recompute Tok",
        "TTFT SLO",
        "Wait p50",
        "Wait p95",
        "Wait max",
        "Burst p50/p95"
    );
    println!("{}", "-".repeat(120));
    for r in &results {
        println!(
            "{:<21} | {:>9.2}% | {:>13} | {:>9.2}% | {:>9.2}s | {:>9.2}s | {:>9.2}s | {:>6.2}s / {:>5.2}s",
            r.policy_name,
            r.prefix_hit_rate * 100.0,
            r.total_recompute_tokens,
            r.ttft_slo_attainment * 100.0,
            r.new_wait_p50,
            r.new_wait_p95,
            r.new_wait_max,
            r.burst_wait_p50,
            r.burst_wait_p95,
        );
    }
    println!();
    for r in &results {
        println!(
            "  {:<21}: pre-burst hit = {:>6.2}%, post-burst returning calls = {}, post-burst new sessions = {}",
            r.policy_name,
            r.pre_burst_hit_rate * 100.0,
            r.returning_calls_post_burst,
            r.new_sessions_post_burst
        );
    }
}
