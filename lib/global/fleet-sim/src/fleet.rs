// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The fleet: routers, network, sessions and perturbations around a set of
//! pool replays, all on one virtual clock.
//!
//! Time advances in windows of `sync_interval_ms`. In each window the fleet
//! first handles its own events (session turns, Relay reports,
//! perturbations), routing requests through the production router and
//! queueing each one for its pool at the time it gets there. It then runs
//! every pool's replay to the end of the window, in parallel, and folds
//! what they report (first tokens, completions) back in. A completion
//! therefore reaches the router at the end of its window at the latest: the
//! quantum bounds how stale the router's in-flight counts are, never what
//! a pool computes.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use aisim_core::replay::{DirectRequest, ReplayRequestContext, ReplayTerminalStatus};
use anyhow::{Result, bail};
use dynamo_global_common::{PoolId, PoolKey};
use dynamo_global_router::affinity::{AffinityConfig, BreakerConfig, tenant_id};
use dynamo_global_router::virtual_clock::{
    VirtualAffinityBackend, VirtualAffinityPolicy, VirtualAffinityStoreConfig, VirtualPolicy,
    VirtualRouterGroup,
};
use dynamo_global_router::{InFlightGuard, LoadReport, Pool, RelaySource, RoutingRequest};
use url::Url;
use uuid::Uuid;

use crate::config::{FleetSimConfig, PoolConfig, RoutingConfig, ScheduledEvent, SessionConfig};
use crate::network::{GIB, Network, Rng, Transmission};
use crate::output::{
    EventExecutionRecord, FleetSimOutput, PoolGenerationRecord, RegionStats, RequestRecord,
};
use crate::pool::{Arrival, KvGauges, PoolEventKind, PoolReplay, Progress};

const MIN_RELAY_WINDOW_MS: u64 = 50;

/// Run a simulation to completion.
pub fn run_simulation(config: FleetSimConfig) -> Result<FleetSimOutput> {
    let wall_start = Instant::now();
    let mut fleet = Fleet::new(config)?;
    fleet.run()?;
    fleet.into_output(wall_start)
}

#[derive(Debug)]
enum EventKind {
    SessionTurn {
        session_idx: usize,
        turn_idx: usize,
    },
    /// The response has fully reached the client.
    ClientComplete {
        req_id: u64,
    },
    RelayTick {
        slot: usize,
    },
    DeliverRelayReport {
        target_region: String,
        pool_id: PoolId,
        source: RelaySource,
        load: LoadReport,
        kv: KvGauges,
    },
    StartPerturbation {
        event_idx: usize,
    },
    EndPerturbation {
        event_idx: usize,
    },
}

struct SimEvent {
    at_ms: f64,
    seq: u64,
    kind: EventKind,
}

impl PartialEq for SimEvent {
    fn eq(&self, other: &Self) -> bool {
        self.at_ms == other.at_ms && self.seq == other.seq
    }
}
impl Eq for SimEvent {}
impl PartialOrd for SimEvent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for SimEvent {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap: earliest first, then insertion order.
        other
            .at_ms
            .total_cmp(&self.at_ms)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

/// The replay currently serving a pool.
struct Generation {
    id: u64,
    replay: PoolReplay,
    /// Routed requests not yet released to the replay.
    outbox: Vec<Arrival>,
    record_idx: usize,
}

struct PoolSlot {
    cfg: PoolConfig,
    pool: Pool,
    runtime_id: u64,
    /// Not taken down by an outage or a scale to zero.
    healthy: bool,
    joins_at_ms: f64,
    relay_suppressed: bool,
    max_concurrency: u64,
    in_flight: u64,
    generating: u64,
    peak_in_flight: u64,
    kv: KvGauges,
    generation: Option<Generation>,
    generations: u64,
}

impl PoolSlot {
    fn new(cfg: PoolConfig, runtime_id: u64) -> Result<Self> {
        let key = PoolKey::new(&cfg.region, "dynamo", &cfg.id)?;
        let frontend = Url::parse(&format!("http://{}:8000", cfg.id.replace('/', "-")))?;
        let pool = Pool::new(&key, &cfg.model, &cfg.region, vec![frontend]);
        let max_concurrency = cfg
            .max_concurrency
            .unwrap_or_else(|| cfg.engine.max_concurrency())
            .max(1);
        let kv = KvGauges {
            active_blocks: 0,
            total_blocks: cfg.engine.total_kv_blocks(),
        };
        Ok(Self {
            cfg,
            pool,
            runtime_id,
            healthy: false,
            joins_at_ms: 0.0,
            relay_suppressed: false,
            max_concurrency,
            in_flight: 0,
            generating: 0,
            peak_in_flight: 0,
            kv,
            generation: None,
            generations: 0,
        })
    }

    fn window(&self) -> Duration {
        Duration::from_millis(self.cfg.relay_report_window_ms.max(MIN_RELAY_WINDOW_MS))
    }

    fn relay_source(&self) -> RelaySource {
        RelaySource {
            runtime_id: self.runtime_id,
            incarnation: self.generations,
        }
    }

    fn load_report(&self) -> LoadReport {
        LoadReport {
            in_flight: self.in_flight,
            generating: self.generating,
            max_concurrency: Some(self.max_concurrency),
            window: self.window(),
        }
    }

    fn selectable(&self, now_ms: f64, model: &str) -> bool {
        self.healthy
            && self.generation.is_some()
            && now_ms >= self.joins_at_ms
            && self.cfg.model == model
    }
}

struct Outcome {
    ok: bool,
    status_code: u16,
    ttft_ms: Option<f64>,
    itl_ms: Option<f64>,
    e2e_ms: f64,
    output_tokens: usize,
    error: Option<String>,
}

struct InFlight {
    session_idx: usize,
    turn_idx: usize,
    slot: usize,
    generation: u64,
    sent_at_ms: f64,
    resp_bytes: u64,
    egress_bytes: u64,
    /// Pool time of the first token, and the response's trip back.
    first_token: Option<(f64, Transmission)>,
    /// Set once the pool finishes it; the record is written when the
    /// response reaches the client.
    outcome: Option<Outcome>,
    _guard: InFlightGuard,
}

struct Fleet {
    duration_ms: f64,
    drain_limit_ms: f64,
    sync_ms: f64,
    prefix_block_tokens: usize,
    sessions: Vec<SessionConfig>,
    events: Vec<ScheduledEvent>,
    regions: Vec<String>,
    network: Network,
    rng: Rng,
    backend: Arc<VirtualAffinityBackend>,
    routers: BTreeMap<String, VirtualRouterGroup>,
    slots: Vec<PoolSlot>,
    slot_by_id: HashMap<String, usize>,
    slot_by_pool_id: HashMap<PoolId, usize>,
    heap: BinaryHeap<SimEvent>,
    next_seq: u64,
    clock_ms: f64,
    in_flight: BTreeMap<u64, InFlight>,
    next_req_id: u64,
    records: Vec<RequestRecord>,
    executed: Vec<EventExecutionRecord>,
    generation_records: Vec<PoolGenerationRecord>,
    retired: Vec<PoolReplay>,
    egress_bytes: u64,
    egress_cost_usd: f64,
}

fn build_policy(cfg: &RoutingConfig) -> VirtualPolicy {
    match cfg.policy.as_str() {
        "round_robin" => VirtualPolicy::RoundRobin,
        "least_in_flight" => VirtualPolicy::LeastInFlight,
        _ => VirtualPolicy::Affinity(VirtualAffinityPolicy {
            headroom_factor: cfg.headroom_factor,
            idle_ttl: Duration::from_secs(cfg.idle_ttl_sec.max(1)),
            cache_ttl: cfg.cache_ttl_sec.map(|s| Duration::from_secs(s.max(1))),
            cache_capacity: cfg.cache_capacity.max(1),
            config: AffinityConfig {
                scope: "fleet-sim".into(),
                policy: "headroom-v1".into(),
                timeout: Duration::from_millis(cfg.timeout_ms.max(1)),
                breaker: BreakerConfig {
                    failures: cfg.breaker_failures.max(1),
                    cooldown: Duration::from_millis(cfg.breaker_cooldown_ms.max(1)),
                },
            },
        }),
    }
}

impl Fleet {
    fn new(config: FleetSimConfig) -> Result<Self> {
        if !(config.sync_interval_ms.is_finite() && config.sync_interval_ms > 0.0) {
            bail!(
                "sync_interval_ms must be positive, got {}",
                config.sync_interval_ms
            );
        }
        let mut regions: Vec<String> = config
            .regions
            .iter()
            .cloned()
            .chain(config.sessions.iter().map(|s| s.client_region.clone()))
            .chain(config.pools.iter().map(|p| p.region.clone()))
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        regions.sort();

        let network = Network::new(
            &config.links,
            &config.regions,
            config.default_rtt_ms,
            config.default_bandwidth_gbps,
        );
        let store = &config.routing.affinity_store;
        let backend = VirtualAffinityBackend::new(
            VirtualAffinityStoreConfig {
                read_latency_ms: store.read_latency_ms,
                write_latency_ms: store.write_latency_ms,
                mrec_replication_lag_ms: store.mrec_replication_lag_ms,
                strongly_consistent: store.kind != "dynamodb_mrec",
            },
            config.regions.clone(),
        );
        let policy = build_policy(&config.routing);
        let routers = regions
            .iter()
            .map(|region| {
                let group = VirtualRouterGroup::new(
                    region.clone(),
                    config.ingress_replicas_per_region.max(1),
                    policy.clone(),
                    Some(Arc::clone(&backend)),
                );
                (region.clone(), group)
            })
            .collect();

        let mut slots = Vec::with_capacity(config.pools.len());
        for (idx, cfg) in config.pools.into_iter().enumerate() {
            slots.push(PoolSlot::new(cfg, idx as u64 + 1)?);
        }
        let slot_by_id = slots
            .iter()
            .enumerate()
            .map(|(i, s)| (s.cfg.id.clone(), i))
            .collect();
        let slot_by_pool_id = slots
            .iter()
            .enumerate()
            .map(|(i, s)| (s.pool.id.clone(), i))
            .collect();

        let mut fleet = Self {
            duration_ms: config.duration_ms,
            drain_limit_ms: config.drain_limit_ms.max(0.0),
            sync_ms: config.sync_interval_ms,
            prefix_block_tokens: config.prefix_block_tokens.max(1),
            sessions: config.sessions,
            events: config.events,
            regions,
            network,
            rng: Rng::new(config.seed),
            backend,
            routers,
            slots,
            slot_by_id,
            slot_by_pool_id,
            heap: BinaryHeap::new(),
            next_seq: 1,
            clock_ms: 0.0,
            in_flight: BTreeMap::new(),
            next_req_id: 1,
            records: Vec::new(),
            executed: Vec::new(),
            generation_records: Vec::new(),
            retired: Vec::new(),
            egress_bytes: 0,
            egress_cost_usd: 0.0,
        };
        fleet.update_router_rtts();
        for slot in 0..fleet.slots.len() {
            fleet.start_generation(slot, 0.0)?;
        }
        fleet.seed_events();
        Ok(fleet)
    }

    fn push(&mut self, at_ms: f64, kind: EventKind) {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.heap.push(SimEvent { at_ms, seq, kind });
    }

    fn seed_events(&mut self) {
        for idx in 0..self.sessions.len() {
            let s = &self.sessions[idx];
            if !s.turns.is_empty() && s.start_ms <= self.duration_ms {
                let at = s.start_ms.max(0.0);
                self.push(
                    at,
                    EventKind::SessionTurn {
                        session_idx: idx,
                        turn_idx: 0,
                    },
                );
            }
        }
        for slot in 0..self.slots.len() {
            let first_tick = self.slots[slot].window().as_millis() as f64;
            if first_tick <= self.duration_ms {
                self.push(first_tick, EventKind::RelayTick { slot });
            }
        }
        for idx in 0..self.events.len() {
            let (at_ms, duration_ms) = (self.events[idx].at_ms, self.events[idx].duration_ms);
            if at_ms > self.duration_ms {
                continue;
            }
            self.push(
                at_ms.max(0.0),
                EventKind::StartPerturbation { event_idx: idx },
            );
            if let Some(dur) = duration_ms {
                let end_ms = at_ms + dur;
                if dur > 0.0 && end_ms <= self.duration_ms + 1.0 {
                    self.push(end_ms, EventKind::EndPerturbation { event_idx: idx });
                }
            }
        }
    }

    fn update_router_rtts(&self) {
        for (src, group) in &self.routers {
            let rtts = self
                .regions
                .iter()
                .filter(|dst| *dst != src)
                .map(|dst| {
                    let rtt_ms = self.network.rtt_ms(src, dst).max(0.0);
                    (dst.clone(), Duration::from_secs_f64(rtt_ms / 1000.0))
                })
                .collect();
            group.set_region_round_trips(rtts);
        }
    }

    /// Start a cold replay for a pool. It joins the router's candidates
    /// once its startup delay has passed.
    fn start_generation(&mut self, slot_idx: usize, now_ms: f64) -> Result<()> {
        let slot = &mut self.slots[slot_idx];
        slot.generations += 1;
        let id = slot.generations;
        let replay = PoolReplay::spawn(
            format!("{}#{id}", slot.cfg.id),
            &slot.cfg.engine,
            slot.window().as_millis() as f64,
        )?;
        let joins_at_ms = now_ms + slot.cfg.engine.startup_delay_ms.max(0.0);
        self.generation_records.push(PoolGenerationRecord {
            pool_id: slot.cfg.id.clone(),
            generation: id,
            started_ms: now_ms,
            joined_ms: joins_at_ms,
            retired_ms: None,
            requests: 0,
        });
        slot.generation = Some(Generation {
            id,
            replay,
            outbox: Vec::new(),
            record_idx: self.generation_records.len() - 1,
        });
        slot.healthy = true;
        slot.joins_at_ms = joins_at_ms;
        slot.in_flight = 0;
        slot.generating = 0;
        slot.kv = KvGauges {
            active_blocks: 0,
            total_blocks: slot.cfg.engine.total_kv_blocks(),
        };
        let (source, report, kv) = (slot.relay_source(), slot.load_report(), slot.kv);
        let pool_id = slot.pool.id.clone();
        for group in self.routers.values() {
            group.broadcast_load_report(&pool_id, source, report, now_ms);
            group.broadcast_kv_report(
                &pool_id,
                source,
                kv.active_blocks,
                kv.total_blocks,
                report.window,
                now_ms,
            );
        }
        Ok(())
    }

    /// Take a pool's replay out of service. Requests it has not finished
    /// fail; the router forgets the pool.
    fn retire_generation(&mut self, slot_idx: usize, now_ms: f64) {
        let slot = &mut self.slots[slot_idx];
        slot.healthy = false;
        let Some(generation) = slot.generation.take() else {
            return;
        };
        generation.replay.retire();
        self.retired.push(generation.replay);
        self.generation_records[generation.record_idx].retired_ms = Some(now_ms);
        slot.in_flight = 0;
        slot.generating = 0;
        slot.kv.active_blocks = 0;
        let pool_id = slot.pool.id.clone();
        for group in self.routers.values() {
            group.forget_pool(&pool_id);
        }
        let lost: Vec<u64> = self
            .in_flight
            .iter()
            .filter(|(_, r)| {
                r.slot == slot_idx && r.generation == generation.id && r.outcome.is_none()
            })
            .map(|(&id, _)| id)
            .collect();
        for req_id in lost {
            let req = self.in_flight.remove(&req_id).unwrap();
            let outcome = Outcome {
                ok: false,
                status_code: 503,
                ttft_ms: None,
                itl_ms: None,
                e2e_ms: now_ms - req.sent_at_ms,
                output_tokens: 0,
                error: Some("pool outage during in-flight generation".into()),
            };
            self.write_record(&req, &outcome);
        }
    }

    fn write_record(&mut self, req: &InFlight, outcome: &Outcome) {
        let sess = &self.sessions[req.session_idx];
        let turn = &sess.turns[req.turn_idx];
        let slot = &self.slots[req.slot];
        self.records.push(RequestRecord {
            stream_id: sess.stream_id.clone(),
            tenant_id: sess.tenant_id.clone(),
            client_region: sess.client_region.clone(),
            model: turn.model.clone(),
            session_id: Some(sess.session_id.clone()),
            ok: outcome.ok,
            status_code: Some(outcome.status_code),
            pool_id: Some(slot.cfg.id.clone()),
            pool_region: Some(slot.cfg.region.clone()),
            sent_at_ms: req.sent_at_ms,
            ttft_ms: outcome.ttft_ms,
            itl_ms: outcome.itl_ms,
            e2e_ms: Some(outcome.e2e_ms),
            input_tokens: turn.input_tokens,
            output_tokens: outcome.output_tokens,
            egress_bytes: req.egress_bytes,
            error: outcome.error.clone(),
        });
    }

    fn run(&mut self) -> Result<()> {
        let hard_stop_ms = self.duration_ms + self.drain_limit_ms;
        let mut window_start = 0.0;
        loop {
            let window_end = window_start + self.sync_ms;
            while self.heap.peek().is_some_and(|e| e.at_ms < window_end) {
                let event = self.heap.pop().unwrap();
                self.clock_ms = self.clock_ms.max(event.at_ms);
                self.handle(event.kind)?;
            }
            self.advance_pools(window_end)?;
            self.clock_ms = self.clock_ms.max(window_end);
            window_start = window_end;

            if window_start > self.duration_ms && self.in_flight.is_empty() {
                break;
            }
            if window_start >= hard_stop_ms {
                break;
            }
            // Nothing is in flight anywhere, so the pools have nothing to
            // simulate until the next fleet event.
            if self.in_flight.is_empty() {
                match self.heap.peek() {
                    Some(next) => window_start = f64::max(window_start, next.at_ms),
                    None if window_start > self.duration_ms => break,
                    None => window_start = self.duration_ms.max(window_start),
                }
            }
        }
        Ok(())
    }

    fn advance_pools(&mut self, until_ms: f64) -> Result<()> {
        for slot in &mut self.slots {
            if let Some(generation) = &mut slot.generation {
                let (mut due, later): (Vec<_>, Vec<_>) = generation
                    .outbox
                    .drain(..)
                    .partition(|a| a.at_ms < until_ms);
                generation.outbox = later;
                due.sort_by(|a, b| a.at_ms.total_cmp(&b.at_ms));
                generation.replay.advance(until_ms, due)?;
            }
        }
        for slot_idx in 0..self.slots.len() {
            let Some(generation) = &mut self.slots[slot_idx].generation else {
                continue;
            };
            let id = generation.id;
            let progress = generation.replay.progress()?;
            self.apply_progress(slot_idx, id, progress);
        }
        Ok(())
    }

    fn apply_progress(&mut self, slot_idx: usize, generation: u64, progress: Progress) {
        let slot = &mut self.slots[slot_idx];
        if let Some(kv) = progress.kv.filter(|kv| kv.total_blocks > 0) {
            slot.kv = kv;
        }
        for event in progress.events {
            let req_id = event.uuid.as_u128() as u64;
            let Some(req) = self.in_flight.get_mut(&req_id) else {
                continue;
            };
            if req.slot != slot_idx || req.generation != generation || req.outcome.is_some() {
                continue;
            }
            let sess = &self.sessions[req.session_idx];
            let turn = &sess.turns[req.turn_idx];
            match event.kind {
                PoolEventKind::FirstToken => {
                    slot.generating += 1;
                    let back = self.network.transmit(
                        &slot.cfg.region,
                        &sess.client_region,
                        event.at_ms,
                        req.resp_bytes,
                        &mut self.rng,
                    );
                    self.egress_cost_usd += back.cost_usd;
                    req.first_token = Some((event.at_ms, back));
                }
                PoolEventKind::Finished(status) => {
                    slot.in_flight = slot.in_flight.saturating_sub(1);
                    if req.first_token.is_some() {
                        slot.generating = slot.generating.saturating_sub(1);
                    }
                    let (outcome, done_at_ms) = match (status, req.first_token) {
                        (ReplayTerminalStatus::Completed, Some((first_ms, back))) => {
                            let done_at_ms = event.at_ms + back.delay_ms;
                            let outcome = if back.dropped {
                                Outcome {
                                    ok: false,
                                    status_code: 502,
                                    ttft_ms: None,
                                    itl_ms: None,
                                    e2e_ms: done_at_ms - req.sent_at_ms,
                                    output_tokens: 0,
                                    error: Some("network packet loss on return hop".into()),
                                }
                            } else {
                                let decode_tokens = turn.output_tokens.max(2) - 1;
                                Outcome {
                                    ok: true,
                                    status_code: 200,
                                    ttft_ms: Some(first_ms + back.delay_ms - req.sent_at_ms),
                                    itl_ms: Some((event.at_ms - first_ms) / decode_tokens as f64),
                                    e2e_ms: done_at_ms - req.sent_at_ms,
                                    output_tokens: turn.output_tokens,
                                    error: None,
                                }
                            };
                            (outcome, done_at_ms)
                        }
                        (status, _) => {
                            let done_at_ms = event.at_ms
                                + self
                                    .network
                                    .one_way_ms(&slot.cfg.region, &sess.client_region);
                            let (status_code, error) = match status {
                                ReplayTerminalStatus::Rejected => {
                                    (503, "rejected by pool admission".to_string())
                                }
                                other => (500, format!("pool reported {other:?}").to_lowercase()),
                            };
                            let outcome = Outcome {
                                ok: false,
                                status_code,
                                ttft_ms: None,
                                itl_ms: None,
                                e2e_ms: done_at_ms - req.sent_at_ms,
                                output_tokens: 0,
                                error: Some(error),
                            };
                            (outcome, done_at_ms)
                        }
                    };
                    req.outcome = Some(outcome);
                    let seq = self.next_seq;
                    self.next_seq += 1;
                    self.heap.push(SimEvent {
                        at_ms: done_at_ms,
                        seq,
                        kind: EventKind::ClientComplete { req_id },
                    });
                }
            }
        }
    }

    fn handle(&mut self, kind: EventKind) -> Result<()> {
        let now_ms = self.clock_ms;
        match kind {
            EventKind::SessionTurn {
                session_idx,
                turn_idx,
            } => self.route_turn(session_idx, turn_idx, now_ms),
            EventKind::ClientComplete { req_id } => {
                self.complete(req_id, now_ms);
                Ok(())
            }
            EventKind::RelayTick { slot } => {
                self.relay_tick(slot, now_ms);
                Ok(())
            }
            EventKind::DeliverRelayReport {
                target_region,
                pool_id,
                source,
                load,
                kv,
            } => {
                if let Some(group) = self.routers.get(&target_region) {
                    group.broadcast_load_report(&pool_id, source, load, now_ms);
                    group.broadcast_kv_report(
                        &pool_id,
                        source,
                        kv.active_blocks,
                        kv.total_blocks,
                        load.window,
                        now_ms,
                    );
                }
                Ok(())
            }
            EventKind::StartPerturbation { event_idx } => {
                self.start_perturbation(event_idx, now_ms)
            }
            EventKind::EndPerturbation { event_idx } => self.end_perturbation(event_idx, now_ms),
        }
    }

    fn route_turn(&mut self, session_idx: usize, turn_idx: usize, now_ms: f64) -> Result<()> {
        if now_ms > self.duration_ms {
            return Ok(());
        }
        let sess = &self.sessions[session_idx];
        let turn = &sess.turns[turn_idx];
        let candidates: Vec<&Pool> = self
            .slots
            .iter()
            .filter(|s| s.selectable(now_ms, &turn.model))
            .map(|s| &s.pool)
            .collect();
        let tenant_hash = tenant_id(sess.credential_id.as_deref());
        let routing_req = RoutingRequest::new(&turn.model)
            .with_session(sess.use_session_header.then_some(sess.session_id.as_str()))
            .with_tenant(&tenant_hash);
        let decision =
            self.routers[&sess.client_region].select_at(now_ms, &routing_req, &candidates);
        let Some(decision) = decision else {
            self.records.push(RequestRecord {
                stream_id: sess.stream_id.clone(),
                tenant_id: sess.tenant_id.clone(),
                client_region: sess.client_region.clone(),
                model: turn.model.clone(),
                session_id: Some(sess.session_id.clone()),
                ok: false,
                status_code: Some(503),
                pool_id: None,
                pool_region: None,
                sent_at_ms: now_ms,
                ttft_ms: None,
                itl_ms: None,
                e2e_ms: Some(1.0),
                input_tokens: turn.input_tokens,
                output_tokens: 0,
                egress_bytes: 0,
                error: Some("no healthy candidate pool".into()),
            });
            return Ok(());
        };

        let slot_idx = self.slot_by_pool_id[&decision.pool_id];
        let pool_region = self.slots[slot_idx].cfg.region.clone();
        let client_region = sess.client_region.clone();
        // Prompt ~4 bytes/token plus JSON overhead; SSE output ~5 bytes/token.
        let req_bytes = (turn.input_tokens as u64) * 4 + 256;
        let resp_bytes = (turn.output_tokens as u64) * 5 + 256;
        let out = self.network.transmit(
            &client_region,
            &pool_region,
            now_ms + decision.affinity_overhead_ms,
            req_bytes,
            &mut self.rng,
        );
        self.egress_cost_usd += out.cost_usd;
        let egress_bytes = if client_region != pool_region {
            req_bytes + resp_bytes
        } else {
            0
        };
        self.egress_bytes += egress_bytes;

        let req_id = self.next_req_id;
        self.next_req_id += 1;
        let slot = &mut self.slots[slot_idx];
        let generation = slot
            .generation
            .as_mut()
            .expect("selectable pools have a generation");
        let req = InFlight {
            session_idx,
            turn_idx,
            slot: slot_idx,
            generation: generation.id,
            sent_at_ms: now_ms,
            resp_bytes,
            egress_bytes,
            first_token: None,
            outcome: None,
            _guard: decision.in_flight_guard,
        };
        if out.dropped {
            let outcome = Outcome {
                ok: false,
                status_code: 502,
                ttft_ms: None,
                itl_ms: None,
                e2e_ms: decision.affinity_overhead_ms + out.delay_ms,
                output_tokens: 0,
                error: Some("network packet loss on outbound hop".into()),
            };
            self.write_record(&req, &outcome);
            return Ok(());
        }

        let sess = &self.sessions[session_idx];
        let turn = &sess.turns[turn_idx];
        generation.outbox.push(Arrival {
            at_ms: now_ms + decision.affinity_overhead_ms + out.delay_ms,
            request: DirectRequest {
                tokens: prompt_tokens(
                    &turn.prefix_hashes,
                    turn.input_tokens,
                    self.prefix_block_tokens,
                    req_id,
                ),
                max_output_tokens: turn.output_tokens.max(1),
                uuid: Some(Uuid::from_u128(req_id as u128)),
                replay_context: Some(ReplayRequestContext {
                    session_id: sess.use_session_header.then(|| sess.session_id.clone()),
                    turn_index: Some(turn_idx),
                    ..Default::default()
                }),
                ..Default::default()
            },
        });
        self.generation_records[generation.record_idx].requests += 1;
        slot.in_flight += 1;
        slot.peak_in_flight = slot.peak_in_flight.max(slot.in_flight);
        self.in_flight.insert(req_id, req);
        Ok(())
    }

    fn complete(&mut self, req_id: u64, now_ms: f64) {
        let Some(mut req) = self.in_flight.remove(&req_id) else {
            return;
        };
        let outcome = req
            .outcome
            .take()
            .expect("completed requests have an outcome");
        self.write_record(&req, &outcome);
        let (session_idx, turn_idx) = (req.session_idx, req.turn_idx);
        // Releases the router replica's in-flight count.
        drop(req);
        let turns = &self.sessions[session_idx].turns;
        if outcome.ok && turn_idx + 1 < turns.len() {
            let next_at = now_ms + turns[turn_idx].tool_wait_ms.max(0.0);
            if next_at <= self.duration_ms {
                self.push(
                    next_at,
                    EventKind::SessionTurn {
                        session_idx,
                        turn_idx: turn_idx + 1,
                    },
                );
            }
        }
    }

    fn relay_tick(&mut self, slot_idx: usize, now_ms: f64) {
        if now_ms > self.duration_ms {
            return;
        }
        let slot = &self.slots[slot_idx];
        let window_ms = slot.window().as_millis() as f64;
        if slot.healthy && slot.generation.is_some() && !slot.relay_suppressed {
            let (source, load, kv) = (slot.relay_source(), slot.load_report(), slot.kv);
            let (pool_id, src_region) = (slot.pool.id.clone(), slot.cfg.region.clone());
            for dst in self.regions.clone() {
                let delay_ms = self.network.one_way_ms(&src_region, &dst);
                self.push(
                    now_ms + delay_ms,
                    EventKind::DeliverRelayReport {
                        target_region: dst,
                        pool_id: pool_id.clone(),
                        source,
                        load,
                        kv,
                    },
                );
            }
        }
        if now_ms + window_ms <= self.duration_ms {
            self.push(now_ms + window_ms, EventKind::RelayTick { slot: slot_idx });
        }
    }

    fn executed(&mut self, at_ms: f64, event_type: &str, reason: String) {
        self.executed.push(EventExecutionRecord {
            at_ms,
            event_type: event_type.into(),
            status: "executed".into(),
            reason: Some(reason),
        });
    }

    fn event_slot(&self, event_idx: usize) -> Option<(usize, String)> {
        let pool_id = self.events[event_idx].pool_id.as_ref()?;
        Some((*self.slot_by_id.get(pool_id)?, pool_id.clone()))
    }

    fn start_perturbation(&mut self, event_idx: usize, now_ms: f64) -> Result<()> {
        let ev = self.events[event_idx].clone();
        let kind = ev.event_type.as_str();
        match kind {
            "pool_outage" => {
                if let Some((slot, pid)) = self.event_slot(event_idx) {
                    self.retire_generation(slot, now_ms);
                    self.executed(now_ms, kind, format!("took pool {pid} offline"));
                }
            }
            "pool_restore" => {
                if let Some((slot, pid)) = self.event_slot(event_idx) {
                    if !self.slots[slot].healthy {
                        self.start_generation(slot, now_ms)?;
                    }
                    let generation = self.slots[slot].generations;
                    self.executed(
                        now_ms,
                        kind,
                        format!("restored pool {pid} (generation {generation})"),
                    );
                }
            }
            "pool_scale" => {
                if let Some((slot_idx, pid)) = self.event_slot(event_idx) {
                    let workers = ev.replicas.unwrap_or(1);
                    if workers == 0 {
                        self.retire_generation(slot_idx, now_ms);
                    } else {
                        let slot = &mut self.slots[slot_idx];
                        let before = slot.cfg.engine.decode_workers() as f64;
                        slot.cfg.engine.scale_to(workers);
                        let scale = slot.cfg.engine.decode_workers() as f64 / before;
                        slot.max_concurrency =
                            ((slot.max_concurrency as f64 * scale).round() as u64).max(1);
                        slot.kv.total_blocks = slot.cfg.engine.total_kv_blocks();
                        match &slot.generation {
                            Some(generation) if slot.healthy => {
                                generation.replay.set_workers(&slot.cfg.engine)
                            }
                            _ => self.start_generation(slot_idx, now_ms)?,
                        }
                    }
                    self.executed(
                        now_ms,
                        kind,
                        format!("scaled pool {pid} to {workers} replicas"),
                    );
                }
            }
            "link_degrade" => {
                if let (Some(a), Some(b)) = (&ev.from_region, &ev.to_region) {
                    self.network.degrade(
                        a,
                        b,
                        ev.override_rtt_ms,
                        ev.override_bandwidth_gbps,
                        ev.loss_rate,
                    );
                    self.update_router_rtts();
                    self.executed(now_ms, kind, format!("degraded link {a}<->{b}"));
                }
            }
            "relay_drop" => {
                if let Some((slot, pid)) = self.event_slot(event_idx) {
                    self.slots[slot].relay_suppressed = true;
                    self.executed(now_ms, kind, format!("suppressed Relay reports from {pid}"));
                }
            }
            "affinity_store_outage" => {
                self.backend.set_outage(ev.region.as_deref(), true);
                self.executed(
                    now_ms,
                    kind,
                    format!("injected affinity store outage in {:?}", ev.region),
                );
            }
            other => self.executed.push(EventExecutionRecord {
                at_ms: now_ms,
                event_type: other.into(),
                status: "skipped".into(),
                reason: Some("unknown event type".into()),
            }),
        }
        Ok(())
    }

    fn end_perturbation(&mut self, event_idx: usize, now_ms: f64) -> Result<()> {
        let ev = self.events[event_idx].clone();
        match ev.event_type.as_str() {
            "pool_outage" => {
                if let Some((slot, _)) = self.event_slot(event_idx)
                    && !self.slots[slot].healthy
                {
                    self.start_generation(slot, now_ms)?;
                }
            }
            "link_degrade" => {
                if let (Some(a), Some(b)) = (&ev.from_region, &ev.to_region) {
                    self.network.restore(a, b);
                    self.update_router_rtts();
                }
            }
            "relay_drop" => {
                if let Some((slot, _)) = self.event_slot(event_idx) {
                    self.slots[slot].relay_suppressed = false;
                }
            }
            "affinity_store_outage" => self.backend.set_outage(ev.region.as_deref(), false),
            _ => {}
        }
        Ok(())
    }

    fn into_output(mut self, wall_start: Instant) -> Result<FleetSimOutput> {
        let unfinished: Vec<u64> = self.in_flight.keys().copied().collect();
        for req_id in unfinished {
            let req = self.in_flight.remove(&req_id).unwrap();
            let outcome = Outcome {
                ok: false,
                status_code: 504,
                ttft_ms: None,
                itl_ms: None,
                e2e_ms: self.clock_ms - req.sent_at_ms,
                output_tokens: 0,
                error: Some("still in flight when the simulation ended".into()),
            };
            self.write_record(&req, &outcome);
        }
        let mut replays: Vec<PoolReplay> = self
            .slots
            .iter_mut()
            .filter_map(|s| s.generation.take().map(|g| g.replay))
            .collect();
        replays.append(&mut self.retired);
        for replay in replays {
            replay.finish()?;
        }

        let router_stats_by_region = self
            .routers
            .iter()
            .map(|(region, group)| {
                let st = group.stats();
                let stats = RegionStats {
                    affinity_hits: st.affinity_hits,
                    affinity_misses: st.affinity_misses,
                    affinity_creates: st.affinity_creates,
                    affinity_moves: st.affinity_moves,
                    affinity_refreshes: st.affinity_refreshes,
                    affinity_conflicts: st.affinity_conflicts,
                    affinity_failures: st.affinity_failures,
                    affinity_timeouts: st.affinity_timeouts,
                    affinity_skipped: st.affinity_skipped,
                    cache_hits: st.cache_hits,
                    cache_misses: st.cache_misses,
                    per_replica_requests: st.per_replica_requests,
                };
                (region.clone(), stats)
            })
            .collect();
        let pool_peaks = self
            .slots
            .iter()
            .map(|s| (s.cfg.id.clone(), s.peak_in_flight))
            .collect();
        Ok(FleetSimOutput {
            records: self.records,
            router_stats_by_region,
            events: self.executed,
            pool_peaks,
            pool_generations: self.generation_records,
            total_egress_gb: self.egress_bytes as f64 / GIB,
            estimated_egress_cost_usd: self.egress_cost_usd,
            simulated_wall_ms: wall_start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

const VOCAB: u64 = 100_000;

/// Prompt tokens for a request: `block_tokens` tokens per prefix hash, equal
/// for equal hashes, then tokens unique to the request.
pub(crate) fn prompt_tokens(
    prefix_hashes: &[u64],
    input_tokens: usize,
    block_tokens: usize,
    req_id: u64,
) -> Vec<u32> {
    let len = input_tokens.max(1);
    let token = |seed: u64, i: u64| (splitmix64(seed ^ splitmix64(i)) % VOCAB) as u32 + 1;
    let mut tokens = Vec::with_capacity(len);
    'blocks: for &hash in prefix_hashes {
        for i in 0..block_tokens as u64 {
            if tokens.len() == len {
                break 'blocks;
            }
            tokens.push(token(hash, i));
        }
    }
    let unique_seed = splitmix64(req_id ^ 0x05EE_D0FF_1EE7);
    let mut i = 0;
    while tokens.len() < len {
        tokens.push(token(unique_seed, i));
        i += 1;
    }
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_prefix_hashes_give_shared_tokens() {
        let a = prompt_tokens(&[7, 8], 200, 64, 1);
        let b = prompt_tokens(&[7, 9], 200, 64, 2);
        assert_eq!(a.len(), 200);
        assert_eq!(a[..64], b[..64]);
        assert_ne!(a[64..128], b[64..128]);
        assert_ne!(a[128..], b[128..]);
        assert_eq!(prompt_tokens(&[7, 8], 100, 64, 1), a[..100]);
    }
}
