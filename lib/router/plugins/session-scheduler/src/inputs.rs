// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What the scheduler reads from the router, each behind one narrow trait or struct, so the
//! logic is tested without a router. Lifecycle events are read directly in `plugin.rs`
//! (`on_event`).
//!
//! | Input | Where it comes from |
//! | --- | --- |
//! | [`Identity`]: trusted tenant and tier | [`MetadataIdentity`] reads the request's metadata |
//! | [`TurnHints`]: next think time, next-turn tokens | [`HeaderHints`] reads the `x-dynamo-hint-*` headers; osl from `nvext.agent_hints.osl` |
//! | [`PoolView`]: HOT (decode HBM), TOTAL (prefill HBM + DRAM in disagg), decode batch | [`RouterPool`] reads the context's worker pools and forward passes |
//! | [`ForwardPass`]: measured step times | the router's forward passes, drained on each classify and sweep |
//! | `metrics::MetricsSink`, `telemetry::Telemetry`: export | both register on the context's metrics registry |
//! | [`PoolView::decode_ranks`]: each decode rank's `max_num_seqs` and turns in flight | [`RouterPool`], with the scheduler's own [`DecodeLedger`]; [`ClassifierWorkers`] reads `WorkerInfo::max_num_seqs` |
//! | class at decode selection | the [`DecodeLedger`] |

use std::collections::HashMap;
use std::sync::Arc;

use dynamo_kv_router::plugins::request_classifier::{
    ClassifyRequest, ForwardPass as CoreForwardPass, PoolWorker, RequestClassifierContext,
    RequestInfo, SessionContext, WorkerInfo, WorkerType, WorkerWithDpRank,
};
use parking_lot::Mutex;
use tokio::sync::broadcast;

use crate::config::KvAware;
use crate::decode_ledger::DecodeLedger;

/// Who a request belongs to, as the gateway says.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RequestIdentity {
    pub tenant: Option<String>,
    pub tier: Option<String>,
    pub class: Option<String>,
}

/// Reads tenant, tier and class for a request.
pub trait Identity: Send + Sync {
    fn identify(&self, request: &ClassifyRequest) -> RequestIdentity;
}

/// The live identity: `tenant` and `tier` of the request's metadata, which the
/// `x-dynamo-meta-tenant` and `x-dynamo-meta-tier` headers set. The gateway owns those headers and
/// strips any a client sent. The class is the request's policy class, which the router sets
/// from its own metadata key, so no class is read here.
#[derive(Clone, Copy, Debug, Default)]
pub struct MetadataIdentity;

impl Identity for MetadataIdentity {
    fn identify(&self, request: &ClassifyRequest) -> RequestIdentity {
        let metadata = request.progress().metadata();
        let read = |key: &str| {
            let value = metadata.get(key)?.trim();
            (!value.is_empty()).then(|| value.to_owned())
        };
        RequestIdentity {
            tenant: read("tenant"),
            tier: read("tier"),
            class: None,
        }
    }
}

/// Identity from the request's agent headers under the given names, for tests and offline
/// tools. Not for live use: a client can send these headers.
#[derive(Clone, Debug)]
pub struct HeaderIdentity {
    pub tenant_header: String,
    pub tier_header: String,
    pub class_header: String,
}

impl Identity for HeaderIdentity {
    fn identify(&self, request: &ClassifyRequest) -> RequestIdentity {
        let info = request.info();
        let Some(session) = info.session_context() else {
            return RequestIdentity::default();
        };
        let headers = session.agent_headers();
        let read = |name: &str| {
            headers
                .get(name)
                .and_then(|values| values.first())
                .map(|v| v.trim().to_owned())
                .filter(|v| !v.is_empty())
        };
        RequestIdentity {
            tenant: read(&self.tenant_header),
            tier: read(&self.tier_header),
            class: read(&self.class_header),
        }
    }
}

/// What the client expects of a session's next turn.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Hints {
    /// The request is a stopping point: the agent hands back to the user or pauses long
    /// (`x-dynamo-hint-stopping-point: true`).
    pub stopping_point: Option<bool>,
    /// The client shortened the conversation before this request
    /// (`x-dynamo-hint-compacted: true`). Says so of this request only, never of a later one.
    pub compacted: bool,
    pub next_think_s: Option<f64>,
    pub next_turn_tokens: Option<u64>,
    pub osl_tokens: Option<u64>,
}

impl Hints {
    /// The hints cut down to what a session can come to. They are the client's word, and they
    /// size what its session books and its tier's seats, which other sessions share: a number
    /// too large, by mistake or not, must cost them no more than a session of the longest
    /// context does.
    ///
    /// `context` is what the session books now, output excluded. That, the output and the next
    /// turn's new tokens are together at most `max_context`; with none known, both are left out.
    /// The pause is at most `max_think_s`.
    pub fn within(self, context: u64, max_context: Option<u64>, max_think_s: f64) -> Self {
        let mut room = max_context.unwrap_or(0).saturating_sub(context);
        let mut take = |tokens: u64| {
            let taken = tokens.min(room);
            room -= taken;
            taken
        };
        Self {
            osl_tokens: self.osl_tokens.map(&mut take),
            next_turn_tokens: self.next_turn_tokens.map(&mut take),
            next_think_s: self.next_think_s.map(|think| think.min(max_think_s)),
            ..self
        }
    }
}

pub trait TurnHints: Send + Sync {
    fn hints(&self, info: &RequestInfo<'_>) -> Hints;
}

/// The yes/no agent header `name`: `1` and `true` are yes, any other value no.
fn flag(session: &SessionContext, name: &str) -> Option<bool> {
    session
        .agent_headers()
        .get(name)
        .and_then(|v| v.first())
        .map(|v| {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("true")
        })
}

/// The live hints, from the client's `x-dynamo-hint-*` headers, and the output length from
/// `nvext.agent_hints.osl`, as sent. Nobody has checked them: [`Hints::within`] limits what they
/// can do to other sessions.
#[derive(Clone, Copy, Debug, Default)]
pub struct HeaderHints;

/// How long until the session's next request, ms.
pub const NEXT_REQUEST_HEADER: &str = "x-dynamo-hint-next-request-ms";
/// The new prompt tokens that request will bring.
pub const NEXT_NEW_TOKENS_HEADER: &str = "x-dynamo-hint-next-new-tokens";
pub const STOPPING_POINT_HEADER: &str = "x-dynamo-hint-stopping-point";
pub const COMPACTED_HEADER: &str = "x-dynamo-hint-compacted";

impl TurnHints for HeaderHints {
    fn hints(&self, info: &RequestInfo<'_>) -> Hints {
        let osl_tokens = info.expected_output_tokens().map(u64::from);
        let Some(session) = info.session_context() else {
            return Hints {
                osl_tokens,
                ..Hints::default()
            };
        };
        let headers = session.agent_headers();
        let number =
            |name: &str| -> Option<u64> { headers.get(name)?.first()?.trim().parse().ok() };
        Hints {
            stopping_point: flag(session, STOPPING_POINT_HEADER),
            compacted: flag(session, COMPACTED_HEADER) == Some(true),
            next_think_s: number(NEXT_REQUEST_HEADER).map(|ms| ms as f64 / 1000.0),
            next_turn_tokens: number(NEXT_NEW_TOKENS_HEADER),
            osl_tokens,
        }
    }
}

/// The KV and decode picture the seating checks read, in tokens.
///
/// Two budgets, which in disagg live on different pools (seats book TOTAL = HBM +
/// DRAM, HBM gates only turns in flight):
/// - HOT, turns in flight: the device KV of the pool that decodes them (the decode pool in
///   disagg, the aggregated workers otherwise).
/// - TOTAL, seated context: the HBM and DRAM of the pool that keeps a session's KV between its
///   turns. In disagg that is the prefill pool: the next turn's prefill reads the session's
///   prefix from a prefill worker's HBM prefix cache or the KVCR host (G2) tier, which peer
///   prefill workers fetch from; the decode pool keeps only evictable HBM that its next prefill
///   never reads. Aggregated, both budgets are the same workers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PoolSnapshot {
    /// HOT: device KV of the pool turns decode on.
    pub hot_hbm_tokens: u64,
    /// TOTAL: device KV of the pool that keeps seated context (prefill in disagg).
    pub total_hbm_tokens: u64,
    /// TOTAL: host (DRAM) KV tier of the same pool as `total_hbm_tokens`.
    pub total_dram_tokens: u64,
    /// Decode workers (ranks) in the pool.
    pub decode_workers: u32,
    /// Requests decoding now, when the pool reports it.
    pub decode_batch: Option<u32>,
    /// Requests the decode engines hold, scheduled plus queued (each rank's latest
    /// pass, `WorkerInputs::LOAD`'s active requests), when the pool reports it.
    pub decode_active: Option<u32>,
    /// KV the engines of the TOTAL pool report in use, HBM plus DRAM, when any of its workers
    /// reports its HBM use (compared with the plugin's own booking, never used to book).
    pub used_tokens: Option<u64>,
}

impl PoolSnapshot {
    /// One pool holding both budgets: aggregated serving, and tests.
    pub fn one_pool(hbm_tokens: u64, dram_tokens: u64, decode_workers: u32) -> Self {
        Self {
            hot_hbm_tokens: hbm_tokens,
            total_hbm_tokens: hbm_tokens,
            total_dram_tokens: dram_tokens,
            decode_workers,
            ..Self::default()
        }
    }

    /// The KV the TOTAL pool's workers register, HBM plus DRAM: what the engines' reported use
    /// is a share of (the drift check). Not the TOTAL budget ([`Self::total_budget`]).
    pub fn total_tokens(&self) -> u64 {
        self.total_hbm_tokens.saturating_add(self.total_dram_tokens)
    }

    /// The room for distinct blocks in the TOTAL pool, before headroom: the larger of its HBM
    /// and its DRAM side. The DRAM tier is write-through and keeps a copy of every block HBM
    /// holds, so HBM adds no room of its own. The DRAM side is the workers' own host tiers, or
    /// with `kv_aware.shared_pool` the one pool figure for the fleet in their place: never both,
    /// so a host tier the workers register beside the pool is not counted twice.
    fn total_capacity(&self, kv: &KvAware) -> u64 {
        let dram = kv
            .shared_pool
            .map_or(self.total_dram_tokens, |pool| pool.capacity_tokens);
        self.total_hbm_tokens.max(dram)
    }

    /// The TOTAL budget seated context books against, tokens: `total_headroom` x the pool's room
    /// ([`Self::total_capacity`]). The one definition: the KV check, the protect cap, the
    /// idle-seat headroom and the seats log all read it here.
    pub fn total_budget(&self, kv: &KvAware) -> f64 {
        kv.total_headroom * self.total_capacity(kv) as f64
    }

    /// The TOTAL pool has device KV but no host tier: seats are booked on HBM alone, which
    /// caps them far below the pool. The scheduler raises it loudly.
    pub fn total_has_no_dram(&self) -> bool {
        self.total_hbm_tokens > 0 && self.total_dram_tokens == 0
    }
}

/// One decode rank (an aggregated rank when there is no decode pool) as the router
/// knows it: the engine's running-request limit and the turns in flight on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeRank {
    pub worker: WorkerWithDpRank,
    /// The engine's `max_num_seqs` on this rank (vLLM's is per data-parallel rank), from the
    /// worker's runtime config; `None` when the worker reports none.
    pub engine_limit: Option<u64>,
    /// Requests the engine holds at its latest pass, scheduled plus queued; `None` before a
    /// pass.
    pub engine_active: Option<u32>,
    /// Turns placed on this rank that have not ended (the [`DecodeLedger`]).
    pub placed: u64,
}

impl DecodeRank {
    /// Turns in flight on the rank: the router's count or the engine's, whichever is larger
    /// (the engine's lags by a pass; the ledger misses requests the scheduler did not see).
    pub fn in_flight(&self) -> u64 {
        self.placed.max(self.engine_active.map_or(0, u64::from))
    }
}

/// What one decode worker holds, under the id its placements carry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeRankLoad {
    pub worker: WorkerWithDpRank,
    /// Its GPU KV, tokens; `None` when the worker reports none.
    pub kv_tokens: Option<u64>,
    /// The engine's `max_num_seqs` on this rank.
    pub slots: Option<u64>,
    /// The turns placed on it and not ended, by class (`None`: untagged).
    pub classes: Vec<(Option<String>, u64)>,
}

pub trait PoolView: Send + Sync {
    fn snapshot(&self) -> PoolSnapshot;

    /// The most tokens one request can come to, prompt and output: the context length, or where
    /// no worker reports one, the KV of a worker. `None` while neither is known.
    fn max_context(&self) -> Option<u64> {
        let pool = self.snapshot();
        let of_a_worker = pool.hot_hbm_tokens / u64::from(pool.decode_workers.max(1));
        (of_a_worker > 0).then_some(of_a_worker)
    }

    /// Every rank turns decode on, with its KV and its turns by class. Empty for a view
    /// that knows no ranks.
    fn decode_rank_loads(&self) -> Vec<DecodeRankLoad> {
        Vec::new()
    }

    /// The turns placed on each decode worker and not ended, by tier (reported only).
    fn decode_turns_by_tier(&self) -> Vec<(WorkerWithDpRank, Vec<(String, u64)>)> {
        Vec::new()
    }

    /// Every rank turns decode on, with its engine limit and load, in worker order.
    /// Empty for a view that knows no ranks (a fixed test pool).
    fn decode_ranks(&self) -> Vec<DecodeRank> {
        Vec::new()
    }
}

/// The pool from the classifier's context, as the engines report it.
///
/// - Disagg (the model runs a decode pool): HOT, the decode workers and the decode batch come
///   from the decode pool; TOTAL (HBM + DRAM) and the engines' KV use from the prefill pool,
///   which keeps the sessions' KV between turns (see [`PoolSnapshot`]). When no prefill rank is
///   known, TOTAL falls back to [`ClassifierWorkers`], which in disagg are the prefill workers.
/// - Aggregated: both budgets from the aggregated workers.
/// - Neither known (a host that serves no pools): [`ClassifierWorkers`] for everything.
///
/// A rank that registered no GPU KV total stays out of its pool until it has one: it would add a
/// worker and no KV, and pull the caps down. A pool whose ranks all lack it has no KV, which holds
/// every seat; it never falls back once its ranks are known.
pub struct RouterPool {
    context: RequestClassifierContext,
    passes: Mutex<LastPasses>,
    decode: Arc<DecodeLedger>,
    fallback: ClassifierWorkers,
}

/// Each rank's latest forward pass, from a subscription of its own, so it is current whenever
/// the pool is read.
struct LastPasses {
    feed: broadcast::Receiver<Arc<CoreForwardPass>>,
    last: HashMap<WorkerWithDpRank, Arc<CoreForwardPass>>,
}

/// One pool's sums, in tokens.
#[derive(Default)]
struct PoolSums {
    hbm: u64,
    dram: u64,
    used: Option<u64>,
    workers: u32,
    batch: Option<u32>,
    active: Option<u32>,
}

impl RouterPool {
    pub fn new(
        context: &RequestClassifierContext,
        passes: broadcast::Receiver<Arc<CoreForwardPass>>,
        decode: Arc<DecodeLedger>,
        fallback: ClassifierWorkers,
    ) -> Self {
        Self {
            context: context.clone(),
            passes: Mutex::new(LastPasses {
                feed: passes,
                last: HashMap::new(),
            }),
            decode,
            fallback,
        }
    }

    fn last_pass(&self, worker: WorkerWithDpRank) -> Option<Arc<CoreForwardPass>> {
        use broadcast::error::TryRecvError;
        let mut passes = self.passes.lock();
        loop {
            match passes.feed.try_recv() {
                Ok(pass) => {
                    passes.last.insert(pass.worker, pass);
                }
                Err(TryRecvError::Lagged(_)) => {}
                Err(TryRecvError::Empty | TryRecvError::Closed) => break,
            }
        }
        passes.last.get(&worker).cloned()
    }

    /// Tokens per block of `worker`: its engine's own when known (a decode pool's may differ
    /// from the prefill router's).
    fn block_size(&self, worker: &PoolWorker) -> u64 {
        let own = worker.block_size();
        u64::from(own.unwrap_or_else(|| self.context.block_size()))
    }

    /// `role`'s ranks with a GPU KV total, summed; `None` when no rank of it is known.
    fn sums(&self, role: WorkerType) -> Option<PoolSums> {
        let mut workers = self.context.pool(role);
        if workers.is_empty() {
            return None;
        }
        workers.retain(|worker| worker.info().total_kv_blocks().is_some());
        let mut sums = PoolSums {
            workers: u32::try_from(workers.len()).unwrap_or(u32::MAX),
            ..PoolSums::default()
        };
        for worker in &workers {
            let size = self.block_size(worker);
            let tokens = |blocks: Option<u64>| blocks.unwrap_or(0).saturating_mul(size);
            let info = worker.info();
            let dram_blocks = info.capacity().cache_owner_capacity_blocks();
            sums.hbm = sums.hbm.saturating_add(tokens(info.total_kv_blocks()));
            sums.dram = sums.dram.saturating_add(tokens(dram_blocks));
            if worker.used_kv_blocks().is_some() {
                let used = tokens(worker.used_kv_blocks())
                    .saturating_add(tokens(worker.cache_owner_blocks()));
                sums.used = Some(sums.used.unwrap_or(0).saturating_add(used));
            }
            if let Some(pass) = self.last_pass(info.worker()) {
                let batch = sums.batch.unwrap_or(0);
                sums.batch = Some(batch.saturating_add(pass.scheduled_decode_requests));
                let active = sums.active.unwrap_or(0);
                sums.active = Some(active.saturating_add(pass.active_requests()));
            }
        }
        Some(sums)
    }

    /// The ranks turns decode on: the decode pool's in disagg, the aggregated ones otherwise.
    fn decode_pool(&self) -> Vec<PoolWorker> {
        let workers = self.context.pool(WorkerType::Decode);
        if workers.is_empty() {
            self.context.pool(WorkerType::Aggregated)
        } else {
            workers
        }
    }
}

impl PoolView for RouterPool {
    /// Every registered rank turns decode on, with or without a KV total;
    /// [`ClassifierWorkers`] when none is known.
    fn decode_ranks(&self) -> Vec<DecodeRank> {
        let workers = self.decode_pool();
        if workers.is_empty() {
            return self.fallback.decode_ranks();
        }
        let rank = |worker: &PoolWorker| {
            let info = worker.info();
            DecodeRank {
                worker: info.worker(),
                engine_limit: info.max_num_seqs(),
                engine_active: self.last_pass(info.worker()).map(|p| p.active_requests()),
                placed: self.decode.count_on(info.worker()),
            }
        };
        let mut ranks: Vec<DecodeRank> = workers.iter().map(rank).collect();
        ranks.sort_unstable_by_key(|rank| rank.worker);
        ranks
    }

    /// The smallest context length of the ranks turns decode on, else the largest KV of one.
    fn max_context(&self) -> Option<u64> {
        let workers = self.decode_pool();
        if workers.is_empty() {
            return self.fallback.max_context();
        }
        let kv = |worker: &PoolWorker| {
            let blocks = worker.info().total_kv_blocks()?;
            Some(blocks.saturating_mul(self.block_size(worker)))
        };
        let reported = workers.iter().filter_map(PoolWorker::context_length).min();
        reported
            .map(u64::from)
            .or_else(|| workers.iter().filter_map(kv).max())
    }

    fn decode_rank_loads(&self) -> Vec<DecodeRankLoad> {
        let load = |worker: &PoolWorker| {
            let info = worker.info();
            let blocks = info.total_kv_blocks();
            let turns = self.decode.turns_on(info.worker());
            DecodeRankLoad {
                worker: info.worker(),
                kv_tokens: blocks.map(|b| b.saturating_mul(self.block_size(worker))),
                slots: info.max_num_seqs(),
                classes: turns.into_iter().map(|(t, n)| (Some(t.class), n)).collect(),
            }
        };
        self.decode_pool().iter().map(load).collect()
    }

    fn decode_turns_by_tier(&self) -> Vec<(WorkerWithDpRank, Vec<(String, u64)>)> {
        let by_tier = |worker: WorkerWithDpRank| {
            let turns = self.decode.turns_on(worker);
            (
                worker,
                turns.into_iter().map(|(t, n)| (t.tier, n)).collect(),
            )
        };
        self.decode_pool()
            .iter()
            .map(|worker| by_tier(worker.info().worker()))
            .collect()
    }

    fn snapshot(&self) -> PoolSnapshot {
        if let Some(decode) = self.sums(WorkerType::Decode) {
            // Disagg: seated context lives on the prefill side, never on decode.
            let (total_hbm_tokens, total_dram_tokens, used_tokens) =
                match self.sums(WorkerType::Prefill) {
                    Some(prefill) => (prefill.hbm, prefill.dram, prefill.used),
                    None => {
                        let own = self.fallback.snapshot();
                        (own.total_hbm_tokens, own.total_dram_tokens, None)
                    }
                };
            return PoolSnapshot {
                hot_hbm_tokens: decode.hbm,
                total_hbm_tokens,
                total_dram_tokens,
                decode_workers: decode.workers,
                decode_batch: decode.batch,
                decode_active: decode.active,
                used_tokens,
            };
        }
        let Some(pool) = self.sums(WorkerType::Aggregated) else {
            return self.fallback.snapshot();
        };
        PoolSnapshot {
            hot_hbm_tokens: pool.hbm,
            total_hbm_tokens: pool.hbm,
            total_dram_tokens: pool.dram,
            decode_workers: pool.workers,
            decode_batch: pool.batch,
            decode_active: pool.active,
            used_tokens: pool.used,
        }
    }
}

/// The fallback pool from the classifier's own worker set: their device KV, their registered
/// host tier (`cache_owner_capacity_blocks`) as DRAM, and the worker count as decode workers.
/// In disagg these are the prefill workers: the TOTAL pool when a decode pool is known but no
/// prefill rank, and a stand-in for everything only for a host that serves no pools.
pub struct ClassifierWorkers {
    block_size: u64,
    workers: Arc<dyn Fn() -> Vec<WorkerInfo> + Send + Sync>,
}

impl ClassifierWorkers {
    pub fn new(block_size: u32, workers: Arc<dyn Fn() -> Vec<WorkerInfo> + Send + Sync>) -> Self {
        Self {
            block_size: u64::from(block_size),
            workers,
        }
    }
}

impl PoolView for ClassifierWorkers {
    /// The classifier's own workers with the limit their `WorkerInfo` reports; no load.
    fn decode_ranks(&self) -> Vec<DecodeRank> {
        let mut ranks: Vec<DecodeRank> = (self.workers)()
            .iter()
            .map(|info| DecodeRank {
                worker: info.worker(),
                engine_limit: info.max_num_seqs(),
                engine_active: None,
                placed: 0,
            })
            .collect();
        ranks.sort_unstable_by_key(|rank| rank.worker);
        ranks
    }

    fn snapshot(&self) -> PoolSnapshot {
        let workers = (self.workers)();
        let hbm_tokens = workers
            .iter()
            .filter_map(WorkerInfo::total_kv_blocks)
            .map(|blocks| blocks.saturating_mul(self.block_size))
            .sum();
        let dram_tokens = workers
            .iter()
            .filter_map(|worker| worker.capacity().cache_owner_capacity_blocks())
            .map(|blocks| blocks.saturating_mul(self.block_size))
            .sum();
        PoolSnapshot::one_pool(
            hbm_tokens,
            dram_tokens,
            u32::try_from(workers.len()).unwrap_or(u32::MAX),
        )
    }
}

/// A fixed pool, for unit tests and offline tools; live use reads [`RouterPool`].
#[derive(Clone, Copy, Debug)]
pub struct FixedPool(pub PoolSnapshot);

impl PoolView for FixedPool {
    fn snapshot(&self) -> PoolSnapshot {
        self.0
    }
}

/// One engine forward pass, as the forward-pass metrics topic reports it.
///
/// The plugin turns each completed one into this and feeds it to `Scheduler::on_forward_pass`;
/// the calibration then uses measured step times instead of TTFT and ITL alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForwardPass {
    pub worker: WorkerWithDpRank,
    /// Requests with prefill tokens in the pass (the fitted model prices attention per
    /// request).
    pub prefill_requests: u32,
    /// New prompt tokens computed in the pass.
    pub prefill_tokens: u64,
    /// Cached prefix the pass's prefill read but did not compute (the topic's
    /// `sum_prefill_kv_tokens`); the step table prices it at its prefix weight.
    pub prefill_prefix_tokens: u64,
    pub decode_batch: u32,
    pub mean_context_tokens: u64,
    /// Prompt tokens waiting in the engine's queue after the pass (the topic's
    /// `queued_requests.sum_prefill_tokens`).
    pub queued_prefill_tokens: u64,
    pub step_s: f64,
}

impl ForwardPass {
    /// The pass with its joining requests counted as decodes, when the prefill requests in
    /// it compute at most one token each (`prefill_tokens <= prefill_requests`); `None`
    /// otherwise.
    ///
    /// On a disaggregated decode worker a joining request's prompt arrives over NIXL as KV:
    /// vLLM counts the loaded tokens as computed, less the last, so the request computes one
    /// token over its prompt, as a decode does over its context. The FPM reports the prompt as
    /// `prefill_prefix_tokens` (read, not computed); priced as a prefill pass it costs the
    /// prefill fit's fixed cost on every join (30 ms fitted against 12 measured in one run). The
    /// joins that compute a token become decode rows: batch `decode_batch + prefill_tokens`,
    /// context the decodes' plus those joins' share of the prompts. A join that computes no
    /// token (its KV still loading) adds nothing. A request that computes more than one token is
    /// prefill work, so such a pass stays as it is.
    pub fn joins_as_decode(&self) -> Option<ForwardPass> {
        let joins = u64::from(self.prefill_requests);
        if joins == 0 || self.prefill_tokens > joins {
            return None;
        }
        // prefill_tokens <= prefill_requests, so it fits in u32.
        let rows = self.prefill_tokens as u32;
        let batch = self.decode_batch.checked_add(rows)?;
        let prompts =
            (u128::from(self.prefill_prefix_tokens) * u128::from(rows) / u128::from(joins)) as u64;
        let context = (u64::from(self.decode_batch) * self.mean_context_tokens)
            .saturating_add(prompts)
            .saturating_add(self.prefill_tokens);
        Some(ForwardPass {
            prefill_requests: 0,
            prefill_tokens: 0,
            prefill_prefix_tokens: 0,
            decode_batch: batch,
            mean_context_tokens: context.checked_div(u64::from(batch)).unwrap_or(0),
            ..*self
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pass(n: u32, nt: u64, pt: u64, b: u32, ctx: u64) -> ForwardPass {
        ForwardPass {
            worker: WorkerWithDpRank::new(1, 0),
            prefill_requests: n,
            prefill_tokens: nt,
            prefill_prefix_tokens: pt,
            decode_batch: b,
            mean_context_tokens: ctx,
            queued_prefill_tokens: 7,
            step_s: 0.012,
        }
    }

    /// Joins that compute at most one token each are decode rows over their prompts; a
    /// pass with prompt tokens computed, or with no joins, is left as it is.
    #[test]
    fn one_token_joins_read_as_decode_rows() {
        let folded = pass(2, 2, 130_000, 94, 90_000).joins_as_decode().unwrap();
        assert_eq!(folded.decode_batch, 96);
        assert_eq!(folded.mean_context_tokens, (94 * 90_000 + 130_002) / 96);
        assert_eq!(
            (folded.prefill_requests, folded.prefill_tokens),
            (0, 0),
            "no prefill left"
        );
        assert_eq!(folded.prefill_prefix_tokens, 0);
        assert_eq!((folded.queued_prefill_tokens, folded.step_s), (7, 0.012));
        // A join on an idle decode worker: a decode step of one.
        let alone = pass(1, 1, 63_000, 0, 0).joins_as_decode().unwrap();
        assert_eq!((alone.decode_batch, alone.mean_context_tokens), (1, 63_001));
        // Two joins, one still loading (no token computed): one decode row, half the prompts.
        let loading = pass(2, 1, 120_000, 95, 90_000).joins_as_decode().unwrap();
        assert_eq!(loading.decode_batch, 96);
        assert_eq!(loading.mean_context_tokens, (95 * 90_000 + 60_001) / 96);
        // Only a loading join: the decodes alone.
        let only = pass(1, 0, 63_000, 95, 90_000).joins_as_decode().unwrap();
        assert_eq!((only.decode_batch, only.mean_context_tokens), (95, 90_000));
        assert!(pass(1, 448, 63_000, 95, 90_000).joins_as_decode().is_none());
        assert!(pass(2, 3, 63_000, 95, 90_000).joins_as_decode().is_none());
        assert!(pass(0, 0, 0, 96, 90_000).joins_as_decode().is_none());
    }
}
