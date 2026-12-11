// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamic routing-policy selector with arrival-time rule evaluation,
//! parameterized cost-function scoring, spillover, and `virtual_pool_id`
//! rolling DGD replacement.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use async_trait::async_trait;
use dynamo_global_common::{
    ArrivalContext, CompiledSelector, CostFunctionConfig, PoolEvalContext, PoolId, PrefixHashMode,
    PrefixHashingConfig, RolloutPhase, RoutingPolicyDocument, VirtualPoolBinding, VirtualPoolId,
    hrw_key_hash_str, hrw_score_unit, hrw_weight,
};
use parking_lot::Mutex;
use tokio::sync::watch;

use crate::Pool;
use crate::affinity::{
    ANONYMOUS_TENANT, AffinityConfig, AffinityKey, AffinitySnapshot, Expected, SessionAffinity,
};
use crate::consistent_hash::{AdaptivePrefixConfig, AdaptivePrefixHasher, AdaptivePrefixTelemetry};
use crate::selector::{Cursors, PoolSelector, PoolTarget, RoutingRequest, reachable, target};
use crate::signals::PoolSignals;

/// Tolerance for checking whether two binding weights are equal.
const WEIGHT_EQUALITY_EPSILON: f64 = 1e-6;
/// Fractional golden ratio used for low-discrepancy weighted selection on
/// stateless requests so empirical traffic shares tightly match configured
/// weights.
const GOLDEN_RATIO_CONJUGATE: f64 = 0.618_033_988_749_894_9;
/// Default deterministic PRNG seed for stochastic [`SelectionMode`] policies.
const DEFAULT_SELECTOR_RNG_SEED: u64 = 0xD1A0_5E1E_C701_2026;

/// One candidate physical pool prepared for [`select_with_compiled_selector`].
#[derive(Clone, Copy, Debug)]
pub struct SelectorPoolCandidate<'a, 'b> {
    pub pool: &'a Pool,
    pub eval_ctx: PoolEvalContext<'b>,
    /// True when this pool's virtual pool is currently in a canary/rollout or
    /// has unequal binding weights, requiring weighted selection within the VP
    /// before comparing across virtual pools.
    pub weighted_rollout_vp: bool,
}

/// Evaluates `compiled` over `candidates`, preserves `VirtualPoolBinding.weight`
/// for any virtual pool in rollout/canary (or with unequal weights), and applies
/// `compiled.selection()` (`ArgMin`, `Softmax`, or `TopKRandom`).
///
/// Returns `None` if `candidates` is empty or every candidate evaluates to
/// `reject` (`None`).
pub fn select_with_compiled_selector<'a, 'b, F>(
    compiled: &CompiledSelector,
    arrival: &ArrivalContext,
    candidates: &[SelectorPoolCandidate<'a, 'b>],
    u01: f64,
    tie_turn: usize,
    mut weighted_draw_for_vp: F,
) -> Option<&'a Pool>
where
    F: FnMut(&str) -> f64,
{
    if candidates.is_empty() {
        return None;
    }

    let mut direct_scored: Vec<(usize, f64)> = Vec::with_capacity(candidates.len());
    let mut rollout_groups: BTreeMap<&str, Vec<(usize, f64, f64)>> = BTreeMap::new();

    for (idx, cand) in candidates.iter().enumerate() {
        let Some(cost) = compiled.eval(arrival, &cand.eval_ctx) else {
            continue;
        };
        if !cost.is_finite() {
            continue;
        }
        if cand.weighted_rollout_vp {
            rollout_groups
                .entry(cand.eval_ctx.virtual_pool)
                .or_default()
                .push((idx, cand.eval_ctx.weight, cost));
        } else {
            direct_scored.push((idx, cost));
        }
    }

    for (vp, mut group) in rollout_groups {
        if group.len() == 1 {
            direct_scored.push((group[0].0, group[0].2));
            continue;
        }
        // Sort canonically by physical pool id for deterministic weighted draws.
        group.sort_unstable_by(|(a, _, _), (b, _, _)| {
            candidates[*a].pool.id.cmp(&candidates[*b].pool.id)
        });
        let total_weight: f64 = group.iter().map(|(_, w, _)| *w).sum();
        if total_weight <= 0.0 || !total_weight.is_finite() {
            continue;
        }
        let draw = weighted_draw_for_vp(vp).clamp(0.0, 1.0 - f64::EPSILON);
        let target_weight = draw * total_weight;
        let mut cumulative = 0.0;
        let mut chosen = group.last().copied();
        for item in &group {
            cumulative += item.1;
            if target_weight < cumulative {
                chosen = Some(*item);
                break;
            }
        }
        if let Some((idx, _, cost)) = chosen {
            direct_scored.push((idx, cost));
        }
    }

    let chosen_idx = compiled
        .selection()
        .select_from_scored(&direct_scored, u01, tie_turn)?;
    Some(candidates[chosen_idx].pool)
}

/// Lock-free SplitMix64 step producing a uniform `f64` in `[0.0, 1.0)`.
pub(crate) fn next_u01(state: &AtomicU64) -> f64 {
    let mut cur = state.load(Ordering::Relaxed);
    loop {
        let next = cur.wrapping_add(0x9E37_79B9_7F4A_7C15);
        match state.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => {
                let mut z = next;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                return ((z >> 11) as f64) / ((1u64 << 53) as f64);
            }
            Err(actual) => cur = actual,
        }
    }
}

/// Precomputed per-candidate HRW ranks, normalized scores, and chained prefix
/// chunk hashes for a single routing decision.
pub(crate) struct HrwCandidatesContext {
    pub(crate) ranks: Vec<Option<usize>>,
    pub(crate) scores: Vec<Option<f64>>,
    pub(crate) chunk_hashes: Vec<u64>,
}

/// Gets or lazily rebuilds an [`AdaptivePrefixHasher`] when `cfg` changes.
pub(crate) fn get_or_rebuild_prefix_hasher(
    slot: &Mutex<Option<(PrefixHashingConfig, Arc<AdaptivePrefixHasher>)>>,
    cfg: &PrefixHashingConfig,
) -> Arc<AdaptivePrefixHasher> {
    let mut guard = slot.lock();
    if let Some((cached_cfg, hasher)) = guard.as_ref()
        && cached_cfg == cfg
    {
        return Arc::clone(hasher);
    }
    let hasher = Arc::new(AdaptivePrefixHasher::new(
        AdaptivePrefixConfig::from_selector_config(cfg),
    ));
    *guard = Some((cfg.clone(), Arc::clone(&hasher)));
    hasher
}

fn hash_scoped_key(model: &str, tenant: &str, key: &str) -> u64 {
    let mut buf = String::with_capacity(model.len() + tenant.len() + key.len() + 2);
    buf.push_str(model);
    buf.push('\0');
    buf.push_str(tenant);
    buf.push('\0');
    buf.push_str(key);
    hrw_key_hash_str(&buf)
}

/// Computes `pool.hrw_rank`, `pool.hrw_score`, and `prefix_chunk_hashes` for
/// `candidate_pool_ids` when `compiled.inputs().reads_hrw` is true.
///
/// Zero-cost when `!compiled.inputs().reads_hrw`: does not touch the prefix
/// hasher or hash any prompt bytes.
pub(crate) fn compute_hrw_for_candidates(
    compiled: &CompiledSelector,
    hasher_slot: &Mutex<Option<(PrefixHashingConfig, Arc<AdaptivePrefixHasher>)>>,
    request: &RoutingRequest<'_>,
    candidate_pool_ids: &[&str],
    now: Instant,
) -> HrwCandidatesContext {
    let n = candidate_pool_ids.len();
    if !compiled.inputs().reads_hrw || n == 0 {
        return HrwCandidatesContext {
            ranks: vec![None; n],
            scores: vec![None; n],
            chunk_hashes: Vec::new(),
        };
    }

    let cfg = compiled.prefix_hashing().cloned().unwrap_or_default();
    let hasher = get_or_rebuild_prefix_hasher(hasher_slot, &cfg);
    let max_chunks = usize::from(cfg.max_depth).max(1);

    let chunk_hashes = if let Some(prefix) = &request.prefix
        && !prefix.is_empty()
    {
        hasher.chunk_hashes_for_prefix(request.model, request.tenant, prefix, max_chunks)
    } else if let Some(hashes) = request.prefix_hashes
        && !hashes.is_empty()
    {
        hasher.chunk_hashes_for_slice(request.model, request.tenant, hashes, max_chunks)
    } else {
        Vec::new()
    };

    let key_hash = if let Some(cache_key) = request.prompt_cache_key
        && !cache_key.is_empty()
    {
        Some(hash_scoped_key(request.model, request.tenant, cache_key))
    } else if matches!(cfg.mode, PrefixHashMode::FixedDepth) && !chunk_hashes.is_empty() {
        let idx = usize::from(cfg.fixed_depth).min(chunk_hashes.len() - 1);
        Some(chunk_hashes[idx])
    } else if let Some(prefix) = &request.prefix
        && !prefix.is_empty()
    {
        hasher.resolve_at(
            request.model,
            request.tenant,
            prefix,
            n,
            !request.retry,
            now,
        )
    } else if let Some(hashes) = request.prefix_hashes
        && !hashes.is_empty()
    {
        hasher.resolve_chunk_hashes_at(
            request.model,
            request.tenant,
            hashes,
            n,
            !request.retry,
            now,
        )
    } else if let Some(session) = request.session
        && !session.is_empty()
    {
        Some(hash_scoped_key(request.model, request.tenant, session))
    } else {
        None
    };

    let Some(kh) = key_hash else {
        return HrwCandidatesContext {
            ranks: vec![None; n],
            scores: vec![None; n],
            chunk_hashes,
        };
    };

    let weights: Vec<u64> = candidate_pool_ids
        .iter()
        .map(|pid| hrw_weight(kh, pid))
        .collect();
    let scores: Vec<Option<f64>> = weights.iter().map(|&w| Some(hrw_score_unit(w))).collect();
    let mut ranks = vec![None; n];
    for i in 0..n {
        let mut r = 0usize;
        for j in 0..n {
            if j == i {
                continue;
            }
            if weights[j] > weights[i]
                || (weights[j] == weights[i] && candidate_pool_ids[j] < candidate_pool_ids[i])
            {
                r += 1;
            }
        }
        ranks[i] = Some(r);
    }

    HrwCandidatesContext {
        ranks,
        scores,
        chunk_hashes,
    }
}

/// Dynamic [`PoolSelector`] backed by an atomically-swapped
/// [`RoutingPolicyDocument`] (`tokio::sync::watch`).
///
/// When no policy document is loaded (`None`), selection delegates to
/// `fallback` so startup and static deployments behave seamlessly.
pub struct PolicySelector {
    policy: watch::Receiver<Option<Arc<RoutingPolicyDocument>>>,
    signals: Arc<PoolSignals>,
    region: Option<String>,
    affinity: Option<Arc<dyn SessionAffinity>>,
    affinity_config: AffinityConfig,
    affinity_scope: Arc<str>,
    affinity_policy: Arc<str>,
    fallback: Arc<dyn PoolSelector>,
    frontends: Cursors<PoolId>,
    weighted_counter: AtomicU64,
    tie_counter: AtomicUsize,
    rng_state: AtomicU64,
    compiled_cache: Mutex<Option<(Arc<RoutingPolicyDocument>, Arc<CompiledSelector>)>>,
    prefix_hasher: Mutex<Option<(PrefixHashingConfig, Arc<AdaptivePrefixHasher>)>>,
}

impl PolicySelector {
    /// Creates a policy selector reading live policy documents from `policy`.
    pub fn new(
        policy: watch::Receiver<Option<Arc<RoutingPolicyDocument>>>,
        signals: Arc<PoolSignals>,
        region: Option<String>,
        fallback: Arc<dyn PoolSelector>,
    ) -> Self {
        let affinity_config = AffinityConfig::default();
        let affinity_scope: Arc<str> = Arc::from(affinity_config.scope.as_str());
        let affinity_policy: Arc<str> = Arc::from(affinity_config.policy.as_str());
        Self {
            policy,
            signals,
            region,
            affinity: None,
            affinity_config,
            affinity_scope,
            affinity_policy,
            fallback,
            frontends: Cursors::default(),
            weighted_counter: AtomicU64::new(0),
            tie_counter: AtomicUsize::new(0),
            rng_state: AtomicU64::new(DEFAULT_SELECTOR_RNG_SEED),
            compiled_cache: Mutex::new(None),
            prefix_hasher: Mutex::new(None),
        }
    }

    /// Returns a point-in-time snapshot of the adaptive prefix hasher's split
    /// table, or `None` if no HRW-reading ASL selector has run yet.
    pub fn prefix_hasher_telemetry(&self) -> Option<AdaptivePrefixTelemetry> {
        let guard = self.prefix_hasher.lock();
        guard.as_ref().map(|(_, hasher)| hasher.snapshot_telemetry())
    }

    /// Sets the deterministic PRNG seed used by stochastic ASL selection modes
    /// (`Softmax`, `TopKRandom`).
    pub fn with_rng_seed(self, seed: u64) -> Self {
        self.rng_state.store(seed, Ordering::Relaxed);
        self
    }

    /// Enables sticky session tracking so pinned sessions remain on `Active`,
    /// `Canary`, or `Draining` (`preserve_sticky_sessions = true`) physical
    /// DGDs during rolling replacement.
    pub fn with_affinity(
        mut self,
        affinity: Arc<dyn SessionAffinity>,
        config: AffinityConfig,
    ) -> Self {
        self.affinity = Some(affinity);
        self.affinity_scope = Arc::from(config.scope.as_str());
        self.affinity_policy = Arc::from(config.policy.as_str());
        self.affinity_config = config;
        self
    }

    /// Computes the scalar routing cost for `pool` under `cost` (lower is
    /// better), combining slot load, KV utilization, prefill queue depth,
    /// region round-trip latency, headroom pressure, and session affinity
    /// bonus.
    pub fn score_pool(&self, pool: &Pool, cost: &CostFunctionConfig, is_pinned: bool) -> f64 {
        let occupancy = self.signals.occupancy(&pool.id);
        let slots = occupancy.map_or(0.0, |o| o.slots);
        let kv_util = occupancy.and_then(|o| o.kv).unwrap_or(0.0);
        let prefill_queue = self.signals.prefill_queue_ratio(&pool.id).unwrap_or(0.0);
        let rtt_ms = self.region_rtt_ms(pool);
        let load = occupancy.map_or(0.0, |o| o.load);

        let soft_limit = 1.0 / cost.headroom_factor.max(1.0);
        let headroom_penalty = if load > soft_limit {
            (load - soft_limit) * cost.headroom_factor
        } else {
            0.0
        };
        let affinity_bonus = if is_pinned {
            cost.session_affinity_bonus
        } else {
            0.0
        };

        cost.load_weight * slots
            + cost.kv_utilization_weight * kv_util
            + cost.prefill_queue_weight * prefill_queue
            + cost.region_rtt_weight * rtt_ms
            + headroom_penalty
            - affinity_bonus
    }

    fn region_rtt_ms(&self, pool: &Pool) -> f64 {
        if self
            .region
            .as_deref()
            .is_some_and(|local| local == pool.location.region)
        {
            return 0.0;
        }
        self.signals
            .region_round_trips()
            .get(&pool.location.region)
            .map_or(0.0, |rtt| rtt.as_secs_f64() * 1000.0)
    }

    fn pool_load(&self, pool: &Pool) -> f64 {
        self.signals.occupancy(&pool.id).map_or(0.0, |o| o.load)
    }

    async fn lookup_session(
        &self,
        request: &RoutingRequest<'_>,
    ) -> Option<(AffinityKey, AffinitySnapshot)> {
        let session = request.session?;
        let affinity = self.affinity.as_ref()?;
        let key = AffinityKey {
            scope: Arc::clone(&self.affinity_scope),
            policy: Arc::clone(&self.affinity_policy),
            tenant: request.tenant.to_owned(),
            session: session.to_owned(),
            model: request.model.to_owned(),
        };
        let snapshot = tokio::time::timeout(self.affinity_config.timeout, affinity.lookup(&key))
            .await
            .ok()
            .and_then(Result::ok)?;
        Some((key, snapshot))
    }

    async fn bind_session(&self, key: &AffinityKey, observed: &AffinitySnapshot, pool_id: &PoolId) {
        let Some(affinity) = self.affinity.as_ref() else {
            return;
        };
        let _ = tokio::time::timeout(
            self.affinity_config.timeout,
            affinity.bind(key, observed, pool_id),
        )
        .await;
    }

    /// Selects a physical pool from eligible bindings in `vp_id` according to
    /// rollout weights (when a rollout/canary or unequal weights are active)
    /// or `score_pool` (for equal-weight steady-state multi-pool virtual
    /// pools).
    fn select_from_bindings<'a>(
        &self,
        vp_id: &VirtualPoolId,
        all_vp_bindings: &[&VirtualPoolBinding],
        eligible: &[(&VirtualPoolBinding, &'a Pool)],
        cost: &CostFunctionConfig,
        request: &RoutingRequest<'_>,
        pinned_id: Option<&PoolId>,
    ) -> Option<&'a Pool> {
        if eligible.is_empty() {
            return None;
        }
        if eligible.len() == 1 {
            return Some(eligible[0].1);
        }

        let in_rollout = all_vp_bindings
            .iter()
            .any(|b| b.rollout_id.is_some() || b.phase == RolloutPhase::Canary);
        let first_weight = eligible[0].0.weight;
        let unequal_weights = eligible
            .iter()
            .any(|(b, _)| (b.weight - first_weight).abs() > WEIGHT_EQUALITY_EPSILON);

        if in_rollout || unequal_weights {
            let total_weight: f64 = eligible.iter().map(|(b, _)| b.weight).sum();
            if total_weight <= 0.0 || !total_weight.is_finite() {
                return None;
            }
            let draw = self.weighted_draw(vp_id, request);
            let target_weight = draw * total_weight;
            let mut cumulative = 0.0;
            for (binding, pool) in eligible {
                cumulative += binding.weight;
                if target_weight < cumulative {
                    return Some(*pool);
                }
            }
            return eligible.last().map(|(_, pool)| *pool);
        }

        // Steady-state multi-pool virtual pool with equal weights: pick the
        // lowest-cost physical pool according to CostFunctionConfig.
        let mut best_score = f64::INFINITY;
        let mut tied: Vec<&'a Pool> = Vec::with_capacity(eligible.len());
        for (_, pool) in eligible {
            let is_pinned = pinned_id.is_some_and(|id| id == &pool.id);
            let score = self.score_pool(pool, cost, is_pinned);
            if score + 1e-12 < best_score {
                best_score = score;
                tied.clear();
                tied.push(*pool);
            } else if (score - best_score).abs() <= 1e-12 {
                tied.push(*pool);
            }
        }
        if tied.is_empty() {
            return None;
        }
        let turn = self.tie_counter.fetch_add(1, Ordering::Relaxed) % tied.len();
        Some(tied[turn])
    }

    /// Deterministic uniform draw in `[0.0, 1.0)`:
    /// - Session-bearing requests hash `(vp_id, tenant, session)` with BLAKE3
    ///   so every replica maps a new session consistently.
    /// - Stateless requests use a golden-ratio low-discrepancy sequence so
    ///   empirical traffic ratios match binding weights closely.
    fn weighted_draw(&self, vp_id: &VirtualPoolId, request: &RoutingRequest<'_>) -> f64 {
        self.weighted_draw_str(vp_id.as_str(), request)
    }

    fn weighted_draw_str(&self, vp: &str, request: &RoutingRequest<'_>) -> f64 {
        if let Some(session) = request.session {
            let mut hasher = blake3::Hasher::new_derive_key("dynamo.global_router.vp_weight.v1");
            hasher.update(vp.as_bytes());
            hasher.update(&[0]);
            hasher.update(request.tenant.as_bytes());
            hasher.update(&[0]);
            hasher.update(session.as_bytes());
            let hash = hasher.finalize();
            let raw = u64::from_le_bytes(hash.as_bytes()[..8].try_into().expect("8 bytes"));
            // Scale into [0.0, 1.0) using the top 53 bits of IEEE-754 mantissa.
            ((raw >> 11) as f64) / ((1u64 << 53) as f64)
        } else {
            let n = self.weighted_counter.fetch_add(1, Ordering::Relaxed);
            ((n as f64) * GOLDEN_RATIO_CONJUGATE).fract()
        }
    }

    fn compiled_selector_for(
        &self,
        doc: &Arc<RoutingPolicyDocument>,
    ) -> Option<Arc<CompiledSelector>> {
        let selector_policy = doc.selector_policy.as_ref()?;
        {
            let guard = self.compiled_cache.lock();
            if let Some((cached_doc, compiled)) = guard.as_ref()
                && Arc::ptr_eq(cached_doc, doc)
            {
                return Some(Arc::clone(compiled));
            }
        }
        let compiled = Arc::new(selector_policy.compile().ok()?);
        let mut guard = self.compiled_cache.lock();
        *guard = Some((Arc::clone(doc), Arc::clone(&compiled)));
        Some(compiled)
    }

    fn make_affinity_key(&self, request: &RoutingRequest<'_>) -> Option<AffinityKey> {
        let session = request.session?;
        Some(AffinityKey {
            scope: Arc::clone(&self.affinity_scope),
            policy: Arc::clone(&self.affinity_policy),
            tenant: request.tenant.to_owned(),
            session: session.to_owned(),
            model: request.model.to_owned(),
        })
    }

    async fn select_with_selector_doc<'a>(
        &self,
        doc: &Arc<RoutingPolicyDocument>,
        compiled: &CompiledSelector,
        arrival: &ArrivalContext,
        request: &RoutingRequest<'_>,
        candidates: &[&'a Pool],
    ) -> Option<PoolTarget<'a>> {
        // Hard system guards outside the AST: model match + reachable(pool).
        let reachable_by_id: HashMap<&PoolId, &'a Pool> = candidates
            .iter()
            .copied()
            .filter(|pool| pool.model == request.model && reachable(pool))
            .map(|pool| (&pool.id, pool))
            .collect();
        if reachable_by_id.is_empty() {
            return None;
        }

        // Check if any bound reachable pool is in Draining with sticky preservation.
        let has_draining_sticky = doc.virtual_pool_bindings.iter().any(|b| {
            b.phase == RolloutPhase::Draining
                && b.accepts_sticky_sessions()
                && reachable_by_id.contains_key(&b.physical_pool_id())
        });

        // Static affinity read gating:
        // When `!compiled.inputs().reads_affinity` and no draining pool needs
        // sticky preservation, skip `lookup_session` completely (0 read RPCs).
        let needs_affinity_read = compiled.inputs().reads_affinity || has_draining_sticky;
        let session_state = if needs_affinity_read {
            self.lookup_session(request).await
        } else {
            None
        };
        let pinned_id = session_state
            .as_ref()
            .and_then(|(_, snap)| snap.pool.clone());

        // Hard system guard: preserve sticky sessions on a Draining DGD so
        // in-flight conversations drain with zero disruption.
        if let (Some((key, snapshot)), Some(pinned)) = (&session_state, &pinned_id)
            && let Some(&pinned_pool) = reachable_by_id.get(pinned)
        {
            let draining_sticky = doc.virtual_pool_bindings.iter().any(|b| {
                b.phase == RolloutPhase::Draining
                    && b.accepts_sticky_sessions()
                    && b.physical_pool_id() == pinned_pool.id
            });
            if draining_sticky {
                self.bind_session(key, snapshot, &pinned_pool.id).await;
                return target(&self.frontends, pinned_pool);
            }
        }

        // Determine per-VP rollout / unequal-weight status across all bindings.
        let mut vp_bindings: HashMap<&str, Vec<&VirtualPoolBinding>> = HashMap::new();
        for b in &doc.virtual_pool_bindings {
            vp_bindings
                .entry(b.virtual_pool_id.as_str())
                .or_default()
                .push(b);
        }

        let mut vp_is_weighted_rollout: HashMap<&str, bool> = HashMap::new();
        for (vp_name, bindings) in &vp_bindings {
            let in_rollout = bindings
                .iter()
                .any(|b| b.rollout_id.is_some() || b.phase == RolloutPhase::Canary);
            let active_weights: Vec<f64> = bindings
                .iter()
                .filter(|b| accepts_new_session(b))
                .map(|b| b.weight)
                .collect();
            let unequal_weights = active_weights.first().is_some_and(|first| {
                active_weights
                    .iter()
                    .any(|w| (*w - *first).abs() > WEIGHT_EQUALITY_EPSILON)
            });
            vp_is_weighted_rollout.insert(*vp_name, in_rollout || unequal_weights);
        }

        // Build eligible selector candidates (excluding Inactive, Draining, and w <= 0.0).
        let mut eligible: Vec<SelectorPoolCandidate<'a, '_>> = Vec::new();
        let mut owned_pool_ids: Vec<String> = Vec::new();
        let mut raw_entries: Vec<(&VirtualPoolBinding, &'a Pool)> = Vec::new();

        for binding in &doc.virtual_pool_bindings {
            if !accepts_new_session(binding) {
                continue;
            }
            let pid = binding.physical_pool_id();
            if let Some(&pool) = reachable_by_id.get(&pid) {
                raw_entries.push((binding, pool));
                owned_pool_ids.push(pool.id.to_string());
            }
        }
        if raw_entries.is_empty() {
            return None;
        }

        let candidate_pool_ids: Vec<&str> = owned_pool_ids.iter().map(String::as_str).collect();
        let hrw = compute_hrw_for_candidates(
            compiled,
            &self.prefix_hasher,
            request,
            &candidate_pool_ids,
            Instant::now(),
        );

        for (idx, ((binding, pool), pool_id_str)) in
            raw_entries.iter().zip(owned_pool_ids.iter()).enumerate()
        {
            let occupancy = self.signals.occupancy(&pool.id);
            let load = occupancy.map_or(0.0, |o| o.load);
            let slots = occupancy.map_or(0.0, |o| o.slots);
            let kv_util = occupancy.and_then(|o| o.kv).unwrap_or(0.0);
            let active_prefill_tokens = occupancy.and_then(|o| o.active_prefill_tokens);
            let prefill_queue = self.signals.prefill_queue_ratio(&pool.id).unwrap_or(0.0);
            let rtt_ms = self.region_rtt_ms(pool);
            let (in_flight, max_concurrency) = self.signals.load_counts(&pool.id);
            let is_local_region = self
                .region
                .as_deref()
                .is_some_and(|local| local == pool.location.region);
            let is_pinned = pinned_id.as_ref().is_some_and(|id| id == &pool.id);
            let vp_name = binding.virtual_pool_id.as_str();
            let weighted_rollout_vp = vp_is_weighted_rollout
                .get(vp_name)
                .copied()
                .unwrap_or(false);

            eligible.push(SelectorPoolCandidate {
                pool,
                eval_ctx: PoolEvalContext {
                    virtual_pool: vp_name,
                    pool_id: pool_id_str.as_str(),
                    region: pool.location.region.as_str(),
                    phase: binding.phase,
                    load,
                    slots,
                    kv_util,
                    prefill_queue,
                    rtt_ms,
                    is_pinned,
                    is_local_region,
                    weight: binding.weight,
                    in_flight,
                    max_concurrency,
                    active_prefill_tokens,
                    hrw_rank: hrw.ranks[idx],
                    hrw_score: hrw.scores[idx],
                    prefix_chunk_hashes: &hrw.chunk_hashes,
                    candidate_pool_ids: &candidate_pool_ids,
                },
                weighted_rollout_vp,
            });
        }

        let u01 = next_u01(&self.rng_state);
        let tie_turn = self.tie_counter.fetch_add(1, Ordering::Relaxed);
        let chosen =
            select_with_compiled_selector(compiled, arrival, &eligible, u01, tie_turn, |vp| {
                self.weighted_draw_str(vp, request)
            })?;

        // Always keep session affinity warm when a session + store are present,
        // even when reads were skipped (`!reads_affinity`).
        if let Some((key, snapshot)) = &session_state {
            self.bind_session(key, snapshot, &chosen.id).await;
        } else if self.affinity.is_some()
            && let Some(key) = self.make_affinity_key(request)
        {
            let upsert_snapshot = AffinitySnapshot {
                pool: None,
                expires_at: None,
                expected: Expected::Unreadable,
            };
            self.bind_session(&key, &upsert_snapshot, &chosen.id).await;
        }

        target(&self.frontends, chosen)
    }
}

/// Whether a binding accepts newly routed sessions.
///
/// Never routes new sessions to `Draining` or `Inactive` bindings, and never
/// routes to bindings with zero weight (e.g., instant canary rollback `w = 0.0`).
fn accepts_new_session(binding: &VirtualPoolBinding) -> bool {
    matches!(binding.phase, RolloutPhase::Active | RolloutPhase::Canary) && binding.weight > 0.0
}

#[async_trait]
impl PoolSelector for PolicySelector {
    fn uses_prefix_key(&self) -> bool {
        let doc = self.policy.borrow().clone();
        let Some(doc) = doc else {
            return self.fallback.uses_prefix_key();
        };
        if doc.selector_policy.is_some() {
            return self
                .compiled_selector_for(&doc)
                .is_some_and(|compiled| compiled.inputs().reads_hrw);
        }
        false
    }

    async fn select<'a>(
        &self,
        request: &RoutingRequest<'_>,
        candidates: &[&'a Pool],
    ) -> Option<PoolTarget<'a>> {
        let doc = self.policy.borrow().clone();
        let Some(doc) = doc else {
            return self.fallback.select(request, candidates).await;
        };

        let owned_arrival;
        let arrival = match request.arrival {
            Some(ctx) => ctx,
            None => {
                owned_arrival = ArrivalContext {
                    model: Some(request.model.to_owned()),
                    org_id: (request.tenant != ANONYMOUS_TENANT).then(|| request.tenant.to_owned()),
                    has_session: request.session.is_some(),
                    estimated_prompt_tokens: request.estimated_prompt_tokens,
                    prompt_cache_key: request.prompt_cache_key.map(str::to_owned),
                    ..ArrivalContext::default()
                };
                &owned_arrival
            }
        };

        if doc.selector_policy.is_some() {
            let compiled = self.compiled_selector_for(&doc)?;
            return self
                .select_with_selector_doc(&doc, &compiled, arrival, request, candidates)
                .await;
        }

        let matched = doc.policy.evaluate(arrival);
        let cost = matched.cost_function;

        // Index reachable candidate pools by their derived PoolId.
        let reachable_by_id: HashMap<&PoolId, &'a Pool> = candidates
            .iter()
            .copied()
            .filter(|pool| reachable(pool))
            .map(|pool| (&pool.id, pool))
            .collect();
        if reachable_by_id.is_empty() {
            return None;
        }

        // Build ordered virtual pool chain: [primary, ...spillover_virtual_pools].
        let mut vp_chain: Vec<&VirtualPoolId> =
            Vec::with_capacity(1 + matched.spillover_virtual_pools.len());
        vp_chain.push(matched.target_virtual_pool);
        for sp in matched.spillover_virtual_pools {
            if !vp_chain.contains(&sp) {
                vp_chain.push(sp);
            }
        }

        // 1. Sticky-session preservation (including zero-disruption Draining).
        let session_state = self.lookup_session(request).await;
        let pinned_id = session_state
            .as_ref()
            .and_then(|(_, snap)| snap.pool.clone());

        if let (Some((key, snapshot)), Some(pinned)) = (&session_state, &pinned_id)
            && let Some(&pinned_pool) = reachable_by_id.get(pinned)
        {
            // Check whether `pinned` belongs to one of the matched virtual pools
            // with sticky preservation enabled (Active, Canary, or Draining with
            // preserve_sticky_sessions = true; never Inactive).
            let sticky_binding = vp_chain.iter().find_map(|vp_id| {
                doc.bindings_for(vp_id)
                    .find(|b| b.accepts_sticky_sessions() && b.physical_pool_id() == pinned_pool.id)
            });

            if let Some(binding) = sticky_binding {
                let keep_pin = match binding.phase {
                    // Always preserve sticky sessions on a Draining DGD so
                    // in-flight conversations drain with zero disruption.
                    RolloutPhase::Draining => true,
                    RolloutPhase::Active | RolloutPhase::Canary => {
                        let has_spillover = vp_chain.len() > 1;
                        !has_spillover || self.pool_load(pinned_pool) < cost.spillover_threshold
                    }
                    RolloutPhase::Inactive => false,
                };
                if keep_pin {
                    self.bind_session(key, snapshot, &pinned_pool.id).await;
                    return target(&self.frontends, pinned_pool);
                }
            }
        }

        // 2. New-session selection across primary and spillover virtual pools.
        // If all pools in a virtual pool exceed `spillover_threshold`, try the
        // next spillover virtual pool; keep the first saturated candidate as a
        // last resort so requests are not dropped if every pool is busy.
        let mut saturated_fallback: Option<&'a Pool> = None;

        for vp_id in &vp_chain {
            let all_vp_bindings: Vec<&VirtualPoolBinding> = doc.bindings_for(vp_id).collect();
            let mut eligible: Vec<(&VirtualPoolBinding, &'a Pool)> = all_vp_bindings
                .iter()
                .copied()
                .filter(|b| accepts_new_session(b))
                .filter_map(|b| {
                    let pid = b.physical_pool_id();
                    reachable_by_id.get(&pid).map(|&pool| (b, pool))
                })
                .collect();

            if eligible.is_empty() {
                continue;
            }

            // Sort bindings canonically by physical_pool_id so weighted draws
            // are independent of binding list ordering.
            eligible.sort_unstable_by(|(_, a), (_, b)| a.id.cmp(&b.id));

            let below_threshold: Vec<(&VirtualPoolBinding, &'a Pool)> = eligible
                .iter()
                .copied()
                .filter(|(_, pool)| self.pool_load(pool) < cost.spillover_threshold)
                .collect();

            if below_threshold.is_empty() {
                if saturated_fallback.is_none() {
                    saturated_fallback = self.select_from_bindings(
                        vp_id,
                        &all_vp_bindings,
                        &eligible,
                        cost,
                        request,
                        pinned_id.as_ref(),
                    );
                }
                continue;
            }

            let chosen = self.select_from_bindings(
                vp_id,
                &all_vp_bindings,
                &below_threshold,
                cost,
                request,
                pinned_id.as_ref(),
            )?;

            if let Some((key, snapshot)) = &session_state {
                self.bind_session(key, snapshot, &chosen.id).await;
            }
            return target(&self.frontends, chosen);
        }

        if let Some(chosen) = saturated_fallback {
            if let Some((key, snapshot)) = &session_state {
                self.bind_session(key, snapshot, &chosen.id).await;
            }
            return target(&self.frontends, chosen);
        }

        // If the policy references pools that are not in `candidates` at all,
        // return None (no healthy physical capacity for the matched virtual pools).
        None
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::time::Duration;

    use dynamo_global_common::{
        NumericOp, ParamValue, PoolKey, Predicate, RolloutId, RoutingPolicy, RoutingRule,
    };

    use super::*;
    use crate::InFlightTracker;
    use crate::affinity::{InMemoryAffinityStore, StoreBackedSessionAffinity};
    use crate::selector::RoundRobinSelector;
    use crate::selector::tests::regional_pool;
    use crate::signals::{LoadReport, RelaySource};

    fn vp(name: &str) -> VirtualPoolId {
        VirtualPoolId::new(name).unwrap()
    }

    fn pk(region: &str, dgd: &str) -> PoolKey {
        PoolKey::new(region, "dynamo", dgd).unwrap()
    }

    fn rid(name: &str) -> RolloutId {
        RolloutId::new(name).unwrap()
    }

    fn relay() -> RelaySource {
        RelaySource {
            runtime_id: 1,
            incarnation: 1,
        }
    }

    fn make_affinity() -> Arc<dyn SessionAffinity> {
        let store = Arc::new(InMemoryAffinityStore::default());
        Arc::new(StoreBackedSessionAffinity::new(store, Duration::from_secs(300)).unwrap())
    }

    #[tokio::test]
    async fn arrival_rules_route_by_org_tokens_params_and_fallback() {
        let fast_pool = regional_pool("us-east-1", "fast-v1", "qwen", &["http://fast:8000"]);
        let long_pool = regional_pool("us-east-1", "long-v1", "qwen", &["http://long:8000"]);
        let vip_pool = regional_pool("us-east-1", "vip-v1", "qwen", &["http://vip:8000"]);

        let mut org_lists = BTreeMap::new();
        org_lists.insert(
            "vip_orgs".to_owned(),
            BTreeSet::from(["org-gold".to_owned()]),
        );

        let doc = RoutingPolicyDocument {
            policy: RoutingPolicy {
                org_lists,
                app_lists: BTreeMap::new(),
                rules: vec![
                    RoutingRule {
                        id: "vip".into(),
                        description: None,
                        predicate: Predicate::OrgInList {
                            list: "vip_orgs".into(),
                        },
                        target_virtual_pool: vp("vip"),
                        spillover_virtual_pools: Vec::new(),
                        cost_function_override: None,
                    },
                    RoutingRule {
                        id: "long-prompt".into(),
                        description: None,
                        predicate: Predicate::All {
                            predicates: vec![
                                Predicate::InputTokens {
                                    cmp: NumericOp::Ge,
                                    value: 8192,
                                },
                                Predicate::ParamEq {
                                    key: "reasoning_effort".into(),
                                    value: ParamValue::String("high".into()),
                                },
                            ],
                        },
                        target_virtual_pool: vp("long"),
                        spillover_virtual_pools: Vec::new(),
                        cost_function_override: None,
                    },
                ],
                fallback_virtual_pool: vp("fast"),
                fallback_spillover_virtual_pools: Vec::new(),
                default_cost_function: CostFunctionConfig::default(),
            },
            virtual_pool_bindings: vec![
                VirtualPoolBinding {
                    virtual_pool_id: vp("fast"),
                    physical_pool: pk("us-east-1", "fast-v1"),
                    rollout_id: None,
                    phase: RolloutPhase::Active,
                    weight: 1.0,
                    preserve_sticky_sessions: true,
                },
                VirtualPoolBinding {
                    virtual_pool_id: vp("long"),
                    physical_pool: pk("us-east-1", "long-v1"),
                    rollout_id: None,
                    phase: RolloutPhase::Active,
                    weight: 1.0,
                    preserve_sticky_sessions: true,
                },
                VirtualPoolBinding {
                    virtual_pool_id: vp("vip"),
                    physical_pool: pk("us-east-1", "vip-v1"),
                    rollout_id: None,
                    phase: RolloutPhase::Active,
                    weight: 1.0,
                    preserve_sticky_sessions: true,
                },
            ],
            selector_policy: None,
        };
        doc.validate().unwrap();

        let (_tx, rx) = watch::channel(Some(Arc::new(doc)));
        let signals = Arc::new(PoolSignals::new(Arc::new(InFlightTracker::new())));
        let selector = PolicySelector::new(
            rx,
            signals,
            Some("us-east-1".into()),
            Arc::new(RoundRobinSelector::new()),
        );
        let candidates = [&fast_pool, &long_pool, &vip_pool];

        // VIP org rule matches first.
        let vip_ctx = ArrivalContext {
            org_id: Some("org-gold".into()),
            input_tokens: Some(16384),
            ..ArrivalContext::default()
        };
        let chosen = selector
            .select(
                &RoutingRequest::new("qwen").with_arrival(Some(&vip_ctx)),
                &candidates,
            )
            .await
            .unwrap();
        assert_eq!(chosen.pool.id, vip_pool.id);

        // Long prompt + high reasoning_effort matches second rule.
        let mut params = BTreeMap::new();
        params.insert("reasoning_effort".into(), ParamValue::String("high".into()));
        let long_ctx = ArrivalContext {
            org_id: Some("org-regular".into()),
            input_tokens: Some(12000),
            request_params: params,
            ..ArrivalContext::default()
        };
        let chosen = selector
            .select(
                &RoutingRequest::new("qwen").with_arrival(Some(&long_ctx)),
                &candidates,
            )
            .await
            .unwrap();
        assert_eq!(chosen.pool.id, long_pool.id);

        // Short prompt falls back to `fast`.
        let short_ctx = ArrivalContext {
            org_id: Some("org-regular".into()),
            input_tokens: Some(256),
            ..ArrivalContext::default()
        };
        let chosen = selector
            .select(
                &RoutingRequest::new("qwen").with_arrival(Some(&short_ctx)),
                &candidates,
            )
            .await
            .unwrap();
        assert_eq!(chosen.pool.id, fast_pool.id);
    }

    #[tokio::test]
    async fn cost_function_weighs_load_kv_prefill_queue_rtt_and_affinity() {
        let east = regional_pool("us-east-1", "east-1", "qwen", &["http://east:8000"]);
        let west = regional_pool("us-west-2", "west-1", "qwen", &["http://west:8000"]);

        let signals = Arc::new(PoolSignals::new(Arc::new(InFlightTracker::new())));
        signals.set_region_round_trips(HashMap::from([
            ("us-east-1".to_owned(), Duration::from_millis(2)),
            ("us-west-2".to_owned(), Duration::from_millis(80)),
        ]));
        // East has moderate KV utilization (projected 0.60) and a prefill queue; West is idle.
        signals.record_load(
            &east.id,
            relay(),
            LoadReport {
                in_flight: 6,
                generating: 4,
                max_concurrency: Some(20),
                active_prefill_tokens: None,
                window: Duration::from_secs(10),
            },
        );
        signals.record_kv(&east.id, relay(), 40, 100, Duration::from_secs(10));
        signals.record_load(
            &west.id,
            relay(),
            LoadReport {
                in_flight: 1,
                generating: 1,
                max_concurrency: Some(20),
                active_prefill_tokens: None,
                window: Duration::from_secs(10),
            },
        );
        signals.record_kv(&west.id, relay(), 5, 100, Duration::from_secs(10));

        let build_doc = |cost: CostFunctionConfig| RoutingPolicyDocument {
            policy: RoutingPolicy {
                org_lists: BTreeMap::new(),
                app_lists: BTreeMap::new(),
                rules: Vec::new(),
                fallback_virtual_pool: vp("global"),
                fallback_spillover_virtual_pools: Vec::new(),
                default_cost_function: cost,
            },
            virtual_pool_bindings: vec![
                VirtualPoolBinding {
                    virtual_pool_id: vp("global"),
                    physical_pool: pk("us-east-1", "east-1"),
                    rollout_id: None,
                    phase: RolloutPhase::Active,
                    weight: 0.5,
                    preserve_sticky_sessions: true,
                },
                VirtualPoolBinding {
                    virtual_pool_id: vp("global"),
                    physical_pool: pk("us-west-2", "west-1"),
                    rollout_id: None,
                    phase: RolloutPhase::Active,
                    weight: 0.5,
                    preserve_sticky_sessions: true,
                },
            ],
            selector_policy: None,
        };

        // Heavy RTT weight keeps traffic in local us-east-1 despite higher load.
        let rtt_heavy = CostFunctionConfig {
            load_weight: 0.1,
            kv_utilization_weight: 0.1,
            prefill_queue_weight: 0.1,
            region_rtt_weight: 0.1, // 80ms * 0.1 = 8.0 penalty on west
            session_affinity_bonus: 0.25,
            headroom_factor: 2.0,
            spillover_threshold: 0.99,
        };
        let (tx, rx) = watch::channel(Some(Arc::new(build_doc(rtt_heavy.clone()))));
        let selector = PolicySelector::new(
            rx,
            signals.clone(),
            Some("us-east-1".into()),
            Arc::new(RoundRobinSelector::new()),
        );
        let candidates = [&east, &west];
        let chosen = selector
            .select(&RoutingRequest::new("qwen"), &candidates)
            .await
            .unwrap();
        assert_eq!(chosen.pool.id, east.id);

        // Switching to KV + prefill-queue-heavy cost function shifts to idle west.
        let kv_heavy = CostFunctionConfig {
            load_weight: 1.0,
            kv_utilization_weight: 5.0,
            prefill_queue_weight: 4.0,
            region_rtt_weight: 0.001, // 80ms * 0.001 = 0.08
            session_affinity_bonus: 0.25,
            headroom_factor: 2.0,
            spillover_threshold: 0.99,
        };
        tx.send(Some(Arc::new(build_doc(kv_heavy.clone()))))
            .unwrap();
        let chosen = selector
            .select(&RoutingRequest::new("qwen"), &candidates)
            .await
            .unwrap();
        assert_eq!(chosen.pool.id, west.id);

        // Verify session_affinity_bonus lowers the score of a pinned pool.
        let pinned_score = selector.score_pool(&east, &kv_heavy, true);
        let unpinned_score = selector.score_pool(&east, &kv_heavy, false);
        assert!((unpinned_score - pinned_score - 0.25).abs() < 1e-9);
    }

    #[tokio::test]
    async fn spillover_activates_when_primary_exceeds_threshold_or_is_unhealthy() {
        let primary = regional_pool("us-east-1", "primary-v1", "qwen", &["http://p:8000"]);
        let backup = regional_pool("us-west-2", "backup-v1", "qwen", &["http://b:8000"]);

        let signals = Arc::new(PoolSignals::new(Arc::new(InFlightTracker::new())));
        let doc = RoutingPolicyDocument {
            policy: RoutingPolicy {
                org_lists: BTreeMap::new(),
                app_lists: BTreeMap::new(),
                rules: Vec::new(),
                fallback_virtual_pool: vp("primary"),
                fallback_spillover_virtual_pools: vec![vp("backup")],
                default_cost_function: CostFunctionConfig {
                    spillover_threshold: 0.80,
                    ..CostFunctionConfig::default()
                },
            },
            virtual_pool_bindings: vec![
                VirtualPoolBinding {
                    virtual_pool_id: vp("primary"),
                    physical_pool: pk("us-east-1", "primary-v1"),
                    rollout_id: None,
                    phase: RolloutPhase::Active,
                    weight: 1.0,
                    preserve_sticky_sessions: true,
                },
                VirtualPoolBinding {
                    virtual_pool_id: vp("backup"),
                    physical_pool: pk("us-west-2", "backup-v1"),
                    rollout_id: None,
                    phase: RolloutPhase::Active,
                    weight: 1.0,
                    preserve_sticky_sessions: true,
                },
            ],
            selector_policy: None,
        };
        doc.validate().unwrap();

        let (_tx, rx) = watch::channel(Some(Arc::new(doc)));
        let selector = PolicySelector::new(
            rx,
            signals.clone(),
            Some("us-east-1".into()),
            Arc::new(RoundRobinSelector::new()),
        );
        let candidates = [&primary, &backup];

        // Below threshold -> routes to primary.
        signals.record_load(
            &primary.id,
            relay(),
            LoadReport {
                in_flight: 5,
                generating: 5,
                max_concurrency: Some(10),
                active_prefill_tokens: None,
                window: Duration::from_secs(10),
            },
        );
        let chosen = selector
            .select(&RoutingRequest::new("qwen"), &candidates)
            .await
            .unwrap();
        assert_eq!(chosen.pool.id, primary.id);

        // Above threshold (0.9 >= 0.8) -> spills over to backup.
        signals.record_load(
            &primary.id,
            relay(),
            LoadReport {
                in_flight: 9,
                generating: 9,
                max_concurrency: Some(10),
                active_prefill_tokens: None,
                window: Duration::from_secs(10),
            },
        );
        let chosen = selector
            .select(&RoutingRequest::new("qwen"), &candidates)
            .await
            .unwrap();
        assert_eq!(chosen.pool.id, backup.id);

        // Primary missing from healthy candidates -> spills over to backup.
        let chosen = selector
            .select(&RoutingRequest::new("qwen"), &[&backup])
            .await
            .unwrap();
        assert_eq!(chosen.pool.id, backup.id);
    }

    #[tokio::test]
    async fn canary_ramp_sticky_drain_and_instant_rollback() {
        let v1 = regional_pool("us-east-1", "dgd-v1", "qwen", &["http://v1:8000"]);
        let v2 = regional_pool("us-east-1", "dgd-v2", "qwen", &["http://v2:8000"]);
        let candidates = [&v1, &v2];

        let build_rollout = |b1: VirtualPoolBinding, b2: VirtualPoolBinding| {
            let doc = RoutingPolicyDocument {
                policy: RoutingPolicy {
                    org_lists: BTreeMap::new(),
                    app_lists: BTreeMap::new(),
                    rules: Vec::new(),
                    fallback_virtual_pool: vp("fast"),
                    fallback_spillover_virtual_pools: Vec::new(),
                    default_cost_function: CostFunctionConfig::default(),
                },
                virtual_pool_bindings: vec![b1, b2],
                selector_policy: None,
            };
            doc.validate().unwrap();
            Arc::new(doc)
        };

        // Stage 0: w = 0.0 (100% dgd-v1, 0% dgd-v2).
        let stage_0 = build_rollout(
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east-1", "dgd-v1"),
                rollout_id: Some(rid("rollout-42")),
                phase: RolloutPhase::Active,
                weight: 1.0,
                preserve_sticky_sessions: true,
            },
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east-1", "dgd-v2"),
                rollout_id: Some(rid("rollout-42")),
                phase: RolloutPhase::Canary,
                weight: 0.0,
                preserve_sticky_sessions: true,
            },
        );

        let (tx, rx) = watch::channel(Some(stage_0));
        let signals = Arc::new(PoolSignals::new(Arc::new(InFlightTracker::new())));
        let selector = PolicySelector::new(
            rx,
            signals,
            Some("us-east-1".into()),
            Arc::new(RoundRobinSelector::new()),
        )
        .with_affinity(make_affinity(), AffinityConfig::default());

        // Pin sticky session `sess-v1` onto dgd-v1 at w = 0.0.
        for _ in 0..5 {
            let chosen = selector
                .select(
                    &RoutingRequest::new("qwen").with_session(Some("sess-v1")),
                    &candidates,
                )
                .await
                .unwrap();
            assert_eq!(chosen.pool.id, v1.id);
        }

        // Stage 1: Canary ramp w = 0.2 (80% dgd-v1, 20% dgd-v2).
        let stage_20 = build_rollout(
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east-1", "dgd-v1"),
                rollout_id: Some(rid("rollout-42")),
                phase: RolloutPhase::Active,
                weight: 0.8,
                preserve_sticky_sessions: true,
            },
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east-1", "dgd-v2"),
                rollout_id: Some(rid("rollout-42")),
                phase: RolloutPhase::Canary,
                weight: 0.2,
                preserve_sticky_sessions: true,
            },
        );
        tx.send(Some(stage_20)).unwrap();

        // Stateless new requests split ~20% to v2, ~80% to v1.
        let mut v2_hits = 0usize;
        let total = 200usize;
        for _ in 0..total {
            let chosen = selector
                .select(&RoutingRequest::new("qwen"), &candidates)
                .await
                .unwrap();
            if chosen.pool.id == v2.id {
                v2_hits += 1;
            }
        }
        assert!(
            (35..=45).contains(&v2_hits),
            "expected ~40/200 (20%) canary traffic, got {v2_hits}/{total}"
        );

        // Sticky session `sess-v1` stays pinned to dgd-v1.
        assert_eq!(
            selector
                .select(
                    &RoutingRequest::new("qwen").with_session(Some("sess-v1")),
                    &candidates,
                )
                .await
                .unwrap()
                .pool
                .id,
            v1.id
        );

        // Stage 2: Full cutover w = 1.0 (dgd-v1 Draining with preserve_sticky_sessions=true,
        // dgd-v2 Active weight 1.0).
        let stage_100_drain = build_rollout(
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east-1", "dgd-v1"),
                rollout_id: Some(rid("rollout-42")),
                phase: RolloutPhase::Draining,
                weight: 0.0,
                preserve_sticky_sessions: true,
            },
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east-1", "dgd-v2"),
                rollout_id: Some(rid("rollout-42")),
                phase: RolloutPhase::Active,
                weight: 1.0,
                preserve_sticky_sessions: true,
            },
        );
        tx.send(Some(stage_100_drain)).unwrap();

        // Zero-disruption drain: existing `sess-v1` STILL stays on Draining dgd-v1!
        for _ in 0..5 {
            assert_eq!(
                selector
                    .select(
                        &RoutingRequest::new("qwen").with_session(Some("sess-v1")),
                        &candidates,
                    )
                    .await
                    .unwrap()
                    .pool
                    .id,
                v1.id
            );
        }

        // All new sessions route 100% to dgd-v2 (never to Draining dgd-v1).
        for i in 0..50 {
            let sid = format!("new-sess-{i}");
            let chosen = selector
                .select(
                    &RoutingRequest::new("qwen").with_session(Some(&sid)),
                    &candidates,
                )
                .await
                .unwrap();
            assert_eq!(chosen.pool.id, v2.id);
        }

        // Stage 3: Instant rollback (w = 0.0 on canary v2, 1.0 Active on v1).
        let rollback = build_rollout(
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east-1", "dgd-v1"),
                rollout_id: Some(rid("rollout-42")),
                phase: RolloutPhase::Active,
                weight: 1.0,
                preserve_sticky_sessions: true,
            },
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east-1", "dgd-v2"),
                rollout_id: Some(rid("rollout-42")),
                phase: RolloutPhase::Canary,
                weight: 0.0,
                preserve_sticky_sessions: true,
            },
        );
        tx.send(Some(rollback)).unwrap();

        // New sessions immediately return 100% to dgd-v1.
        for i in 0..50 {
            let sid = format!("post-rollback-sess-{i}");
            let chosen = selector
                .select(
                    &RoutingRequest::new("qwen").with_session(Some(&sid)),
                    &candidates,
                )
                .await
                .unwrap();
            assert_eq!(chosen.pool.id, v1.id);
        }

        // Stage 4: Draining binding with non-zero weight STILL never receives new sessions.
        let draining_nonzero = build_rollout(
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east-1", "dgd-v1"),
                rollout_id: Some(rid("rollout-42")),
                phase: RolloutPhase::Draining,
                weight: 0.5,
                preserve_sticky_sessions: true,
            },
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east-1", "dgd-v2"),
                rollout_id: Some(rid("rollout-42")),
                phase: RolloutPhase::Canary,
                weight: 0.5,
                preserve_sticky_sessions: true,
            },
        );
        tx.send(Some(draining_nonzero)).unwrap();
        for i in 0..30 {
            let sid = format!("brand-new-{i}");
            let chosen = selector
                .select(
                    &RoutingRequest::new("qwen").with_session(Some(&sid)),
                    &candidates,
                )
                .await
                .unwrap();
            assert_eq!(chosen.pool.id, v2.id);
        }

        // Stage 5: Inactive dgd-v1 no longer preserves sticky session `sess-v1`.
        let inactive = build_rollout(
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east-1", "dgd-v1"),
                rollout_id: None,
                phase: RolloutPhase::Inactive,
                weight: 0.0,
                preserve_sticky_sessions: false,
            },
            VirtualPoolBinding {
                virtual_pool_id: vp("fast"),
                physical_pool: pk("us-east-1", "dgd-v2"),
                rollout_id: None,
                phase: RolloutPhase::Active,
                weight: 1.0,
                preserve_sticky_sessions: true,
            },
        );
        tx.send(Some(inactive)).unwrap();
        assert_eq!(
            selector
                .select(
                    &RoutingRequest::new("qwen").with_session(Some("sess-v1")),
                    &candidates,
                )
                .await
                .unwrap()
                .pool
                .id,
            v2.id
        );
    }

    #[tokio::test]
    async fn delegates_to_fallback_when_no_policy_loaded() {
        let a = regional_pool("us-east-1", "a", "qwen", &["http://a:8000"]);
        let b = regional_pool("us-east-1", "b", "qwen", &["http://b:8000"]);
        let (_tx, rx) = watch::channel(None);
        let signals = Arc::new(PoolSignals::new(Arc::new(InFlightTracker::new())));
        let selector = PolicySelector::new(rx, signals, None, Arc::new(RoundRobinSelector::new()));

        let first = selector
            .select(&RoutingRequest::new("qwen"), &[&a, &b])
            .await
            .unwrap();
        let second = selector
            .select(&RoutingRequest::new("qwen"), &[&a, &b])
            .await
            .unwrap();
        assert_eq!(first.pool.id, a.id);
        assert_eq!(second.pool.id, b.id);
    }

    struct CountingAffinity {
        inner: Arc<dyn SessionAffinity>,
        lookups: AtomicU64,
        binds: AtomicU64,
    }

    impl CountingAffinity {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                inner: make_affinity(),
                lookups: AtomicU64::new(0),
                binds: AtomicU64::new(0),
            })
        }

        fn lookup_count(&self) -> u64 {
            self.lookups.load(Ordering::Relaxed)
        }

        fn bind_count(&self) -> u64 {
            self.binds.load(Ordering::Relaxed)
        }
    }

    #[async_trait]
    impl SessionAffinity for CountingAffinity {
        async fn lookup(
            &self,
            key: &AffinityKey,
        ) -> Result<AffinitySnapshot, crate::affinity::AffinityError> {
            self.lookups.fetch_add(1, Ordering::Relaxed);
            self.inner.lookup(key).await
        }

        async fn bind(
            &self,
            key: &AffinityKey,
            observed: &AffinitySnapshot,
            pool: &PoolId,
        ) -> Result<crate::affinity::WriteOutcome, crate::affinity::AffinityError> {
            self.binds.fetch_add(1, Ordering::Relaxed);
            self.inner.bind(key, observed, pool).await
        }
    }

    #[tokio::test]
    async fn asl_static_affinity_read_gating_skips_reads_and_keeps_writes_warm() {
        use dynamo_global_common::{SelectionMode, SelectorPolicy};

        let short = regional_pool("us-east-1", "short-v1", "qwen", &["http://short:8000"]);
        let long = regional_pool("us-east-1", "long-v1", "qwen", &["http://long:8000"]);
        let candidates = [&short, &long];

        // Expression does NOT reference `pool.is_pinned` -> `!reads_affinity`.
        let no_aff_selector = SelectorPolicy {
            org_lists: BTreeMap::new(),
            app_lists: BTreeMap::new(),
            expr: "if(coalesce(req.input_tokens, 0) <= 2048, if(pool.vp == 'short', pool.load, pool.load + 5.0), if(pool.vp == 'long', pool.load, pool.load + 5.0))".to_owned(),
            selection: SelectionMode::ArgMin,
            prefix_hashing: None,
        };
        assert!(!no_aff_selector.compile().unwrap().inputs().reads_affinity);

        let build_doc = |sel: SelectorPolicy| RoutingPolicyDocument {
            policy: RoutingPolicy {
                org_lists: BTreeMap::new(),
                app_lists: BTreeMap::new(),
                rules: Vec::new(),
                fallback_virtual_pool: vp("short"),
                fallback_spillover_virtual_pools: Vec::new(),
                default_cost_function: CostFunctionConfig::default(),
            },
            virtual_pool_bindings: vec![
                VirtualPoolBinding {
                    virtual_pool_id: vp("short"),
                    physical_pool: pk("us-east-1", "short-v1"),
                    rollout_id: None,
                    phase: RolloutPhase::Active,
                    weight: 1.0,
                    preserve_sticky_sessions: true,
                },
                VirtualPoolBinding {
                    virtual_pool_id: vp("long"),
                    physical_pool: pk("us-east-1", "long-v1"),
                    rollout_id: None,
                    phase: RolloutPhase::Active,
                    weight: 1.0,
                    preserve_sticky_sessions: true,
                },
            ],
            selector_policy: Some(sel),
        };

        let counting = CountingAffinity::new();
        let (tx, rx) = watch::channel(Some(Arc::new(build_doc(no_aff_selector))));
        let signals = Arc::new(PoolSignals::new(Arc::new(InFlightTracker::new())));
        let selector = PolicySelector::new(
            rx,
            signals,
            Some("us-east-1".into()),
            Arc::new(RoundRobinSelector::new()),
        )
        .with_affinity(counting.clone(), AffinityConfig::default());

        let short_ctx = ArrivalContext {
            input_tokens: Some(512),
            has_session: true,
            ..ArrivalContext::default()
        };
        for _ in 0..3 {
            let chosen = selector
                .select(
                    &RoutingRequest::new("qwen")
                        .with_session(Some("sess-warm"))
                        .with_arrival(Some(&short_ctx)),
                    &candidates,
                )
                .await
                .unwrap();
            assert_eq!(chosen.pool.id, short.id);
        }
        assert_eq!(
            counting.lookup_count(),
            0,
            "must perform 0 affinity reads when !reads_affinity"
        );
        assert!(
            counting.bind_count() >= 3,
            "must still perform affinity writes to keep store warm, got {}",
            counting.bind_count()
        );

        // Now hot-swap to an expression that DOES read `pool.is_pinned`.
        // Because the previous turns kept the store warm, `sess-warm` is ALREADY pinned to `short`!
        let with_aff_selector = SelectorPolicy {
            org_lists: BTreeMap::new(),
            app_lists: BTreeMap::new(),
            expr: "if(pool.is_pinned, 0.0, 10.0)".to_owned(),
            selection: SelectionMode::ArgMin,
            prefix_hashing: None,
        };
        assert!(with_aff_selector.compile().unwrap().inputs().reads_affinity);
        tx.send(Some(Arc::new(build_doc(with_aff_selector))))
            .unwrap();

        let chosen = selector
            .select(
                &RoutingRequest::new("qwen").with_session(Some("sess-warm")),
                &candidates,
            )
            .await
            .unwrap();
        assert_eq!(chosen.pool.id, short.id);
        assert_eq!(counting.lookup_count(), 1);
    }

    #[tokio::test]
    async fn asl_selection_modes_all_reject_and_rollout_weights() {
        use dynamo_global_common::{SelectionMode, SelectorPolicy};

        let a = regional_pool("us-east-1", "a-v1", "qwen", &["http://a:8000"]);
        let b = regional_pool("us-east-1", "b-v1", "qwen", &["http://b:8000"]);
        let c = regional_pool("us-east-1", "c-v1", "qwen", &["http://c:8000"]);
        let candidates = [&a, &b, &c];

        let signals = Arc::new(PoolSignals::new(Arc::new(InFlightTracker::new())));
        let base_doc = |sel: SelectorPolicy, bindings: Vec<VirtualPoolBinding>| {
            let doc = RoutingPolicyDocument {
                policy: RoutingPolicy {
                    org_lists: BTreeMap::new(),
                    app_lists: BTreeMap::new(),
                    rules: Vec::new(),
                    fallback_virtual_pool: vp("vp-a"),
                    fallback_spillover_virtual_pools: Vec::new(),
                    default_cost_function: CostFunctionConfig::default(),
                },
                virtual_pool_bindings: bindings,
                selector_policy: Some(sel),
            };
            doc.validate().unwrap();
            Arc::new(doc)
        };

        let three_vps = vec![
            VirtualPoolBinding {
                virtual_pool_id: vp("vp-a"),
                physical_pool: pk("us-east-1", "a-v1"),
                rollout_id: None,
                phase: RolloutPhase::Active,
                weight: 1.0,
                preserve_sticky_sessions: true,
            },
            VirtualPoolBinding {
                virtual_pool_id: vp("vp-b"),
                physical_pool: pk("us-east-1", "b-v1"),
                rollout_id: None,
                phase: RolloutPhase::Active,
                weight: 1.0,
                preserve_sticky_sessions: true,
            },
            VirtualPoolBinding {
                virtual_pool_id: vp("vp-c"),
                physical_pool: pk("us-east-1", "c-v1"),
                rollout_id: None,
                phase: RolloutPhase::Active,
                weight: 1.0,
                preserve_sticky_sessions: true,
            },
        ];

        // 1. All-reject returns None (no queuing).
        let reject_doc = base_doc(
            SelectorPolicy {
                org_lists: BTreeMap::new(),
                app_lists: BTreeMap::new(),
                expr: "if(req.sla_tier == 'vip', 0.0, reject)".to_owned(),
                selection: SelectionMode::ArgMin,
                prefix_hashing: None,
            },
            three_vps.clone(),
        );
        let (tx, rx) = watch::channel(Some(reject_doc));
        let selector = PolicySelector::new(
            rx,
            signals.clone(),
            Some("us-east-1".into()),
            Arc::new(RoundRobinSelector::new()),
        )
        .with_rng_seed(42);
        let batch_ctx = ArrivalContext {
            sla_tier: Some("batch".into()),
            ..ArrivalContext::default()
        };
        assert!(
            selector
                .select(
                    &RoutingRequest::new("qwen").with_arrival(Some(&batch_ctx)),
                    &candidates,
                )
                .await
                .is_none()
        );

        // 2. Softmax with large cost offset (1e9) is numerically stable and favors lowest-cost pool.
        let softmax_doc = base_doc(
            SelectorPolicy {
                org_lists: BTreeMap::new(),
                app_lists: BTreeMap::new(),
                expr: "match(pool.vp, 'vp-a' => 1e9, 'vp-b' => 1e9 + 1.0, _ => 1e9 + 100.0)"
                    .to_owned(),
                selection: SelectionMode::Softmax { temperature: 1.0 },
                prefix_hashing: None,
            },
            three_vps.clone(),
        );
        tx.send(Some(softmax_doc)).unwrap();
        let (mut a_hits, mut b_hits, mut c_hits) = (0usize, 0usize, 0usize);
        for _ in 0..200 {
            let chosen = selector
                .select(&RoutingRequest::new("qwen"), &candidates)
                .await
                .unwrap();
            if chosen.pool.id == a.id {
                a_hits += 1;
            } else if chosen.pool.id == b.id {
                b_hits += 1;
            } else if chosen.pool.id == c.id {
                c_hits += 1;
            }
        }
        assert!(
            a_hits > b_hits && b_hits > 0 && c_hits == 0,
            "a={a_hits} b={b_hits} c={c_hits}"
        );

        // 3. TopKRandom with k=2, epsilon=0.5 picks only from vp-a (1.0) and vp-b (1.3), never vp-c (5.0).
        let topk_doc = base_doc(
            SelectorPolicy {
                org_lists: BTreeMap::new(),
                app_lists: BTreeMap::new(),
                expr: "match(pool.vp, 'vp-a' => 1.0, 'vp-b' => 1.3, _ => 5.0)".to_owned(),
                selection: SelectionMode::TopKRandom { k: 2, epsilon: 0.5 },
                prefix_hashing: None,
            },
            three_vps,
        );
        tx.send(Some(topk_doc)).unwrap();
        let (mut a_k, mut b_k, mut c_k) = (0usize, 0usize, 0usize);
        for _ in 0..100 {
            let chosen = selector
                .select(&RoutingRequest::new("qwen"), &candidates)
                .await
                .unwrap();
            if chosen.pool.id == a.id {
                a_k += 1;
            } else if chosen.pool.id == b.id {
                b_k += 1;
            } else if chosen.pool.id == c.id {
                c_k += 1;
            }
        }
        assert!(a_k > 25 && b_k > 25 && c_k == 0, "a={a_k} b={b_k} c={c_k}");

        // 4. Canary rollout weights inside a virtual pool are preserved under ASL.
        let rollout_bindings = vec![
            VirtualPoolBinding {
                virtual_pool_id: vp("vp-a"),
                physical_pool: pk("us-east-1", "a-v1"),
                rollout_id: Some(rid("rollout-asl")),
                phase: RolloutPhase::Active,
                weight: 0.8,
                preserve_sticky_sessions: true,
            },
            VirtualPoolBinding {
                virtual_pool_id: vp("vp-a"),
                physical_pool: pk("us-east-1", "b-v1"),
                rollout_id: Some(rid("rollout-asl")),
                phase: RolloutPhase::Canary,
                weight: 0.2,
                preserve_sticky_sessions: true,
            },
        ];
        let rollout_doc = base_doc(
            SelectorPolicy {
                org_lists: BTreeMap::new(),
                app_lists: BTreeMap::new(),
                expr: "pool.load".to_owned(),
                selection: SelectionMode::ArgMin,
                prefix_hashing: None,
            },
            rollout_bindings,
        );
        tx.send(Some(rollout_doc)).unwrap();
        let mut canary_hits = 0usize;
        for _ in 0..200 {
            let chosen = selector
                .select(&RoutingRequest::new("qwen"), &[&a, &b])
                .await
                .unwrap();
            if chosen.pool.id == b.id {
                canary_hits += 1;
            }
        }
        assert!(
            (35..=45).contains(&canary_hits),
            "expected ~40/200 (20%) canary traffic, got {canary_hits}/200"
        );
    }

    #[tokio::test]
    async fn asl_hrw_uses_prefix_key_gating_prefill_spillover_and_depth_control() {
        use dynamo_global_common::{PrefixHashMode, PrefixHashingConfig, SelectionMode, SelectorPolicy};
        use crate::consistent_hash::extract_prompt_fields;

        let p0 = regional_pool("us-east-1", "p0", "qwen", &["http://p0:8000"]);
        let p1 = regional_pool("us-east-1", "p1", "qwen", &["http://p1:8000"]);
        let p2 = regional_pool("us-east-1", "p2", "qwen", &["http://p2:8000"]);
        let candidates = [&p0, &p1, &p2];

        let bindings = vec![
            VirtualPoolBinding {
                virtual_pool_id: vp("pool-0"),
                physical_pool: pk("us-east-1", "p0"),
                rollout_id: None,
                phase: RolloutPhase::Active,
                weight: 1.0,
                preserve_sticky_sessions: true,
            },
            VirtualPoolBinding {
                virtual_pool_id: vp("pool-1"),
                physical_pool: pk("us-east-1", "p1"),
                rollout_id: None,
                phase: RolloutPhase::Active,
                weight: 1.0,
                preserve_sticky_sessions: true,
            },
            VirtualPoolBinding {
                virtual_pool_id: vp("pool-2"),
                physical_pool: pk("us-east-1", "p2"),
                rollout_id: None,
                phase: RolloutPhase::Active,
                weight: 1.0,
                preserve_sticky_sessions: true,
            },
        ];

        let make_doc = |sel: SelectorPolicy| {
            let doc = RoutingPolicyDocument {
                policy: RoutingPolicy {
                    org_lists: BTreeMap::new(),
                    app_lists: BTreeMap::new(),
                    rules: Vec::new(),
                    fallback_virtual_pool: vp("pool-0"),
                    fallback_spillover_virtual_pools: Vec::new(),
                    default_cost_function: CostFunctionConfig::default(),
                },
                virtual_pool_bindings: bindings.clone(),
                selector_policy: Some(sel),
            };
            doc.validate().unwrap();
            Arc::new(doc)
        };

        // 1. Non-HRW ASL selector opts out of prefix byte extraction.
        let load_only = SelectorPolicy {
            org_lists: BTreeMap::new(),
            app_lists: BTreeMap::new(),
            expr: "pool.load".to_owned(),
            selection: SelectionMode::ArgMin,
            prefix_hashing: None,
        };
        let (tx, rx) = watch::channel(Some(make_doc(load_only)));
        let signals = Arc::new(PoolSignals::new(Arc::new(InFlightTracker::new())));
        let selector = PolicySelector::new(
            rx,
            signals.clone(),
            Some("us-east-1".into()),
            Arc::new(RoundRobinSelector::new()),
        );
        assert!(!selector.uses_prefix_key());
        assert!(selector.prefix_hasher_telemetry().is_none());

        // 2. Hot-swap to HRW + active_prefill_tokens spillover -> uses_prefix_key flips true!
        let hrw_spill = SelectorPolicy {
            org_lists: BTreeMap::new(),
            app_lists: BTreeMap::new(),
            expr: "if(coalesce(pool.active_prefill_tokens, 0) > 10000, coalesce(pool.hrw_rank, 0) + 100.0, coalesce(pool.hrw_rank, 0))"
                .to_owned(),
            selection: SelectionMode::ArgMin,
            prefix_hashing: Some(PrefixHashingConfig {
                mode: PrefixHashMode::FixedDepth,
                chunk_size: 64,
                max_depth: 8,
                fixed_depth: 0,
                ..PrefixHashingConfig::default()
            }),
        };
        tx.send(Some(make_doc(hrw_spill))).unwrap();
        assert!(selector.uses_prefix_key());

        let body = br#"{"messages":[{"role":"system","content":"Shared system prefix 0123456789abcdef 0123456789abcdef 0123456789abcdef 0123456789abcdef"},{"role":"user","content":"Question A unique suffix 9876543210"}]}"#;
        let extracted = extract_prompt_fields(body);
        let req = RoutingRequest::new("qwen")
            .with_prefix(Some(extracted.prefix))
            .with_estimated_prompt_tokens(Some(64));

        // Same prompt prefix deterministically picks rank 0.
        let first = selector.select(&req, &candidates).await.unwrap().pool.id.clone();
        for _ in 0..5 {
            assert_eq!(selector.select(&req, &candidates).await.unwrap().pool.id, first);
        }
        assert!(selector.prefix_hasher_telemetry().is_some());

        // Saturate rank-0 pool's active_prefill_tokens -> spills deterministically to rank 1!
        let relay = RelaySource {
            runtime_id: 1,
            incarnation: 1,
        };
        signals.record_load(
            &first,
            relay,
            LoadReport {
                in_flight: 4,
                generating: 1,
                max_concurrency: Some(64),
                active_prefill_tokens: Some(25_000),
                window: Duration::from_secs(30),
            },
        );
        let spilled = selector.select(&req, &candidates).await.unwrap().pool.id.clone();
        assert_ne!(spilled, first, "must spill off rank-0 pool when active_prefill_tokens > 10000");

        // 3. Explicit depth built-in `hrw_rank_at(0)` matches FixedDepth { fixed_depth: 0 }.
        signals.record_load(
            &first,
            relay,
            LoadReport {
                in_flight: 0,
                generating: 0,
                max_concurrency: Some(64),
                active_prefill_tokens: Some(0),
                window: Duration::from_secs(30),
            },
        );
        let explicit_depth = SelectorPolicy {
            org_lists: BTreeMap::new(),
            app_lists: BTreeMap::new(),
            expr: "coalesce(hrw_rank_at(0), 0)".to_owned(),
            selection: SelectionMode::ArgMin,
            prefix_hashing: Some(PrefixHashingConfig {
                mode: PrefixHashMode::Adaptive,
                chunk_size: 64,
                max_depth: 8,
                ..PrefixHashingConfig::default()
            }),
        };
        tx.send(Some(make_doc(explicit_depth))).unwrap();
        let chosen_depth0 = selector.select(&req, &candidates).await.unwrap().pool.id.clone();
        assert_eq!(chosen_depth0, first);
    }
}
