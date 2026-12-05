// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamic routing-policy selector with arrival-time rule evaluation,
//! parameterized cost-function scoring, spillover, and `virtual_pool_id`
//! rolling DGD replacement.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use async_trait::async_trait;
use dynamo_global_common::{
    ArrivalContext, CostFunctionConfig, PoolId, RolloutPhase, RoutingPolicyDocument,
    VirtualPoolBinding, VirtualPoolId,
};
use tokio::sync::watch;

use crate::Pool;
use crate::affinity::{
    ANONYMOUS_TENANT, AffinityConfig, AffinityKey, AffinitySnapshot, SessionAffinity,
};
use crate::selector::{Cursors, PoolSelector, PoolTarget, RoutingRequest, reachable, target};
use crate::signals::PoolSignals;

/// Tolerance for checking whether two binding weights are equal.
const WEIGHT_EQUALITY_EPSILON: f64 = 1e-6;
/// Fractional golden ratio used for low-discrepancy weighted selection on
/// stateless requests so empirical traffic shares tightly match configured
/// weights.
const GOLDEN_RATIO_CONJUGATE: f64 = 0.618_033_988_749_894_9;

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
        }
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
        if let Some(session) = request.session {
            let mut hasher = blake3::Hasher::new_derive_key("dynamo.global_router.vp_weight.v1");
            hasher.update(vp_id.as_str().as_bytes());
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
                    ..ArrivalContext::default()
                };
                &owned_arrival
            }
        };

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
}
