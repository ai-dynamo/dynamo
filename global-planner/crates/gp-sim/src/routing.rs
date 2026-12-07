// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Arrival-time routing evaluator enforcing 100% traffic coverage, spillover /
//! cost-function routing, and strict zero post-generation leakage.

use std::collections::{BTreeMap, VecDeque};

use gp_schema::{
    ArrivalContext, CostFunctionConfig, FleetPlan, PoolTopology, RoutingAuditSummary,
    RoutingPolicy, VirtualPoolId, WorkerGroupSpec,
};
use gp_traffic::TrafficRecord;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::SimError;

/// Per-request routing assignment emitted by [`RoutingEvaluator`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RoutedRequest {
    /// Index of the request in the input `&[TrafficRecord]` slice.
    pub record_index: usize,
    pub request_id: String,
    /// Primary virtual pool selected by the matching rule (or fallback).
    pub primary_virtual_pool: VirtualPoolId,
    /// Final virtual pool after cost-function spillover evaluation.
    pub assigned_virtual_pool: VirtualPoolId,
    /// Matched rule ID (`None` if handled by `fallback_virtual_pool`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_rule_id: Option<String>,
    /// True when the request spilled over from `primary_virtual_pool`.
    pub spilled_over: bool,
}

/// Complete routing evaluation output for a trace under a [`FleetPlan`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RoutingEvaluation {
    pub assignments: Vec<RoutedRequest>,
    /// Ordered trace indices routed to each virtual pool.
    pub by_virtual_pool: BTreeMap<VirtualPoolId, Vec<usize>>,
    pub rule_hit_counts: BTreeMap<String, u64>,
    pub fallback_count: u64,
    pub spillover_count: u64,
    /// Guaranteed to be `0` for every valid [`RoutingPolicy`].
    pub unroutable_count: u64,
    pub spillover_in_by_pool: BTreeMap<VirtualPoolId, u64>,
    pub spillover_out_by_pool: BTreeMap<VirtualPoolId, u64>,
    pub audit: RoutingAuditSummary,
}

/// Arrival-time-only routing evaluator.
///
/// Every decision is computed strictly from [`TrafficRecord::to_arrival_context`]
/// and arrival-time pool load trackers; `record.ground_truth` is never read.
pub struct RoutingEvaluator;

/// Rolling arrival-time demand tracker for one virtual pool (used only for
/// spillover cost estimation without peeking at post-generation fields).
struct PoolLoadTracker {
    capacity_tps: f64,
    region: Option<String>,
    window_ms: u64,
    /// Sliding window of `(timestamp_ms, estimated_arrival_tokens)`.
    recent: VecDeque<(u64, f64)>,
    rolling_tokens: f64,
    active_sessions: BTreeMap<String, u64>,
}

impl PoolLoadTracker {
    fn new(capacity_tps: f64, region: Option<String>) -> Self {
        Self {
            capacity_tps: capacity_tps.max(100.0),
            region,
            window_ms: 5_000,
            recent: VecDeque::new(),
            rolling_tokens: 0.0,
            active_sessions: BTreeMap::new(),
        }
    }

    fn evict_before(&mut self, now_ms: u64) {
        let cutoff = now_ms.saturating_sub(self.window_ms);
        while let Some(&(ts, toks)) = self.recent.front() {
            if ts < cutoff {
                self.recent.pop_front();
                self.rolling_tokens = (self.rolling_tokens - toks).max(0.0);
            } else {
                break;
            }
        }
        // Keep session affinity cache bounded to the recent 30s horizon.
        let session_cutoff = now_ms.saturating_sub(30_000);
        if self.active_sessions.len() > 4_096 {
            self.active_sessions
                .retain(|_, last_ts| *last_ts >= session_cutoff);
        }
    }

    fn utilization(&mut self, now_ms: u64) -> f64 {
        self.evict_before(now_ms);
        let window_secs = self.window_ms as f64 / 1_000.0;
        let current_tps = self.rolling_tokens / window_secs;
        (current_tps / self.capacity_tps).max(0.0)
    }

    fn has_warm_session(&self, session_id: Option<&str>, now_ms: u64) -> bool {
        let Some(sid) = session_id else {
            return false;
        };
        self.active_sessions
            .get(sid)
            .is_some_and(|&last| now_ms.saturating_sub(last) <= 30_000)
    }

    fn record_arrival(&mut self, now_ms: u64, ctx: &ArrivalContext, session_id: Option<&str>) {
        self.evict_before(now_ms);
        // Arrival-time-only token work estimate: input tokens plus conservative
        // fraction of declared `max_tokens` (never uses ground_truth!).
        let est_gen = ctx.max_tokens.unwrap_or(512).min(2_048) as f64 * 0.25;
        let prefix_discount = ctx.prefix_reuse.unwrap_or(0.0).clamp(0.0, 0.95);
        let effective_input = ctx.input_tokens.unwrap_or(0) as f64 * (1.0 - 0.7 * prefix_discount);
        let work_tokens = (effective_input + est_gen).max(1.0);
        self.recent.push_back((now_ms, work_tokens));
        self.rolling_tokens += work_tokens;
        if let Some(sid) = session_id {
            self.active_sessions.insert(sid.to_owned(), now_ms);
        }
    }
}

impl RoutingEvaluator {
    /// Evaluates `plan.routing_policy` across all `records` strictly using
    /// [`TrafficRecord::to_arrival_context`].
    pub fn evaluate(
        plan: &FleetPlan,
        records: &[TrafficRecord],
        enable_spillover: bool,
    ) -> Result<RoutingEvaluation, SimError> {
        Self::evaluate_with_capacities(plan, records, None, enable_spillover)
    }

    /// Evaluates `plan.routing_policy` using optional caller-provided arrival
    /// capacity estimates (tokens/sec per virtual pool) for spillover load
    /// ratios. Any pool absent from `pool_capacities_tps` falls back to a
    /// transparent worker-count and scheduler-budget capacity estimate.
    pub fn evaluate_with_capacities(
        plan: &FleetPlan,
        records: &[TrafficRecord],
        pool_capacities_tps: Option<&BTreeMap<VirtualPoolId, f64>>,
        enable_spillover: bool,
    ) -> Result<RoutingEvaluation, SimError> {
        plan.routing_policy
            .validate()
            .map_err(gp_schema::SchemaValidationError::from)?;

        let mut trackers: BTreeMap<VirtualPoolId, PoolLoadTracker> = BTreeMap::new();
        let mut by_virtual_pool: BTreeMap<VirtualPoolId, Vec<usize>> = BTreeMap::new();
        let mut requests_by_virtual_pool: BTreeMap<VirtualPoolId, u64> = BTreeMap::new();
        let mut spillover_in_by_pool: BTreeMap<VirtualPoolId, u64> = BTreeMap::new();
        let mut spillover_out_by_pool: BTreeMap<VirtualPoolId, u64> = BTreeMap::new();

        for pool in &plan.pools {
            let cap_tps = pool_capacities_tps
                .and_then(|m| m.get(&pool.virtual_pool_id).copied())
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or_else(|| estimate_pool_arrival_capacity_tps(&pool.topology));
            trackers.insert(
                pool.virtual_pool_id.clone(),
                PoolLoadTracker::new(cap_tps, pool.region.clone()),
            );
            by_virtual_pool.insert(pool.virtual_pool_id.clone(), Vec::new());
            requests_by_virtual_pool.insert(pool.virtual_pool_id.clone(), 0);
        }

        let mut rule_hit_counts: BTreeMap<String, u64> = BTreeMap::new();
        for rule in &plan.routing_policy.rules {
            rule_hit_counts.insert(rule.id.clone(), 0);
        }

        let mut assignments = Vec::with_capacity(records.len());
        let mut fallback_count = 0u64;
        let mut spillover_count = 0u64;

        for (idx, record) in records.iter().enumerate() {
            // Strict arrival-time projection: `record.ground_truth` is never touched.
            let ctx = record.to_arrival_context();
            let now_ms = record.timestamp_ms;
            let session_id = record.session_id.as_deref();

            let matched = plan.routing_policy.evaluate(&ctx);
            let primary = matched.target_virtual_pool.clone();
            let matched_rule_id = matched.matched_rule_id.map(str::to_owned);
            let cost_fn = matched.cost_function;

            if let Some(ref rule_id) = matched_rule_id {
                *rule_hit_counts.entry(rule_id.clone()).or_insert(0) += 1;
            } else {
                fallback_count += 1;
            }

            let chosen = if enable_spillover && !matched.spillover_virtual_pools.is_empty() {
                select_with_spillover(
                    &primary,
                    matched.spillover_virtual_pools,
                    cost_fn,
                    &ctx,
                    session_id,
                    now_ms,
                    &mut trackers,
                )
            } else {
                primary.clone()
            };

            let spilled_over = chosen != primary;
            if spilled_over {
                spillover_count += 1;
                *spillover_out_by_pool.entry(primary.clone()).or_insert(0) += 1;
                *spillover_in_by_pool.entry(chosen.clone()).or_insert(0) += 1;
            }

            if let Some(tracker) = trackers.get_mut(&chosen) {
                tracker.record_arrival(now_ms, &ctx, session_id);
            } else {
                return Err(SimError::RoutingInvariant(format!(
                    "routed to undefined virtual pool `{chosen}`"
                )));
            }

            by_virtual_pool.entry(chosen.clone()).or_default().push(idx);
            *requests_by_virtual_pool.entry(chosen.clone()).or_insert(0) += 1;

            assignments.push(RoutedRequest {
                record_index: idx,
                request_id: record.request_id.clone(),
                primary_virtual_pool: primary,
                assigned_virtual_pool: chosen,
                matched_rule_id,
                spilled_over,
            });
        }

        let total_requests = records.len() as u64;
        let routed_sum: u64 = requests_by_virtual_pool.values().sum();
        let unroutable_count = total_requests.saturating_sub(routed_sum);
        if unroutable_count != 0 {
            return Err(SimError::RoutingInvariant(format!(
                "expected 100% routing coverage, but {unroutable_count} requests were unrouted"
            )));
        }

        let coverage_ratio = if total_requests == 0 {
            1.0
        } else {
            routed_sum as f64 / total_requests as f64
        };
        let fallback_ratio = if total_requests == 0 {
            0.0
        } else {
            fallback_count as f64 / total_requests as f64
        };

        let audit = RoutingAuditSummary {
            total_requests,
            coverage_ratio,
            fallback_ratio,
            requests_by_virtual_pool,
            leakage_violations: 0,
        };

        Ok(RoutingEvaluation {
            assignments,
            by_virtual_pool,
            rule_hit_counts,
            fallback_count,
            spillover_count,
            unroutable_count,
            spillover_in_by_pool,
            spillover_out_by_pool,
            audit,
        })
    }

    /// Auditing helper confirming that `policy` passes static arrival-time
    /// validation AND that routing decisions over `records` are completely
    /// invariant when `ground_truth` execution fields are perturbed.
    pub fn audit_arrival_time_purity(
        plan: &FleetPlan,
        records: &[TrafficRecord],
        enable_spillover: bool,
    ) -> Result<u64, SimError> {
        let baseline = Self::evaluate(plan, records, enable_spillover)?;
        let perturbed: Vec<TrafficRecord> = records
            .iter()
            .map(|r| {
                let mut cloned = r.clone();
                cloned.ground_truth.output_tokens =
                    r.ground_truth.output_tokens.wrapping_add(9_999);
                cloned.ground_truth.reasoning_tokens =
                    r.ground_truth.reasoning_tokens.wrapping_add(7_777);
                cloned.ground_truth.cached_tokens = r.ground_truth.cached_tokens.wrapping_add(555);
                cloned.ground_truth.regime_label = Some("mutated_ground_truth".to_owned());
                cloned
            })
            .collect();
        let after = Self::evaluate(plan, &perturbed, enable_spillover)?;
        let mismatches = baseline
            .assignments
            .iter()
            .zip(after.assignments.iter())
            .filter(|(a, b)| a != b)
            .count() as u64;
        Ok(mismatches)
    }

    /// Evaluates a standalone [`RoutingPolicy`] without spillover (pure rule matching).
    pub fn evaluate_policy_only(
        policy: &RoutingPolicy,
        records: &[TrafficRecord],
    ) -> Result<RoutingAuditSummary, SimError> {
        policy
            .validate()
            .map_err(gp_schema::SchemaValidationError::from)?;
        let mut counts: BTreeMap<VirtualPoolId, u64> = BTreeMap::new();
        let mut fallback = 0u64;
        for rec in records {
            let ctx = rec.to_arrival_context();
            let m = policy.evaluate(&ctx);
            if m.used_fallback {
                fallback += 1;
            }
            *counts.entry(m.target_virtual_pool.clone()).or_insert(0) += 1;
        }
        let total = records.len() as u64;
        Ok(RoutingAuditSummary {
            total_requests: total,
            coverage_ratio: 1.0,
            fallback_ratio: if total == 0 {
                0.0
            } else {
                fallback as f64 / total as f64
            },
            requests_by_virtual_pool: counts,
            leakage_violations: 0,
        })
    }
}

fn select_with_spillover(
    primary: &VirtualPoolId,
    spillovers: &[VirtualPoolId],
    cost_fn: &CostFunctionConfig,
    ctx: &ArrivalContext,
    session_id: Option<&str>,
    now_ms: u64,
    trackers: &mut BTreeMap<VirtualPoolId, PoolLoadTracker>,
) -> VirtualPoolId {
    let primary_util = trackers
        .get_mut(primary)
        .map_or(0.0, |t| t.utilization(now_ms));

    // Stay on the primary pool whenever it is below `spillover_threshold`.
    if primary_util <= cost_fn.spillover_threshold {
        return primary.clone();
    }

    let mut best_pool = primary.clone();
    let mut best_score = score_candidate(primary, cost_fn, ctx, session_id, now_ms, trackers);

    for candidate in spillovers {
        let score = score_candidate(candidate, cost_fn, ctx, session_id, now_ms, trackers);
        if score < best_score {
            best_score = score;
            best_pool = candidate.clone();
        }
    }
    best_pool
}

fn score_candidate(
    pool_id: &VirtualPoolId,
    cost_fn: &CostFunctionConfig,
    ctx: &ArrivalContext,
    session_id: Option<&str>,
    now_ms: u64,
    trackers: &mut BTreeMap<VirtualPoolId, PoolLoadTracker>,
) -> f64 {
    let Some(tracker) = trackers.get_mut(pool_id) else {
        return f64::INFINITY;
    };
    let util = tracker.utilization(now_ms);
    let headroom_penalty = if util > cost_fn.spillover_threshold {
        (util - cost_fn.spillover_threshold) * cost_fn.headroom_factor
    } else {
        0.0
    };
    let load_term = (util + headroom_penalty)
        * (cost_fn.load_weight + cost_fn.kv_utilization_weight + cost_fn.prefill_queue_weight);
    let region_penalty = match (&ctx.region, &tracker.region) {
        (Some(req_r), Some(pool_r)) if req_r != pool_r => cost_fn.region_rtt_weight * 0.5,
        _ => 0.0,
    };
    let affinity_bonus = if ctx.has_session && tracker.has_warm_session(session_id, now_ms) {
        cost_fn.session_affinity_bonus
    } else {
        0.0
    };
    load_term + region_penalty - affinity_bonus
}

/// Transparent arrival-time nominal token throughput estimate derived strictly
/// from declared pool worker counts and scheduler budgets (`max_num_seqs`,
/// `max_num_batched_tokens`), with no hardcoded GPU hardware catalog.
fn estimate_pool_arrival_capacity_tps(topology: &PoolTopology) -> f64 {
    match topology {
        PoolTopology::Aggregated { workers, .. } => worker_group_arrival_capacity_tps(workers),
        PoolTopology::Disaggregated {
            prefill, decode, ..
        } => {
            let prefill_cap = worker_group_arrival_capacity_tps(prefill);
            let decode_cap = worker_group_arrival_capacity_tps(decode);
            // Bounded by the tighter role, weighted toward arrival token intake.
            prefill_cap.min(decode_cap * 1.5).max(500.0)
        }
    }
}

fn worker_group_arrival_capacity_tps(workers: &WorkerGroupSpec) -> f64 {
    let replicas = workers.replicas.max(1) as f64;
    let dp = workers.data_parallel_size.max(1) as f64;
    let max_seqs = workers.max_num_seqs.unwrap_or(128).max(1) as f64;
    let max_batched = workers.max_num_batched_tokens.unwrap_or(8_192).max(256) as f64;
    (replicas * dp * (max_batched * 0.5 + max_seqs * 20.0)).max(500.0)
}
