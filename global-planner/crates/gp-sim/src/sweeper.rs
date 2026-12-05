// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic `rayon`-parallel configuration sweeper constrained strictly
//! to a fixed [`gp_schema::FleetInventory`].

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use gp_schema::{
    CostFunctionConfig, FleetInventory, FleetPlan, GpuSku, PoolSpec, PoolTopology, RoutingPolicy,
    Scorecard, ServingBackend, SlaSpec, VirtualPoolId, WorkerGroupSpec,
};
use gp_traffic::TrafficRecord;
use rayon::prelude::*;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::SimError;
use crate::hardware::HardwareCatalog;
use crate::simulator::{FleetSimulator, PoolDiagnostics, SimulationConfig};

/// One candidate [`FleetPlan`] submitted to [`ConfigSweeper`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SweepCandidate {
    pub candidate_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub plan: FleetPlan,
}

/// Ranking objective used to order valid candidates in [`SweepSummary`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SweepRankingObjective {
    /// Weighted SLA tier goodrate + SLA target compliance + P95 latency margin + throughput.
    #[default]
    BalancedSla,
    /// Maximize global goodrate, tie-broken by lower TTFT/TPOT P95 and higher throughput.
    MaxGoodrate,
    /// Minimize combined TTFT P95 and TPOT P95 while honoring SLA targets.
    MinTailLatency,
    /// Maximize total output tokens/sec while penalizing SLA misses.
    MaxThroughput,
}

/// Configuration for [`ConfigSweeper::sweep`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SweepConfig {
    #[serde(default)]
    pub sim_config: SimulationConfig,
    #[serde(default)]
    pub objective: SweepRankingObjective,
    /// Optional cap on `rayon` worker threads for this sweep (`None` uses global pool).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_parallelism: Option<usize>,
    /// Optional limit on number of ranked candidates retained in [`SweepSummary::results`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
}

/// Ranked evaluation result for one candidate in [`SweepSummary`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SweepCandidateOutcome {
    pub rank: usize,
    pub candidate_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub valid: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejection_reason: Option<String>,
    pub composite_score: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scorecard: Option<Scorecard>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pool_diagnostics: Vec<PoolDiagnostics>,
    pub sim_wall_time_ms: u64,
}

/// Deterministic, JSON-serializable summary of a parallel configuration sweep.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SweepSummary {
    pub total_candidates: usize,
    pub valid_candidates: usize,
    pub rejected_candidates: usize,
    pub objective: SweepRankingObjective,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_candidate_id: Option<String>,
    pub results: Vec<SweepCandidateOutcome>,
    pub sweep_wall_time_ms: u64,
}

/// Grid dimensions for synthesizing single-pool or disaggregated candidate
/// configurations within a fixed [`FleetInventory`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PoolGridSpec {
    pub model: String,
    #[serde(default)]
    pub backend: ServingBackend,
    pub virtual_pool_id: VirtualPoolId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    /// Candidate tensor-parallel sizes to try (e.g., `[2, 4, 8]`).
    pub tp_sizes: Vec<u32>,
    /// Candidate pipeline-parallel sizes (e.g., `[1, 2]`).
    #[serde(default = "default_ones")]
    pub pp_sizes: Vec<u32>,
    /// Candidate data-parallel sizes (e.g., `[1, 2]`).
    #[serde(default = "default_ones")]
    pub dp_sizes: Vec<u32>,
    /// Candidate precisions (e.g., `["fp8", "bf16"]`).
    #[serde(default = "default_precisions")]
    pub precisions: Vec<String>,
    /// Candidate `max_num_batched_tokens` settings.
    #[serde(default = "default_batch_tokens")]
    pub max_num_batched_tokens: Vec<u32>,
    /// Include disaggregated prefill/decode splits in addition to aggregated pools.
    #[serde(default = "default_true")]
    pub include_disaggregated: bool,
}

fn default_ones() -> Vec<u32> {
    vec![1]
}

fn default_precisions() -> Vec<String> {
    vec!["fp8".to_owned()]
}

fn default_batch_tokens() -> Vec<u32> {
    vec![8_192]
}

fn default_true() -> bool {
    true
}

/// Parallel `rayon`-backed configuration sweeper over [`FleetSimulator`].
#[derive(Clone, Default)]
pub struct ConfigSweeper {
    hardware_catalog: HardwareCatalog,
}

impl ConfigSweeper {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_hardware_catalog(mut self, catalog: HardwareCatalog) -> Self {
        self.hardware_catalog = catalog;
        self
    }

    /// Evaluates all `candidates` in parallel via `rayon` against the fixed
    /// `inventory`, `sla`, and `records`, returning a deterministically ranked
    /// [`SweepSummary`].
    ///
    /// Candidates that violate fixed GPU conservation or schema invariants are
    /// marked `valid: false` with `rejection_reason` rather than failing the
    /// entire sweep.
    pub fn sweep(
        &self,
        candidates: &[SweepCandidate],
        inventory: &FleetInventory,
        sla: &SlaSpec,
        records: &[TrafficRecord],
        config: &SweepConfig,
    ) -> Result<SweepSummary, SimError> {
        let started = Instant::now();
        if records.is_empty() {
            return Err(SimError::EmptyTrace);
        }
        inventory.validate()?;
        sla.validate()?;

        let simulator = FleetSimulator::new(config.sim_config.clone())
            .with_hardware_catalog(self.hardware_catalog.clone());

        let eval_one = |candidate: &SweepCandidate| -> SweepCandidateOutcome {
            let t0 = Instant::now();
            match simulator.simulate(&candidate.plan, inventory, sla, records) {
                Ok(sim) => {
                    let score = compute_composite_score(&sim.scorecard, sla, config.objective);
                    SweepCandidateOutcome {
                        rank: 0,
                        candidate_id: candidate.candidate_id.clone(),
                        label: candidate.label.clone(),
                        valid: true,
                        rejection_reason: None,
                        composite_score: score,
                        scorecard: Some(sim.scorecard),
                        pool_diagnostics: sim.pool_diagnostics,
                        sim_wall_time_ms: t0.elapsed().as_millis() as u64,
                    }
                }
                Err(err) => SweepCandidateOutcome {
                    rank: 0,
                    candidate_id: candidate.candidate_id.clone(),
                    label: candidate.label.clone(),
                    valid: false,
                    rejection_reason: Some(err.to_string()),
                    composite_score: f64::NEG_INFINITY,
                    scorecard: None,
                    pool_diagnostics: Vec::new(),
                    sim_wall_time_ms: t0.elapsed().as_millis() as u64,
                },
            }
        };

        let mut outcomes: Vec<SweepCandidateOutcome> = if let Some(threads) =
            config.max_parallelism.filter(|&n| n > 0)
        {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .map_err(|e| SimError::InvalidConfig(format!("rayon pool build failed: {e}")))?;
            pool.install(|| candidates.par_iter().map(eval_one).collect())
        } else {
            candidates.par_iter().map(eval_one).collect()
        };

        // Deterministic total order: valid candidates first by descending score,
        // tie-broken by candidate_id; rejected candidates sorted by candidate_id.
        outcomes.sort_by(|a, b| match (a.valid, b.valid) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            (true, true) => b
                .composite_score
                .total_cmp(&a.composite_score)
                .then_with(|| a.candidate_id.cmp(&b.candidate_id)),
            (false, false) => a.candidate_id.cmp(&b.candidate_id),
        });

        let valid_candidates = outcomes.iter().filter(|o| o.valid).count();
        let rejected_candidates = outcomes.len() - valid_candidates;
        let best_candidate_id = outcomes
            .iter()
            .find(|o| o.valid)
            .map(|o| o.candidate_id.clone());

        if let Some(top_k) = config.top_k {
            outcomes.truncate(top_k);
        }
        for (idx, item) in outcomes.iter_mut().enumerate() {
            item.rank = idx + 1;
        }

        // Normalize -inf to 0.0 for JSON serialization friendliness on rejected candidates.
        for item in &mut outcomes {
            if !item.composite_score.is_finite() {
                item.composite_score = 0.0;
            }
        }

        Ok(SweepSummary {
            total_candidates: candidates.len(),
            valid_candidates,
            rejected_candidates,
            objective: config.objective,
            best_candidate_id,
            results: outcomes,
            sweep_wall_time_ms: started.elapsed().as_millis() as u64,
        })
    }

    /// Generates valid single-pool (aggregated and optionally disaggregated)
    /// candidate [`FleetPlan`]s across the grid dimensions constrained strictly
    /// to `inventory`.
    pub fn generate_pool_grid_candidates(
        inventory: &FleetInventory,
        grid: &PoolGridSpec,
    ) -> Result<Vec<SweepCandidate>, SimError> {
        inventory.validate()?;
        let sku_totals = inventory.total_by_sku();
        let mut candidates = Vec::new();

        // 1. Aggregated candidates for each SKU in inventory.
        for (sku, &avail_gpus) in &sku_totals {
            for &tp in &grid.tp_sizes {
                for &pp in &grid.pp_sizes {
                    for &dp in &grid.dp_sizes {
                        let gpus_per_replica = u64::from(tp)
                            .saturating_mul(u64::from(pp))
                            .saturating_mul(u64::from(dp));
                        if gpus_per_replica == 0 || gpus_per_replica > avail_gpus {
                            continue;
                        }
                        let Ok(replicas) = u32::try_from(avail_gpus / gpus_per_replica) else {
                            continue;
                        };
                        if replicas == 0 {
                            continue;
                        }
                        for precision in &grid.precisions {
                            for &batched in &grid.max_num_batched_tokens {
                                let cid = format!(
                                    "agg-{}-r{}tp{}pp{}dp{}-{}-b{}",
                                    sku.as_str().to_ascii_lowercase(),
                                    replicas,
                                    tp,
                                    pp,
                                    dp,
                                    precision,
                                    batched
                                );
                                let plan = single_pool_plan(
                                    &cid,
                                    grid,
                                    PoolTopology::Aggregated {
                                        sku: sku.clone(),
                                        workers: WorkerGroupSpec {
                                            replicas,
                                            tensor_parallel_size: tp,
                                            pipeline_parallel_size: pp,
                                            data_parallel_size: dp,
                                            expert_parallel_size: None,
                                            max_num_seqs: Some(128),
                                            max_num_batched_tokens: Some(batched),
                                            kv_block_size: Some(64),
                                            gpu_memory_utilization: Some(0.90),
                                            enable_prefix_caching: true,
                                            precision: Some(precision.clone()),
                                        },
                                    },
                                );
                                if plan.validate(inventory).is_ok() {
                                    candidates.push(SweepCandidate {
                                        candidate_id: cid,
                                        label: Some(format!(
                                            "Aggregated {} ({}x TP={} PP={} DP={}, {})",
                                            sku, replicas, tp, pp, dp, precision
                                        )),
                                        plan,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Disaggregated candidates (same-SKU splits and heterogeneous SKU pairs).
        if grid.include_disaggregated {
            let skus: Vec<(&GpuSku, u64)> = sku_totals.iter().map(|(k, &v)| (k, v)).collect();
            for (p_sku, p_avail) in &skus {
                for (d_sku, d_avail) in &skus {
                    for &tp in &grid.tp_sizes {
                        if tp == 0 {
                            continue;
                        }
                        let tp_u64 = u64::from(tp);
                        let (p_replicas, d_replicas) = if p_sku == d_sku {
                            let total_units = *p_avail / tp_u64;
                            if total_units < 2 {
                                continue;
                            }
                            let p_r = (total_units / 2).max(1);
                            let d_r = total_units - p_r;
                            if d_r == 0 {
                                continue;
                            }
                            let (Ok(pr), Ok(dr)) = (u32::try_from(p_r), u32::try_from(d_r)) else {
                                continue;
                            };
                            (pr, dr)
                        } else {
                            let (Ok(p_r), Ok(d_r)) = (
                                u32::try_from(*p_avail / tp_u64),
                                u32::try_from(*d_avail / tp_u64),
                            ) else {
                                continue;
                            };
                            if p_r == 0 || d_r == 0 {
                                continue;
                            }
                            (p_r, d_r)
                        };

                        for precision in &grid.precisions {
                            let cid = format!(
                                "disagg-p{}-r{}tp{}-d{}-r{}tp{}-{}",
                                p_sku.as_str().to_ascii_lowercase(),
                                p_replicas,
                                tp,
                                d_sku.as_str().to_ascii_lowercase(),
                                d_replicas,
                                tp,
                                precision
                            );
                            let plan = single_pool_plan(
                                &cid,
                                grid,
                                PoolTopology::Disaggregated {
                                    prefill_sku: (*p_sku).clone(),
                                    prefill: WorkerGroupSpec {
                                        replicas: p_replicas,
                                        tensor_parallel_size: tp,
                                        pipeline_parallel_size: 1,
                                        data_parallel_size: 1,
                                        expert_parallel_size: None,
                                        max_num_seqs: Some(64),
                                        max_num_batched_tokens: Some(16_384),
                                        kv_block_size: Some(64),
                                        gpu_memory_utilization: Some(0.90),
                                        enable_prefix_caching: true,
                                        precision: Some(precision.clone()),
                                    },
                                    decode_sku: (*d_sku).clone(),
                                    decode: WorkerGroupSpec {
                                        replicas: d_replicas,
                                        tensor_parallel_size: tp,
                                        pipeline_parallel_size: 1,
                                        data_parallel_size: 1,
                                        expert_parallel_size: None,
                                        max_num_seqs: Some(256),
                                        max_num_batched_tokens: Some(4_096),
                                        kv_block_size: Some(64),
                                        gpu_memory_utilization: Some(0.92),
                                        enable_prefix_caching: true,
                                        precision: Some(precision.clone()),
                                    },
                                    kv_transfer_bandwidth_gbps: Some(400.0),
                                },
                            );
                            if plan.validate(inventory).is_ok() {
                                candidates.push(SweepCandidate {
                                    candidate_id: cid,
                                    label: Some(format!(
                                        "Disaggregated P:{}({}xTP={}) D:{}({}xTP={}) {}",
                                        p_sku, p_replicas, tp, d_sku, d_replicas, tp, precision
                                    )),
                                    plan,
                                });
                            }
                        }
                    }
                }
            }
        }

        candidates.sort_by(|a, b| a.candidate_id.cmp(&b.candidate_id));
        Ok(candidates)
    }
}

fn single_pool_plan(plan_id: &str, grid: &PoolGridSpec, topology: PoolTopology) -> FleetPlan {
    FleetPlan {
        plan_id: plan_id.to_owned(),
        description: None,
        pools: vec![PoolSpec {
            virtual_pool_id: grid.virtual_pool_id.clone(),
            model: grid.model.clone(),
            region: grid.region.clone(),
            backend: grid.backend,
            topology,
            description: None,
            capabilities: BTreeSet::new(),
        }],
        routing_policy: RoutingPolicy {
            org_lists: BTreeMap::new(),
            app_lists: BTreeMap::new(),
            rules: vec![],
            fallback_virtual_pool: grid.virtual_pool_id.clone(),
            fallback_spillover_virtual_pools: vec![],
            default_cost_function: CostFunctionConfig::default(),
        },
        virtual_pool_bindings: vec![],
    }
}

fn compute_composite_score(
    scorecard: &Scorecard,
    sla: &SlaSpec,
    objective: SweepRankingObjective,
) -> f64 {
    // Priority-weighted goodrate across SLA tiers.
    let mut weighted_good = 0.0;
    let mut weight_sum = 0.0;
    let mut all_tiers_meet_target = true;
    for (tier_name, tier_card) in &scorecard.per_tier {
        let w = sla
            .target_for(Some(tier_name))
            .map_or(1.0, |t| t.priority_weight);
        weighted_good += tier_card.goodrate * w;
        weight_sum += w;
        if !tier_card.meets_sla_target {
            all_tiers_meet_target = false;
        }
    }
    let weighted_goodrate = if weight_sum > 0.0 {
        weighted_good / weight_sum
    } else {
        scorecard.goodrate
    };

    // Normalized latency score in (0, 1]: higher is lower tail latency.
    let ttft_norm = 1.0 / (1.0 + scorecard.ttft.p95_ms / 500.0);
    let tpot_norm = 1.0 / (1.0 + scorecard.tpot.p95_ms / 30.0);
    let latency_score = 0.5 * ttft_norm + 0.5 * tpot_norm;

    // Throughput bonus (strictly output tok/s, never goodput/GPU).
    let throughput_bonus = (1.0 + scorecard.throughput.output_tokens_per_sec / 1_000.0).ln();
    let compliance_bonus = if all_tiers_meet_target { 0.15 } else { 0.0 };

    match objective {
        SweepRankingObjective::BalancedSla => {
            10.0 * weighted_goodrate
                + 2.0 * scorecard.goodrate
                + compliance_bonus
                + 1.5 * latency_score
                + 0.1 * throughput_bonus
        }
        SweepRankingObjective::MaxGoodrate => {
            100.0 * scorecard.goodrate
                + 10.0 * weighted_goodrate
                + latency_score
                + 0.05 * throughput_bonus
        }
        SweepRankingObjective::MinTailLatency => {
            10.0 * latency_score + 5.0 * weighted_goodrate + compliance_bonus
        }
        SweepRankingObjective::MaxThroughput => {
            5.0 * throughput_bonus + 4.0 * weighted_goodrate + latency_score
        }
    }
}
