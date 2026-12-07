// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! In-process `aisim-core` heterogeneous fleet simulator producing validated
//! [`gp_schema::Scorecard`]s (Throughput, Goodrate, TTFT P90/P95, TPOT P90/P95)
//! and per-pool utilization diagnostics.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;

use aisim_core::engine::{Backend, EngineConfig, TimingModel, TimingModelConfig};
use aisim_core::replay::{
    AggregatedRoundRobinPlacement, CURRENT_REPLAY_SPEC_VERSION, NoEngineEvents, NoReplayMetadata,
    PerRequestRecord, PoolRoundRobinPlacement, ReplayAdapters, ReplayComposition,
    ReplayEngineConfig, ReplayEngineFactory, ReplayReport, ReplayRequest, ReplayRoleConfig,
    ReplaySpec, ReplayTerminalStatus, ReplayTopology, Replayer, SlaThresholds, WorkerPoolSpec,
    WorkerTopology,
};
use aisim_core::{ForwardPassPerfModel, ForwardPassWorkerType};
use anyhow::Result as AnyResult;
use gp_schema::{
    FleetInventory, FleetPlan, InventoryUsage, LatencyPercentiles, PoolSpec, PoolTopology,
    Scorecard, SlaSpec, ThroughputMetrics, TierScorecard, VirtualPoolId, WorkerGroupSpec,
};
use gp_traffic::TrafficRecord;
use rayon::prelude::*;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::aisim_adapter::{
    AisimModelCache, ForwardPassTimingModel, ResolvedKvBudget, TimingBackendConfig,
    map_replay_backend,
};
use crate::error::SimError;
use crate::routing::RoutingEvaluator;

type ResolvedRoleTimingAndKv = (Option<Arc<dyn TimingModel>>, Option<ResolvedKvBudget>);

/// Configuration knobs for [`FleetSimulator`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SimulationConfig {
    /// Timing & KV-memory backend inside `aisim-core` (`Aisim` with `Sol`/`Hybrid`/`Silicon`/`Empirical`,
    /// or pure-Rust built-in `Polynomial` / `Fixed`).
    #[serde(default)]
    pub timing_backend: TimingBackendConfig,
    /// Enable session-sticky worker placement inside `aisim-core` pools.
    #[serde(default = "default_true")]
    pub enable_session_affinity: bool,
    /// Enable arrival-time spillover routing when a pool's load exceeds `spillover_threshold`.
    #[serde(default = "default_true")]
    pub enable_spillover: bool,
    /// Enable token-balanced placement across workers in disaggregated pools.
    #[serde(default = "default_true")]
    pub enable_token_balance: bool,
    /// Base disaggregated control-plane KV handoff overhead in milliseconds.
    #[serde(default = "default_handoff_ms")]
    pub default_handoff_latency_ms: f64,
    /// Default P/D KV-transfer link bandwidth in GB/s when not specified on `PoolTopology::Disaggregated`.
    #[serde(default = "default_kv_bandwidth_gbps")]
    pub default_kv_transfer_bandwidth_gbps: f64,
    /// Optional virtual-time simulation cutoff in milliseconds relative to trace start.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_sim_time_ms: Option<f64>,
    /// Include per-request simulated outcomes in [`SimulationResult`].
    #[serde(default)]
    pub include_per_request: bool,
}

fn default_true() -> bool {
    true
}

fn default_handoff_ms() -> f64 {
    1.5
}

fn default_kv_bandwidth_gbps() -> f64 {
    400.0
}

impl Default for SimulationConfig {
    fn default() -> Self {
        Self {
            timing_backend: TimingBackendConfig::default(),
            enable_session_affinity: true,
            enable_spillover: true,
            enable_token_balance: true,
            default_handoff_latency_ms: default_handoff_ms(),
            default_kv_transfer_bandwidth_gbps: default_kv_bandwidth_gbps(),
            max_sim_time_ms: None,
            include_per_request: false,
        }
    }
}

/// Per-pool utilization and latency diagnostics emitted by [`FleetSimulator`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PoolDiagnostics {
    pub virtual_pool_id: VirtualPoolId,
    pub topology_kind: String,
    pub total_gpus: u64,
    pub routed_requests: u64,
    pub completed_requests: u64,
    pub failed_or_incomplete_requests: u64,
    pub mean_ttft_ms: f64,
    pub p90_ttft_ms: f64,
    pub p95_ttft_ms: f64,
    pub mean_tpot_ms: f64,
    pub p90_tpot_ms: f64,
    pub p95_tpot_ms: f64,
    pub prefix_cache_reused_ratio: f64,
    pub request_throughput_rps: f64,
    pub output_throughput_tok_s: f64,
    pub spillover_in: u64,
    pub spillover_out: u64,
}

/// Optional per-request simulation record for detailed inspection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SimulatedRequestOutcome {
    pub request_id: String,
    pub virtual_pool_id: VirtualPoolId,
    pub sla_tier: String,
    pub ttft_ms: f64,
    pub tpot_ms: f64,
    pub e2e_latency_ms: f64,
    pub reused_input_tokens: usize,
    pub completed: bool,
    pub meets_sla: bool,
    pub spilled_over: bool,
}

/// Complete output of simulating one [`FleetPlan`] against a traffic trace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SimulationResult {
    pub scorecard: Scorecard,
    pub inventory_usage: InventoryUsage,
    pub pool_diagnostics: Vec<PoolDiagnostics>,
    pub rule_hit_counts: BTreeMap<String, u64>,
    pub spillover_count: u64,
    pub unroutable_count: u64,
    pub sim_wall_time_ms: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub per_request: Vec<SimulatedRequestOutcome>,
}

/// In-process `aisim-core` heterogeneous fleet simulator.
#[derive(Clone)]
pub struct FleetSimulator {
    config: SimulationConfig,
    cache: Arc<AisimModelCache>,
    fpm_override: Option<Arc<ForwardPassPerfModel>>,
}

impl Default for FleetSimulator {
    fn default() -> Self {
        Self::new(SimulationConfig::default())
    }
}

impl FleetSimulator {
    pub fn new(config: SimulationConfig) -> Self {
        Self {
            config,
            cache: Arc::new(AisimModelCache::new()),
            fpm_override: None,
        }
    }

    /// Shares an existing [`AisimModelCache`] across simulator instances (e.g.
    /// across `ConfigSweeper` candidates or planner tool invocations).
    pub fn with_model_cache(mut self, cache: Arc<AisimModelCache>) -> Self {
        self.cache = cache;
        self
    }

    pub fn model_cache(&self) -> &Arc<AisimModelCache> {
        &self.cache
    }

    /// Optional [`aisim_core::ForwardPassPerfModel`] override for FPM-calibrated
    /// step-latency prediction inside `aisim-core`.
    pub fn with_fpm_model(mut self, fpm: Arc<ForwardPassPerfModel>) -> Self {
        self.fpm_override = Some(fpm);
        self
    }

    pub fn config(&self) -> &SimulationConfig {
        &self.config
    }

    /// Validates `plan` against `inventory` and `sla`, routes `records` strictly
    /// on arrival-time observables, simulates every active pool in-process with
    /// `aisim-core`, and returns a validated [`SimulationResult`].
    pub fn simulate(
        &self,
        plan: &FleetPlan,
        inventory: &FleetInventory,
        sla: &SlaSpec,
        records: &[TrafficRecord],
    ) -> Result<SimulationResult, SimError> {
        let started = Instant::now();
        if records.is_empty() {
            return Err(SimError::EmptyTrace);
        }
        if let Some(cutoff) = self.config.max_sim_time_ms
            && (!cutoff.is_finite() || cutoff <= 0.0)
        {
            return Err(SimError::InvalidConfig(
                "max_sim_time_ms must be finite and > 0".to_owned(),
            ));
        }

        // Enforce fixed GPU inventory conservation, routing validity, and SLA alignment.
        let inventory_usage = plan.validate_with_sla(inventory, sla)?;

        // Arrival-time-only routing (never inspects `record.ground_truth`).
        let routing = RoutingEvaluator::evaluate(plan, records, self.config.enable_spillover)?;

        let min_ts_ms = records.iter().map(|r| r.timestamp_ms).min().unwrap_or(0);

        let pool_by_id: BTreeMap<VirtualPoolId, &PoolSpec> = plan
            .pools
            .iter()
            .map(|p| (p.virtual_pool_id.clone(), p))
            .collect();

        // Simulate each pool with >= 1 routed request in parallel via rayon.
        let pool_runs: Vec<(VirtualPoolId, Result<Option<PoolReplayOutput>, SimError>)> = plan
            .pools
            .par_iter()
            .map(|pool| {
                let indices = routing
                    .by_virtual_pool
                    .get(&pool.virtual_pool_id)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                if indices.is_empty() {
                    return (pool.virtual_pool_id.clone(), Ok(None));
                }
                let res = self.simulate_pool(pool, records, indices, min_ts_ms);
                (pool.virtual_pool_id.clone(), res.map(Some))
            })
            .collect();

        let mut pool_outputs: BTreeMap<VirtualPoolId, PoolReplayOutput> = BTreeMap::new();
        for (pool_id, res) in pool_runs {
            if let Some(output) = res? {
                pool_outputs.insert(pool_id, output);
            }
        }

        // Replay IDs are row indices: upstream request IDs can repeat across trace rows.
        let mut assignment_by_row = vec![None; records.len()];
        for a in &routing.assignments {
            assignment_by_row[a.record_index] = Some(a);
        }

        let mut all_ttft = Vec::with_capacity(records.len());
        let mut all_tpot = Vec::with_capacity(records.len());
        let mut good_requests = 0u64;
        let mut total_completed = 0u64;
        let mut total_output_tokens = 0u64;
        let mut total_tokens = 0u64;
        let mut max_completion_rel_ms = 0.0_f64;

        let mut tier_accum: BTreeMap<String, TierAccumulator> = BTreeMap::new();
        let mut per_request_out = if self.config.include_per_request {
            Vec::with_capacity(records.len())
        } else {
            Vec::new()
        };

        let mut pool_diagnostics = Vec::with_capacity(plan.pools.len());

        for pool in &plan.pools {
            let pool_id = &pool.virtual_pool_id;
            let spillover_in = *routing.spillover_in_by_pool.get(pool_id).unwrap_or(&0);
            let spillover_out = *routing.spillover_out_by_pool.get(pool_id).unwrap_or(&0);
            let topology_kind = match pool.topology {
                PoolTopology::Aggregated { .. } => "aggregated".to_owned(),
                PoolTopology::Disaggregated { .. } => "disaggregated".to_owned(),
            };

            let Some(output) = pool_outputs.get(pool_id) else {
                pool_diagnostics.push(PoolDiagnostics {
                    virtual_pool_id: pool_id.clone(),
                    topology_kind,
                    total_gpus: pool.total_gpus()?,
                    routed_requests: 0,
                    completed_requests: 0,
                    failed_or_incomplete_requests: 0,
                    mean_ttft_ms: 0.0,
                    p90_ttft_ms: 0.0,
                    p95_ttft_ms: 0.0,
                    mean_tpot_ms: 0.0,
                    p90_tpot_ms: 0.0,
                    p95_tpot_ms: 0.0,
                    prefix_cache_reused_ratio: 0.0,
                    request_throughput_rps: 0.0,
                    output_throughput_tok_s: 0.0,
                    spillover_in,
                    spillover_out,
                });
                continue;
            };

            let mut pool_ttft = Vec::with_capacity(output.report.per_request.len());
            let mut pool_tpot = Vec::with_capacity(output.report.per_request.len());
            let mut pool_completed = 0u64;
            let mut pool_failed = 0u64;

            for pr in &output.report.per_request {
                let rec_idx = pr
                    .request_id
                    .as_deref()
                    .and_then(|id| id.parse::<usize>().ok())
                    .filter(|&idx| idx < records.len())
                    .ok_or_else(|| {
                        SimError::RoutingInvariant("invalid replay row ID".to_owned())
                    })?;
                let assignment = assignment_by_row[rec_idx]
                    .ok_or_else(|| SimError::RoutingInvariant("missing replay route".to_owned()))?;
                let rec = &records[rec_idx];
                let tier_name = rec
                    .sla_tier
                    .as_deref()
                    .and_then(|t| sla.tiers.iter().find(|s| s.tier == t))
                    .map_or(sla.default_tier.as_str(), |s| s.tier.as_str())
                    .to_owned();

                let completed = pr.terminal_status == ReplayTerminalStatus::Completed;
                let ttft_ms = extract_ttft_ms(pr);
                let tpot_ms = extract_tpot_ms(pr);
                let e2e_ms = pr.e2e_latency_ms.unwrap_or(ttft_ms).max(0.0);

                if completed {
                    pool_completed += 1;
                    total_completed += 1;
                    total_output_tokens += rec.ground_truth.output_tokens;
                    total_tokens += rec.input_tokens + rec.ground_truth.output_tokens;
                    max_completion_rel_ms = max_completion_rel_ms.max(pr.terminal_time_ms);
                } else {
                    pool_failed += 1;
                }

                let meets_sla =
                    completed && sla.meets_sla(rec.sla_tier.as_deref(), ttft_ms, tpot_ms);
                if meets_sla {
                    good_requests += 1;
                }

                pool_ttft.push(ttft_ms);
                pool_tpot.push(tpot_ms);
                all_ttft.push(ttft_ms);
                all_tpot.push(tpot_ms);

                let acc = tier_accum.entry(tier_name.clone()).or_default();
                acc.total_requests += 1;
                if completed {
                    acc.completed_requests += 1;
                    acc.output_tokens += rec.ground_truth.output_tokens;
                    acc.total_tokens += rec.input_tokens + rec.ground_truth.output_tokens;
                }
                if meets_sla {
                    acc.good_requests += 1;
                }
                acc.ttft_ms.push(ttft_ms);
                acc.tpot_ms.push(tpot_ms);

                if self.config.include_per_request {
                    per_request_out.push((
                        rec_idx,
                        SimulatedRequestOutcome {
                            request_id: rec.request_id.clone(),
                            virtual_pool_id: assignment.assigned_virtual_pool.clone(),
                            sla_tier: tier_name,
                            ttft_ms,
                            tpot_ms,
                            e2e_latency_ms: e2e_ms,
                            reused_input_tokens: pr.reused_input_tokens,
                            completed,
                            meets_sla,
                            spilled_over: assignment.spilled_over,
                        },
                    ));
                }
            }

            let routed_count = output.routed_count as u64;
            let unaccounted = routed_count.saturating_sub(pool_completed + pool_failed);
            pool_failed += unaccounted;

            let pool_ttft_pct = compute_percentiles(&mut pool_ttft);
            let pool_tpot_pct = compute_percentiles(&mut pool_tpot);

            pool_diagnostics.push(PoolDiagnostics {
                virtual_pool_id: pool_id.clone(),
                topology_kind,
                total_gpus: pool_by_id[pool_id].total_gpus()?,
                routed_requests: routed_count,
                completed_requests: pool_completed,
                failed_or_incomplete_requests: pool_failed,
                mean_ttft_ms: mean(&pool_ttft),
                p90_ttft_ms: pool_ttft_pct.p90_ms,
                p95_ttft_ms: pool_ttft_pct.p95_ms,
                mean_tpot_ms: mean(&pool_tpot),
                p90_tpot_ms: pool_tpot_pct.p90_ms,
                p95_tpot_ms: pool_tpot_pct.p95_ms,
                prefix_cache_reused_ratio: output.report.prefix_cache_reused_ratio,
                request_throughput_rps: output.report.throughput.request_throughput_rps,
                output_throughput_tok_s: output.report.throughput.output_throughput_tok_s,
                spillover_in,
                spillover_out,
            });
        }

        // Global duration: span from trace start to final completion (at least 1ms).
        let trace_span_ms = records
            .iter()
            .map(|r| r.timestamp_ms.saturating_sub(min_ts_ms) as f64)
            .fold(0.0_f64, f64::max);
        let duration_secs = (max_completion_rel_ms.max(trace_span_ms).max(1.0)) / 1_000.0;

        let total_requests = records.len() as u64;
        let goodrate = good_requests as f64 / total_requests as f64;
        let global_ttft = compute_percentiles(&mut all_ttft);
        let global_tpot = compute_percentiles(&mut all_tpot);

        let mut per_tier = BTreeMap::new();
        for (tier_name, mut acc) in tier_accum {
            let tier_goodrate = if acc.total_requests == 0 {
                0.0
            } else {
                acc.good_requests as f64 / acc.total_requests as f64
            };
            let tier_ttft = compute_percentiles(&mut acc.ttft_ms);
            let tier_tpot = compute_percentiles(&mut acc.tpot_ms);
            let target_goodrate = sla
                .target_for(Some(&tier_name))
                .map_or(0.95, |t| t.target_goodrate);

            per_tier.insert(
                tier_name.clone(),
                TierScorecard {
                    tier: tier_name,
                    total_requests: acc.total_requests,
                    good_requests: acc.good_requests,
                    goodrate: tier_goodrate,
                    throughput: ThroughputMetrics {
                        requests_per_sec: acc.completed_requests as f64 / duration_secs,
                        output_tokens_per_sec: acc.output_tokens as f64 / duration_secs,
                        total_tokens_per_sec: acc.total_tokens as f64 / duration_secs,
                    },
                    ttft: tier_ttft,
                    tpot: tier_tpot,
                    meets_sla_target: tier_goodrate + 1e-12 >= target_goodrate,
                },
            );
        }

        let scorecard = Scorecard {
            plan_id: plan.plan_id.clone(),
            total_requests,
            good_requests,
            goodrate,
            throughput: ThroughputMetrics {
                requests_per_sec: total_completed as f64 / duration_secs,
                output_tokens_per_sec: total_output_tokens as f64 / duration_secs,
                total_tokens_per_sec: total_tokens as f64 / duration_secs,
            },
            ttft: global_ttft,
            tpot: global_tpot,
            per_tier,
            routing_audit: Some(routing.audit),
        };
        scorecard.validate()?;

        per_request_out.sort_unstable_by_key(|(idx, _)| *idx);

        Ok(SimulationResult {
            scorecard,
            inventory_usage,
            pool_diagnostics,
            rule_hit_counts: routing.rule_hit_counts,
            spillover_count: routing.spillover_count,
            unroutable_count: routing.unroutable_count,
            sim_wall_time_ms: started.elapsed().as_millis() as u64,
            per_request: per_request_out
                .into_iter()
                .map(|(_, outcome)| outcome)
                .collect(),
        })
    }

    fn resolve_role_timing_and_kv(
        &self,
        pool: &PoolSpec,
        sku: &gp_schema::GpuSku,
        worker_type: ForwardPassWorkerType,
        workers: &WorkerGroupSpec,
        block_size: usize,
    ) -> Result<ResolvedRoleTimingAndKv, SimError> {
        if let Some(fpm) = &self.fpm_override {
            let timing: Arc<dyn TimingModel> =
                Arc::new(ForwardPassTimingModel::new(Arc::clone(fpm)));
            return Ok((Some(timing), None));
        }

        match &self.config.timing_backend {
            TimingBackendConfig::Polynomial | TimingBackendConfig::Fixed { .. } => Ok((None, None)),
            TimingBackendConfig::Aisim {
                database_mode,
                systems_paths,
                allow_naive_kv_fallback,
            } => {
                #[cfg(feature = "aisim-python")]
                {
                    let fpm = self.cache.get_or_build_fpm(
                        &pool.model,
                        sku,
                        pool.backend,
                        worker_type,
                        workers,
                        *database_mode,
                        systems_paths,
                    )?;
                    let kv = self.cache.get_or_estimate_kv(
                        &pool.model,
                        sku,
                        pool.backend,
                        worker_type,
                        workers,
                        block_size,
                        systems_paths,
                        *allow_naive_kv_fallback,
                    )?;
                    let timing: Arc<dyn TimingModel> = Arc::new(ForwardPassTimingModel::new(fpm));
                    Ok((Some(timing), Some(kv)))
                }
                #[cfg(not(feature = "aisim-python"))]
                {
                    let _ = (
                        pool,
                        sku,
                        worker_type,
                        workers,
                        block_size,
                        database_mode,
                        systems_paths,
                        allow_naive_kv_fallback,
                    );
                    Err(SimError::InvalidConfig(
                        "TimingBackendConfig::Aisim requires building gp-sim with `--features aisim-python` (or use `Polynomial` / `Fixed` timing mode)".to_owned(),
                    ))
                }
            }
        }
    }

    fn simulate_pool(
        &self,
        pool: &PoolSpec,
        records: &[TrafficRecord],
        indices: &[usize],
        min_ts_ms: u64,
    ) -> Result<PoolReplayOutput, SimError> {
        let backend = map_replay_backend(pool.backend);

        let (topology, engine_cfg, factory, enable_prefix_caching) = match &pool.topology {
            PoolTopology::Aggregated { sku, workers } => {
                let default_bs = EngineConfig::for_backend(backend).block_size;
                let block_size = workers.kv_block_size.map_or(default_bs, |v| v as usize);
                let (timing, kv_budget) = self.resolve_role_timing_and_kv(
                    pool,
                    sku,
                    ForwardPassWorkerType::Aggregated,
                    workers,
                    block_size,
                )?;
                let rank_cfg = build_rank_config(
                    backend,
                    workers,
                    kv_budget,
                    None,
                    &self.config.timing_backend,
                    timing.is_some(),
                );
                let engine_cfg = ReplayEngineConfig {
                    dp_size: workers.data_parallel_size.max(1),
                    tensor_parallel_size: workers.tensor_parallel_size.max(1),
                    rank: rank_cfg,
                    ..ReplayEngineConfig::default()
                };
                let topology = ReplayTopology::Aggregated {
                    workers: WorkerPoolSpec {
                        initial_workers: workers.replicas as usize,
                        startup_delay_ms: 0.0,
                    },
                };
                let factory = match timing {
                    Some(t) => ReplayEngineFactory::with_timing_model(t),
                    None => ReplayEngineFactory::default(),
                };
                (topology, engine_cfg, factory, workers.enable_prefix_caching)
            }
            PoolTopology::Disaggregated {
                prefill_sku,
                prefill,
                decode_sku,
                decode,
                kv_transfer_bandwidth_gbps,
            } => {
                let default_bs = EngineConfig::for_backend(backend).block_size;
                let p_bs = prefill.kv_block_size.map_or(default_bs, |v| v as usize);
                let d_bs = decode.kv_block_size.map_or(default_bs, |v| v as usize);
                let (p_timing, p_kv) = self.resolve_role_timing_and_kv(
                    pool,
                    prefill_sku,
                    ForwardPassWorkerType::Prefill,
                    prefill,
                    p_bs,
                )?;
                let (d_timing, d_kv) = self.resolve_role_timing_and_kv(
                    pool,
                    decode_sku,
                    ForwardPassWorkerType::Decode,
                    decode,
                    d_bs,
                )?;
                let kv_bw = kv_transfer_bandwidth_gbps
                    .unwrap_or(self.config.default_kv_transfer_bandwidth_gbps);
                let p_rank = build_rank_config(
                    backend,
                    prefill,
                    p_kv,
                    Some(kv_bw),
                    &self.config.timing_backend,
                    p_timing.is_some(),
                );
                let d_rank = build_rank_config(
                    backend,
                    decode,
                    d_kv,
                    Some(kv_bw),
                    &self.config.timing_backend,
                    d_timing.is_some(),
                );

                let engine_cfg = ReplayEngineConfig {
                    dp_size: decode.data_parallel_size.max(1),
                    tensor_parallel_size: decode.tensor_parallel_size.max(1),
                    rank: d_rank.clone(),
                    prefill: Some(ReplayRoleConfig {
                        dp_size: prefill.data_parallel_size.max(1),
                        tensor_parallel_size: prefill.tensor_parallel_size.max(1),
                        rank: p_rank,
                        ..ReplayRoleConfig::default()
                    }),
                    decode: Some(ReplayRoleConfig {
                        dp_size: decode.data_parallel_size.max(1),
                        tensor_parallel_size: decode.tensor_parallel_size.max(1),
                        rank: d_rank,
                        ..ReplayRoleConfig::default()
                    }),
                    ..ReplayEngineConfig::default()
                };
                let topology = ReplayTopology::Disaggregated {
                    prefill: WorkerPoolSpec {
                        initial_workers: prefill.replicas as usize,
                        startup_delay_ms: 0.0,
                    },
                    decode: WorkerPoolSpec {
                        initial_workers: decode.replicas as usize,
                        startup_delay_ms: 0.0,
                    },
                    handoff_latency_ms: self.config.default_handoff_latency_ms,
                };
                let factory =
                    ReplayEngineFactory::with_optional_role_timing_models(p_timing, d_timing);
                let prefix_enabled = prefill.enable_prefix_caching || decode.enable_prefix_caching;
                (topology, engine_cfg, factory, prefix_enabled)
            }
        };

        let replay_requests =
            build_replay_requests(records, indices, min_ts_ms, enable_prefix_caching);
        let routed_count = replay_requests.len();

        let engine_json = serde_json::to_value(&engine_cfg).map_err(|e| SimError::Replay {
            pool: pool.virtual_pool_id.to_string(),
            message: format!("failed to serialize ReplayEngineConfig: {e}"),
        })?;

        let spec = ReplaySpec {
            version: CURRENT_REPLAY_SPEC_VERSION,
            topology,
            engine: engine_json,
            adapters: ReplayAdapters::default(),
            max_sim_time_ms: self.config.max_sim_time_ms,
            max_in_flight: None,
            record_per_request: true,
            sla: SlaThresholds::default(),
            encoder: None,
            requests: replay_requests,
        };

        let composition = GpReplayComposition {
            session_affinity: self.config.enable_session_affinity,
            token_balance: self.config.enable_token_balance && backend == Backend::Sglang,
        };

        let report = Replayer::with_composition(spec, factory, composition)
            .and_then(|r| r.run())
            .map_err(|e| SimError::Replay {
                pool: pool.virtual_pool_id.to_string(),
                message: e.to_string(),
            })?;

        Ok(PoolReplayOutput {
            routed_count,
            report,
        })
    }
}

struct PoolReplayOutput {
    routed_count: usize,
    report: ReplayReport,
}

#[derive(Default)]
struct TierAccumulator {
    total_requests: u64,
    completed_requests: u64,
    good_requests: u64,
    output_tokens: u64,
    total_tokens: u64,
    ttft_ms: Vec<f64>,
    tpot_ms: Vec<f64>,
}

/// Custom `aisim-core` [`ReplayComposition`] enabling session-sticky worker
/// placement and optional token-balanced disaggregated dispatch.
struct GpReplayComposition {
    session_affinity: bool,
    token_balance: bool,
}

impl ReplayComposition for GpReplayComposition {
    type Metadata = NoReplayMetadata;
    type Observation = NoEngineEvents;
    type AggregatedPlacement = AggregatedRoundRobinPlacement<()>;
    type DisaggregatedPlacement = PoolRoundRobinPlacement<()>;

    fn create_aggregated_placement(
        &mut self,
        dp_size: u32,
        topology: Vec<WorkerTopology>,
    ) -> AnyResult<Self::AggregatedPlacement> {
        Ok(AggregatedRoundRobinPlacement::new(dp_size, topology)
            .with_session_affinity(self.session_affinity))
    }

    fn create_disaggregated_placements(
        &mut self,
        _prefill_dp_size: u32,
        prefill_topology: Vec<WorkerTopology>,
        _decode_dp_size: u32,
        decode_topology: Vec<WorkerTopology>,
    ) -> AnyResult<(Self::DisaggregatedPlacement, Self::DisaggregatedPlacement)> {
        let prefill = PoolRoundRobinPlacement::new(prefill_topology)
            .with_session_affinity(self.session_affinity)
            .with_token_balance(self.token_balance);
        let decode = PoolRoundRobinPlacement::new(decode_topology)
            .with_session_affinity(self.session_affinity)
            .with_token_balance(self.token_balance);
        Ok((prefill, decode))
    }
}

fn build_rank_config(
    backend: Backend,
    workers: &WorkerGroupSpec,
    kv_budget: Option<ResolvedKvBudget>,
    disagg_kv_bandwidth_gbps: Option<f64>,
    timing_backend: &TimingBackendConfig,
    has_external_timing: bool,
) -> EngineConfig {
    let mut cfg = EngineConfig::for_backend(backend);
    if let Some(bs) = workers.kv_block_size {
        cfg.block_size = bs as usize;
    }
    if let Some(kv) = kv_budget {
        cfg.num_gpu_blocks = kv.num_gpu_blocks;
    }
    if let Some(seqs) = workers.max_num_seqs {
        cfg.max_num_seqs = seqs as usize;
    }
    if let Some(batched) = workers.max_num_batched_tokens {
        cfg.max_num_batched_tokens = batched as usize;
    }
    cfg.enable_prefix_caching = workers.enable_prefix_caching;
    cfg.enable_chunked_prefill = true;

    if !has_external_timing {
        cfg.timing_model = match timing_backend {
            TimingBackendConfig::Fixed {
                prefill_ms,
                decode_ms,
            } => TimingModelConfig::Fixed {
                prefill_ms: *prefill_ms,
                decode_ms: *decode_ms,
            },
            TimingBackendConfig::Polynomial | TimingBackendConfig::Aisim { .. } => {
                TimingModelConfig::Polynomial
            }
        };
    }

    if let (Some(bw_gbps), Some(bytes_per_tok)) = (
        disagg_kv_bandwidth_gbps,
        kv_budget.and_then(|kv| kv.kv_bytes_per_token),
    ) {
        cfg.kv_transfer_bandwidth = Some(bw_gbps.max(1.0));
        cfg.kv_transfer_bytes_per_token = Some(bytes_per_tok);
    }
    cfg
}

/// Lowers routed [`TrafficRecord`]s into `aisim-core` [`ReplayRequest`]s.
///
/// Consumes `record.ground_truth` (`output_tokens`, `cached_tokens`) strictly
/// here inside execution simulation — never during routing.
fn build_replay_requests(
    records: &[TrafficRecord],
    indices: &[usize],
    min_ts_ms: u64,
    enable_prefix_caching: bool,
) -> Vec<ReplayRequest> {
    // Pre-scan max shared prefix length per prefix/session key so turn 0 populates
    // the full prefix blocks that later turns can genuinely hit in `aisim-core`'s KV cache.
    let mut max_prefix_by_key: HashMap<&str, usize> = HashMap::new();
    let mut count_by_key: HashMap<&str, usize> = HashMap::new();
    if enable_prefix_caching {
        for &idx in indices {
            let rec = &records[idx];
            if let Some(key) = rec.prefix_hash.as_deref().or(rec.session_id.as_deref()) {
                *count_by_key.entry(key).or_insert(0) += 1;
                let cached = rec.ground_truth.cached_tokens as usize;
                let entry = max_prefix_by_key.entry(key).or_insert(0);
                if cached > *entry {
                    *entry = cached;
                }
            }
        }
    }

    let mut turn_counters: HashMap<&str, usize> = HashMap::new();
    let mut requests = Vec::with_capacity(indices.len());

    for &idx in indices {
        let rec = &records[idx];
        let input_tokens = (rec.input_tokens as usize).max(1);
        let output_tokens = (rec.ground_truth.output_tokens as usize).max(1);
        let arrival_time_ms = rec.timestamp_ms.saturating_sub(min_ts_ms) as f64;
        let replay_id = idx.to_string();

        let prefix_key = rec.prefix_hash.as_deref().or(rec.session_id.as_deref());
        let turn_index = rec.session_id.as_deref().map(|sid| {
            let c = turn_counters.entry(sid).or_insert(0);
            let cur = *c;
            *c += 1;
            cur
        });

        // Materialize deterministic prefix-sharing token IDs only for multi-turn /
        // shared-prefix requests so `aisim-core`'s block/radix cache tracks authentic hits.
        let input_token_ids = if enable_prefix_caching
            && let Some(key) = prefix_key
            && count_by_key.get(key).copied().unwrap_or(0) > 1
        {
            let group_max = max_prefix_by_key.get(key).copied().unwrap_or(0);
            let shared_len = group_max
                .max(rec.ground_truth.cached_tokens as usize)
                .min(input_tokens);
            if shared_len > 0 {
                Some(synthesize_prompt_tokens(
                    key,
                    &replay_id,
                    input_tokens,
                    shared_len,
                ))
            } else {
                None
            }
        } else {
            None
        };

        // Pass `session_id` (or fall back to `prefix_hash` for hidden multi-turn prefix
        // affinity inside the pool when prefix caching is enabled).
        let session_id = rec.session_id.clone().or_else(|| {
            enable_prefix_caching
                .then(|| rec.prefix_hash.clone())
                .flatten()
        });

        requests.push(ReplayRequest {
            id: replay_id,
            arrival_time_ms,
            input_tokens,
            input_token_ids,
            cache_salt: None,
            output_tokens,
            output_token_ids: None,
            dp_rank: None,
            prefill_dp_rank: None,
            kv_hints: None,
            session_id,
            turn_index,
            metadata: serde_json::Value::Null,
        });
    }

    requests
}

fn synthesize_prompt_tokens(
    prefix_key: &str,
    request_id: &str,
    total_len: usize,
    shared_len: usize,
) -> Vec<u32> {
    let prefix_seed = fnv1a_hash(prefix_key.as_bytes());
    let req_seed = fnv1a_hash(request_id.as_bytes());
    let mut tokens = Vec::with_capacity(total_len);
    for pos in 0..shared_len {
        tokens.push(mix_u32(prefix_seed, pos as u64));
    }
    for pos in shared_len..total_len {
        tokens.push(mix_u32(req_seed, pos as u64));
    }
    tokens
}

fn fnv1a_hash(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn mix_u32(seed: u64, pos: u64) -> u32 {
    let mut x = seed ^ pos.wrapping_mul(0x9e3779b97f4a7c15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    (x as u32) & 0x00ff_ffff
}

fn extract_ttft_ms(pr: &PerRequestRecord) -> f64 {
    pr.ttft_ms
        .or(pr.e2e_latency_ms)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.0)
}

fn extract_tpot_ms(pr: &PerRequestRecord) -> f64 {
    if let Some(itl) = pr.itl_ms.filter(|v| v.is_finite() && *v >= 0.0) {
        return itl;
    }
    if pr.output_length > 1
        && let (Some(e2e), Some(ttft)) = (pr.e2e_latency_ms, pr.ttft_ms)
    {
        return ((e2e - ttft).max(0.0)) / (pr.output_length as f64 - 1.0);
    }
    0.0
}

fn compute_percentiles(values: &mut [f64]) -> LatencyPercentiles {
    if values.is_empty() {
        return LatencyPercentiles {
            p90_ms: 0.0,
            p95_ms: 0.0,
        };
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let p90_ms = percentile_sorted(values, 0.90);
    let p95_ms = percentile_sorted(values, 0.95).max(p90_ms);
    LatencyPercentiles { p90_ms, p95_ms }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / values.len() as f64
}
