// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! In-process `aisim-core` heterogeneous fleet simulator, arrival-time routing
//! evaluator, and `rayon`-parallel config sweeper for the Agentic Global Planner.

mod aisim_adapter;
mod error;
mod routing;
mod simulator;
mod sweeper;

pub use aisim_adapter::{
    AisimDatabaseMode, AisimModelCache, ForwardPassTimingModel, ResolvedKvBudget,
    TimingBackendConfig, build_fpm_config, map_backend_kind, map_replay_backend,
    map_sku_to_aisim_system,
};
pub use error::SimError;
pub use routing::{RoutedRequest, RoutingEvaluation, RoutingEvaluator};
pub use simulator::{
    FleetSimulator, PoolDiagnostics, SimulatedRequestOutcome, SimulationConfig, SimulationResult,
};
pub use sweeper::{
    ConfigSweeper, PoolGridSpec, SweepCandidate, SweepCandidateOutcome, SweepConfig,
    SweepRankingObjective, SweepSummary,
};

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use gp_schema::{
        CostFunctionConfig, FleetInventory, FleetPlan, GpuSku, NumericOp, ParamValue, PoolSpec,
        PoolTopology, Predicate, RoutingPolicy, RoutingRule, SchemaValidationError, ServingBackend,
        SkuCapacity, SlaSpec, TierSlaTarget, VirtualPoolId, WorkerGroupSpec, json_schema_for,
    };
    use gp_traffic::{RegimeMix, SyntheticTraceGenerator, SyntheticWorkloadConfig};

    use super::*;

    fn sku(name: &str) -> GpuSku {
        GpuSku::new(name).unwrap()
    }

    fn vp(name: &str) -> VirtualPoolId {
        VirtualPoolId::new(name).unwrap()
    }

    fn heterogeneous_inventory() -> FleetInventory {
        FleetInventory {
            skus: vec![
                SkuCapacity {
                    sku: sku("GB300"),
                    count: 16,
                    region: None,
                    gpus_per_node: Some(4),
                },
                SkuCapacity {
                    sku: sku("H200"),
                    count: 16,
                    region: None,
                    gpus_per_node: Some(8),
                },
            ],
        }
    }

    fn multi_tier_sla() -> SlaSpec {
        SlaSpec {
            tiers: vec![
                TierSlaTarget {
                    tier: "realtime".to_owned(),
                    max_ttft_ms: 350.0,
                    max_tpot_ms: 25.0,
                    target_goodrate: 0.95,
                    priority_weight: 3.0,
                },
                TierSlaTarget {
                    tier: "interactive".to_owned(),
                    max_ttft_ms: 900.0,
                    max_tpot_ms: 45.0,
                    target_goodrate: 0.90,
                    priority_weight: 2.0,
                },
                TierSlaTarget {
                    tier: "batch".to_owned(),
                    max_ttft_ms: 6_000.0,
                    max_tpot_ms: 120.0,
                    target_goodrate: 0.85,
                    priority_weight: 1.0,
                },
            ],
            default_tier: "interactive".to_owned(),
        }
    }

    fn workers(
        replicas: u32,
        tp: u32,
        max_num_seqs: u32,
        max_num_batched_tokens: u32,
        precision: &str,
    ) -> WorkerGroupSpec {
        WorkerGroupSpec {
            replicas,
            tensor_parallel_size: tp,
            pipeline_parallel_size: 1,
            data_parallel_size: 1,
            expert_parallel_size: None,
            max_num_seqs: Some(max_num_seqs),
            max_num_batched_tokens: Some(max_num_batched_tokens),
            kv_block_size: Some(64),
            gpu_memory_utilization: Some(0.90),
            enable_prefix_caching: true,
            precision: Some(precision.to_owned()),
        }
    }

    /// Naive single-pool baseline that mixes interactive chat, agentic loops,
    /// heavy reasoning, and huge 32K cold-prefill batch jobs onto one shared
    /// aggregated H200 pool (using only half the fleet or unspecialized layout).
    fn naive_single_pool_baseline() -> FleetPlan {
        let shared = vp("shared-all");
        FleetPlan {
            plan_id: "baseline-naive-shared".to_owned(),
            description: Some(
                "Naive single aggregated pool mixing all regimes without specialization".to_owned(),
            ),
            pools: vec![PoolSpec {
                virtual_pool_id: shared.clone(),
                model: "meta-llama/Llama-3.3-70B-Instruct".to_owned(),
                region: None,
                backend: ServingBackend::Vllm,
                topology: PoolTopology::Aggregated {
                    sku: sku("H200"),
                    // 2 replicas x TP=8 on H200 = 16 GPUs, BF16, mixed prefill/decode contention.
                    workers: workers(2, 8, 128, 16_384, "bf16"),
                },
                description: None,
                capabilities: BTreeSet::new(),
            }],
            routing_policy: RoutingPolicy {
                org_lists: BTreeMap::new(),
                app_lists: BTreeMap::new(),
                rules: vec![],
                fallback_virtual_pool: shared,
                fallback_spillover_virtual_pools: vec![],
                default_cost_function: CostFunctionConfig::default(),
            },
            virtual_pool_bindings: vec![],
        }
    }

    /// Specialized heterogeneous multi-pool plan within the exact same fixed
    /// 16x GB300 + 16x H200 inventory:
    /// - Fast interactive/agentic pool on GB300 (FP8, TP=4, 2 replicas = 8 GB300)
    /// - Disaggregated reasoning + long-context pool: Prefill on 8 GB300 (2x TP=4)
    ///   + Decode on 8 H200 (1x TP=8)
    /// - Batch / fallback pool on 8 H200 (1x TP=8, FP8)
    fn specialized_heterogeneous_plan() -> FleetPlan {
        let fast_interactive = vp("fast-interactive");
        let disagg_reasoning = vp("reasoning-disagg");
        let batch_fallback = vp("batch-fallback");

        FleetPlan {
            plan_id: "specialized-heterogeneous-disagg".to_owned(),
            description: Some(
                "Isolates realtime/agentic traffic on GB300, reasoning on GB300->H200 disagg, and batch on H200"
                    .to_owned(),
            ),
            pools: vec![
                PoolSpec {
                    virtual_pool_id: fast_interactive.clone(),
                    model: "meta-llama/Llama-3.3-70B-Instruct".to_owned(),
                    region: None,
                    backend: ServingBackend::Vllm,
                    topology: PoolTopology::Aggregated {
                        sku: sku("GB300"),
                        workers: workers(2, 4, 128, 8_192, "fp8"),
                    },
                    description: Some("Low-latency realtime + agentic pool".to_owned()),
                    capabilities: BTreeSet::from(["prefix_caching".to_owned()]),
                },
                PoolSpec {
                    virtual_pool_id: disagg_reasoning.clone(),
                    model: "meta-llama/Llama-3.3-70B-Instruct".to_owned(),
                    region: None,
                    backend: ServingBackend::Vllm,
                    topology: PoolTopology::Disaggregated {
                        prefill_sku: sku("GB300"),
                        prefill: workers(2, 4, 64, 16_384, "fp8"),
                        decode_sku: sku("H200"),
                        decode: workers(1, 8, 256, 4_096, "fp8"),
                        kv_transfer_bandwidth_gbps: Some(400.0),
                    },
                    description: Some("Heterogeneous P/D pool for heavy reasoning".to_owned()),
                    capabilities: BTreeSet::from(["disagg".to_owned()]),
                },
                PoolSpec {
                    virtual_pool_id: batch_fallback.clone(),
                    model: "meta-llama/Llama-3.3-70B-Instruct".to_owned(),
                    region: None,
                    backend: ServingBackend::Vllm,
                    topology: PoolTopology::Aggregated {
                        sku: sku("H200"),
                        workers: workers(1, 8, 128, 16_384, "fp8"),
                    },
                    description: Some("Cold long-context batch and fallback pool".to_owned()),
                    capabilities: BTreeSet::new(),
                },
            ],
            routing_policy: RoutingPolicy {
                org_lists: BTreeMap::from([(
                    "heavy_reasoning_orgs".to_owned(),
                    BTreeSet::from([
                        "org-reasoning-1".to_owned(),
                        "org-reasoning-2".to_owned(),
                    ]),
                )]),
                app_lists: BTreeMap::new(),
                rules: vec![
                    RoutingRule {
                        id: "cold-long-batch".to_owned(),
                        description: Some("Isolate long-context batch away from interactive SLA".to_owned()),
                        predicate: Predicate::Any {
                            predicates: vec![
                                Predicate::SlaTierEq {
                                    value: "batch".to_owned(),
                                },
                                Predicate::InputTokens {
                                    cmp: NumericOp::Ge,
                                    value: 12_000,
                                },
                            ],
                        },
                        target_virtual_pool: batch_fallback.clone(),
                        spillover_virtual_pools: vec![disagg_reasoning.clone()],
                        cost_function_override: None,
                    },
                    RoutingRule {
                        id: "reasoning-proxies".to_owned(),
                        description: Some("Arrival-time reasoning proxies (org list or reasoning_effort param)".to_owned()),
                        predicate: Predicate::Any {
                            predicates: vec![
                                Predicate::OrgInList {
                                    list: "heavy_reasoning_orgs".to_owned(),
                                },
                                Predicate::ParamEq {
                                    key: "reasoning_effort".to_owned(),
                                    value: ParamValue::String("high".to_owned()),
                                },
                            ],
                        },
                        target_virtual_pool: disagg_reasoning.clone(),
                        spillover_virtual_pools: vec![fast_interactive.clone()],
                        cost_function_override: None,
                    },
                    RoutingRule {
                        id: "realtime-and-agentic".to_owned(),
                        description: Some("Route realtime & session-sticky agentic traffic to GB300".to_owned()),
                        predicate: Predicate::Any {
                            predicates: vec![
                                Predicate::SlaTierEq {
                                    value: "realtime".to_owned(),
                                },
                                Predicate::HasSession { value: true },
                            ],
                        },
                        target_virtual_pool: fast_interactive.clone(),
                        spillover_virtual_pools: vec![disagg_reasoning.clone()],
                        cost_function_override: None,
                    },
                ],
                fallback_virtual_pool: batch_fallback,
                fallback_spillover_virtual_pools: vec![fast_interactive],
                default_cost_function: CostFunctionConfig::default(),
            },
            virtual_pool_bindings: vec![],
        }
    }

    #[test]
    fn routing_evaluator_enforces_100pct_coverage_fallback_spillover_and_zero_leakage() {
        let mut plan = specialized_heterogeneous_plan();
        // Force aggressive spillover threshold so bursts trigger spillover cleanly.
        plan.routing_policy
            .default_cost_function
            .spillover_threshold = 0.01;

        let records = SyntheticTraceGenerator::generate(&SyntheticWorkloadConfig {
            seed: 42,
            num_requests: 300,
            duration_secs: 8,
            ..Default::default()
        })
        .unwrap();

        let eval = RoutingEvaluator::evaluate(&plan, &records, true).unwrap();

        assert_eq!(eval.assignments.len(), records.len());
        assert_eq!(eval.unroutable_count, 0);
        assert_eq!(eval.audit.total_requests, records.len() as u64);
        assert!((eval.audit.coverage_ratio - 1.0).abs() < 1e-12);
        assert_eq!(eval.audit.leakage_violations, 0);
        assert!(eval.fallback_count > 0 || eval.rule_hit_counts.values().sum::<u64>() > 0);
        assert!(
            eval.spillover_count > 0,
            "expected spillover_count > 0 under aggressive spillover_threshold"
        );
        let routed_sum: u64 = eval.audit.requests_by_virtual_pool.values().sum();
        assert_eq!(routed_sum, records.len() as u64);

        // Purity audit: mutating ground_truth must produce 0 routing changes.
        let mismatches =
            RoutingEvaluator::audit_arrival_time_purity(&plan, &records, true).unwrap();
        assert_eq!(
            mismatches, 0,
            "routing must never depend on ground_truth execution fields"
        );
    }

    #[test]
    fn aisim_core_simulates_aggregated_and_disaggregated_heterogeneous_plans() {
        let inventory = heterogeneous_inventory();
        let sla = multi_tier_sla();
        let plan = specialized_heterogeneous_plan();

        let records = SyntheticTraceGenerator::generate(&SyntheticWorkloadConfig {
            seed: 77,
            num_requests: 120,
            duration_secs: 20,
            ..Default::default()
        })
        .unwrap();

        let sim = FleetSimulator::new(SimulationConfig {
            include_per_request: true,
            ..Default::default()
        });
        let result = sim.simulate(&plan, &inventory, &sla, &records).unwrap();

        result.scorecard.validate().unwrap();
        assert_eq!(result.scorecard.total_requests, 120);
        assert_eq!(result.unroutable_count, 0);
        assert_eq!(result.per_request.len(), 120);
        assert!(result.scorecard.throughput.requests_per_sec > 0.0);
        assert!(result.scorecard.throughput.output_tokens_per_sec > 0.0);
        assert!(result.scorecard.ttft.p90_ms > 0.0);
        assert!(result.scorecard.ttft.p95_ms >= result.scorecard.ttft.p90_ms);
        assert!(result.scorecard.tpot.p90_ms > 0.0);
        assert!(result.scorecard.tpot.p95_ms >= result.scorecard.tpot.p90_ms);
        assert_eq!(result.pool_diagnostics.len(), 3);

        // Verify disaggregated pool actually ran and completed requests.
        let disagg_diag = result
            .pool_diagnostics
            .iter()
            .find(|d| d.virtual_pool_id == vp("reasoning-disagg"))
            .unwrap();
        assert_eq!(disagg_diag.topology_kind, "disaggregated");
        assert!(disagg_diag.routed_requests > 0);
        assert_eq!(disagg_diag.completed_requests, disagg_diag.routed_requests);

        // Verify agentic multi-turn requests on fast-interactive achieved genuine
        // prefix cache reuse inside aisim-core's KV cache.
        let fast_diag = result
            .pool_diagnostics
            .iter()
            .find(|d| d.virtual_pool_id == vp("fast-interactive"))
            .unwrap();
        assert!(
            fast_diag.prefix_cache_reused_ratio > 0.0,
            "expected positive KV prefix cache reuse ratio on agentic/session pool"
        );
    }

    #[test]
    fn specialized_multi_pool_disagg_plan_outperforms_naive_single_pool_baseline() {
        let inventory = heterogeneous_inventory();
        let sla = multi_tier_sla();

        // Heavy multi-regime trace with high load & long-context cold batch + heavy reasoning.
        let records = SyntheticTraceGenerator::generate(&SyntheticWorkloadConfig {
            seed: 101,
            num_requests: 180,
            duration_secs: 12,
            regime_mix: RegimeMix {
                interactive_chat: 0.30,
                heavy_reasoning: 0.25,
                agentic_loop: 0.20,
                long_context_batch: 0.15,
                bursty_tenant: 0.10,
            },
            ..Default::default()
        })
        .unwrap();

        let sim = FleetSimulator::default();
        let baseline = sim
            .simulate(&naive_single_pool_baseline(), &inventory, &sla, &records)
            .unwrap();
        let specialized = sim
            .simulate(
                &specialized_heterogeneous_plan(),
                &inventory,
                &sla,
                &records,
            )
            .unwrap();

        baseline.scorecard.validate().unwrap();
        specialized.scorecard.validate().unwrap();

        assert!(
            specialized.scorecard.goodrate > baseline.scorecard.goodrate,
            "expected specialized Goodrate ({:.4}) > baseline ({:.4}); specialized TTFT p95={:.1}ms TPOT p95={:.1}ms vs baseline TTFT p95={:.1}ms TPOT p95={:.1}ms",
            specialized.scorecard.goodrate,
            baseline.scorecard.goodrate,
            specialized.scorecard.ttft.p95_ms,
            specialized.scorecard.tpot.p95_ms,
            baseline.scorecard.ttft.p95_ms,
            baseline.scorecard.tpot.p95_ms,
        );
        assert!(
            specialized.scorecard.ttft.p95_ms < baseline.scorecard.ttft.p95_ms,
            "expected specialized TTFT P95 ({:.1}ms) < baseline ({:.1}ms)",
            specialized.scorecard.ttft.p95_ms,
            baseline.scorecard.ttft.p95_ms
        );
        assert!(
            specialized.scorecard.tpot.p95_ms < baseline.scorecard.tpot.p95_ms,
            "expected specialized TPOT P95 ({:.1}ms) < baseline ({:.1}ms)",
            specialized.scorecard.tpot.p95_ms,
            baseline.scorecard.tpot.p95_ms
        );
    }

    #[test]
    fn simulator_rejects_gpu_over_allocation() {
        let inventory = heterogeneous_inventory();
        let sla = multi_tier_sla();
        let records = SyntheticTraceGenerator::generate(&SyntheticWorkloadConfig {
            seed: 5,
            num_requests: 20,
            duration_secs: 10,
            ..Default::default()
        })
        .unwrap();

        let mut over = specialized_heterogeneous_plan();
        // Request 4 * 4 = 16 GB300 in pool 0 + 8 GB300 in pool 1 = 24 > 16 available.
        if let PoolTopology::Aggregated { workers, .. } = &mut over.pools[0].topology {
            workers.replicas = 4;
        }

        let err = FleetSimulator::default()
            .simulate(&over, &inventory, &sla, &records)
            .unwrap_err();
        assert!(
            matches!(
                err,
                SimError::Schema(SchemaValidationError::GpuOverAllocated { .. })
            ),
            "expected GpuOverAllocated error, got {err:?}"
        );
    }

    #[cfg(feature = "aisim-python")]
    #[test]
    fn aisim_python_replays_sol_and_hybrid_with_estimated_kv() {
        use aisim_core::{DatabaseMode, ForwardPassWorkerType};
        use std::sync::Arc;

        let mut plan = naive_single_pool_baseline();
        let pool = &mut plan.pools[0];
        pool.model = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8".to_owned();
        pool.backend = ServingBackend::Sglang;
        pool.topology = PoolTopology::Aggregated {
            sku: sku("H200"),
            workers: workers(1, 2, 256, 16_384, "fp8"),
        };
        let mut records = SyntheticTraceGenerator::generate(&SyntheticWorkloadConfig {
            num_requests: 4,
            duration_secs: 1,
            ..Default::default()
        })
        .unwrap();
        for record in &mut records {
            record.model.clone_from(&pool.model);
            record.input_tokens = 256;
            record.max_tokens = Some(8);
            record.prefix_hash = None;
            record.ground_truth.output_tokens = 8;
            record.ground_truth.reasoning_tokens = 0;
            record.ground_truth.cached_tokens = 0;
        }

        let pool = &plan.pools[0];
        let PoolTopology::Aggregated { sku, workers } = &pool.topology else {
            unreachable!();
        };
        let cache = Arc::new(AisimModelCache::new());
        let inventory = heterogeneous_inventory();
        let sla = multi_tier_sla();
        for (i, (mode, expected)) in [
            (AisimDatabaseMode::Sol, DatabaseMode::Sol),
            (AisimDatabaseMode::Hybrid, DatabaseMode::Hybrid),
        ]
        .into_iter()
        .enumerate()
        {
            let sim = FleetSimulator::new(SimulationConfig {
                timing_backend: TimingBackendConfig::Aisim {
                    database_mode: mode,
                    systems_paths: Vec::new(),
                    allow_naive_kv_fallback: false,
                },
                ..Default::default()
            })
            .with_model_cache(Arc::clone(&cache));
            let result = sim
                .simulate(&plan, &inventory, &sla, &records)
                .unwrap_or_else(|err| panic!("{mode:?} simulation failed: {err}"));
            result.scorecard.validate().unwrap();
            assert_eq!(result.pool_diagnostics[0].completed_requests, 4);
            assert!(result.scorecard.ttft.p95_ms > 0.0);
            assert!(result.scorecard.tpot.p95_ms > 0.0);
            assert_eq!(cache.cached_fpm_count(), i + 1);
            assert_eq!(cache.cached_kv_count(), 1);

            let fpm = cache
                .get_or_build_fpm(
                    &pool.model,
                    sku,
                    pool.backend,
                    ForwardPassWorkerType::Aggregated,
                    workers,
                    mode,
                    &[],
                )
                .unwrap();
            let provenance = fpm.diagnostics().provenance.unwrap();
            assert_eq!(provenance.selected_database_mode, Some(expected));
            let kv = cache
                .get_or_estimate_kv(
                    &pool.model,
                    sku,
                    pool.backend,
                    ForwardPassWorkerType::Aggregated,
                    workers,
                    64,
                    &[],
                    false,
                )
                .unwrap();
            assert!(kv.num_gpu_blocks > 0);
            assert!(kv.kv_bytes_per_token.is_some());
        }
    }

    #[test]
    fn replay_preserves_rows_with_duplicate_upstream_request_ids() {
        let mut records = SyntheticTraceGenerator::generate(&SyntheticWorkloadConfig {
            num_requests: 2,
            ..Default::default()
        })
        .unwrap();
        for (record, tier) in records.iter_mut().zip(["realtime", "batch"]) {
            record.request_id = "shared-upstream-id".to_owned();
            record.sla_tier = Some(tier.to_owned());
        }
        let result = FleetSimulator::new(SimulationConfig {
            include_per_request: true,
            ..Default::default()
        })
        .simulate(
            &naive_single_pool_baseline(),
            &heterogeneous_inventory(),
            &multi_tier_sla(),
            &records,
        )
        .unwrap();
        assert_eq!(result.pool_diagnostics[0].completed_requests, 2);
        assert_eq!(result.per_request.len(), 2);
        for (request, tier) in result.per_request.iter().zip(["realtime", "batch"]) {
            assert_eq!(request.request_id, "shared-upstream-id");
            assert_eq!(request.sla_tier, tier);
            assert_eq!(result.scorecard.per_tier[tier].total_requests, 1);
        }
    }

    #[test]
    fn rayon_config_sweeper_is_deterministic_and_handles_invalid_candidates() {
        let inventory = heterogeneous_inventory();
        let sla = multi_tier_sla();
        let records = SyntheticTraceGenerator::generate(&SyntheticWorkloadConfig {
            seed: 33,
            num_requests: 90,
            duration_secs: 15,
            ..Default::default()
        })
        .unwrap();

        // Build grid candidates + our specialized plan + one deliberately over-allocated plan.
        let mut candidates = ConfigSweeper::generate_pool_grid_candidates(
            &inventory,
            &PoolGridSpec {
                model: "meta-llama/Llama-3.3-70B-Instruct".to_owned(),
                backend: ServingBackend::Vllm,
                virtual_pool_id: vp("grid-pool"),
                region: None,
                tp_sizes: vec![4, 8],
                pp_sizes: vec![1],
                dp_sizes: vec![1],
                precisions: vec!["fp8".to_owned()],
                max_num_batched_tokens: vec![8_192],
                include_disaggregated: true,
            },
        )
        .unwrap();
        assert!(candidates.len() >= 4);

        candidates.push(SweepCandidate {
            candidate_id: "specialized-multi-pool".to_owned(),
            label: Some("Specialized multi-pool disagg".to_owned()),
            plan: specialized_heterogeneous_plan(),
        });

        let mut invalid_plan = specialized_heterogeneous_plan();
        if let PoolTopology::Aggregated { workers, .. } = &mut invalid_plan.pools[0].topology {
            workers.replicas = 10; // Over-allocates GB300
        }
        candidates.push(SweepCandidate {
            candidate_id: "invalid-overallocated".to_owned(),
            label: Some("Invalid over-allocated plan".to_owned()),
            plan: invalid_plan,
        });

        let sweeper = ConfigSweeper::new();
        let cfg = SweepConfig {
            objective: SweepRankingObjective::BalancedSla,
            max_parallelism: Some(4),
            ..Default::default()
        };

        let run_a = sweeper
            .sweep(&candidates, &inventory, &sla, &records, &cfg)
            .unwrap();
        let run_b = sweeper
            .sweep(&candidates, &inventory, &sla, &records, &cfg)
            .unwrap();

        assert_eq!(run_a.total_candidates, candidates.len());
        assert_eq!(run_a.rejected_candidates, 1);
        assert_eq!(run_a.valid_candidates, candidates.len() - 1);
        assert!(run_a.best_candidate_id.is_some());
        assert_eq!(run_a.best_candidate_id, run_b.best_candidate_id);

        // Ranking order and scorecards must be 100% deterministic across rayon runs.
        let order_a: Vec<(&str, bool, Option<&gp_schema::Scorecard>)> = run_a
            .results
            .iter()
            .map(|r| (r.candidate_id.as_str(), r.valid, r.scorecard.as_ref()))
            .collect();
        let order_b: Vec<(&str, bool, Option<&gp_schema::Scorecard>)> = run_b
            .results
            .iter()
            .map(|r| (r.candidate_id.as_str(), r.valid, r.scorecard.as_ref()))
            .collect();
        assert_eq!(order_a, order_b);

        // Rejected candidate must be sorted after all valid candidates.
        let last = run_a.results.last().unwrap();
        assert_eq!(last.candidate_id, "invalid-overallocated");
        assert!(!last.valid);
        assert!(last.rejection_reason.is_some());

        // top_k truncation preserves top ranks deterministically.
        let top2 = sweeper
            .sweep(
                &candidates,
                &inventory,
                &sla,
                &records,
                &SweepConfig {
                    top_k: Some(2),
                    ..cfg
                },
            )
            .unwrap();
        assert_eq!(top2.results.len(), 2);
        assert_eq!(top2.results[0].rank, 1);
        assert_eq!(top2.results[1].rank, 2);
        assert_eq!(top2.results[0].candidate_id, run_a.results[0].candidate_id);
        assert_eq!(top2.results[1].candidate_id, run_a.results[1].candidate_id);
    }

    #[test]
    fn simulates_sglang_disagg_and_attention_dp_pools_and_rejects_empty_trace() {
        let inventory = heterogeneous_inventory();
        let sla = multi_tier_sla();
        let records = SyntheticTraceGenerator::generate(&SyntheticWorkloadConfig {
            seed: 88,
            num_requests: 60,
            duration_secs: 15,
            ..Default::default()
        })
        .unwrap();

        // Empty trace must be rejected cleanly.
        let mut plan = specialized_heterogeneous_plan();
        assert!(matches!(
            FleetSimulator::default().simulate(&plan, &inventory, &sla, &[]),
            Err(SimError::EmptyTrace)
        ));

        // Switch disaggregated pool to SGLang backend and fast pool to DP=2 (TP=2, DP=2 -> 4 GPUs/replica * 2 = 8 GB300).
        plan.pools[1].backend = ServingBackend::Sglang;
        if let PoolTopology::Aggregated { workers, .. } = &mut plan.pools[0].topology {
            workers.tensor_parallel_size = 2;
            workers.data_parallel_size = 2;
        }

        let res = FleetSimulator::default()
            .simulate(&plan, &inventory, &sla, &records)
            .unwrap();
        res.scorecard.validate().unwrap();
        assert_eq!(res.scorecard.total_requests, 60);
        assert_eq!(res.unroutable_count, 0);

        // Policy referencing a forbidden post-generation param key must be rejected.
        let mut leaky = plan;
        leaky.routing_policy.rules[0].predicate = Predicate::ParamNumeric {
            key: "output_tokens".to_owned(),
            cmp: NumericOp::Ge,
            value: 500.0,
        };
        assert!(matches!(
            FleetSimulator::default().simulate(&leaky, &inventory, &sla, &records),
            Err(SimError::Schema(_))
        ));
    }

    #[test]
    fn tool_facing_sim_types_generate_valid_json_schemas_without_goodput() {
        let schemas = [
            json_schema_for::<SimulationConfig>(),
            json_schema_for::<SimulationResult>(),
            json_schema_for::<PoolDiagnostics>(),
            json_schema_for::<RoutingEvaluation>(),
            json_schema_for::<SweepCandidate>(),
            json_schema_for::<SweepConfig>(),
            json_schema_for::<SweepSummary>(),
            json_schema_for::<PoolGridSpec>(),
        ];
        for schema in schemas {
            assert!(schema.is_object());
            let prop_names = collect_property_names(&schema);
            assert!(
                !prop_names
                    .iter()
                    .any(|p| p.to_ascii_lowercase().contains("goodput")),
                "gp-sim schema must never expose goodput/GPU properties: {prop_names:?}"
            );
        }
    }

    fn collect_property_names(value: &serde_json::Value) -> Vec<String> {
        let mut names = Vec::new();
        if let Some(obj) = value.as_object() {
            if let Some(props) = obj.get("properties").and_then(|v| v.as_object()) {
                names.extend(props.keys().cloned());
            }
            for child in obj.values() {
                names.extend(collect_property_names(child));
            }
        } else if let Some(arr) = value.as_array() {
            for item in arr {
                names.extend(collect_property_names(item));
            }
        }
        names
    }
}
