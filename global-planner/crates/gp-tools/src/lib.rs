// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Harness-agnostic deterministic tool suite, train-window isolation, and
//! `trajectory.jsonl` logging for the Agentic Global Planner.

mod context;
mod error;
mod registry;
mod tools;
mod trajectory;

pub use context::{
    DEFAULT_TRAFFIC_TABLE, PlannerSessionContext, SubmittedPlanRecord, clamp_window,
};
pub use error::ToolError;
pub use registry::{Tool, ToolDescriptor, ToolRegistry};
pub use tools::{
    ALL_PLANNER_TOOL_NAMES, AuditRoutingPolicyInput, AuditRoutingPolicyOutput,
    AuditRoutingPolicyTool, DescribeEnvironmentInput, DescribeEnvironmentOutput,
    DescribeEnvironmentTool, GeneratePoolGridInput, GeneratePoolGridOutput, GeneratePoolGridTool,
    ProfileTrafficInput, ProfileTrafficTool, QueryTrafficSqlInput, QueryTrafficSqlTool,
    SimulateFleetPlanInput, SimulateFleetPlanTool, SubmitFleetPlanInput, SubmitFleetPlanOutput,
    SubmitFleetPlanTool, SweepPoolConfigsInput, SweepPoolConfigsTool, TableColumnSummary,
    ValidateFleetPlanInput, ValidateFleetPlanOutput, ValidateFleetPlanTool,
    default_planner_registry,
};
pub use trajectory::{TrajectoryEvent, TrajectoryLogger, TrajectorySummary, summarize_trajectory};

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    use gp_schema::{
        CostFunctionConfig, FleetInventory, FleetPlan, GpuSku, PoolSpec, PoolTopology,
        RoutingPolicy, ServingBackend, SkuCapacity, SlaSpec, TierSlaTarget, VirtualPoolId,
        WorkerGroupSpec,
    };
    use gp_sim::{
        PoolGridSpec, SimulationConfig, SimulationResult, SweepSummary, TimingBackendConfig,
    };
    use gp_traffic::{
        ParquetTrafficSource, SqlQueryGuard, SqlQueryResult, SyntheticTraceGenerator,
        SyntheticWorkloadConfig, TimeWindow, TrafficProfile,
    };
    use tempfile::tempdir;

    use super::*;

    fn test_inventory() -> FleetInventory {
        FleetInventory {
            skus: vec![
                SkuCapacity {
                    sku: GpuSku::new("GB300").unwrap(),
                    count: 8,
                    region: None,
                    gpus_per_node: Some(4),
                },
                SkuCapacity {
                    sku: GpuSku::new("H200").unwrap(),
                    count: 8,
                    region: None,
                    gpus_per_node: Some(8),
                },
            ],
        }
    }

    fn test_sla() -> SlaSpec {
        SlaSpec {
            tiers: vec![
                TierSlaTarget {
                    tier: "realtime".to_owned(),
                    max_ttft_ms: 400.0,
                    max_tpot_ms: 30.0,
                    target_goodrate: 0.90,
                    priority_weight: 3.0,
                },
                TierSlaTarget {
                    tier: "interactive".to_owned(),
                    max_ttft_ms: 1_000.0,
                    max_tpot_ms: 50.0,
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

    fn simple_plan() -> FleetPlan {
        let vp = VirtualPoolId::new("main-pool").unwrap();
        FleetPlan {
            plan_id: "plan-test-1".to_owned(),
            description: Some("Simple GB300 test plan".to_owned()),
            pools: vec![PoolSpec {
                virtual_pool_id: vp.clone(),
                model: "meta-llama/Llama-3.3-70B-Instruct".to_owned(),
                region: None,
                backend: ServingBackend::Vllm,
                topology: PoolTopology::Aggregated {
                    sku: GpuSku::new("GB300").unwrap(),
                    workers: WorkerGroupSpec {
                        replicas: 2,
                        tensor_parallel_size: 4,
                        pipeline_parallel_size: 1,
                        data_parallel_size: 1,
                        expert_parallel_size: None,
                        max_num_seqs: Some(128),
                        max_num_batched_tokens: Some(8_192),
                        kv_block_size: Some(64),
                        gpu_memory_utilization: Some(0.90),
                        enable_prefix_caching: true,
                        precision: Some("fp8".to_owned()),
                    },
                },
                description: None,
                capabilities: BTreeSet::new(),
            }],
            routing_policy: RoutingPolicy {
                org_lists: BTreeMap::new(),
                app_lists: BTreeMap::new(),
                rules: vec![],
                fallback_virtual_pool: vp,
                fallback_spillover_virtual_pools: vec![],
                default_cost_function: CostFunctionConfig::default(),
            },
            virtual_pool_bindings: vec![],
        }
    }

    #[tokio::test]
    async fn sweep_inherits_session_timing_unless_explicitly_overridden() {
        use gp_sim::SweepCandidate;
        use gp_traffic::{LiveTrafficSource, LiveWindowConfig};
        use serde_json::json;

        let records = SyntheticTraceGenerator::generate(&SyntheticWorkloadConfig {
            num_requests: 5,
            ..Default::default()
        })
        .unwrap();
        let source = Arc::new(
            LiveTrafficSource::new(
                "timing-test",
                LiveWindowConfig {
                    max_records: records.len(),
                    window_duration_ms: None,
                },
            )
            .unwrap(),
        );
        source.ingest_batch(records);
        let ctx = Arc::new(
            PlannerSessionContext::new(
                test_inventory(),
                test_sla(),
                source,
                None,
                SqlQueryGuard::default(),
                SimulationConfig {
                    timing_backend: TimingBackendConfig::Fixed {
                        prefill_ms: 10.0,
                        decode_ms: 20.0,
                    },
                    ..Default::default()
                },
            )
            .await
            .unwrap(),
        );
        let registry = default_planner_registry(ctx, None);
        let plan = simple_plan();
        let fixed: SimulationResult = serde_json::from_value(
            registry
                .call("simulate_fleet_plan", json!({"plan": plan}))
                .await
                .unwrap(),
        )
        .unwrap();
        let polynomial: SimulationResult = serde_json::from_value(
            registry
                .call(
                    "simulate_fleet_plan",
                    json!({"plan": plan, "config": {"timing_backend": {"kind": "polynomial"}}}),
                )
                .await
                .unwrap(),
        )
        .unwrap();
        assert_ne!(fixed.scorecard.ttft, polynomial.scorecard.ttft);

        let candidates = [SweepCandidate {
            candidate_id: "candidate".to_owned(),
            label: None,
            plan,
        }];
        for (config, expected) in [
            (json!({"sim_config": {"enable_spillover": false}}), fixed),
            (
                json!({"sim_config": {"timing_backend": {"kind": "polynomial"}}}),
                polynomial,
            ),
        ] {
            let sweep: SweepSummary = serde_json::from_value(
                registry
                    .call(
                        "sweep_pool_configs",
                        json!({"candidates": candidates, "config": config}),
                    )
                    .await
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(
                sweep.results[0].scorecard.as_ref().unwrap().ttft,
                expected.scorecard.ttft
            );
        }
    }

    #[tokio::test]
    async fn all_nine_tools_execute_clamp_window_and_record_trajectory() {
        let dir = tempdir().unwrap();
        let parquet_path = dir.path().join("trace.parquet");
        let traj_path = dir.path().join("trajectory.jsonl");

        let cfg = SyntheticWorkloadConfig {
            seed: 17,
            num_requests: 120,
            duration_secs: 60,
            ..Default::default()
        };
        let all_records = SyntheticTraceGenerator::generate_parquet(&cfg, &parquet_path).unwrap();
        let split_ts = cfg.start_timestamp_ms + 30_000;
        let train_window = TimeWindow::new(Some(cfg.start_timestamp_ms), Some(split_ts));
        let expected_train_count = all_records
            .iter()
            .filter(|r| train_window.contains(r.timestamp_ms))
            .count();

        let source = Arc::new(ParquetTrafficSource::new(&parquet_path));
        let ctx = Arc::new(
            PlannerSessionContext::new(
                test_inventory(),
                test_sla(),
                source,
                Some(train_window),
                SqlQueryGuard::default(),
                SimulationConfig::default(),
            )
            .await
            .unwrap(),
        );
        let logger = Arc::new(
            TrajectoryLogger::with_file("run-test-01", "rust_unit_test", &traj_path).unwrap(),
        );
        let registry = default_planner_registry(Arc::clone(&ctx), Some(Arc::clone(&logger)));

        // Deterministic 9-tool catalog.
        assert_eq!(registry.len(), 9);
        let names = registry.names();
        let expected_names: Vec<String> = ALL_PLANNER_TOOL_NAMES
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        assert_eq!(names, expected_names);

        // 1. describe_environment
        let env_out: DescribeEnvironmentOutput = serde_json::from_value(
            registry
                .call("describe_environment", serde_json::json!({}))
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(env_out.active_window, Some(train_window));
        assert_eq!(env_out.traffic_table_name, "traffic");
        assert!(!env_out.traffic_table_columns.is_empty());

        // 2. query_traffic_sql — verifies hard train-window isolation in SQL!
        let sql_out: SqlQueryResult = serde_json::from_value(
            registry
                .call(
                    "query_traffic_sql",
                    serde_json::json!({
                        "sql": "SELECT COUNT(*) AS n, MAX(timestamp_ms) AS max_ts FROM traffic"
                    }),
                )
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            sql_out.rows[0][0],
            serde_json::json!(expected_train_count as i64)
        );
        let max_ts = sql_out.rows[0][1].as_i64().unwrap() as u64;
        assert!(
            max_ts <= split_ts,
            "SQL saw timestamp {max_ts} beyond train split {split_ts}"
        );

        // 3. profile_traffic — caller requesting a wider window still gets clamped!
        let prof_out: TrafficProfile = serde_json::from_value(
            registry
                .call(
                    "profile_traffic",
                    serde_json::json!({
                        "window": {
                            "start_ms": cfg.start_timestamp_ms,
                            "end_ms": cfg.start_timestamp_ms + 999_999
                        }
                    }),
                )
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(prof_out.total_requests as usize, expected_train_count);

        // 4. generate_pool_grid
        let grid_out: GeneratePoolGridOutput = serde_json::from_value(
            registry
                .call(
                    "generate_pool_grid",
                    serde_json::to_value(GeneratePoolGridInput {
                        grid: PoolGridSpec {
                            model: "meta-llama/Llama-3.3-70B-Instruct".to_owned(),
                            backend: ServingBackend::Vllm,
                            virtual_pool_id: VirtualPoolId::new("grid-pool").unwrap(),
                            region: None,
                            tp_sizes: vec![4],
                            pp_sizes: vec![1],
                            dp_sizes: vec![1],
                            precisions: vec!["fp8".to_owned()],
                            max_num_batched_tokens: vec![8_192],
                            include_disaggregated: true,
                        },
                    })
                    .unwrap(),
                )
                .await
                .unwrap(),
        )
        .unwrap();
        assert!(grid_out.candidate_count >= 2);

        // 5. validate_fleet_plan
        let plan = simple_plan();
        let val_out: ValidateFleetPlanOutput = serde_json::from_value(
            registry
                .call(
                    "validate_fleet_plan",
                    serde_json::to_value(ValidateFleetPlanInput { plan: plan.clone() }).unwrap(),
                )
                .await
                .unwrap(),
        )
        .unwrap();
        assert!(val_out.valid);

        // 6. audit_routing_policy
        let audit_out: AuditRoutingPolicyOutput = serde_json::from_value(
            registry
                .call(
                    "audit_routing_policy",
                    serde_json::to_value(AuditRoutingPolicyInput {
                        plan: plan.clone(),
                        window: None,
                        enable_spillover: true,
                    })
                    .unwrap(),
                )
                .await
                .unwrap(),
        )
        .unwrap();
        assert!(audit_out.passed);
        assert_eq!(audit_out.arrival_time_purity_mismatches, 0);
        assert_eq!(
            audit_out.evaluation.audit.total_requests as usize,
            expected_train_count
        );

        // 7. simulate_fleet_plan
        let sim_out: SimulationResult = serde_json::from_value(
            registry
                .call(
                    "simulate_fleet_plan",
                    serde_json::to_value(SimulateFleetPlanInput {
                        plan: plan.clone(),
                        window: None,
                        config: None,
                    })
                    .unwrap(),
                )
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            sim_out.scorecard.total_requests as usize,
            expected_train_count
        );

        // 8. sweep_pool_configs
        let sweep_out: SweepSummary = serde_json::from_value(
            registry
                .call(
                    "sweep_pool_configs",
                    serde_json::to_value(SweepPoolConfigsInput {
                        candidates: grid_out.candidates.into_iter().take(2).collect(),
                        window: None,
                        config: Default::default(),
                    })
                    .unwrap(),
                )
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(sweep_out.valid_candidates, 2);

        // 9. submit_fleet_plan
        let sub_out: SubmitFleetPlanOutput = serde_json::from_value(
            registry
                .call(
                    "submit_fleet_plan",
                    serde_json::to_value(SubmitFleetPlanInput {
                        plan: plan.clone(),
                        notes: Some("Unit test submission".to_owned()),
                    })
                    .unwrap(),
                )
                .await
                .unwrap(),
        )
        .unwrap();
        assert!(sub_out.accepted);
        assert_eq!(sub_out.leakage_violations, 0);
        assert!(ctx.submitted().is_some());

        // Trajectory JSONL round-trip & summary check.
        let disk_events = TrajectoryLogger::read_jsonl(&traj_path).unwrap();
        assert_eq!(disk_events.len(), 9);
        assert!(disk_events.iter().all(|e| e.ok));
        let summary = logger.summary();
        assert_eq!(summary.total_steps, 9);
        assert_eq!(summary.succeeded_steps, 9);
        assert_eq!(summary.failed_steps, 0);
        assert!(summary.best_scorecard.is_some());
    }
}
