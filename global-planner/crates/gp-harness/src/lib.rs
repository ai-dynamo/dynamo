// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `gp-harness` — Dual agent harnesses (`ClaudeCodeHarness` in strict-MCP and
//! open modes + `RustAgentHarness` with `OpenAiCompatibleClient` and built-in
//! offline `HeuristicPlannerClient`) and rolling-window out-of-sample evaluator.

pub mod claude_code;
pub mod error;
pub mod eval;
pub mod presets;
pub mod rust_agent;

pub use claude_code::{
    ClaudeCodeConfig, ClaudeCodeHarness, ClaudeCodeMode, ClaudeCodeRunResult, CommandOutput,
    CommandRunner, CommandSpec, STRICT_DISALLOWED_BUILTIN_TOOLS, TokioCommandRunner,
};
pub use error::HarnessError;
pub use eval::{
    AggregateEvalMetrics, FoldEvalResult, RollingEvalConfig, RollingEvalReport,
    RollingWindowEvaluator, ScorecardDelta,
};
pub use presets::{
    build_naive_baseline_plan, default_heterogeneous_inventory, default_multi_tier_sla,
    planner_system_prompt,
};
pub use rust_agent::{
    ChatMessage, ChatRole, HeuristicPlannerClient, LlmClient, LlmResponse, LlmToolDefinition,
    OpenAiCompatibleClient, RustAgentConfig, RustAgentHarness, RustAgentRunResult, ToolCallRequest,
};

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use gp_sim::SimulationConfig;
    use gp_tools::{
        ALL_PLANNER_TOOL_NAMES, PlannerSessionContext, TrajectoryLogger, default_planner_registry,
    };
    use gp_traffic::{
        LiveTrafficSource, LiveWindowConfig, SqlQueryGuard, SyntheticTraceGenerator,
        SyntheticWorkloadConfig, TimeWindow, TrafficSource,
    };
    use schemars::schema_for;
    use serde_json::json;

    use super::*;

    struct MockCommandRunner {
        captured: Arc<Mutex<Vec<CommandSpec>>>,
        response: CommandOutput,
    }

    #[async_trait]
    impl CommandRunner for MockCommandRunner {
        async fn run(&self, spec: &CommandSpec) -> Result<CommandOutput, HarnessError> {
            self.captured.lock().expect("lock").push(spec.clone());
            Ok(self.response.clone())
        }
    }

    #[tokio::test]
    async fn claude_code_harness_strict_mcp_vs_open_mode() {
        let dir = tempfile::tempdir().expect("tempdir");
        let captured = Arc::new(Mutex::new(Vec::new()));
        let runner = MockCommandRunner {
            captured: Arc::clone(&captured),
            response: CommandOutput {
                exit_code: 0,
                stdout: json!({"status": "ok", "result": "plan submitted"}).to_string(),
                stderr: String::new(),
            },
        };
        let harness = ClaudeCodeHarness::new(runner);

        // 1. StrictMcp mode
        let strict_cfg = ClaudeCodeConfig {
            claude_bin: "claude".to_owned(),
            gp_mcp_bin: "/usr/local/bin/gp-mcp".to_owned(),
            mode: ClaudeCodeMode::StrictMcp,
            model: Some("claude-sonnet-4-5".to_owned()),
            max_turns: 16,
            inventory_path: Some(PathBuf::from("/tmp/inv.json")),
            sla_path: Some(PathBuf::from("/tmp/sla.json")),
            traffic_path: Some(PathBuf::from("/tmp/traffic.parquet")),
            timing_mode: Some("hybrid".to_owned()),
            synthetic_seed: None,
            trajectory_path: Some(dir.path().join("claude-strict.trajectory.jsonl")),
            window: Some(TimeWindow::new(Some(1_000), Some(50_000))),
            work_dir: dir.path().join("strict"),
            extra_args: vec![],
        };

        let strict_res = harness
            .run(&strict_cfg, "Design an optimal FleetPlan")
            .await
            .expect("strict run");
        assert_eq!(strict_res.mode, ClaudeCodeMode::StrictMcp);
        assert!(strict_res.mcp_config_path.exists());
        assert_eq!(
            strict_res.mcp_config_json["mcpServers"]["gp"]["command"],
            "/usr/local/bin/gp-mcp"
        );
        let mcp_args = strict_res.mcp_config_json["mcpServers"]["gp"]["args"]
            .as_array()
            .expect("args array");
        assert!(mcp_args.iter().any(|v| v == "--window-start-ms"));
        assert!(mcp_args.iter().any(|v| v == "--window-end-ms"));
        assert!(
            mcp_args
                .windows(2)
                .any(|args| args[0] == "--timing-mode" && args[1] == "hybrid")
        );

        let args = &strict_res.command_spec.args;
        assert!(args.contains(&"--strict-mcp-config".to_owned()));
        assert!(args.contains(&"--disallowedTools".to_owned()));
        let allowed_idx = args
            .iter()
            .position(|a| a == "--allowedTools")
            .expect("allowedTools flag");
        let allowed_val = &args[allowed_idx + 1];
        for tool in ALL_PLANNER_TOOL_NAMES {
            assert!(
                allowed_val.contains(&format!("mcp__gp__{tool}")),
                "missing allowed tool {tool}"
            );
        }
        let disallowed_idx = args
            .iter()
            .position(|a| a == "--disallowedTools")
            .expect("disallowedTools flag");
        assert!(args[disallowed_idx + 1].contains("Bash"));

        // 2. Open mode
        let mut open_cfg = strict_cfg;
        open_cfg.mode = ClaudeCodeMode::Open;
        open_cfg.work_dir = dir.path().join("open");
        let open_res = harness
            .run(&open_cfg, "Design an optimal FleetPlan")
            .await
            .expect("open run");
        assert_eq!(open_res.mode, ClaudeCodeMode::Open);
        assert!(
            !open_res
                .command_spec
                .args
                .contains(&"--strict-mcp-config".to_owned())
        );
        assert!(
            !open_res
                .command_spec
                .args
                .contains(&"--disallowedTools".to_owned())
        );
        assert!(open_res.parsed_output.is_some());
        assert_eq!(captured.lock().expect("lock").len(), 2);
    }

    #[tokio::test]
    async fn offline_rust_agent_harness_and_rolling_window_eval() {
        let dir = tempfile::tempdir().expect("tempdir");
        let inventory = default_heterogeneous_inventory();
        let sla = default_multi_tier_sla();

        // Synthetic drifting multi-regime workload across 240 seconds.
        let trace_cfg = SyntheticWorkloadConfig {
            seed: 42,
            num_requests: 360,
            duration_secs: 240,
            regime_drift_strength: 0.75,
            ..Default::default()
        };
        let records = SyntheticTraceGenerator::generate(&trace_cfg).expect("generate trace");
        let live = LiveTrafficSource::new(
            "synthetic-drifting",
            LiveWindowConfig {
                max_records: records.len().max(1),
                window_duration_ms: None,
            },
        )
        .expect("live source");
        live.ingest_batch(records);
        let source: Arc<dyn TrafficSource> = Arc::new(live);

        // Direct single-window RustAgentHarness test with trajectory logging.
        let single_traj = dir.path().join("single-run.trajectory.jsonl");
        let ctx = Arc::new(
            PlannerSessionContext::new(
                inventory.clone(),
                sla.clone(),
                Arc::clone(&source),
                None,
                SqlQueryGuard::default(),
                SimulationConfig::default(),
            )
            .await
            .expect("ctx"),
        );
        let logger = Arc::new(
            TrajectoryLogger::with_file("single-offline", "rust_agent", &single_traj)
                .expect("logger"),
        );
        let registry = default_planner_registry(Arc::clone(&ctx), Some(logger));
        let harness = RustAgentHarness::new(HeuristicPlannerClient::default());
        let run_res = harness
            .run(&ctx, &registry, &RustAgentConfig::default())
            .await
            .expect("offline agent run");
        assert!(run_res.turns_executed >= 7);
        assert_eq!(run_res.submitted_plan.leakage_violations, 0);
        assert_eq!(
            run_res.submitted_plan.simulation.scorecard.total_requests,
            360
        );

        let traj_events = TrajectoryLogger::read_jsonl(&single_traj).expect("read traj");
        assert!(
            traj_events
                .iter()
                .any(|e| e.tool_name == "describe_environment")
        );
        assert!(traj_events.iter().any(|e| e.tool_name == "profile_traffic"));
        assert!(
            traj_events
                .iter()
                .any(|e| e.tool_name == "sweep_pool_configs")
        );
        assert!(
            traj_events
                .iter()
                .any(|e| e.tool_name == "submit_fleet_plan")
        );

        // Multi-fold rolling-window evaluation proving zero test-window leakage.
        let eval_cfg = RollingEvalConfig {
            num_folds: 2,
            trajectory_dir: Some(dir.path().join("folds")),
            ..Default::default()
        };
        let evaluator = RollingWindowEvaluator;
        let report = evaluator
            .evaluate(
                "rust_agent:heuristic",
                HeuristicPlannerClient::default(),
                &inventory,
                &sla,
                Arc::clone(&source),
                &eval_cfg,
            )
            .await
            .expect("rolling eval");

        assert_eq!(report.folds.len(), 2);
        assert!(report.aggregate.all_folds_arrival_time_pure);
        assert!(report.aggregate.zero_test_window_leakage);

        for fold in &report.folds {
            assert!(
                fold.train_window.end_ms < fold.test_window.start_ms,
                "train window must end strictly before test window starts"
            );
            assert!(fold.train_request_count > 0);
            assert!(fold.test_request_count > 0);
            // Verify agent's in-session simulation only ever saw train_request_count rows!
            assert_eq!(
                fold.train_scorecard.total_requests, fold.train_request_count as u64,
                "agent session must be strictly isolated to train_window"
            );
            assert_eq!(
                fold.test_agent_scorecard.total_requests,
                fold.test_request_count as u64
            );
            assert_eq!(
                fold.test_baseline_scorecard.total_requests,
                fold.test_request_count as u64
            );
            assert!(fold.arrival_time_pure);
            let tp = fold.trajectory_path.as_ref().expect("fold traj path");
            assert!(tp.exists());
        }

        // Verify RollingEvalReport schema exposes zero goodput/GPU properties.
        let schema_val = serde_json::to_value(schema_for!(RollingEvalReport)).expect("schema json");
        let prop_names = collect_property_names(&schema_val);
        assert!(
            !prop_names
                .iter()
                .any(|p| p.to_ascii_lowercase().contains("goodput")),
            "RollingEvalReport schema must never expose goodput/GPU properties: {prop_names:?}"
        );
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
