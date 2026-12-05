// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rolling-window train/test out-of-sample evaluator with strict train-window
//! isolation (zero test-window leakage into planner tools).
//!
//! All reported metrics are strictly open-source and engine-neutral:
//! Throughput (req/s, output tok/s, total tok/s), Goodrate, TTFT P90/P95, and
//! TPOT P90/P95 — never goodput/GPU.

use std::path::PathBuf;
use std::sync::Arc;

use gp_schema::{FleetInventory, FleetPlan, Scorecard, SlaSpec};
use gp_sim::{FleetSimulator, HardwareCatalog, RoutingEvaluator, SimulationConfig};
use gp_tools::{
    PlannerSessionContext, TrajectoryLogger, TrajectorySummary, default_planner_registry,
};
use gp_traffic::{SqlQueryGuard, TimeWindow, TrafficSource};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::HarnessError;
use crate::presets::build_naive_baseline_plan;
use crate::rust_agent::{LlmClient, RustAgentConfig, RustAgentHarness};

/// Configuration for [`RollingWindowEvaluator`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RollingEvalConfig {
    /// Number of sequential `(train_window, test_window)` folds to evaluate.
    #[serde(default = "default_num_folds")]
    pub num_folds: usize,
    /// Explicit train window duration in milliseconds. When `None`, derived
    /// automatically from the traffic time span and `num_folds`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_window_ms: Option<u64>,
    /// Explicit test window duration in milliseconds. When `None`, derived
    /// automatically from the traffic time span and `num_folds`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_window_ms: Option<u64>,
    /// Explicit step between consecutive fold starts in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_ms: Option<u64>,
    /// Optional directory where per-fold `fold_<idx>.trajectory.jsonl` files
    /// are written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trajectory_dir: Option<PathBuf>,
    #[serde(default)]
    pub agent_config: RustAgentConfig,
    #[serde(default)]
    pub sim_config: SimulationConfig,
}

fn default_num_folds() -> usize {
    2
}

impl Default for RollingEvalConfig {
    fn default() -> Self {
        Self {
            num_folds: default_num_folds(),
            train_window_ms: None,
            test_window_ms: None,
            step_ms: None,
            trajectory_dir: None,
            agent_config: RustAgentConfig::default(),
            sim_config: SimulationConfig::default(),
        }
    }
}

/// Compact out-of-sample metric comparison (agent minus naive baseline).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ScorecardDelta {
    /// Agent goodrate minus baseline goodrate (positive is better).
    pub goodrate_delta: f64,
    /// Agent throughput (req/s) minus baseline throughput (positive is better).
    pub throughput_rps_delta: f64,
    /// Agent output tok/s minus baseline output tok/s (positive is better).
    pub output_toks_per_sec_delta: f64,
    /// Agent TTFT P90 minus baseline TTFT P90 in ms (negative is better).
    pub ttft_p90_ms_delta: f64,
    /// Agent TTFT P95 minus baseline TTFT P95 in ms (negative is better).
    pub ttft_p95_ms_delta: f64,
    /// Agent TPOT P90 minus baseline TPOT P90 in ms (negative is better).
    pub tpot_p90_ms_delta: f64,
    /// Agent TPOT P95 minus baseline TPOT P95 in ms (negative is better).
    pub tpot_p95_ms_delta: f64,
}

impl ScorecardDelta {
    pub fn between(agent: &Scorecard, baseline: &Scorecard) -> Self {
        Self {
            goodrate_delta: agent.goodrate - baseline.goodrate,
            throughput_rps_delta: agent.throughput.requests_per_sec
                - baseline.throughput.requests_per_sec,
            output_toks_per_sec_delta: agent.throughput.output_tokens_per_sec
                - baseline.throughput.output_tokens_per_sec,
            ttft_p90_ms_delta: agent.ttft.p90_ms - baseline.ttft.p90_ms,
            ttft_p95_ms_delta: agent.ttft.p95_ms - baseline.ttft.p95_ms,
            tpot_p90_ms_delta: agent.tpot.p90_ms - baseline.tpot.p90_ms,
            tpot_p95_ms_delta: agent.tpot.p95_ms - baseline.tpot.p95_ms,
        }
    }
}

/// Evaluation results for one rolling `(train_window, test_window)` fold.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FoldEvalResult {
    pub fold_index: usize,
    pub train_window: TimeWindow,
    pub test_window: TimeWindow,
    pub train_request_count: usize,
    pub test_request_count: usize,
    pub submitted_plan: FleetPlan,
    pub baseline_plan_id: String,
    pub train_scorecard: Scorecard,
    pub test_agent_scorecard: Scorecard,
    pub test_baseline_scorecard: Scorecard,
    pub test_delta_vs_baseline: ScorecardDelta,
    pub arrival_time_pure: bool,
    pub turns_executed: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trajectory_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trajectory_summary: Option<TrajectorySummary>,
}

/// Aggregate out-of-sample summary across all rolling folds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AggregateEvalMetrics {
    pub mean_agent_goodrate: f64,
    pub mean_baseline_goodrate: f64,
    pub mean_goodrate_delta: f64,
    pub mean_agent_throughput_rps: f64,
    pub mean_baseline_throughput_rps: f64,
    pub mean_agent_ttft_p90_ms: f64,
    pub mean_baseline_ttft_p90_ms: f64,
    pub mean_agent_ttft_p95_ms: f64,
    pub mean_baseline_ttft_p95_ms: f64,
    pub mean_agent_tpot_p90_ms: f64,
    pub mean_baseline_tpot_p90_ms: f64,
    pub mean_agent_tpot_p95_ms: f64,
    pub mean_baseline_tpot_p95_ms: f64,
    pub all_folds_arrival_time_pure: bool,
    pub zero_test_window_leakage: bool,
}

/// Complete rolling-window evaluation report (serializable + `JsonSchema`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RollingEvalReport {
    pub harness_mode: String,
    pub inventory: FleetInventory,
    pub sla: SlaSpec,
    pub total_source_requests: usize,
    pub folds: Vec<FoldEvalResult>,
    pub aggregate: AggregateEvalMetrics,
}

/// Rolling-window train/test evaluator ensuring strict train-window isolation.
#[derive(Default)]
pub struct RollingWindowEvaluator;

impl RollingWindowEvaluator {
    pub fn new() -> Self {
        Self
    }

    /// Computes strictly disjoint inclusive `(train_window, test_window)` folds
    /// obeying `train_window.end_ms < test_window.start_ms`.
    pub fn compute_folds(
        min_ts_ms: u64,
        max_ts_ms: u64,
        config: &RollingEvalConfig,
    ) -> Result<Vec<(TimeWindow, TimeWindow)>, HarnessError> {
        if config.num_folds == 0 {
            return Err(HarnessError::InvalidConfig(
                "num_folds must be >= 1".to_owned(),
            ));
        }
        let span_ms = max_ts_ms.saturating_sub(min_ts_ms).max(1);
        let default_unit = (span_ms / (config.num_folds as u64 + 2)).max(1);
        let train_ms = config.train_window_ms.unwrap_or(default_unit * 2);
        let test_ms = config.test_window_ms.unwrap_or(default_unit);
        let step_ms = config.step_ms.unwrap_or(test_ms);

        if train_ms == 0 || test_ms == 0 || step_ms == 0 {
            return Err(HarnessError::InvalidConfig(
                "train_window_ms, test_window_ms, and step_ms must be >= 1".to_owned(),
            ));
        }

        let mut folds = Vec::with_capacity(config.num_folds);
        for i in 0..config.num_folds {
            let start = min_ts_ms.saturating_add((i as u64).saturating_mul(step_ms));
            let train_end = start.saturating_add(train_ms);
            let test_start = train_end.saturating_add(1);
            if test_start > max_ts_ms {
                break;
            }
            let test_end = test_start.saturating_add(test_ms).min(max_ts_ms);
            folds.push((
                TimeWindow::new(Some(start), Some(train_end)),
                TimeWindow::new(Some(test_start), Some(test_end)),
            ));
        }

        if folds.is_empty() {
            return Err(HarnessError::InvalidConfig(
                "traffic time span is too short for the requested rolling-window fold sizes"
                    .to_owned(),
            ));
        }
        Ok(folds)
    }

    /// Runs the agent across all rolling `(train_window, test_window)` folds and
    /// evaluates every submitted [`FleetPlan`] out-of-sample against the naive
    /// baseline on `test_window`.
    pub async fn evaluate<C: LlmClient>(
        &self,
        harness_mode: impl Into<String>,
        client: C,
        inventory: &FleetInventory,
        sla: &SlaSpec,
        source: Arc<dyn TrafficSource>,
        config: &RollingEvalConfig,
    ) -> Result<RollingEvalReport, HarnessError> {
        inventory.validate()?;
        sla.validate()?;

        let all_records = source.load_records(None).await?;
        if all_records.len() < 4 {
            return Err(HarnessError::InvalidConfig(format!(
                "expected at least 4 traffic records, got {}",
                all_records.len()
            )));
        }

        let min_ts = all_records
            .iter()
            .map(|r| r.timestamp_ms)
            .min()
            .expect("non-empty");
        let max_ts = all_records
            .iter()
            .map(|r| r.timestamp_ms)
            .max()
            .expect("non-empty");
        let primary_model = all_records[0].model.clone();
        let baseline_plan = build_naive_baseline_plan(inventory, &primary_model);
        baseline_plan.validate_with_sla(inventory, sla)?;

        let fold_windows = Self::compute_folds(min_ts, max_ts, config)?;
        let harness_mode = harness_mode.into();
        let agent = RustAgentHarness::new(client);
        let simulator = FleetSimulator::new(config.sim_config.clone());
        let catalog = HardwareCatalog::default();

        let mut folds = Vec::with_capacity(fold_windows.len());
        let mut zero_leakage = true;

        for (idx, (train_win, test_win)) in fold_windows.into_iter().enumerate() {
            if train_win.end_ms >= test_win.start_ms {
                zero_leakage = false;
            }

            let train_count = source.load_records(Some(train_win)).await?.len();
            let test_records = source.load_records(Some(test_win)).await?;
            if train_count == 0 || test_records.is_empty() {
                continue;
            }

            // Strictly clamp the agent's PlannerSessionContext to train_win!
            let ctx = Arc::new(
                PlannerSessionContext::new(
                    inventory.clone(),
                    sla.clone(),
                    Arc::clone(&source),
                    Some(train_win),
                    SqlQueryGuard::default(),
                    config.sim_config.clone(),
                )
                .await?,
            );

            let trajectory_path = config
                .trajectory_dir
                .as_ref()
                .map(|dir| dir.join(format!("fold_{idx}.trajectory.jsonl")));
            let logger = match &trajectory_path {
                Some(path) => Arc::new(TrajectoryLogger::with_file(
                    format!("rolling-fold-{idx}"),
                    harness_mode.clone(),
                    path,
                )?),
                None => Arc::new(TrajectoryLogger::in_memory(
                    format!("rolling-fold-{idx}"),
                    harness_mode.clone(),
                )),
            };
            let registry = default_planner_registry(Arc::clone(&ctx), Some(logger));

            let run_res = agent.run(&ctx, &registry, &config.agent_config).await?;
            let submitted_plan = run_res.submitted_plan.plan.clone();
            let train_scorecard = run_res.submitted_plan.simulation.scorecard.clone();

            let purity_violations = RoutingEvaluator::audit_arrival_time_purity(
                &submitted_plan,
                &test_records,
                &catalog,
                true,
            )?;
            let test_agent_sim =
                simulator.simulate(&submitted_plan, inventory, sla, &test_records)?;
            let test_base_sim =
                simulator.simulate(&baseline_plan, inventory, sla, &test_records)?;

            let delta =
                ScorecardDelta::between(&test_agent_sim.scorecard, &test_base_sim.scorecard);

            folds.push(FoldEvalResult {
                fold_index: idx,
                train_window: train_win,
                test_window: test_win,
                train_request_count: train_count,
                test_request_count: test_records.len(),
                submitted_plan,
                baseline_plan_id: baseline_plan.plan_id.clone(),
                train_scorecard,
                test_agent_scorecard: test_agent_sim.scorecard,
                test_baseline_scorecard: test_base_sim.scorecard,
                test_delta_vs_baseline: delta,
                arrival_time_pure: purity_violations == 0,
                turns_executed: run_res.turns_executed,
                trajectory_path,
                trajectory_summary: run_res.trajectory_summary,
            });
        }

        if folds.is_empty() {
            return Err(HarnessError::InvalidConfig(
                "no folds contained both non-empty train and test traffic".to_owned(),
            ));
        }

        let n = folds.len() as f64;
        let mean = |f: fn(&FoldEvalResult) -> f64| -> f64 { folds.iter().map(f).sum::<f64>() / n };

        let aggregate = AggregateEvalMetrics {
            mean_agent_goodrate: mean(|r| r.test_agent_scorecard.goodrate),
            mean_baseline_goodrate: mean(|r| r.test_baseline_scorecard.goodrate),
            mean_goodrate_delta: mean(|r| r.test_delta_vs_baseline.goodrate_delta),
            mean_agent_throughput_rps: mean(|r| r.test_agent_scorecard.throughput.requests_per_sec),
            mean_baseline_throughput_rps: mean(|r| {
                r.test_baseline_scorecard.throughput.requests_per_sec
            }),
            mean_agent_ttft_p90_ms: mean(|r| r.test_agent_scorecard.ttft.p90_ms),
            mean_baseline_ttft_p90_ms: mean(|r| r.test_baseline_scorecard.ttft.p90_ms),
            mean_agent_ttft_p95_ms: mean(|r| r.test_agent_scorecard.ttft.p95_ms),
            mean_baseline_ttft_p95_ms: mean(|r| r.test_baseline_scorecard.ttft.p95_ms),
            mean_agent_tpot_p90_ms: mean(|r| r.test_agent_scorecard.tpot.p90_ms),
            mean_baseline_tpot_p90_ms: mean(|r| r.test_baseline_scorecard.tpot.p90_ms),
            mean_agent_tpot_p95_ms: mean(|r| r.test_agent_scorecard.tpot.p95_ms),
            mean_baseline_tpot_p95_ms: mean(|r| r.test_baseline_scorecard.tpot.p95_ms),
            all_folds_arrival_time_pure: folds.iter().all(|r| r.arrival_time_pure),
            zero_test_window_leakage: zero_leakage,
        };

        Ok(RollingEvalReport {
            harness_mode,
            inventory: inventory.clone(),
            sla: sla.clone(),
            total_source_requests: all_records.len(),
            folds,
            aggregate,
        })
    }
}
