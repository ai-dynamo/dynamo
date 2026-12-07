// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic suite of 9 planner tools over `gp-schema`, `gp-traffic`, and `gp-sim`.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use chrono::Utc;
use gp_schema::{
    FleetInventory, FleetPlan, InventoryUsage, RoutingPolicyDocument, Scorecard, SlaSpec,
    json_schema_for,
};
use gp_sim::{
    ConfigSweeper, FleetSimulator, PoolGridSpec, RoutingEvaluation, RoutingEvaluator,
    SimulationConfig, SimulationResult, SweepCandidate, SweepConfig, SweepSummary,
};
use gp_traffic::{
    SqlQueryResult, TimeWindow, TrafficProfile, TrafficProfiler, TrafficProfilerConfig,
    traffic_arrow_schema,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::context::{PlannerSessionContext, SubmittedPlanRecord};
use crate::error::ToolError;
use crate::registry::{Tool, ToolRegistry};
use crate::trajectory::TrajectoryLogger;

/// Canonical names of all 9 deterministic planner tools.
pub const ALL_PLANNER_TOOL_NAMES: &[&str] = &[
    "audit_routing_policy",
    "describe_environment",
    "generate_pool_grid",
    "profile_traffic",
    "query_traffic_sql",
    "simulate_fleet_plan",
    "submit_fleet_plan",
    "sweep_pool_configs",
    "validate_fleet_plan",
];

/// Registers all 9 deterministic planner tools onto a [`ToolRegistry`].
pub fn default_planner_registry(
    ctx: Arc<PlannerSessionContext>,
    logger: Option<Arc<TrajectoryLogger>>,
) -> ToolRegistry {
    let mut reg = ToolRegistry::new(logger);
    reg.register(DescribeEnvironmentTool(Arc::clone(&ctx)))
        .register(QueryTrafficSqlTool(Arc::clone(&ctx)))
        .register(ProfileTrafficTool(Arc::clone(&ctx)))
        .register(GeneratePoolGridTool(Arc::clone(&ctx)))
        .register(ValidateFleetPlanTool(Arc::clone(&ctx)))
        .register(AuditRoutingPolicyTool(Arc::clone(&ctx)))
        .register(SimulateFleetPlanTool(Arc::clone(&ctx)))
        .register(SweepPoolConfigsTool(Arc::clone(&ctx)))
        .register(SubmitFleetPlanTool(ctx));
    reg
}

fn parse_input<T: for<'de> Deserialize<'de>>(
    tool: &str,
    value: serde_json::Value,
) -> Result<T, ToolError> {
    let normalized = if value.is_null() {
        serde_json::json!({})
    } else {
        value
    };
    serde_json::from_value(normalized).map_err(|e| ToolError::InvalidInput {
        tool: tool.to_owned(),
        reason: e.to_string(),
    })
}

// ============================================================================
// 1. describe_environment
// ============================================================================

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DescribeEnvironmentInput {}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TableColumnSummary {
    pub name: String,
    pub data_type: String,
    pub nullable: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DescribeEnvironmentOutput {
    /// Fixed GPU fleet inventory (`skus[*].count` is TOTAL GPU count, NOT node count).
    pub inventory: FleetInventory,
    /// Total available GPUs across the entire fleet.
    pub total_gpus: u64,
    /// Explicit total GPU budget per SKU (`sku -> total_gpus`), summing all regions.
    pub total_gpus_by_sku: BTreeMap<String, u64>,
    pub sla: SlaSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_window: Option<TimeWindow>,
    pub traffic_source_name: String,
    pub traffic_table_name: String,
    pub traffic_table_columns: Vec<TableColumnSummary>,
    pub hard_constraints: Vec<String>,
}

pub struct DescribeEnvironmentTool(pub Arc<PlannerSessionContext>);

#[async_trait]
impl Tool for DescribeEnvironmentTool {
    fn name(&self) -> &'static str {
        "describe_environment"
    }

    fn description(&self) -> &'static str {
        "Returns the fixed GPU FleetInventory, SlaSpec, active traffic TimeWindow, SQL traffic table schema, and hard planning constraints."
    }

    fn input_schema(&self) -> serde_json::Value {
        json_schema_for::<DescribeEnvironmentInput>()
    }

    fn output_schema(&self) -> serde_json::Value {
        json_schema_for::<DescribeEnvironmentOutput>()
    }

    async fn execute(&self, input: serde_json::Value) -> Result<serde_json::Value, ToolError> {
        let _: DescribeEnvironmentInput = parse_input(self.name(), input)?;
        let schema = traffic_arrow_schema();
        let columns = schema
            .fields()
            .iter()
            .map(|f| TableColumnSummary {
                name: f.name().clone(),
                data_type: format!("{}", f.data_type()),
                nullable: f.is_nullable(),
            })
            .collect();

        let mut total_gpus_by_sku = BTreeMap::new();
        for entry in &self.0.inventory.skus {
            *total_gpus_by_sku
                .entry(entry.sku.as_str().to_owned())
                .or_insert(0_u64) += u64::from(entry.count);
        }
        let total_gpus = self.0.inventory.total_gpus();

        let out = DescribeEnvironmentOutput {
            inventory: self.0.inventory.clone(),
            total_gpus,
            total_gpus_by_sku,
            sla: self.0.sla.clone(),
            active_window: self.0.allowed_window(),
            traffic_source_name: self.0.source_name().to_owned(),
            traffic_table_name: self.0.table_name().to_owned(),
            traffic_table_columns: columns,
            hard_constraints: vec![
                "Fixed GPU inventory conservation: inventory.skus[*].count is TOTAL GPUs (not node count — do NOT multiply by gpus_per_node); allocated GPUs per SKU (and region) must not exceed total_gpus_by_sku / FleetInventory.".to_owned(),
                "Arrival-time-only routing: RoutingPolicy predicates may only inspect ArrivalContext observables, never post-generation output_tokens/reasoning_tokens/realized latency.".to_owned(),
                "100% traffic coverage: every request must route to a defined virtual pool or fallback_virtual_pool.".to_owned(),
                "Evaluation metrics: Throughput, Goodrate, TTFT (P90, P95), and TPOT (P90, P95) globally and per SLA tier.".to_owned(),
            ],
        };
        Ok(serde_json::to_value(out)?)
    }
}

// ============================================================================
// 2. query_traffic_sql
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct QueryTrafficSqlInput {
    /// Read-only DataFusion SQL (`SELECT` / `WITH ... SELECT`) over the `traffic` table.
    pub sql: String,
}

pub struct QueryTrafficSqlTool(pub Arc<PlannerSessionContext>);

#[async_trait]
impl Tool for QueryTrafficSqlTool {
    fn name(&self) -> &'static str {
        "query_traffic_sql"
    }

    fn description(&self) -> &'static str {
        "Executes a guarded read-only DataFusion SQL query (SELECT / WITH ... SELECT only) over the active session's traffic table."
    }

    fn input_schema(&self) -> serde_json::Value {
        json_schema_for::<QueryTrafficSqlInput>()
    }

    fn output_schema(&self) -> serde_json::Value {
        json_schema_for::<SqlQueryResult>()
    }

    async fn execute(&self, input: serde_json::Value) -> Result<serde_json::Value, ToolError> {
        let req: QueryTrafficSqlInput = parse_input(self.name(), input)?;
        let result = self.0.sql_engine().query(&req.sql).await?;
        Ok(serde_json::to_value(result)?)
    }
}

// ============================================================================
// 3. profile_traffic
// ============================================================================

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProfileTrafficInput {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<TimeWindow>,
    #[serde(default)]
    pub config: TrafficProfilerConfig,
}

pub struct ProfileTrafficTool(pub Arc<PlannerSessionContext>);

#[async_trait]
impl Tool for ProfileTrafficTool {
    fn name(&self) -> &'static str {
        "profile_traffic"
    }

    fn description(&self) -> &'static str {
        "Profiles traffic rate/burstiness, ISL/OSL/reasoning quantiles, SLA tiers, regions, prefix reuse, org/app skew with recommended org_priors, and JSD drift (clamped to session TimeWindow)."
    }

    fn input_schema(&self) -> serde_json::Value {
        json_schema_for::<ProfileTrafficInput>()
    }

    fn output_schema(&self) -> serde_json::Value {
        json_schema_for::<TrafficProfile>()
    }

    async fn execute(&self, input: serde_json::Value) -> Result<serde_json::Value, ToolError> {
        let req: ProfileTrafficInput = parse_input(self.name(), input)?;
        let records = self.0.load_records(req.window).await?;
        let profile = TrafficProfiler::profile(&records, &req.config)?;
        Ok(serde_json::to_value(profile)?)
    }
}

// ============================================================================
// 4. generate_pool_grid
// ============================================================================

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GeneratePoolGridInput {
    pub grid: PoolGridSpec,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GeneratePoolGridOutput {
    pub candidate_count: usize,
    pub candidates: Vec<SweepCandidate>,
}

pub struct GeneratePoolGridTool(pub Arc<PlannerSessionContext>);

#[async_trait]
impl Tool for GeneratePoolGridTool {
    fn name(&self) -> &'static str {
        "generate_pool_grid"
    }

    fn description(&self) -> &'static str {
        "Generates valid single-pool aggregated and disaggregated candidate FleetPlans across TP/PP/DP/precision/batch settings strictly within the fixed FleetInventory."
    }

    fn input_schema(&self) -> serde_json::Value {
        json_schema_for::<GeneratePoolGridInput>()
    }

    fn output_schema(&self) -> serde_json::Value {
        json_schema_for::<GeneratePoolGridOutput>()
    }

    async fn execute(&self, input: serde_json::Value) -> Result<serde_json::Value, ToolError> {
        let req: GeneratePoolGridInput = parse_input(self.name(), input)?;
        let candidates =
            ConfigSweeper::generate_pool_grid_candidates(&self.0.inventory, &req.grid)?;
        let out = GeneratePoolGridOutput {
            candidate_count: candidates.len(),
            candidates,
        };
        Ok(serde_json::to_value(out)?)
    }
}

// ============================================================================
// 5. validate_fleet_plan
// ============================================================================

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ValidateFleetPlanInput {
    pub plan: FleetPlan,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ValidateFleetPlanOutput {
    pub valid: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inventory_usage: Option<InventoryUsage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing_policy_document: Option<RoutingPolicyDocument>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub errors: Vec<String>,
}

pub struct ValidateFleetPlanTool(pub Arc<PlannerSessionContext>);

#[async_trait]
impl Tool for ValidateFleetPlanTool {
    fn name(&self) -> &'static str {
        "validate_fleet_plan"
    }

    fn description(&self) -> &'static str {
        "Validates a candidate FleetPlan against fixed FleetInventory conservation, SlaSpec tier alignment, arrival-time routing constraints, and compiles RoutingPolicyDocument when virtual_pool_bindings are supplied."
    }

    fn input_schema(&self) -> serde_json::Value {
        json_schema_for::<ValidateFleetPlanInput>()
    }

    fn output_schema(&self) -> serde_json::Value {
        json_schema_for::<ValidateFleetPlanOutput>()
    }

    async fn execute(&self, input: serde_json::Value) -> Result<serde_json::Value, ToolError> {
        let req: ValidateFleetPlanInput = parse_input(self.name(), input)?;
        match req.plan.validate_with_sla(&self.0.inventory, &self.0.sla) {
            Ok(usage) => {
                let (doc, digest) = if req.plan.virtual_pool_bindings.is_empty() {
                    (None, None)
                } else {
                    match req.plan.to_routing_policy_document() {
                        Ok(d) => {
                            let dig = d.digest();
                            (Some(d), Some(dig))
                        }
                        Err(err) => {
                            return Ok(serde_json::to_value(ValidateFleetPlanOutput {
                                valid: false,
                                inventory_usage: Some(usage),
                                routing_policy_document: None,
                                policy_digest: None,
                                errors: vec![err.to_string()],
                            })?);
                        }
                    }
                };
                Ok(serde_json::to_value(ValidateFleetPlanOutput {
                    valid: true,
                    inventory_usage: Some(usage),
                    routing_policy_document: doc,
                    policy_digest: digest,
                    errors: Vec::new(),
                })?)
            }
            Err(err) => Ok(serde_json::to_value(ValidateFleetPlanOutput {
                valid: false,
                inventory_usage: None,
                routing_policy_document: None,
                policy_digest: None,
                errors: vec![err.to_string()],
            })?),
        }
    }
}

// ============================================================================
// 6. audit_routing_policy
// ============================================================================

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AuditRoutingPolicyInput {
    pub plan: FleetPlan,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<TimeWindow>,
    #[serde(default = "default_true")]
    pub enable_spillover: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AuditRoutingPolicyOutput {
    pub evaluation: RoutingEvaluation,
    pub arrival_time_purity_mismatches: u64,
    pub passed: bool,
}

pub struct AuditRoutingPolicyTool(pub Arc<PlannerSessionContext>);

#[async_trait]
impl Tool for AuditRoutingPolicyTool {
    fn name(&self) -> &'static str {
        "audit_routing_policy"
    }

    fn description(&self) -> &'static str {
        "Evaluates a FleetPlan's RoutingPolicy over session traffic, checking 100% coverage, rule hit counts, fallback/spillover rates, and arrival-time zero-leakage purity."
    }

    fn input_schema(&self) -> serde_json::Value {
        json_schema_for::<AuditRoutingPolicyInput>()
    }

    fn output_schema(&self) -> serde_json::Value {
        json_schema_for::<AuditRoutingPolicyOutput>()
    }

    async fn execute(&self, input: serde_json::Value) -> Result<serde_json::Value, ToolError> {
        let req: AuditRoutingPolicyInput = parse_input(self.name(), input)?;
        req.plan.validate_with_sla(&self.0.inventory, &self.0.sla)?;
        let records = self.0.load_records(req.window).await?;
        let evaluation = RoutingEvaluator::evaluate(&req.plan, &records, req.enable_spillover)?;
        let mismatches =
            RoutingEvaluator::audit_arrival_time_purity(&req.plan, &records, req.enable_spillover)?;
        let passed = evaluation.unroutable_count == 0
            && evaluation.audit.leakage_violations == 0
            && mismatches == 0;
        let out = AuditRoutingPolicyOutput {
            evaluation,
            arrival_time_purity_mismatches: mismatches,
            passed,
        };
        Ok(serde_json::to_value(out)?)
    }
}

// ============================================================================
// 7. simulate_fleet_plan
// ============================================================================

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SimulateFleetPlanInput {
    pub plan: FleetPlan,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<TimeWindow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config: Option<SimulationConfig>,
}

pub struct SimulateFleetPlanTool(pub Arc<PlannerSessionContext>);

#[async_trait]
impl Tool for SimulateFleetPlanTool {
    fn name(&self) -> &'static str {
        "simulate_fleet_plan"
    }

    fn description(&self) -> &'static str {
        "Simulates a FleetPlan in-process with aisim-core over session traffic (clamped to TimeWindow) and returns Throughput, Goodrate, TTFT P90/P95, TPOT P90/P95, and pool diagnostics."
    }

    fn input_schema(&self) -> serde_json::Value {
        json_schema_for::<SimulateFleetPlanInput>()
    }

    fn output_schema(&self) -> serde_json::Value {
        json_schema_for::<SimulationResult>()
    }

    async fn execute(&self, input: serde_json::Value) -> Result<serde_json::Value, ToolError> {
        let overrides_timing = input.pointer("/config/timing_backend").is_some();
        let req: SimulateFleetPlanInput = parse_input(self.name(), input)?;
        let records = self.0.load_records(req.window).await?;
        let session_sim = self.0.simulator();
        let sim = match req.config {
            Some(mut cfg) => {
                if !overrides_timing {
                    cfg.timing_backend = session_sim.config().timing_backend.clone();
                }
                FleetSimulator::new(cfg).with_model_cache(Arc::clone(session_sim.model_cache()))
            }
            None => session_sim.clone(),
        };
        let inventory = self.0.inventory.clone();
        let sla = self.0.sla.clone();
        let plan = req.plan;
        let result =
            tokio::task::spawn_blocking(move || sim.simulate(&plan, &inventory, &sla, &records))
                .await
                .map_err(|e| ToolError::Execution(format!("simulation task panicked: {e}")))??;

        Ok(serde_json::to_value(result)?)
    }
}

// ============================================================================
// 8. sweep_pool_configs
// ============================================================================

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SweepPoolConfigsInput {
    pub candidates: Vec<SweepCandidate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<TimeWindow>,
    #[serde(default)]
    pub config: SweepConfig,
}

pub struct SweepPoolConfigsTool(pub Arc<PlannerSessionContext>);

#[async_trait]
impl Tool for SweepPoolConfigsTool {
    fn name(&self) -> &'static str {
        "sweep_pool_configs"
    }

    fn description(&self) -> &'static str {
        "Evaluates candidate FleetPlans in parallel via rayon against the fixed FleetInventory and session traffic, returning deterministically ranked scorecards."
    }

    fn input_schema(&self) -> serde_json::Value {
        json_schema_for::<SweepPoolConfigsInput>()
    }

    fn output_schema(&self) -> serde_json::Value {
        json_schema_for::<SweepSummary>()
    }

    async fn execute(&self, input: serde_json::Value) -> Result<serde_json::Value, ToolError> {
        let overrides_timing = input.pointer("/config/sim_config/timing_backend").is_some();
        let req: SweepPoolConfigsInput = parse_input(self.name(), input)?;
        let records = self.0.load_records(req.window).await?;
        let sweeper = self.0.sweeper().clone();
        let inventory = self.0.inventory.clone();
        let sla = self.0.sla.clone();
        let candidates = req.candidates;
        let mut sweep_cfg = req.config;
        if !overrides_timing {
            sweep_cfg.sim_config.timing_backend =
                self.0.simulator().config().timing_backend.clone();
        }

        let summary = tokio::task::spawn_blocking(move || {
            sweeper.sweep(&candidates, &inventory, &sla, &records, &sweep_cfg)
        })
        .await
        .map_err(|e| ToolError::Execution(format!("sweep task panicked: {e}")))??;

        Ok(serde_json::to_value(summary)?)
    }
}

// ============================================================================
// 9. submit_fleet_plan
// ============================================================================

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SubmitFleetPlanInput {
    pub plan: FleetPlan,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SubmitFleetPlanOutput {
    pub accepted: bool,
    pub plan_id: String,
    pub scorecard: Scorecard,
    pub inventory_usage: InventoryUsage,
    pub leakage_violations: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing_policy_document: Option<RoutingPolicyDocument>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

pub struct SubmitFleetPlanTool(pub Arc<PlannerSessionContext>);

#[async_trait]
impl Tool for SubmitFleetPlanTool {
    fn name(&self) -> &'static str {
        "submit_fleet_plan"
    }

    fn description(&self) -> &'static str {
        "Validates, audits arrival-time purity, simulates over the session window, and records the final accepted FleetPlan in session state."
    }

    fn input_schema(&self) -> serde_json::Value {
        json_schema_for::<SubmitFleetPlanInput>()
    }

    fn output_schema(&self) -> serde_json::Value {
        json_schema_for::<SubmitFleetPlanOutput>()
    }

    async fn execute(&self, input: serde_json::Value) -> Result<serde_json::Value, ToolError> {
        let req: SubmitFleetPlanInput = parse_input(self.name(), input)?;
        req.plan.validate_with_sla(&self.0.inventory, &self.0.sla)?;

        let (routing_policy_document, policy_digest) = if req.plan.virtual_pool_bindings.is_empty()
        {
            (None, None)
        } else {
            let doc = req.plan.to_routing_policy_document()?;
            let dig = doc.digest();
            (Some(doc), Some(dig))
        };

        let records = self.0.load_records(None).await?;
        let sim = self.0.simulator().clone();
        let inventory = self.0.inventory.clone();
        let sla = self.0.sla.clone();
        let plan = req.plan.clone();

        let (simulation, leakage_violations) = tokio::task::spawn_blocking(move || {
            let purity_mismatches = RoutingEvaluator::audit_arrival_time_purity(
                &plan,
                &records,
                sim.config().enable_spillover,
            )?;
            let sim_res = sim.simulate(&plan, &inventory, &sla, &records)?;
            Ok::<_, gp_sim::SimError>((sim_res, purity_mismatches))
        })
        .await
        .map_err(|e| ToolError::Execution(format!("submit task panicked: {e}")))??;

        if leakage_violations != 0 {
            return Err(ToolError::Execution(format!(
                "plan rejected: detected {leakage_violations} arrival-time leakage violations"
            )));
        }

        let out = SubmitFleetPlanOutput {
            accepted: true,
            plan_id: req.plan.plan_id.clone(),
            scorecard: simulation.scorecard.clone(),
            inventory_usage: simulation.inventory_usage.clone(),
            leakage_violations,
            routing_policy_document: routing_policy_document.clone(),
            policy_digest: policy_digest.clone(),
            notes: req.notes.clone(),
        };

        self.0.set_submitted(SubmittedPlanRecord {
            plan: req.plan,
            simulation,
            routing_policy_document,
            policy_digest,
            leakage_violations,
            notes: req.notes,
            submitted_at_ms: Utc::now().timestamp_millis().max(0) as u64,
        });

        Ok(serde_json::to_value(out)?)
    }
}
