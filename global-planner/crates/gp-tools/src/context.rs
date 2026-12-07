// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared planner session state with hard train-window isolation.

use std::sync::Arc;

use chrono::Utc;
use gp_schema::{FleetInventory, FleetPlan, RoutingPolicyDocument, SlaSpec};
use gp_sim::{ConfigSweeper, FleetSimulator, SimulationConfig, SimulationResult};
use gp_traffic::{
    LiveTrafficSource, LiveWindowConfig, SqlQueryGuard, TimeWindow, TrafficRecord, TrafficSource,
    TrafficSqlEngine,
};
use parking_lot::RwLock;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::ToolError;

/// Default DataFusion table name exposed to `query_traffic_sql`.
pub const DEFAULT_TRAFFIC_TABLE: &str = "traffic";

/// Final accepted plan recorded by `submit_fleet_plan`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SubmittedPlanRecord {
    pub plan: FleetPlan,
    pub simulation: SimulationResult,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub routing_policy_document: Option<RoutingPolicyDocument>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_digest: Option<String>,
    pub leakage_violations: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    pub submitted_at_ms: u64,
}

/// Shared execution context passed to every deterministic planner tool.
///
/// When `allowed_window` is `Some(window)`, the traffic source materialized
/// into both DataFusion (`TrafficSqlEngine`) and record loaders is strictly
/// clamped to `window`, making out-of-window (test-set) leakage physically
/// impossible through any tool.
pub struct PlannerSessionContext {
    pub inventory: FleetInventory,
    pub sla: SlaSpec,
    /// Traffic source already restricted to `allowed_window` when set.
    traffic_source: Arc<dyn TrafficSource>,
    source_name: String,
    allowed_window: Option<TimeWindow>,
    table_name: String,
    sql_engine: TrafficSqlEngine,
    simulator: FleetSimulator,
    sweeper: ConfigSweeper,
    submitted: RwLock<Option<SubmittedPlanRecord>>,
}

impl PlannerSessionContext {
    /// Builds a validated [`PlannerSessionContext`].
    ///
    /// If `allowed_window` is `Some`, loads only records inside `allowed_window`
    /// into an isolated in-memory [`LiveTrafficSource`] so neither SQL queries
    /// nor profiling/simulation tools can access out-of-window rows.
    pub async fn new(
        inventory: FleetInventory,
        sla: SlaSpec,
        raw_traffic_source: Arc<dyn TrafficSource>,
        allowed_window: Option<TimeWindow>,
        sql_guard: SqlQueryGuard,
        sim_config: SimulationConfig,
    ) -> Result<Self, ToolError> {
        inventory.validate()?;
        sla.validate()?;

        let source_name = raw_traffic_source.name().to_owned();
        let scoped_source: Arc<dyn TrafficSource> = if let Some(win) = allowed_window {
            let records = raw_traffic_source.load_records(Some(win)).await?;
            let live = LiveTrafficSource::new(
                format!("{source_name}[windowed]"),
                LiveWindowConfig {
                    max_records: records.len().max(1),
                    window_duration_ms: None,
                },
            )?;
            live.ingest_batch(records);
            Arc::new(live)
        } else {
            raw_traffic_source
        };

        let sql_engine =
            TrafficSqlEngine::from_source(scoped_source.as_ref(), DEFAULT_TRAFFIC_TABLE, sql_guard)
                .await?;
        let simulator = FleetSimulator::new(sim_config);
        let sweeper = ConfigSweeper::new().with_model_cache(Arc::clone(simulator.model_cache()));

        Ok(Self {
            inventory,
            sla,
            traffic_source: scoped_source,
            source_name,
            allowed_window,
            table_name: DEFAULT_TRAFFIC_TABLE.to_owned(),
            sql_engine,
            simulator,
            sweeper,
            submitted: RwLock::new(None),
        })
    }

    pub fn traffic_source(&self) -> &dyn TrafficSource {
        self.traffic_source.as_ref()
    }

    pub fn source_name(&self) -> &str {
        &self.source_name
    }

    pub fn allowed_window(&self) -> Option<TimeWindow> {
        self.allowed_window
    }

    pub fn table_name(&self) -> &str {
        &self.table_name
    }

    pub fn sql_engine(&self) -> &TrafficSqlEngine {
        &self.sql_engine
    }

    pub fn simulator(&self) -> &FleetSimulator {
        &self.simulator
    }

    pub fn sweeper(&self) -> &ConfigSweeper {
        &self.sweeper
    }

    /// Loads traffic records within the intersection of `requested` and `allowed_window`.
    pub async fn load_records(
        &self,
        requested: Option<TimeWindow>,
    ) -> Result<Vec<TrafficRecord>, ToolError> {
        let effective = clamp_window(self.allowed_window, requested);
        Ok(self.traffic_source.load_records(effective).await?)
    }

    pub fn set_submitted(&self, mut record: SubmittedPlanRecord) {
        if record.submitted_at_ms == 0 {
            record.submitted_at_ms = Utc::now().timestamp_millis().max(0) as u64;
        }
        *self.submitted.write() = Some(record);
    }

    pub fn submitted(&self) -> Option<SubmittedPlanRecord> {
        self.submitted.read().clone()
    }
}

/// Computes the strict intersection of an enforced session `allowed` window
/// and a caller-`requested` sub-window.
pub fn clamp_window(
    allowed: Option<TimeWindow>,
    requested: Option<TimeWindow>,
) -> Option<TimeWindow> {
    match (allowed, requested) {
        (None, None) => None,
        (Some(a), None) => Some(a),
        (None, Some(r)) => Some(r),
        (Some(a), Some(r)) => {
            let start = match (a.start_ms, r.start_ms) {
                (Some(x), Some(y)) => Some(x.max(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                (None, None) => None,
            };
            let end = match (a.end_ms, r.end_ms) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                (None, None) => None,
            };
            Some(TimeWindow::new(start, end))
        }
    }
}
