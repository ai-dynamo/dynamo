// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Harness-agnostic [`Tool`] trait and deterministic [`ToolRegistry`].

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use gp_schema::Scorecard;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::ToolError;
use crate::trajectory::TrajectoryLogger;

/// Harness-agnostic asynchronous tool contract shared by `gp-mcp` and `gp-harness`.
#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    fn input_schema(&self) -> serde_json::Value;
    fn output_schema(&self) -> serde_json::Value;
    async fn execute(&self, input: serde_json::Value) -> Result<serde_json::Value, ToolError>;
}

/// JSON-serializable metadata describing one registered tool.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ToolDescriptor {
    pub name: String,
    pub description: String,
    pub input_schema: serde_json::Value,
    pub output_schema: serde_json::Value,
}

/// Deterministic tool registry (`BTreeMap`-ordered) with automatic timing and
/// optional [`TrajectoryLogger`] recording.
#[derive(Clone, Default)]
pub struct ToolRegistry {
    tools: BTreeMap<String, Arc<dyn Tool>>,
    logger: Option<Arc<TrajectoryLogger>>,
}

impl ToolRegistry {
    pub fn new(logger: Option<Arc<TrajectoryLogger>>) -> Self {
        Self {
            tools: BTreeMap::new(),
            logger,
        }
    }

    pub fn register<T: Tool + 'static>(&mut self, tool: T) -> &mut Self {
        self.tools.insert(tool.name().to_owned(), Arc::new(tool));
        self
    }

    pub fn get(&self, name: &str) -> Option<&Arc<dyn Tool>> {
        self.tools.get(name)
    }

    pub fn names(&self) -> Vec<String> {
        self.tools.keys().cloned().collect()
    }

    pub fn len(&self) -> usize {
        self.tools.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    pub fn logger(&self) -> Option<&Arc<TrajectoryLogger>> {
        self.logger.as_ref()
    }

    /// Returns deterministically ordered descriptors for all registered tools.
    pub fn descriptors(&self) -> Vec<ToolDescriptor> {
        self.tools
            .values()
            .map(|t| ToolDescriptor {
                name: t.name().to_owned(),
                description: t.description().to_owned(),
                input_schema: t.input_schema(),
                output_schema: t.output_schema(),
            })
            .collect()
    }

    /// Dispatches a tool call by name, recording timing and trajectory events.
    pub async fn call(
        &self,
        name: &str,
        input: serde_json::Value,
    ) -> Result<serde_json::Value, ToolError> {
        let tool = self
            .tools
            .get(name)
            .cloned()
            .ok_or_else(|| ToolError::UnknownTool(name.to_owned()))?;

        let started = Instant::now();
        let result = tool.execute(input.clone()).await;
        let duration_ms = started.elapsed().as_millis() as u64;

        let scorecard = result
            .as_ref()
            .ok()
            .and_then(|v| extract_scorecard(name, v));
        if let Some(logger) = &self.logger {
            let _ = logger.record(name, input, &result, duration_ms, scorecard);
        }

        result
    }
}

fn extract_scorecard(tool_name: &str, output: &serde_json::Value) -> Option<Scorecard> {
    match tool_name {
        "simulate_fleet_plan" | "submit_fleet_plan" => output
            .get("scorecard")
            .and_then(|v| serde_json::from_value::<Scorecard>(v.clone()).ok()),
        "sweep_pool_configs" => output
            .get("results")
            .and_then(|v| v.as_array())
            .and_then(|arr| {
                arr.iter()
                    .find(|r| r.get("valid") == Some(&serde_json::Value::Bool(true)))
            })
            .and_then(|best| best.get("scorecard"))
            .and_then(|v| serde_json::from_value::<Scorecard>(v.clone()).ok()),
        _ => None,
    }
}
