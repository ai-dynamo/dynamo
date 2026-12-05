// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Error types for `gp-harness`.

use gp_schema::SchemaValidationError;
use gp_sim::SimError;
use gp_tools::ToolError;
use gp_traffic::TrafficError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum HarnessError {
    #[error("schema validation failed: {0}")]
    Schema(#[from] SchemaValidationError),

    #[error("traffic error: {0}")]
    Traffic(#[from] TrafficError),

    #[error("simulation error: {0}")]
    Sim(#[from] SimError),

    #[error("tool error: {0}")]
    Tool(#[from] ToolError),

    #[error("LLM client error: {0}")]
    Llm(String),

    #[error("subprocess execution error: {0}")]
    Command(String),

    #[error("agent finished without submitting an accepted FleetPlan after {turns} turns")]
    NoSubmittedPlan { turns: usize },

    #[error("invalid evaluation configuration: {0}")]
    InvalidConfig(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("serialization error: {0}")]
    Json(#[from] serde_json::Error),
}
