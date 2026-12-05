// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Error types for `gp-tools`.

use gp_schema::SchemaValidationError;
use gp_sim::SimError;
use gp_traffic::TrafficError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ToolError {
    #[error("unknown tool `{0}`")]
    UnknownTool(String),

    #[error("invalid tool input for `{tool}`: {reason}")]
    InvalidInput { tool: String, reason: String },

    #[error("schema validation failed: {0}")]
    Schema(#[from] SchemaValidationError),

    #[error("traffic error: {0}")]
    Traffic(#[from] TrafficError),

    #[error("simulation error: {0}")]
    Sim(#[from] SimError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    #[error("tool execution error: {0}")]
    Execution(String),
}
