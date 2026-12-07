// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Error types for `gp-sim`.

use gp_schema::SchemaValidationError;
use gp_traffic::TrafficError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SimError {
    #[error("plan or inventory validation failed: {0}")]
    Schema(#[from] SchemaValidationError),

    #[error("traffic error: {0}")]
    Traffic(#[from] TrafficError),

    #[error("aisim-core replay error for pool `{pool}`: {message}")]
    Replay { pool: String, message: String },

    #[error("aisim-core performance model error: {0}")]
    Aisim(String),

    #[error("invalid simulation configuration: {0}")]
    InvalidConfig(String),

    #[error("traffic trace must contain at least one record")]
    EmptyTrace,

    #[error("routing invariant violated: {0}")]
    RoutingInvariant(String),
}
