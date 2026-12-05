// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Error types for `gp-traffic`.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum TrafficError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization/deserialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Arrow error: {0}")]
    Arrow(#[from] datafusion::arrow::error::ArrowError),

    #[error("Parquet error: {0}")]
    Parquet(#[from] datafusion::parquet::errors::ParquetError),

    #[error("DataFusion query error: {0}")]
    DataFusion(#[from] datafusion::error::DataFusionError),

    #[error("SQL statement rejected by guard: {0}")]
    SqlGuardRejected(String),

    #[error("SQL query timed out after {timeout_ms}ms")]
    SqlTimeout { timeout_ms: u64 },

    #[error("invalid trace record at line {line}: {reason}")]
    InvalidRecord { line: usize, reason: String },

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
}
