// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine-neutral aggregated and disaggregated serving pool configurations.

use std::collections::{BTreeMap, BTreeSet};

use dynamo_global_common::VirtualPoolId;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::SchemaValidationError;
use crate::inventory::GpuSku;

/// Open-source serving backend family for a pool.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum ServingBackend {
    /// Engine-neutral analytical / generic backend.
    #[default]
    Generic,
    Vllm,
    Sglang,
    Trtllm,
}

/// Parallelism and scheduler configuration for one worker group (an aggregated
/// pool's workers, or the prefill/decode worker group of a disaggregated pool).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WorkerGroupSpec {
    /// Number of worker replicas in this group (`>= 1`).
    pub replicas: u32,
    /// Tensor parallelism degree per replica (`>= 1`).
    #[serde(default = "default_one")]
    pub tensor_parallel_size: u32,
    /// Pipeline parallelism degree per replica (`>= 1`).
    #[serde(default = "default_one")]
    pub pipeline_parallel_size: u32,
    /// Data parallelism degree per replica (`>= 1`).
    #[serde(default = "default_one")]
    pub data_parallel_size: u32,
    /// Optional MoE expert parallelism degree (`>= 1`, must divide `TP * DP`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_parallel_size: Option<u32>,
    /// Maximum concurrent sequences per replica.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_num_seqs: Option<u32>,
    /// Maximum batched tokens per forward pass (chunked prefill budget).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_num_batched_tokens: Option<u32>,
    /// KV cache block size in tokens (e.g., 16, 32, 64, 128).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_block_size: Option<u32>,
    /// Fraction of GPU memory allocated to KV cache (`0.0 < f <= 1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_memory_utilization: Option<f64>,
    /// Whether prefix caching / KV reuse is enabled for this worker group.
    #[serde(default = "default_true")]
    pub enable_prefix_caching: bool,
    /// Optional numeric precision / quantization tag (e.g., `"fp8"`, `"fp4"`, `"bf16"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<String>,
}

fn default_one() -> u32 {
    1
}

fn default_true() -> bool {
    true
}

impl WorkerGroupSpec {
    /// Number of GPUs required per replica (`TP * PP * DP`).
    pub fn gpus_per_replica(&self) -> Option<u64> {
        u64::from(self.tensor_parallel_size)
            .checked_mul(u64::from(self.pipeline_parallel_size))?
            .checked_mul(u64::from(self.data_parallel_size))
    }

    /// Total GPUs required by this worker group (`replicas * TP * PP * DP`).
    pub fn total_gpus(&self) -> Option<u64> {
        u64::from(self.replicas).checked_mul(self.gpus_per_replica()?)
    }

    pub fn validate(&self, virtual_pool_id: &VirtualPoolId) -> Result<(), SchemaValidationError> {
        if self.replicas == 0 {
            return Err(SchemaValidationError::InvalidPoolConfig {
                virtual_pool_id: virtual_pool_id.clone(),
                field: "replicas",
                reason: "must be >= 1",
            });
        }
        if self.tensor_parallel_size == 0 {
            return Err(SchemaValidationError::InvalidPoolConfig {
                virtual_pool_id: virtual_pool_id.clone(),
                field: "tensor_parallel_size",
                reason: "must be >= 1",
            });
        }
        if self.pipeline_parallel_size == 0 {
            return Err(SchemaValidationError::InvalidPoolConfig {
                virtual_pool_id: virtual_pool_id.clone(),
                field: "pipeline_parallel_size",
                reason: "must be >= 1",
            });
        }
        if self.data_parallel_size == 0 {
            return Err(SchemaValidationError::InvalidPoolConfig {
                virtual_pool_id: virtual_pool_id.clone(),
                field: "data_parallel_size",
                reason: "must be >= 1",
            });
        }
        if self.total_gpus().is_none() {
            return Err(SchemaValidationError::GpuCountOverflow {
                virtual_pool_id: virtual_pool_id.clone(),
            });
        }
        if let Some(ep) = self.expert_parallel_size {
            let tp_dp = u64::from(self.tensor_parallel_size) * u64::from(self.data_parallel_size);
            if ep == 0 || u64::from(ep) > tp_dp || tp_dp % u64::from(ep) != 0 {
                return Err(SchemaValidationError::InvalidPoolConfig {
                    virtual_pool_id: virtual_pool_id.clone(),
                    field: "expert_parallel_size",
                    reason: "must be >= 1 and divide tensor_parallel_size * data_parallel_size",
                });
            }
        }
        if let Some(seqs) = self.max_num_seqs
            && seqs == 0
        {
            return Err(SchemaValidationError::InvalidPoolConfig {
                virtual_pool_id: virtual_pool_id.clone(),
                field: "max_num_seqs",
                reason: "must be >= 1 when specified",
            });
        }
        if let Some(tokens) = self.max_num_batched_tokens
            && tokens == 0
        {
            return Err(SchemaValidationError::InvalidPoolConfig {
                virtual_pool_id: virtual_pool_id.clone(),
                field: "max_num_batched_tokens",
                reason: "must be >= 1 when specified",
            });
        }
        if let Some(block_size) = self.kv_block_size
            && block_size == 0
        {
            return Err(SchemaValidationError::InvalidPoolConfig {
                virtual_pool_id: virtual_pool_id.clone(),
                field: "kv_block_size",
                reason: "must be >= 1 when specified",
            });
        }
        if let Some(util) = self.gpu_memory_utilization
            && (!util.is_finite() || util <= 0.0 || util > 1.0)
        {
            return Err(SchemaValidationError::InvalidPoolConfig {
                virtual_pool_id: virtual_pool_id.clone(),
                field: "gpu_memory_utilization",
                reason: "must be finite and within (0.0, 1.0]",
            });
        }
        if let Some(precision) = &self.precision
            && (precision.is_empty()
                || precision.trim() != precision
                || precision.chars().any(char::is_control))
        {
            return Err(SchemaValidationError::InvalidPoolConfig {
                virtual_pool_id: virtual_pool_id.clone(),
                field: "precision",
                reason: "must be non-empty without surrounding whitespace or control characters",
            });
        }
        Ok(())
    }
}

/// Aggregated or disaggregated serving topology for a [`PoolSpec`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum PoolTopology {
    /// Combined prefill and decode workers on one GPU SKU.
    Aggregated {
        sku: GpuSku,
        workers: WorkerGroupSpec,
    },
    /// Disaggregated prefill and decode worker groups (supporting either
    /// homogeneous or heterogeneous prefill/decode GPU SKUs).
    Disaggregated {
        prefill_sku: GpuSku,
        prefill: WorkerGroupSpec,
        decode_sku: GpuSku,
        decode: WorkerGroupSpec,
        /// Optional KV transfer bandwidth override in GB/s for simulation.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        kv_transfer_bandwidth_gbps: Option<f64>,
    },
}

/// Engine-neutral specification of a logical serving pool in a [`crate::FleetPlan`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PoolSpec {
    /// Logical virtual pool identifier targeted by routing rules.
    pub virtual_pool_id: VirtualPoolId,
    /// Model identifier served by this pool.
    pub model: String,
    /// Optional region where this pool is deployed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    /// Open-source serving backend family.
    #[serde(default)]
    pub backend: ServingBackend,
    /// Aggregated or disaggregated worker topology and GPU allocation.
    pub topology: PoolTopology,
    /// Optional human-readable description of this pool's specialization role.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Optional capability labels (e.g., `"prefix_caching"`, `"disagg"`).
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub capabilities: BTreeSet<String>,
}

impl PoolSpec {
    /// Returns the total GPUs allocated by this pool grouped by [`GpuSku`].
    pub fn gpu_allocations(&self) -> Result<BTreeMap<GpuSku, u64>, SchemaValidationError> {
        let mut allocs = BTreeMap::new();
        match &self.topology {
            PoolTopology::Aggregated { sku, workers } => {
                let gpus = workers.total_gpus().ok_or_else(|| {
                    SchemaValidationError::GpuCountOverflow {
                        virtual_pool_id: self.virtual_pool_id.clone(),
                    }
                })?;
                allocs.insert(sku.clone(), gpus);
            }
            PoolTopology::Disaggregated {
                prefill_sku,
                prefill,
                decode_sku,
                decode,
                ..
            } => {
                let p_gpus = prefill.total_gpus().ok_or_else(|| {
                    SchemaValidationError::GpuCountOverflow {
                        virtual_pool_id: self.virtual_pool_id.clone(),
                    }
                })?;
                let d_gpus =
                    decode
                        .total_gpus()
                        .ok_or_else(|| SchemaValidationError::GpuCountOverflow {
                            virtual_pool_id: self.virtual_pool_id.clone(),
                        })?;
                *allocs.entry(prefill_sku.clone()).or_insert(0) = p_gpus;
                let entry = allocs.entry(decode_sku.clone()).or_insert(0);
                *entry = entry.checked_add(d_gpus).ok_or_else(|| {
                    SchemaValidationError::GpuCountOverflow {
                        virtual_pool_id: self.virtual_pool_id.clone(),
                    }
                })?;
            }
        }
        Ok(allocs)
    }

    /// Total GPUs consumed across all SKUs by this pool.
    pub fn total_gpus(&self) -> Result<u64, SchemaValidationError> {
        let mut total = 0u64;
        for gpus in self.gpu_allocations()?.into_values() {
            total =
                total
                    .checked_add(gpus)
                    .ok_or_else(|| SchemaValidationError::GpuCountOverflow {
                        virtual_pool_id: self.virtual_pool_id.clone(),
                    })?;
        }
        Ok(total)
    }

    pub fn validate(&self) -> Result<(), SchemaValidationError> {
        if self.model.is_empty()
            || self.model.trim() != self.model
            || self.model.chars().any(char::is_control)
        {
            return Err(SchemaValidationError::InvalidPoolConfig {
                virtual_pool_id: self.virtual_pool_id.clone(),
                field: "model",
                reason: "must be non-empty without surrounding whitespace or control characters",
            });
        }
        if let Some(region) = &self.region
            && (region.is_empty()
                || region.trim() != region
                || region.chars().any(char::is_control))
        {
            return Err(SchemaValidationError::InvalidPoolConfig {
                virtual_pool_id: self.virtual_pool_id.clone(),
                field: "region",
                reason: "must be non-empty without surrounding whitespace or control characters",
            });
        }
        match &self.topology {
            PoolTopology::Aggregated { workers, .. } => {
                workers.validate(&self.virtual_pool_id)?;
            }
            PoolTopology::Disaggregated {
                prefill,
                decode,
                kv_transfer_bandwidth_gbps,
                ..
            } => {
                prefill.validate(&self.virtual_pool_id)?;
                decode.validate(&self.virtual_pool_id)?;
                if let Some(bw) = kv_transfer_bandwidth_gbps
                    && (!bw.is_finite() || *bw <= 0.0)
                {
                    return Err(SchemaValidationError::InvalidPoolConfig {
                        virtual_pool_id: self.virtual_pool_id.clone(),
                        field: "kv_transfer_bandwidth_gbps",
                        reason: "must be finite and > 0.0 when specified",
                    });
                }
            }
        }
        self.total_gpus()?;
        Ok(())
    }
}
