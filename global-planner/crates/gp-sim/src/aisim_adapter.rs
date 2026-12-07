// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Thin adapter bridging `gp-schema` fleet specifications to real `aisim-core`
//! forward-pass performance models, KV-cache estimators, and pure-Rust timing
//! models.
//!
//! Zero hardware specs, model geometry tables, KV-block formulas, or roofline
//! equations live here:
//! - When `TimingBackendConfig::Aisim` is selected (with the `aisim-python`
//!   feature), `aisim_core::ForwardPassPerfModel::best_available` and
//!   `aisim_core::estimate_kv_cache` supply native latency and KV-cache sizing,
//!   compiled once per unique configuration and cached for lock-free pure-Rust
//!   execution inside `aisim_core::replay::Replayer`.
//! - When `TimingBackendConfig::Polynomial` or `TimingBackendConfig::Fixed` is
//!   selected, `aisim_core::engine::TimingModelConfig` built-in models execute
//!   100% in pure Rust with zero Python dependency.

#[cfg(feature = "aisim-python")]
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(feature = "aisim-python")]
use std::sync::{Mutex, RwLock};

use aisim_core::engine::{Backend, IterationMs, MixedPassMs, PrefillTotals, RankWork, TimingModel};
use aisim_core::{
    BackendKind, DatabaseMode, ForwardPassMetrics, ForwardPassPerfModel,
    ForwardPassPerfModelConfig, ForwardPassWorkerType, ScheduledRequestMetrics,
};
#[cfg(feature = "aisim-python")]
use aisim_core::{
    DataType, ENGINE_CONFIG_SCHEMA_VERSION, EngineConfig as AicEngineConfig,
    ForwardPassPerfReadiness, KvCacheEstimateOptions, KvCacheEstimateRequest,
    KvCacheMemoryFraction, ParallelMapping, QuantizationConfig, estimate_kv_cache,
};
use anyhow::{Context, Result as AnyResult, ensure};
use gp_schema::{GpuSku, ServingBackend, WorkerGroupSpec};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::SimError;

/// Performance database mode forwarded to `aisim_core::DatabaseMode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AisimDatabaseMode {
    /// Strict measured silicon operator tables only.
    Silicon,
    /// Measured silicon tables with automatic Speed-of-Light fallback for
    /// missing operators or unsupported configurations.
    #[default]
    Hybrid,
    /// Empirical utilization tables.
    Empirical,
    /// AISimulate's built-in Speed-of-Light (SOL) roofline physics model.
    Sol,
}

impl From<AisimDatabaseMode> for DatabaseMode {
    fn from(mode: AisimDatabaseMode) -> Self {
        match mode {
            AisimDatabaseMode::Silicon => Self::Silicon,
            AisimDatabaseMode::Hybrid => Self::Hybrid,
            AisimDatabaseMode::Empirical => Self::Empirical,
            AisimDatabaseMode::Sol => Self::Sol,
        }
    }
}

fn default_true() -> bool {
    true
}

/// Selectable timing backend embedded in [`crate::SimulationConfig`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum TimingBackendConfig {
    /// Real `aisim-core` `ForwardPassPerfModel::best_available` + native
    /// `estimate_kv_cache` (requires building with `--features aisim-python`).
    Aisim {
        #[serde(default)]
        database_mode: AisimDatabaseMode,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        systems_paths: Vec<PathBuf>,
        #[serde(default = "default_true")]
        allow_naive_kv_fallback: bool,
    },
    /// AISimulate's built-in pure-Rust polynomial timing model
    /// (`aisim_core::engine::TimingModelConfig::Polynomial`).
    #[default]
    Polynomial,
    /// AISimulate's built-in deterministic fixed per-pass timing model
    /// (`aisim_core::engine::TimingModelConfig::Fixed`).
    Fixed { prefill_ms: f64, decode_ms: f64 },
}

impl TimingBackendConfig {
    pub const CLI_MODES: [&str; 5] = ["polynomial", "sol", "hybrid", "silicon", "empirical"];

    /// Resolves a CLI mode without silently substituting polynomial timing.
    pub fn from_cli_mode(mode: &str) -> Result<Self, SimError> {
        let database_mode = match mode {
            "polynomial" => return Ok(Self::Polynomial),
            "sol" => AisimDatabaseMode::Sol,
            "hybrid" => AisimDatabaseMode::Hybrid,
            "silicon" => AisimDatabaseMode::Silicon,
            "empirical" => AisimDatabaseMode::Empirical,
            _ => {
                return Err(SimError::InvalidConfig(format!(
                    "unknown timing mode `{mode}`; expected one of {}",
                    Self::CLI_MODES.join(", ")
                )));
            }
        };
        if !cfg!(feature = "aisim-python") {
            return Err(SimError::InvalidConfig(format!(
                "timing mode `{mode}` requires building with --features aisim-python"
            )));
        }
        Ok(Self::Aisim {
            database_mode,
            systems_paths: Vec::new(),
            allow_naive_kv_fallback: false,
        })
    }
}

/// Maps a [`GpuSku`] label to AISimulate's canonical system identifier.
///
/// Shorthand SKU names (e.g. `GB300`, `H200`, `H100`, `B200`) are normalized to
/// AISimulate's bundled system names (`gb300`, `h200_sxm`, `h100_sxm`,
/// `b200_sxm`). Already-canonical names such as `h200_sxm`, `h100_pcie`, or
/// `rtx_pro_6000_server` pass through unchanged (lowercased with `-` -> `_`).
pub fn map_sku_to_aisim_system(sku: &GpuSku) -> String {
    let normalized = sku.as_str().trim().to_ascii_lowercase().replace('-', "_");

    match normalized.as_str() {
        "gb300" | "gb300_sxm" | "gb300_nvl" => "gb300".to_owned(),
        "gb200" | "gb200_sxm" | "gb200_nvl" => "gb200".to_owned(),
        "b300" | "b300_sxm" => "b300_sxm".to_owned(),
        "b200" | "b200_sxm" => "b200_sxm".to_owned(),
        "h200" | "h200_sxm" | "h200_141gb" => "h200_sxm".to_owned(),
        "h100" | "h100_sxm" | "h100_80gb" => "h100_sxm".to_owned(),
        "h100_pcie" => "h100_pcie".to_owned(),
        "a100" | "a100_sxm" | "a100_80gb" => "a100_sxm".to_owned(),
        "a100_pcie" => "a100_pcie".to_owned(),
        "l40s" => "l40s".to_owned(),
        "l4" => "l4".to_owned(),
        "a30" => "a30".to_owned(),
        "b60" => "b60".to_owned(),
        _ => normalized,
    }
}

/// Maps `gp_schema::ServingBackend` to `aisim_core::engine::Backend`.
pub fn map_replay_backend(backend: ServingBackend) -> Backend {
    match backend {
        ServingBackend::Generic | ServingBackend::Vllm => Backend::Vllm,
        ServingBackend::Sglang => Backend::Sglang,
        ServingBackend::Trtllm => Backend::Trtllm,
    }
}

/// Maps `gp_schema::ServingBackend` to `aisim_core::BackendKind`.
pub fn map_backend_kind(backend: ServingBackend) -> BackendKind {
    match backend {
        ServingBackend::Generic | ServingBackend::Vllm => BackendKind::Vllm,
        ServingBackend::Sglang => BackendKind::Sglang,
        ServingBackend::Trtllm => BackendKind::Trtllm,
    }
}

/// Computes `(moe_tp_size, moe_ep_size)` consistent with AISimulate's invariant
/// `tp * attention_dp * cp == moe_tp * moe_ep`.
fn resolve_moe_parallelism(workers: &WorkerGroupSpec) -> (Option<u32>, Option<u32>) {
    let tp = workers.tensor_parallel_size.max(1);
    let dp = workers.data_parallel_size.max(1);
    let attn_width = tp.saturating_mul(dp);
    let ep = workers.expert_parallel_size.unwrap_or(1).max(1);
    if attn_width.is_multiple_of(ep) {
        (Some(attn_width / ep), Some(ep))
    } else {
        (Some(1), Some(ep))
    }
}

/// Maps an optional precision hint (e.g. `"fp8"`, `"bf16"`, `"nvfp4"`) into
/// AISimulate `(gemm_quant_mode, moe_quant_mode, kvcache_quant_mode)` strings.
///
/// Leaves `fmha_quant_mode` unset so AISimulate picks the backend's supported
/// attention kernel precision automatically.
fn map_quant_modes(precision: Option<&str>) -> (Option<String>, Option<String>, Option<String>) {
    let Some(raw) = precision.map(str::trim).filter(|s| !s.is_empty()) else {
        return (None, None, None);
    };
    match raw.to_ascii_lowercase().as_str() {
        "bf16" | "bfloat16" => (
            Some("bfloat16".to_owned()),
            Some("bfloat16".to_owned()),
            Some("bfloat16".to_owned()),
        ),
        "fp16" | "float16" => (
            Some("float16".to_owned()),
            Some("float16".to_owned()),
            Some("float16".to_owned()),
        ),
        "fp8" | "fp8_e4m3" => (
            Some("fp8".to_owned()),
            Some("fp8".to_owned()),
            Some("fp8".to_owned()),
        ),
        "fp8_block" => (
            Some("fp8_block".to_owned()),
            Some("fp8_block".to_owned()),
            Some("fp8".to_owned()),
        ),
        "fp4" | "nvfp4" => (
            Some("nvfp4".to_owned()),
            Some("nvfp4".to_owned()),
            Some("fp8".to_owned()),
        ),
        "int8" => (
            Some("int8".to_owned()),
            Some("int8".to_owned()),
            Some("bfloat16".to_owned()),
        ),
        "int4" => (
            Some("int4".to_owned()),
            Some("int4".to_owned()),
            Some("bfloat16".to_owned()),
        ),
        other => (Some(other.to_owned()), Some(other.to_owned()), None),
    }
}

#[cfg(feature = "aisim-python")]
fn map_quant_dtypes(precision: Option<&str>) -> QuantizationConfig {
    let Some(raw) = precision.map(str::trim).filter(|s| !s.is_empty()) else {
        return QuantizationConfig {
            weight_dtype: None,
            moe_dtype: None,
            activation_dtype: None,
            fpm_fmha_dtype: None,
            kv_cache_dtype: None,
        };
    };
    let (weight_dtype, moe_dtype, kv_cache_dtype) = match raw.to_ascii_lowercase().as_str() {
        "bf16" | "bfloat16" => (
            Some(DataType::Bfloat16),
            Some(DataType::Bfloat16),
            Some(DataType::Bfloat16),
        ),
        "fp16" | "float16" => (
            Some(DataType::Float16),
            Some(DataType::Float16),
            Some(DataType::Float16),
        ),
        "fp8" | "fp8_e4m3" => (
            Some(DataType::Fp8),
            Some(DataType::Fp8),
            Some(DataType::Fp8),
        ),
        "fp8_block" => (
            Some(DataType::Fp8Block),
            Some(DataType::Fp8Block),
            Some(DataType::Fp8),
        ),
        "fp4" | "nvfp4" => (
            Some(DataType::Nvfp4),
            Some(DataType::Nvfp4),
            Some(DataType::Fp8),
        ),
        "int8" => (
            Some(DataType::Int8),
            Some(DataType::Int8),
            Some(DataType::Bfloat16),
        ),
        "int4" => (
            Some(DataType::Int4),
            Some(DataType::Int4),
            Some(DataType::Bfloat16),
        ),
        _ => (None, None, None),
    };
    QuantizationConfig {
        weight_dtype,
        moe_dtype,
        activation_dtype: None,
        fpm_fmha_dtype: None,
        kv_cache_dtype,
    }
}

/// Builds a canonical [`ForwardPassPerfModelConfig`] from a pool's model,
/// GPU SKU, backend, worker role, and [`WorkerGroupSpec`].
pub fn build_fpm_config(
    model: &str,
    sku: &GpuSku,
    backend: ServingBackend,
    worker_type: ForwardPassWorkerType,
    workers: &WorkerGroupSpec,
    database_mode: AisimDatabaseMode,
    systems_paths: &[PathBuf],
) -> ForwardPassPerfModelConfig {
    let system = map_sku_to_aisim_system(sku);
    let backend_kind = map_backend_kind(backend);
    let mut cfg = ForwardPassPerfModelConfig::new(model, system, backend_kind, worker_type);
    cfg.tp = workers.tensor_parallel_size.max(1);
    cfg.pp = workers.pipeline_parallel_size.max(1);
    cfg.attention_dp = workers.data_parallel_size.max(1);
    let (moe_tp, moe_ep) = resolve_moe_parallelism(workers);
    cfg.moe_tp_size = moe_tp;
    cfg.moe_ep_size = moe_ep;
    cfg.kv_block_size = workers.kv_block_size;
    let (gemm, moe, kv) = map_quant_modes(workers.precision.as_deref());
    cfg.gemm_quant_mode = gemm;
    cfg.moe_quant_mode = moe;
    cfg.kvcache_quant_mode = kv;
    cfg.database_mode = database_mode.into();
    cfg.systems_paths = systems_paths.to_vec();
    cfg
}

/// Builds a canonical [`aisim_core::KvCacheEstimateRequest`] for one worker group.
#[cfg(feature = "aisim-python")]
#[allow(clippy::too_many_arguments)]
pub fn build_kv_cache_request(
    model: &str,
    sku: &GpuSku,
    backend: ServingBackend,
    worker_type: ForwardPassWorkerType,
    workers: &WorkerGroupSpec,
    block_size: usize,
    systems_paths: &[PathBuf],
    allow_naive_fallback: bool,
) -> KvCacheEstimateRequest {
    let system = map_sku_to_aisim_system(sku);
    let backend_kind = map_backend_kind(backend);
    let (moe_tp, moe_ep) = resolve_moe_parallelism(workers);
    let mem_util = workers
        .gpu_memory_utilization
        .unwrap_or(0.90)
        .clamp(0.10, 0.99);
    let kv_cache_memory_fraction = match backend_kind {
        BackendKind::Trtllm => KvCacheMemoryFraction::OfFree(mem_util),
        BackendKind::Vllm | BackendKind::Sglang => KvCacheMemoryFraction::OfTotal(mem_util),
    };
    let mut extra = std::collections::BTreeMap::new();
    let role_str = match worker_type {
        ForwardPassWorkerType::Prefill => "prefill",
        ForwardPassWorkerType::Decode => "decode",
        ForwardPassWorkerType::Aggregated => "aggregated",
    };
    extra.insert("worker_type".to_owned(), role_str.to_owned());

    KvCacheEstimateRequest {
        engine: AicEngineConfig {
            schema_version: ENGINE_CONFIG_SCHEMA_VERSION,
            model_name: model.to_owned(),
            system_name: system,
            systems_path: systems_paths.first().cloned(),
            backend: backend_kind,
            backend_version: None,
            forward_model: None,
            fpm_parquet_path: None,
            decoder_replay: false,
            moe_kernel_source: None,
            kv_block_size: u32::try_from(block_size).ok(),
            parallel: ParallelMapping {
                tp_size: workers.tensor_parallel_size.max(1),
                pp_size: workers.pipeline_parallel_size.max(1),
                attention_dp_size: Some(workers.data_parallel_size.max(1)),
                moe_tp_size: moe_tp,
                moe_ep_size: moe_ep,
                cp_size: Some(1),
                dcp_size: Some(1),
            },
            quantization: map_quant_dtypes(workers.precision.as_deref()),
            speculative: None,
            enable_shared_layer: None,
            strict_provenance: false,
            tolerate_dirless_version: false,
            database_mode: DatabaseMode::default(),
            transfer_policy: None,
            extra,
        },
        max_num_tokens: workers.max_num_batched_tokens.unwrap_or(8_192).max(1),
        max_batch_size: workers.max_num_seqs.unwrap_or(128).max(1),
        kv_cache_memory_fraction,
        gpu_memory_capacity_bytes_override: None,
        cuda_graph_reserved_bytes: 0,
        tolerance_fraction: None,
        options: KvCacheEstimateOptions {
            allow_naive_fallback,
            allow_hf_config_download: true,
            naive_kv_reservation: 0.80,
        },
    }
}

/// Resolved KV-cache sizing returned by [`AisimModelCache::get_or_estimate_kv`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedKvBudget {
    /// Usable KV blocks per rank (passed to `EngineConfig::num_gpu_blocks`).
    pub num_gpu_blocks: usize,
    /// KV-cache bytes per token per rank (used for disaggregated handoff timing).
    pub kv_bytes_per_token: Option<usize>,
}

/// Pure-Rust [`TimingModel`] wrapper around a compiled
/// [`Arc<ForwardPassPerfModel>`].
///
/// Mirrors Dynamo's canonical `ais_callback.rs` and AISimulate's
/// `AicTimingModel` semantics:
/// - Executes 100% natively in Rust with zero Python/GIL re-entry during
///   `aisim_core::replay::Replayer`.
/// - Prices single-rank and attention-DP multi-rank iterations directly via
///   `ForwardPassPerfModel::estimate_forward_pass_time_ms`.
/// - Prices prefill, decode (using exact past-KV tokens), and mixed batches
///   through the same compiled model.
pub struct ForwardPassTimingModel {
    model: Arc<ForwardPassPerfModel>,
}

impl ForwardPassTimingModel {
    pub fn new(model: Arc<ForwardPassPerfModel>) -> Self {
        Self { model }
    }

    fn estimate(&self, metrics_by_rank: &[ForwardPassMetrics]) -> AnyResult<f64> {
        let value = self
            .model
            .estimate_forward_pass_time_ms(metrics_by_rank)
            .context("AISim ForwardPassPerfModel forward-pass estimation failed")?
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "AISim ForwardPassPerfModel is not ready; simulator has no FPM training source"
                )
            })?;
        ensure!(
            value.is_finite() && value >= 0.0,
            "AISim ForwardPassPerfModel returned invalid latency {value}ms"
        );
        Ok(value)
    }
}

fn checked_u32(value: usize, field: &str) -> AnyResult<u32> {
    u32::try_from(value).map_err(|_| anyhow::anyhow!("AISim {field} ({value}) exceeds u32"))
}

fn total_past_kv_tokens(
    batch_size: usize,
    active_kv_tokens: usize,
    total_kv_tokens: usize,
) -> usize {
    active_kv_tokens
        .saturating_sub(batch_size)
        .min(total_kv_tokens)
}

impl TimingModel for ForwardPassTimingModel {
    fn predict_iteration_ms(&self, ranks: &[RankWork]) -> AnyResult<Option<IterationMs>> {
        if ranks.is_empty() {
            return Ok(None);
        }
        // Only price multi-rank DP groups directly when the compiled model's
        // attention_dp matches `ranks.len()`. This preserves compatibility when
        // an explicit `with_fpm_model` override is reused across pools with
        // different DP widths.
        if ranks.len() > 1 {
            let expected_dp = self
                .model
                .deployment_topology()
                .map(|t| t.attention_dp as usize);
            if expected_dp.is_some_and(|dp| dp != ranks.len()) {
                return Ok(None);
            }
        }

        let mut metrics_by_rank = Vec::with_capacity(ranks.len());
        let mut any_work = false;
        for rank in ranks {
            let mut scheduled = ScheduledRequestMetrics::default();
            if let Some(prefill) = &rank.prefill
                && prefill.totals.batch_size > 0
                && prefill.totals.new_tokens > 0
            {
                scheduled.num_prefill_requests =
                    checked_u32(prefill.totals.batch_size, "prefill batch_size")?;
                scheduled.sum_prefill_tokens =
                    checked_u32(prefill.totals.new_tokens, "sum_prefill_tokens")?;
                scheduled.sum_prefill_kv_tokens =
                    checked_u32(prefill.totals.prefix_tokens, "sum_prefill_kv_tokens")?;
                any_work = true;
            }
            if let Some(decode) = &rank.decode
                && decode.batch_size > 0
            {
                let verify_batch = decode.batch_size.saturating_mul(decode.verify_width.max(1));
                let past_kv = total_past_kv_tokens(
                    decode.batch_size,
                    decode.active_kv_tokens,
                    decode.kv_bound_tokens,
                );
                scheduled.num_decode_requests =
                    checked_u32(verify_batch, "decode verification batch")?;
                scheduled.sum_decode_kv_tokens = checked_u32(past_kv, "sum_decode_kv_tokens")?;
                any_work = true;
            }
            metrics_by_rank.push(ForwardPassMetrics {
                scheduled_requests: scheduled,
                ..Default::default()
            });
        }

        if !any_work {
            return Ok(Some(IterationMs::new(0.0)));
        }

        let ms = self.estimate(&metrics_by_rank)?;
        Ok(Some(IterationMs::new(ms)))
    }

    fn predict_prefill_ms(
        &self,
        batch_size: usize,
        mean_isl: usize,
        mean_prefix: usize,
    ) -> AnyResult<f64> {
        if batch_size == 0 {
            return Ok(0.0);
        }
        let new_tokens = batch_size.saturating_mul(mean_isl.saturating_sub(mean_prefix));
        let prefix_tokens = batch_size.saturating_mul(mean_prefix);
        self.predict_prefill_totals_ms(batch_size, new_tokens, prefix_tokens)
    }

    fn predict_prefill_totals_ms(
        &self,
        batch_size: usize,
        new_tokens: usize,
        prefix_tokens: usize,
    ) -> AnyResult<f64> {
        if batch_size == 0 || new_tokens == 0 {
            return Ok(0.0);
        }
        let metrics = ForwardPassMetrics {
            scheduled_requests: ScheduledRequestMetrics {
                num_prefill_requests: checked_u32(batch_size, "prefill batch_size")?,
                sum_prefill_tokens: checked_u32(new_tokens, "sum_prefill_tokens")?,
                sum_prefill_kv_tokens: checked_u32(prefix_tokens, "sum_prefill_kv_tokens")?,
                ..Default::default()
            },
            ..Default::default()
        };
        self.estimate(&[metrics])
    }

    fn predict_decode_ms(
        &self,
        batch_size: usize,
        active_kv_tokens: usize,
        _mean_context_length: usize,
        total_kv_tokens: usize,
    ) -> AnyResult<f64> {
        if batch_size == 0 {
            return Ok(0.0);
        }
        let past_kv = total_past_kv_tokens(batch_size, active_kv_tokens, total_kv_tokens);
        let metrics = ForwardPassMetrics {
            scheduled_requests: ScheduledRequestMetrics {
                num_decode_requests: checked_u32(batch_size, "decode batch_size")?,
                sum_decode_kv_tokens: checked_u32(past_kv, "sum_decode_kv_tokens")?,
                ..Default::default()
            },
            ..Default::default()
        };
        self.estimate(&[metrics])
    }

    fn predict_mixed_pass_ms(
        &self,
        prefill: PrefillTotals,
        batch_size: usize,
        active_kv_tokens: usize,
        _mean_context_length: usize,
        total_kv_tokens: usize,
    ) -> AnyResult<Option<MixedPassMs>> {
        if prefill.batch_size == 0 || prefill.new_tokens == 0 || batch_size == 0 {
            return Ok(None);
        }
        let past_kv = total_past_kv_tokens(batch_size, active_kv_tokens, total_kv_tokens);
        let mixed_metrics = ForwardPassMetrics {
            scheduled_requests: ScheduledRequestMetrics {
                num_prefill_requests: checked_u32(prefill.batch_size, "prefill batch_size")?,
                sum_prefill_tokens: checked_u32(prefill.new_tokens, "sum_prefill_tokens")?,
                sum_prefill_kv_tokens: checked_u32(prefill.prefix_tokens, "sum_prefill_kv_tokens")?,
                num_decode_requests: checked_u32(batch_size, "decode batch_size")?,
                sum_decode_kv_tokens: checked_u32(past_kv, "sum_decode_kv_tokens")?,
                ..Default::default()
            },
            ..Default::default()
        };
        let total_ms = self.estimate(&[mixed_metrics])?;
        let prefill_ms = self
            .predict_prefill_totals_ms(
                prefill.batch_size,
                prefill.new_tokens,
                prefill.prefix_tokens,
            )?
            .min(total_ms);
        let decode_ms = (total_ms - prefill_ms).max(0.0);
        Ok(Some(MixedPassMs {
            prefill_ms,
            decode_ms,
        }))
    }
}

#[cfg(feature = "aisim-python")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FpmCacheKey {
    model: String,
    system: String,
    backend: ServingBackend,
    worker_type_tag: u8,
    tp: u32,
    pp: u32,
    dp: u32,
    ep: Option<u32>,
    precision: Option<String>,
    kv_block_size: Option<u32>,
    database_mode: AisimDatabaseMode,
    systems_paths: Vec<PathBuf>,
}

#[cfg(feature = "aisim-python")]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct KvCacheKey {
    model: String,
    system: String,
    backend: ServingBackend,
    worker_type_tag: u8,
    tp: u32,
    pp: u32,
    dp: u32,
    ep: Option<u32>,
    precision: Option<String>,
    block_size: usize,
    gpu_memory_utilization_bits: Option<u64>,
    max_num_seqs: Option<u32>,
    max_num_batched_tokens: Option<u32>,
    systems_paths: Vec<PathBuf>,
    allow_naive_fallback: bool,
}

#[cfg(feature = "aisim-python")]
fn model_backend_key(backend: ServingBackend) -> ServingBackend {
    match backend {
        ServingBackend::Generic => ServingBackend::Vllm,
        backend => backend,
    }
}

#[cfg(feature = "aisim-python")]
fn worker_type_tag(wt: ForwardPassWorkerType) -> u8 {
    match wt {
        ForwardPassWorkerType::Aggregated => 0,
        ForwardPassWorkerType::Prefill => 1,
        ForwardPassWorkerType::Decode => 2,
    }
}

/// Thread-safe cache of compiled `aisim-core` [`ForwardPassPerfModel`] handles
/// and native KV-cache budgets, shared across `rayon` parallel sweeps.
#[derive(Default)]
pub struct AisimModelCache {
    #[cfg(feature = "aisim-python")]
    fpm_models: RwLock<HashMap<FpmCacheKey, Arc<ForwardPassPerfModel>>>,
    #[cfg(feature = "aisim-python")]
    kv_budgets: RwLock<HashMap<KvCacheKey, ResolvedKvBudget>>,
    #[cfg(feature = "aisim-python")]
    compile_lock: Mutex<()>,
}

impl AisimModelCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of compiled [`ForwardPassPerfModel`] entries currently cached.
    pub fn cached_fpm_count(&self) -> usize {
        #[cfg(feature = "aisim-python")]
        {
            self.fpm_models
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .len()
        }
        #[cfg(not(feature = "aisim-python"))]
        {
            0
        }
    }

    /// Number of KV-cache estimate entries currently cached.
    pub fn cached_kv_count(&self) -> usize {
        #[cfg(feature = "aisim-python")]
        {
            self.kv_budgets
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .len()
        }
        #[cfg(not(feature = "aisim-python"))]
        {
            0
        }
    }

    /// Returns a cached compiled [`ForwardPassPerfModel`], compiling once via
    /// `ForwardPassPerfModel::best_available` on cache miss.
    #[cfg(feature = "aisim-python")]
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_build_fpm(
        &self,
        model: &str,
        sku: &GpuSku,
        backend: ServingBackend,
        worker_type: ForwardPassWorkerType,
        workers: &WorkerGroupSpec,
        database_mode: AisimDatabaseMode,
        systems_paths: &[PathBuf],
    ) -> Result<Arc<ForwardPassPerfModel>, SimError> {
        let key = FpmCacheKey {
            model: model.to_owned(),
            system: map_sku_to_aisim_system(sku),
            backend: model_backend_key(backend),
            worker_type_tag: worker_type_tag(worker_type),
            tp: workers.tensor_parallel_size.max(1),
            pp: workers.pipeline_parallel_size.max(1),
            dp: workers.data_parallel_size.max(1),
            ep: workers.expert_parallel_size,
            precision: workers.precision.clone(),
            kv_block_size: workers.kv_block_size,
            database_mode,
            systems_paths: systems_paths.to_vec(),
        };

        if let Some(existing) = self
            .fpm_models
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Ok(Arc::clone(existing));
        }

        // Serialize cache-miss compilations so identical configs under rayon
        // parallel sweeps are compiled once.
        let _guard = self.compile_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = self
            .fpm_models
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Ok(Arc::clone(existing));
        }

        let cfg = build_fpm_config(
            model,
            sku,
            backend,
            worker_type,
            workers,
            database_mode,
            systems_paths,
        );
        let built = build_ready_fpm(cfg, database_mode)?;
        let arc = Arc::new(built);
        self.fpm_models
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, Arc::clone(&arc));
        Ok(arc)
    }

    /// Returns a cached KV-cache budget computed via `aisim_core::estimate_kv_cache`.
    #[cfg(feature = "aisim-python")]
    #[allow(clippy::too_many_arguments)]
    pub fn get_or_estimate_kv(
        &self,
        model: &str,
        sku: &GpuSku,
        backend: ServingBackend,
        worker_type: ForwardPassWorkerType,
        workers: &WorkerGroupSpec,
        block_size: usize,
        systems_paths: &[PathBuf],
        allow_naive_fallback: bool,
    ) -> Result<ResolvedKvBudget, SimError> {
        let key = KvCacheKey {
            model: model.to_owned(),
            system: map_sku_to_aisim_system(sku),
            backend: model_backend_key(backend),
            worker_type_tag: worker_type_tag(worker_type),
            tp: workers.tensor_parallel_size.max(1),
            pp: workers.pipeline_parallel_size.max(1),
            dp: workers.data_parallel_size.max(1),
            ep: workers.expert_parallel_size,
            precision: workers.precision.clone(),
            block_size: block_size.max(1),
            gpu_memory_utilization_bits: workers.gpu_memory_utilization.map(f64::to_bits),
            max_num_seqs: workers.max_num_seqs,
            max_num_batched_tokens: workers.max_num_batched_tokens,
            systems_paths: systems_paths.to_vec(),
            allow_naive_fallback,
        };

        if let Some(&existing) = self
            .kv_budgets
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Ok(existing);
        }

        let _guard = self.compile_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&existing) = self
            .kv_budgets
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Ok(existing);
        }

        let req = build_kv_cache_request(
            model,
            sku,
            backend,
            worker_type,
            workers,
            block_size.max(1),
            systems_paths,
            allow_naive_fallback,
        );
        let budget = match estimate_kv_cache(req) {
            Ok(est) => {
                let effective_tokens = est
                    .tolerance_adjusted
                    .map_or(est.total_kv_size_tokens, |adj| adj.total_kv_size_tokens);
                let blocks = (effective_tokens / block_size.max(1) as u64).clamp(16, 1_048_576);
                let bytes_per_tok = usize::try_from(est.kv_size_per_token_bytes)
                    .ok()
                    .filter(|&b| b > 0);
                ResolvedKvBudget {
                    num_gpu_blocks: blocks as usize,
                    kv_bytes_per_token: bytes_per_tok,
                }
            }
            Err(err) if allow_naive_fallback => {
                tracing::warn!(
                    model,
                    system = %map_sku_to_aisim_system(sku),
                    error = %err,
                    "aisim_core::estimate_kv_cache failed; falling back to default engine KV block count"
                );
                let replay_backend = map_replay_backend(backend);
                ResolvedKvBudget {
                    num_gpu_blocks: aisim_core::engine::EngineConfig::for_backend(replay_backend)
                        .num_gpu_blocks,
                    kv_bytes_per_token: None,
                }
            }
            Err(err) => {
                return Err(SimError::Aisim(format!(
                    "estimate_kv_cache failed for model `{model}` on `{sku}`: {err}"
                )));
            }
        };

        self.kv_budgets
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, budget);
        Ok(budget)
    }
}

#[cfg(feature = "aisim-python")]
fn build_ready_fpm(
    cfg: ForwardPassPerfModelConfig,
    requested_mode: AisimDatabaseMode,
) -> Result<ForwardPassPerfModel, SimError> {
    let try_build = |c: ForwardPassPerfModelConfig| -> Result<ForwardPassPerfModel, SimError> {
        let model = ForwardPassPerfModel::best_available(c).map_err(|e| {
            SimError::Aisim(format!("ForwardPassPerfModel::best_available failed: {e}"))
        })?;
        let diag = model.diagnostics();
        if diag.readiness != ForwardPassPerfReadiness::Ready {
            return Err(SimError::Aisim(format!(
                "AISim ForwardPassPerfModel is not ready (readiness={:?}, warning={:?})",
                diag.readiness, diag.last_warning
            )));
        }
        Ok(model)
    };

    match try_build(cfg.clone()) {
        Ok(model) => Ok(model),
        Err(hybrid_err) if requested_mode == AisimDatabaseMode::Hybrid => {
            tracing::warn!(
                model = %cfg.model,
                system = %cfg.system,
                backend = ?cfg.backend,
                error = %hybrid_err,
                "AISim Hybrid model unavailable; retrying with DatabaseMode::Sol"
            );
            let mut sol_cfg = cfg;
            sol_cfg.database_mode = DatabaseMode::Sol;
            try_build(sol_cfg)
        }
        Err(err) => Err(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_gpu_skus_to_canonical_aisim_system_names() {
        let cases = [
            ("GB300", "gb300"),
            ("GB200", "gb200"),
            ("B300", "b300_sxm"),
            ("B200", "b200_sxm"),
            ("H200", "h200_sxm"),
            ("H100", "h100_sxm"),
            ("A100", "a100_sxm"),
            ("L40S", "l40s"),
            ("h200_sxm", "h200_sxm"),
            ("h100_pcie", "h100_pcie"),
            ("H100-PCIE", "h100_pcie"),
            ("rtx_pro_6000_server", "rtx_pro_6000_server"),
        ];
        for (input, expected) in cases {
            let sku = GpuSku::new(input).unwrap();
            assert_eq!(map_sku_to_aisim_system(&sku), expected, "input={input}");
        }
    }

    #[test]
    fn builds_consistent_parallelism_and_quantization_in_fpm_config() {
        let workers = WorkerGroupSpec {
            replicas: 2,
            tensor_parallel_size: 4,
            pipeline_parallel_size: 1,
            data_parallel_size: 2,
            expert_parallel_size: Some(4),
            max_num_seqs: Some(128),
            max_num_batched_tokens: Some(8_192),
            kv_block_size: Some(64),
            gpu_memory_utilization: Some(0.90),
            enable_prefix_caching: true,
            precision: Some("fp8".to_owned()),
        };
        let sku = GpuSku::new("H200").unwrap();
        let cfg = build_fpm_config(
            "Qwen/Qwen3-30B-A3B",
            &sku,
            ServingBackend::Vllm,
            ForwardPassWorkerType::Aggregated,
            &workers,
            AisimDatabaseMode::Hybrid,
            &[],
        );
        assert_eq!(cfg.system, "h200_sxm");
        assert_eq!(cfg.backend, BackendKind::Vllm);
        assert_eq!(cfg.tp, 4);
        assert_eq!(cfg.attention_dp, 2);
        // tp(4) * dp(2) = 8 == moe_tp(2) * moe_ep(4)
        assert_eq!(cfg.moe_tp_size, Some(2));
        assert_eq!(cfg.moe_ep_size, Some(4));
        assert_eq!(cfg.gemm_quant_mode.as_deref(), Some("fp8"));
        assert_eq!(cfg.moe_quant_mode.as_deref(), Some("fp8"));
        assert_eq!(cfg.kvcache_quant_mode.as_deref(), Some("fp8"));
        assert_eq!(cfg.fmha_quant_mode, None);
        assert_eq!(cfg.database_mode, DatabaseMode::Hybrid);
    }
}
