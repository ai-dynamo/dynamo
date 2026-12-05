// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hardware SKU catalog, open-source model geometry profiles, and physics-grounded
//! [`aisim_core::TimingModel`] implementation (with optional
//! [`aisim_core::ForwardPassPerfModel`] FPM plug-in) for heterogeneous fleet simulation.

use std::collections::BTreeMap;
use std::sync::Arc;

use aisim_core::engine::{MixedPassMs, PrefillTotals, TimingModel};
use aisim_core::{ForwardPassMetrics, ForwardPassPerfModel, ScheduledRequestMetrics};
use anyhow::Result;
use gp_schema::{GpuSku, PoolTopology, WorkerGroupSpec};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Role of a worker group inside a pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PoolRole {
    Aggregated,
    Prefill,
    Decode,
}

/// Published hardware performance characteristics for one GPU SKU.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GpuHardwareSpec {
    pub sku: String,
    /// HBM capacity per GPU in gigabytes.
    pub hbm_capacity_gb: f64,
    /// Peak HBM memory bandwidth per GPU in GB/s.
    pub hbm_bandwidth_gbps: f64,
    /// Dense Tensor Core BF16/FP16 peak TFLOPS.
    pub bf16_tflops: f64,
    /// Dense Tensor Core FP8 peak TFLOPS (None if hardware lacks native FP8).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fp8_tflops: Option<f64>,
    /// Dense Tensor Core FP4 peak TFLOPS (None if hardware lacks native FP4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fp4_tflops: Option<f64>,
    /// Intra-node interconnect bandwidth per GPU in GB/s (e.g., NVLink).
    pub interconnect_bandwidth_gbps: f64,
    /// Typical GPUs per node for this SKU.
    pub default_gpus_per_node: u32,
}

impl GpuHardwareSpec {
    /// Returns effective peak TFLOPS and weight bytes per parameter for `precision`.
    pub fn precision_profile(&self, precision: Option<&str>) -> (f64, f64) {
        match precision.map(str::to_ascii_lowercase).as_deref() {
            Some("fp4" | "nvfp4" | "int4") => {
                if let Some(fp4) = self.fp4_tflops {
                    (fp4, 0.55)
                } else if let Some(fp8) = self.fp8_tflops {
                    (fp8, 0.55)
                } else {
                    (self.bf16_tflops, 0.55)
                }
            }
            Some("fp8" | "fp8_e4m3" | "int8") => {
                if let Some(fp8) = self.fp8_tflops {
                    (fp8, 1.0)
                } else {
                    (self.bf16_tflops, 1.0)
                }
            }
            _ => (self.bf16_tflops, 2.0),
        }
    }
}

/// Extensible hardware catalog mapping [`GpuSku`] names to [`GpuHardwareSpec`].
#[derive(Clone, Debug)]
pub struct HardwareCatalog {
    specs: BTreeMap<String, GpuHardwareSpec>,
}

impl Default for HardwareCatalog {
    fn default() -> Self {
        let mut catalog = Self {
            specs: BTreeMap::new(),
        };
        for spec in built_in_gpu_specs() {
            catalog.insert(spec);
        }
        catalog
    }
}

impl HardwareCatalog {
    pub fn insert(&mut self, spec: GpuHardwareSpec) {
        self.specs.insert(normalize_sku_key(&spec.sku), spec);
    }

    /// Resolves a GPU SKU by normalized name (case-insensitive, stripping
    /// common suffixes like `_SXM`, `-SXM`, `-NVL`, `-80GB`). Falls back to a
    /// conservative H100-class spec for unrecognized custom SKUs.
    pub fn resolve(&self, sku: &GpuSku) -> GpuHardwareSpec {
        let key = normalize_sku_key(sku.as_str());
        if let Some(found) = self.specs.get(&key) {
            return found.clone();
        }
        for (known_key, spec) in &self.specs {
            if key.starts_with(known_key) {
                return spec.clone();
            }
        }
        GpuHardwareSpec {
            sku: sku.as_str().to_owned(),
            hbm_capacity_gb: 80.0,
            hbm_bandwidth_gbps: 3_350.0,
            bf16_tflops: 989.0,
            fp8_tflops: Some(1_979.0),
            fp4_tflops: None,
            interconnect_bandwidth_gbps: 900.0,
            default_gpus_per_node: 8,
        }
    }
}

fn normalize_sku_key(raw: &str) -> String {
    raw.trim().to_ascii_uppercase().replace(['-', '_', ' '], "")
}

fn built_in_gpu_specs() -> Vec<GpuHardwareSpec> {
    vec![
        GpuHardwareSpec {
            sku: "GB300".to_owned(),
            hbm_capacity_gb: 288.0,
            hbm_bandwidth_gbps: 8_000.0,
            bf16_tflops: 2_500.0,
            fp8_tflops: Some(5_000.0),
            fp4_tflops: Some(10_000.0),
            interconnect_bandwidth_gbps: 1_800.0,
            default_gpus_per_node: 4,
        },
        GpuHardwareSpec {
            sku: "GB200".to_owned(),
            hbm_capacity_gb: 192.0,
            hbm_bandwidth_gbps: 8_000.0,
            bf16_tflops: 2_250.0,
            fp8_tflops: Some(4_500.0),
            fp4_tflops: Some(9_000.0),
            interconnect_bandwidth_gbps: 1_800.0,
            default_gpus_per_node: 4,
        },
        GpuHardwareSpec {
            sku: "B200".to_owned(),
            hbm_capacity_gb: 192.0,
            hbm_bandwidth_gbps: 8_000.0,
            bf16_tflops: 2_250.0,
            fp8_tflops: Some(4_500.0),
            fp4_tflops: Some(9_000.0),
            interconnect_bandwidth_gbps: 1_800.0,
            default_gpus_per_node: 8,
        },
        GpuHardwareSpec {
            sku: "B100".to_owned(),
            hbm_capacity_gb: 192.0,
            hbm_bandwidth_gbps: 8_000.0,
            bf16_tflops: 1_750.0,
            fp8_tflops: Some(3_500.0),
            fp4_tflops: Some(7_000.0),
            interconnect_bandwidth_gbps: 1_800.0,
            default_gpus_per_node: 8,
        },
        GpuHardwareSpec {
            sku: "H200".to_owned(),
            hbm_capacity_gb: 141.0,
            hbm_bandwidth_gbps: 4_800.0,
            bf16_tflops: 989.0,
            fp8_tflops: Some(1_979.0),
            fp4_tflops: None,
            interconnect_bandwidth_gbps: 900.0,
            default_gpus_per_node: 8,
        },
        GpuHardwareSpec {
            sku: "H100".to_owned(),
            hbm_capacity_gb: 80.0,
            hbm_bandwidth_gbps: 3_350.0,
            bf16_tflops: 989.0,
            fp8_tflops: Some(1_979.0),
            fp4_tflops: None,
            interconnect_bandwidth_gbps: 900.0,
            default_gpus_per_node: 8,
        },
        GpuHardwareSpec {
            sku: "L40S".to_owned(),
            hbm_capacity_gb: 48.0,
            hbm_bandwidth_gbps: 864.0,
            bf16_tflops: 362.0,
            fp8_tflops: Some(733.0),
            fp4_tflops: None,
            interconnect_bandwidth_gbps: 64.0,
            default_gpus_per_node: 8,
        },
        GpuHardwareSpec {
            sku: "A100".to_owned(),
            hbm_capacity_gb: 80.0,
            hbm_bandwidth_gbps: 2_039.0,
            bf16_tflops: 312.0,
            fp8_tflops: None,
            fp4_tflops: None,
            interconnect_bandwidth_gbps: 600.0,
            default_gpus_per_node: 8,
        },
    ]
}

/// Architectural geometry of an open-source LLM used for roofline latency and
/// KV-cache sizing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelProfile {
    pub name: String,
    /// Active parameters per token in billions.
    pub active_params_b: f64,
    /// Total resident parameters in billions (equals `active_params_b` for dense models).
    pub total_params_b: f64,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub is_moe: bool,
}

impl ModelProfile {
    /// Infers an open-source [`ModelProfile`] from a model identifier string
    /// (e.g., `"meta-llama/Llama-3.3-70B-Instruct"`, `"Qwen/Qwen3-32B"`,
    /// `"deepseek-ai/DeepSeek-R1"`).
    pub fn from_model_name(model_name: &str) -> Self {
        let lower = model_name.to_ascii_lowercase();
        if lower.contains("deepseek-r1") || lower.contains("deepseek-v3") || lower.contains("671b")
        {
            return Self {
                name: model_name.to_owned(),
                active_params_b: 37.0,
                total_params_b: 671.0,
                num_layers: 61,
                hidden_size: 7_168,
                num_kv_heads: 8,
                head_dim: 128,
                is_moe: true,
            };
        }
        if lower.contains("405b") {
            return Self {
                name: model_name.to_owned(),
                active_params_b: 405.0,
                total_params_b: 405.0,
                num_layers: 126,
                hidden_size: 16_384,
                num_kv_heads: 8,
                head_dim: 128,
                is_moe: false,
            };
        }
        if lower.contains("235b") {
            return Self {
                name: model_name.to_owned(),
                active_params_b: 22.0,
                total_params_b: 235.0,
                num_layers: 94,
                hidden_size: 4_096,
                num_kv_heads: 4,
                head_dim: 128,
                is_moe: true,
            };
        }
        if lower.contains("70b") || lower.contains("72b") {
            return Self {
                name: model_name.to_owned(),
                active_params_b: 70.6,
                total_params_b: 70.6,
                num_layers: 80,
                hidden_size: 8_192,
                num_kv_heads: 8,
                head_dim: 128,
                is_moe: false,
            };
        }
        if lower.contains("32b") || lower.contains("34b") {
            return Self {
                name: model_name.to_owned(),
                active_params_b: 32.8,
                total_params_b: 32.8,
                num_layers: 64,
                hidden_size: 5_120,
                num_kv_heads: 8,
                head_dim: 128,
                is_moe: false,
            };
        }
        if lower.contains("8b") || lower.contains("7b") {
            return Self {
                name: model_name.to_owned(),
                active_params_b: 8.0,
                total_params_b: 8.0,
                num_layers: 32,
                hidden_size: 4_096,
                num_kv_heads: 8,
                head_dim: 128,
                is_moe: false,
            };
        }

        // Generic parameter-count parser (e.g., "model-14b", "model-120b").
        let params_b = parse_billions_hint(&lower).unwrap_or(70.0);
        let scale = (params_b / 70.0).clamp(0.1, 6.0);
        Self {
            name: model_name.to_owned(),
            active_params_b: params_b,
            total_params_b: params_b,
            num_layers: ((80.0 * scale.cbrt()).round() as usize).clamp(24, 128),
            hidden_size: ((8_192.0 * scale.cbrt()).round() as usize).clamp(2_048, 16_384),
            num_kv_heads: 8,
            head_dim: 128,
            is_moe: lower.contains("moe") || lower.contains("mixtral"),
        }
    }

    /// Bytes of KV cache stored per token across all layers (before TP sharding).
    pub fn kv_bytes_per_token(&self, precision: Option<&str>) -> usize {
        let elem_bytes: usize = match precision.map(str::to_ascii_lowercase).as_deref() {
            Some("fp8" | "fp8_e4m3" | "fp4" | "nvfp4") => 1,
            _ => 2,
        };
        // 2 (K and V) * num_layers * num_kv_heads * head_dim * elem_bytes.
        (2 * self.num_layers * self.num_kv_heads * self.head_dim * elem_bytes).max(1_024)
    }
}

fn parse_billions_hint(lower: &str) -> Option<f64> {
    for token in lower.split(['-', '_', '/', ' ']) {
        if let Some(prefix) = token.strip_suffix('b')
            && !prefix.is_empty()
            && let Ok(val) = prefix.parse::<f64>()
            && val.is_finite()
            && (0.5..=2_000.0).contains(&val)
        {
            return Some(val);
        }
    }
    None
}

/// Estimates usable KV-cache block capacity (`num_gpu_blocks`) for one worker rank.
pub fn estimate_num_gpu_blocks(
    hw: &GpuHardwareSpec,
    model: &ModelProfile,
    workers: &WorkerGroupSpec,
    block_size: usize,
) -> usize {
    let (_, weight_bytes_per_param) = hw.precision_profile(workers.precision.as_deref());
    let tp = workers.tensor_parallel_size.max(1) as f64;
    let pp = workers.pipeline_parallel_size.max(1) as f64;
    let ep = workers.expert_parallel_size.unwrap_or(1).max(1) as f64;
    let util = workers
        .gpu_memory_utilization
        .unwrap_or(0.90)
        .clamp(0.5, 0.98);

    let total_hbm_bytes = hw.hbm_capacity_gb * 1e9 * util;
    let shard_divisor = if model.is_moe {
        (tp * pp * ep.sqrt()).max(1.0)
    } else {
        (tp * pp).max(1.0)
    };
    let weights_per_gpu_bytes =
        (model.total_params_b * 1e9 * weight_bytes_per_param) / shard_divisor;
    // Reserve modest workspace/activation memory (10% of usable HBM, min 4 GB).
    let activation_reserve = (total_hbm_bytes * 0.10).max(4e9);
    let kv_budget_per_gpu = (total_hbm_bytes - weights_per_gpu_bytes - activation_reserve).max(4e9);
    // Total rank KV budget across TP GPUs (KV heads shard across TP).
    let rank_kv_budget_bytes = kv_budget_per_gpu * tp;
    let bytes_per_block =
        (model.kv_bytes_per_token(workers.precision.as_deref()) * block_size.max(1)) as f64;

    ((rank_kv_budget_bytes / bytes_per_block).floor() as usize).clamp(512, 262_144)
}

/// Rough arrival-time sustainable token throughput estimate (tokens/sec) for a
/// pool, used strictly by [`crate::routing::RoutingEvaluator`] for spillover
/// load-ratio estimation without peeking at ground-truth execution outputs.
pub fn estimate_pool_capacity_tps(
    catalog: &HardwareCatalog,
    model: &ModelProfile,
    topology: &PoolTopology,
) -> f64 {
    match topology {
        PoolTopology::Aggregated { sku, workers } => {
            let hw = catalog.resolve(sku);
            let single_worker_tps =
                estimate_worker_group_tps(&hw, model, workers, PoolRole::Aggregated);
            single_worker_tps * workers.replicas as f64
        }
        PoolTopology::Disaggregated {
            prefill_sku,
            prefill,
            decode_sku,
            decode,
            ..
        } => {
            let p_hw = catalog.resolve(prefill_sku);
            let d_hw = catalog.resolve(decode_sku);
            let p_tps = estimate_worker_group_tps(&p_hw, model, prefill, PoolRole::Prefill)
                * prefill.replicas as f64;
            let d_tps = estimate_worker_group_tps(&d_hw, model, decode, PoolRole::Decode)
                * decode.replicas as f64;
            // Disaggregated throughput is bounded by the tighter of prefill & decode capacity,
            // weighted to reflect realistic ISL/OSL ratio (~4:1 prefill:decode token mix).
            (p_tps * 0.8 + d_tps * 2.5).min(p_tps.max(d_tps))
        }
    }
}

fn estimate_worker_group_tps(
    hw: &GpuHardwareSpec,
    model: &ModelProfile,
    workers: &WorkerGroupSpec,
    role: PoolRole,
) -> f64 {
    let (peak_tflops, elem_bytes) = hw.precision_profile(workers.precision.as_deref());
    let tp = workers.tensor_parallel_size.max(1) as f64;
    let dp = workers.data_parallel_size.max(1) as f64;
    let pp = workers.pipeline_parallel_size.max(1) as f64;
    let flops_per_token = 2.0 * model.active_params_b * 1e9;
    let effective_flops = peak_tflops * 1e12 * 0.45 * tp * dp * pp;
    let compute_tps = effective_flops / flops_per_token.max(1.0);
    let weight_bytes = model.active_params_b * 1e9 * elem_bytes;
    let max_batch = workers.max_num_seqs.unwrap_or(128).min(256) as f64;
    let bw_tps = (hw.hbm_bandwidth_gbps * 1e9 * 0.55 * tp * dp * pp / weight_bytes.max(1.0))
        * (max_batch * 0.25).max(1.0);

    match role {
        PoolRole::Prefill => compute_tps,
        PoolRole::Decode => bw_tps.min(compute_tps),
        PoolRole::Aggregated => (compute_tps * 0.70).min(bw_tps * 1.4),
    }
    .max(250.0)
}

/// Physics-grounded SKU roofline [`TimingModel`] for `aisim-core`, optionally
/// backed by a live or pre-trained [`aisim_core::ForwardPassPerfModel`].
pub struct SkuRooflineTimingModel {
    hw: GpuHardwareSpec,
    model: ModelProfile,
    role: PoolRole,
    tp: usize,
    pp: usize,
    ep: usize,
    peak_tflops: f64,
    weight_bytes_per_param: f64,
    kv_bytes_per_token: usize,
    fpm: Option<Arc<ForwardPassPerfModel>>,
}

impl SkuRooflineTimingModel {
    pub fn new(
        hw: GpuHardwareSpec,
        model: ModelProfile,
        workers: &WorkerGroupSpec,
        role: PoolRole,
    ) -> Self {
        let (peak_tflops, weight_bytes_per_param) =
            hw.precision_profile(workers.precision.as_deref());
        let kv_bytes_per_token = model.kv_bytes_per_token(workers.precision.as_deref());
        Self {
            hw,
            model,
            role,
            tp: workers.tensor_parallel_size.max(1) as usize,
            pp: workers.pipeline_parallel_size.max(1) as usize,
            ep: workers.expert_parallel_size.unwrap_or(1).max(1) as usize,
            peak_tflops,
            weight_bytes_per_param,
            kv_bytes_per_token,
            fpm: None,
        }
    }

    /// Attaches an optional [`aisim_core::ForwardPassPerfModel`]. When the FPM
    /// store is ready, forward-pass latency queries delegate to it first and
    /// fall back to the SKU roofline model otherwise.
    pub fn with_fpm_model(mut self, fpm: Arc<ForwardPassPerfModel>) -> Self {
        self.fpm = Some(fpm);
        self
    }

    fn try_fpm_prefill(
        &self,
        batch_size: usize,
        new_tokens: usize,
        prefix_tokens: usize,
    ) -> Option<f64> {
        let fpm = self.fpm.as_ref()?;
        let metrics = ForwardPassMetrics {
            scheduled_requests: ScheduledRequestMetrics {
                num_prefill_requests: u32::try_from(batch_size).ok()?,
                sum_prefill_tokens: u32::try_from(new_tokens).ok()?,
                sum_prefill_kv_tokens: u32::try_from(prefix_tokens).ok()?,
                ..Default::default()
            },
            ..Default::default()
        };
        fpm.estimate_forward_pass_time_ms(&[metrics])
            .ok()
            .flatten()
            .filter(|v| v.is_finite() && *v > 0.0)
    }

    fn try_fpm_decode(&self, batch_size: usize, total_kv_tokens: usize) -> Option<f64> {
        let fpm = self.fpm.as_ref()?;
        let metrics = ForwardPassMetrics {
            scheduled_requests: ScheduledRequestMetrics {
                num_decode_requests: u32::try_from(batch_size).ok()?,
                sum_decode_kv_tokens: u32::try_from(total_kv_tokens).ok()?,
                ..Default::default()
            },
            ..Default::default()
        };
        fpm.estimate_forward_pass_time_ms(&[metrics])
            .ok()
            .flatten()
            .filter(|v| v.is_finite() && *v > 0.0)
    }

    fn comm_overhead_ms(&self, tokens: usize) -> f64 {
        let mut comm_ms = 0.0;
        let elem_bytes = self.weight_bytes_per_param.max(1.0);
        let msg_bytes = tokens as f64 * self.model.hidden_size as f64 * elem_bytes;
        let bw_bytes_per_ms = self.hw.interconnect_bandwidth_gbps * 1e6;

        if self.tp > 1 {
            let ring_factor = 2.0 * (self.tp as f64 - 1.0) / self.tp as f64;
            // 2 all-reduces per transformer layer (attention + MLP).
            let per_layer_bw_ms = (ring_factor * msg_bytes) / bw_bytes_per_ms.max(1.0);
            let per_layer_lat_ms = 0.008;
            comm_ms += (2.0 * self.model.num_layers as f64) * (per_layer_bw_ms + per_layer_lat_ms);
        }
        if self.pp > 1 {
            let stage_hops = (self.pp - 1) as f64;
            comm_ms += stage_hops * (msg_bytes / bw_bytes_per_ms.max(1.0) + 0.04);
        }
        if self.ep > 1 {
            comm_ms += self.model.num_layers as f64
                * (0.010 + (msg_bytes * 0.5) / bw_bytes_per_ms.max(1.0));
        }
        comm_ms
    }

    fn roofline_prefill_ms(
        &self,
        batch_size: usize,
        new_tokens: usize,
        prefix_tokens: usize,
    ) -> f64 {
        if batch_size == 0 || new_tokens == 0 {
            return 0.05;
        }
        let tp = self.tp as f64;
        let pp = self.pp as f64;
        let parallel_compute = tp * pp;

        // Effective MFU ramps up with token count (small prefills are launch/BW bound).
        let mfu = if new_tokens < 128 {
            0.22
        } else if new_tokens < 512 {
            0.38
        } else {
            0.52
        };
        let effective_flops_per_ms = self.peak_tflops * 1e9 * mfu * parallel_compute;

        // Linear projections: 2 * active_params * new_tokens.
        let linear_flops = 2.0 * self.model.active_params_b * 1e9 * new_tokens as f64;
        // Attention compute over (new_tokens / 2 + prefix_tokens) context per request.
        let mean_new = (new_tokens as f64 / batch_size.max(1) as f64).max(1.0);
        let mean_prefix = prefix_tokens as f64 / batch_size.max(1) as f64;
        let attn_flops = 4.0
            * self.model.num_layers as f64
            * self.model.hidden_size as f64
            * new_tokens as f64
            * (0.5 * mean_new + mean_prefix);
        let compute_ms = (linear_flops + attn_flops) / effective_flops_per_ms.max(1.0);

        // HBM traffic: read active weights once + read cached prefix KV + write new KV.
        let weight_bytes =
            (self.model.active_params_b * 1e9 * self.weight_bytes_per_param) / parallel_compute;
        let kv_bytes = ((prefix_tokens + new_tokens) as f64 * self.kv_bytes_per_token as f64) / tp;
        let effective_bw_bytes_per_ms = self.hw.hbm_bandwidth_gbps * 1e6 * 0.65;
        let memory_ms = (weight_bytes + kv_bytes) / effective_bw_bytes_per_ms.max(1.0);

        // Roofline combination (smooth max + communication + kernel launch overhead).
        let kernel_launch_ms = 0.25;
        let base_ms = compute_ms.max(memory_ms) + 0.15 * compute_ms.min(memory_ms);
        (base_ms + self.comm_overhead_ms(new_tokens) + kernel_launch_ms).max(0.1)
    }

    fn roofline_decode_ms(
        &self,
        batch_size: usize,
        active_kv_tokens: usize,
        total_kv_tokens: usize,
    ) -> f64 {
        if batch_size == 0 {
            return 0.05;
        }
        let tp = self.tp as f64;
        let pp = self.pp as f64;
        let parallel = tp * pp;

        let weight_bytes =
            (self.model.active_params_b * 1e9 * self.weight_bytes_per_param) / parallel;
        let kv_tokens = total_kv_tokens.max(active_kv_tokens).max(batch_size) as f64;
        let kv_bytes = (kv_tokens * self.kv_bytes_per_token as f64) / tp;
        let effective_bw_bytes_per_ms = self.hw.hbm_bandwidth_gbps * 1e6 * 0.62;
        let memory_ms = (weight_bytes + kv_bytes) / effective_bw_bytes_per_ms.max(1.0);

        // Compute term matters at large decode batch sizes.
        let linear_flops = 2.0 * self.model.active_params_b * 1e9 * batch_size as f64;
        let effective_flops_per_ms = self.peak_tflops * 1e9 * 0.42 * parallel;
        let compute_ms = linear_flops / effective_flops_per_ms.max(1.0);

        let role_efficiency = match self.role {
            // Dedicated decode pools avoid prefill cache-line pollution & chunking overhead.
            PoolRole::Decode => 0.94,
            PoolRole::Aggregated | PoolRole::Prefill => 1.0,
        };
        let kernel_launch_ms = 0.18;
        let base_ms =
            (memory_ms.max(compute_ms) + 0.12 * memory_ms.min(compute_ms)) * role_efficiency;
        (base_ms + self.comm_overhead_ms(batch_size) + kernel_launch_ms).max(0.1)
    }
}

impl TimingModel for SkuRooflineTimingModel {
    fn predict_prefill_ms(
        &self,
        batch_size: usize,
        mean_isl: usize,
        mean_prefix: usize,
    ) -> Result<f64> {
        let new_tokens = batch_size.saturating_mul(mean_isl);
        let prefix_tokens = batch_size.saturating_mul(mean_prefix);
        self.predict_prefill_totals_ms(batch_size, new_tokens, prefix_tokens)
    }

    fn predict_prefill_totals_ms(
        &self,
        batch_size: usize,
        new_tokens: usize,
        prefix_tokens: usize,
    ) -> Result<f64> {
        if let Some(ms) = self.try_fpm_prefill(batch_size, new_tokens, prefix_tokens) {
            return Ok(ms);
        }
        Ok(self.roofline_prefill_ms(batch_size, new_tokens, prefix_tokens))
    }

    fn predict_decode_ms(
        &self,
        batch_size: usize,
        active_kv_tokens: usize,
        _mean_context_length: usize,
        total_kv_tokens: usize,
    ) -> Result<f64> {
        if let Some(ms) = self.try_fpm_decode(batch_size, total_kv_tokens) {
            return Ok(ms);
        }
        Ok(self.roofline_decode_ms(batch_size, active_kv_tokens, total_kv_tokens))
    }

    fn predict_mixed_pass_ms(
        &self,
        prefill: PrefillTotals,
        batch_size: usize,
        active_kv_tokens: usize,
        mean_context_length: usize,
        total_kv_tokens: usize,
    ) -> Result<Option<MixedPassMs>> {
        // In aggregated pools, chunked prefill and active decode sequences share
        // the same forward pass, creating realistic prefill-decode interference.
        let prefill_ms = self.predict_prefill_totals_ms(
            prefill.batch_size,
            prefill.new_tokens,
            prefill.prefix_tokens,
        )?;
        let decode_ms = self.predict_decode_ms(
            batch_size,
            active_kv_tokens,
            mean_context_length,
            total_kv_tokens,
        )?;
        // Shared SM/HBM contention adds ~12% overhead to the co-scheduled decode step.
        Ok(Some(MixedPassMs {
            prefill_ms,
            decode_ms: decode_ms * 1.12,
        }))
    }
}
