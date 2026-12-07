// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A pool's engine configuration, and the AISim replay it becomes.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use aisim_core::engine::{Backend, EngineConfig, TimingModelConfig};
use aisim_core::replay::{
    AggregatedRoundRobinPlacement, CURRENT_REPLAY_SPEC_VERSION, NoEngineEvents, NoReplayMetadata,
    PoolRoundRobinPlacement, ReplayAdapters, ReplayComposition, ReplayEngineConfig,
    ReplayRoleConfig, ReplayScalingDecision, ReplayScalingPolicy, ReplayScalingSnapshot,
    ReplaySpec, ReplayTopology, SlaThresholds, WorkerPoolSpec, WorkerTopology,
};
use anyhow::{Result as AnyResult, bail};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineMode {
    #[default]
    Aggregated,
    Disaggregated,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineBackend {
    #[default]
    Vllm,
    Sglang,
    Trtllm,
}

impl From<EngineBackend> for Backend {
    fn from(backend: EngineBackend) -> Self {
        match backend {
            EngineBackend::Vllm => Backend::Vllm,
            EngineBackend::Sglang => Backend::Sglang,
            EngineBackend::Trtllm => Backend::Trtllm,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ParallelismConfig {
    pub tensor: u32,
    pub attention_data: u32,
}

impl Default for ParallelismConfig {
    fn default() -> Self {
        Self {
            tensor: 1,
            attention_data: 1,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct KvCacheConfig {
    pub block_size: usize,
    pub prefix_caching: bool,
    /// Per worker.
    pub num_gpu_blocks: Option<usize>,
}

impl Default for KvCacheConfig {
    fn default() -> Self {
        Self {
            block_size: 64,
            prefix_caching: true,
            num_gpu_blocks: None,
        }
    }
}

const DEFAULT_GPU_BLOCKS: usize = 16_384;

/// A pool's engines, in the gym's `EngineSpec` shape. Unknown keys are
/// ignored.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PoolEngineConfig {
    pub mode: EngineMode,
    /// GPU class, which scales the timing model; see [`hardware_speedup`].
    pub hardware: String,
    pub backend: EngineBackend,
    pub context_length: Option<usize>,
    pub max_batched_tokens: usize,
    pub max_sequences: usize,
    /// Workers of an aggregated pool, and the default role size of a
    /// disaggregated one.
    pub replicas: usize,
    pub prefill_replicas: Option<usize>,
    pub decode_replicas: Option<usize>,
    pub parallelism: Option<ParallelismConfig>,
    pub kv_cache: KvCacheConfig,
    pub speedup_ratio: f64,
    pub timing_model: TimingModelConfig,
    /// Applies to workers added by scaling; a pool generation joins the
    /// router this long after it starts.
    pub startup_delay_ms: f64,
    pub handoff_latency_ms: f64,
}

impl Default for PoolEngineConfig {
    fn default() -> Self {
        Self {
            mode: EngineMode::Aggregated,
            hardware: "h100_sxm".into(),
            backend: EngineBackend::Vllm,
            context_length: None,
            max_batched_tokens: 8192,
            max_sequences: 256,
            replicas: 1,
            prefill_replicas: None,
            decode_replicas: None,
            parallelism: None,
            kv_cache: KvCacheConfig::default(),
            speedup_ratio: 1.0,
            timing_model: TimingModelConfig::Polynomial,
            startup_delay_ms: 0.0,
            handoff_latency_ms: 0.0,
        }
    }
}

/// Relative (prefill, decode) speed of a GPU class against H100. The
/// built-in timing models are hardware-neutral; this keeps GPU classes
/// ordered until a calibrated per-hardware model is wired in.
pub fn hardware_speedup(hardware: &str) -> (f64, f64) {
    const PROFILES: [(&str, f64, f64); 7] = [
        ("gb200", 2.25, 1.733),
        ("b200", 1.9, 1.467),
        ("h200", 1.3, 1.167),
        ("h100", 1.0, 1.0),
        ("a100", 0.6, 0.667),
        ("l40s", 0.5, 0.6),
        ("cpu", 0.8, 1.067),
    ];
    let hw = hardware.to_ascii_lowercase();
    PROFILES
        .iter()
        .find(|(prefix, _, _)| hw.contains(prefix))
        .map(|&(_, p, d)| (p, d))
        .unwrap_or((0.9, 0.933))
}

impl PoolEngineConfig {
    pub fn prefill_workers(&self) -> usize {
        self.prefill_replicas.unwrap_or(self.replicas).max(1)
    }

    pub fn decode_workers(&self) -> usize {
        match self.mode {
            EngineMode::Aggregated => self.replicas.max(1),
            EngineMode::Disaggregated => self.decode_replicas.unwrap_or(self.replicas).max(1),
        }
    }

    /// Sequences the pool can run at once.
    pub fn max_concurrency(&self) -> u64 {
        let dp = self
            .parallelism
            .as_ref()
            .map_or(1, |p| p.attention_data.max(1));
        (self.max_sequences * self.decode_workers() * dp as usize).max(1) as u64
    }

    /// KV blocks across the pool's decode (or aggregated) workers.
    pub fn total_kv_blocks(&self) -> u64 {
        let dp = self
            .parallelism
            .as_ref()
            .map_or(1, |p| p.attention_data.max(1));
        let per_worker = self.kv_cache.num_gpu_blocks.unwrap_or(DEFAULT_GPU_BLOCKS);
        (per_worker * self.decode_workers() * dp as usize).max(1) as u64
    }

    /// Set the worker count of an aggregated pool, or scale both roles of a
    /// disaggregated pool by the same factor.
    pub fn scale_to(&mut self, workers: usize) {
        let workers = workers.max(1);
        match self.mode {
            EngineMode::Aggregated => self.replicas = workers,
            EngineMode::Disaggregated => {
                let factor = workers as f64 / self.decode_workers() as f64;
                let prefill = ((self.prefill_workers() as f64) * factor).round() as usize;
                self.prefill_replicas = Some(prefill.max(1));
                self.decode_replicas = Some(workers);
            }
        }
    }

    fn rank_config(&self) -> EngineConfig {
        let mut cfg = EngineConfig::for_backend(self.backend.into());
        cfg.block_size = self.kv_cache.block_size.max(1);
        cfg.num_gpu_blocks = self.kv_cache.num_gpu_blocks.unwrap_or(DEFAULT_GPU_BLOCKS);
        cfg.max_num_seqs = self.max_sequences.max(1);
        cfg.max_num_batched_tokens = self.max_batched_tokens.max(1);
        cfg.max_model_len = self.context_length;
        cfg.enable_prefix_caching = self.kv_cache.prefix_caching;
        cfg.enable_chunked_prefill = true;
        let (prefill, decode) = hardware_speedup(&self.hardware);
        cfg.speedup_ratio = prefill * self.speedup_ratio.max(1e-3);
        cfg.decode_speedup_ratio = decode / prefill;
        cfg.timing_model = self.timing_model.clone();
        cfg
    }

    /// The replay spec of one generation of this pool. Requests come from
    /// the fleet, so the spec carries none.
    pub(crate) fn replay_spec(&self) -> AnyResult<ReplaySpec> {
        let parallelism = self.parallelism.clone().unwrap_or_default();
        let dp_size = parallelism.attention_data.max(1);
        let tensor_parallel_size = parallelism.tensor.max(1);
        let rank = self.rank_config();
        let workers = |count: usize| WorkerPoolSpec {
            initial_workers: count,
            startup_delay_ms: self.startup_delay_ms.max(0.0),
        };
        let (topology, engine) = match self.mode {
            EngineMode::Aggregated => (
                ReplayTopology::Aggregated {
                    workers: workers(self.decode_workers()),
                },
                ReplayEngineConfig {
                    dp_size,
                    tensor_parallel_size,
                    rank,
                    ..ReplayEngineConfig::default()
                },
            ),
            EngineMode::Disaggregated => {
                let role = |rank: EngineConfig| ReplayRoleConfig {
                    dp_size,
                    tensor_parallel_size,
                    rank,
                    ..ReplayRoleConfig::default()
                };
                (
                    ReplayTopology::Disaggregated {
                        prefill: workers(self.prefill_workers()),
                        decode: workers(self.decode_workers()),
                        handoff_latency_ms: self.handoff_latency_ms.max(0.0),
                    },
                    ReplayEngineConfig {
                        dp_size,
                        tensor_parallel_size,
                        rank: rank.clone(),
                        prefill: Some(role(rank.clone())),
                        decode: Some(role(rank)),
                        ..ReplayEngineConfig::default()
                    },
                )
            }
        };
        if !(self.speedup_ratio.is_finite() && self.speedup_ratio > 0.0) {
            bail!("speedup_ratio must be positive, got {}", self.speedup_ratio);
        }
        Ok(ReplaySpec {
            version: CURRENT_REPLAY_SPEC_VERSION,
            topology,
            engine: serde_json::to_value(engine)?,
            adapters: ReplayAdapters::default(),
            max_sim_time_ms: None,
            max_in_flight: None,
            record_per_request: false,
            sla: SlaThresholds::default(),
            encoder: None,
            requests: Vec::new(),
        })
    }
}

/// Worker targets handed from the fleet to a running replay.
#[derive(Debug, Default)]
pub(crate) struct ScaleTarget {
    pending: Mutex<Option<(Option<usize>, usize)>>,
    stopped: AtomicBool,
}

impl ScaleTarget {
    pub(crate) fn request(&self, engine: &PoolEngineConfig) {
        let prefill = (engine.mode == EngineMode::Disaggregated).then(|| engine.prefill_workers());
        *self.pending.lock().unwrap() = Some((prefill, engine.decode_workers()));
    }

    pub(crate) fn stop(&self) {
        self.stopped.store(true, Ordering::Relaxed);
    }
}

/// How often a replay checks for a new worker target.
const SCALE_TICK_MS: f64 = 100.0;

struct FleetScaling(Arc<ScaleTarget>);

impl ReplayScalingPolicy for FleetScaling {
    fn initial_tick_ms(&mut self) -> anyhow::Result<f64> {
        Ok(SCALE_TICK_MS)
    }

    fn on_tick(
        &mut self,
        snapshot: ReplayScalingSnapshot,
    ) -> anyhow::Result<ReplayScalingDecision> {
        let pending = self.0.pending.lock().unwrap().take();
        Ok(ReplayScalingDecision {
            target_prefill: pending.and_then(|(prefill, _)| prefill),
            target_decode: pending.map(|(_, decode)| decode),
            next_tick_ms: (!self.0.stopped.load(Ordering::Relaxed))
                .then_some(snapshot.now_ms + SCALE_TICK_MS),
        })
    }
}

/// Round-robin local placement (session-sticky), plus fleet-driven scaling.
pub(crate) struct FleetComposition {
    pub(crate) scale: Arc<ScaleTarget>,
}

impl ReplayComposition for FleetComposition {
    type Metadata = NoReplayMetadata;
    type Observation = NoEngineEvents;
    type AggregatedPlacement = AggregatedRoundRobinPlacement<()>;
    type DisaggregatedPlacement = PoolRoundRobinPlacement<()>;

    fn create_aggregated_placement(
        &mut self,
        dp_size: u32,
        topology: Vec<WorkerTopology>,
    ) -> AnyResult<Self::AggregatedPlacement> {
        Ok(AggregatedRoundRobinPlacement::new(dp_size, topology).with_session_affinity(true))
    }

    fn create_disaggregated_placements(
        &mut self,
        _prefill_dp_size: u32,
        prefill_topology: Vec<WorkerTopology>,
        _decode_dp_size: u32,
        decode_topology: Vec<WorkerTopology>,
    ) -> AnyResult<(Self::DisaggregatedPlacement, Self::DisaggregatedPlacement)> {
        Ok((
            PoolRoundRobinPlacement::new(prefill_topology).with_session_affinity(true),
            PoolRoundRobinPlacement::new(decode_topology).with_session_affinity(true),
        ))
    }

    fn take_scaling_policy(&mut self) -> AnyResult<Option<Box<dyn ReplayScalingPolicy>>> {
        Ok(Some(Box::new(FleetScaling(Arc::clone(&self.scale)))))
    }
}
