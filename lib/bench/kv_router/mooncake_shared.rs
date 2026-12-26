// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::sync::Arc;

use dynamo_kv_events::event::{KvCacheEvent, KvCacheEventData};
use dynamo_kv_events::residency::StorageTier;
use dynamo_kv_hashing::LocalBlockHash;
use dynamo_kv_indexer::host::{
    BranchShardedIndexer, ConcurrentRadixTreeCompressed, KvIndexer, KvIndexerInterface,
    KvIndexerMetrics, PositionalIndexer, PruneConfig, ThreadPoolIndexer,
};
use serde::Serialize;
use tokio_util::sync::CancellationToken;

use dynamo_bench::kv_router_common::replay::WorkerReplayArtifacts;
use dynamo_bench::kv_router_common::trace_gen::WorkerTimelines;

use super::mooncake_lower_tier::derive_kvcr_layer;
use super::mooncake_recurrent::{CheckpointPolicy, derive_checkpoint_layer};

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MooncakeIndexerKind {
    RadixTree,
    NestedMap,
    ConcurrentRadixTreeCompressed,
    BranchShardedCrtc,
    Rattle,
}

#[derive(Clone, Debug)]
pub struct MooncakeIndexerConfig {
    pub kind: MooncakeIndexerKind,
    pub jump_size: usize,
    pub num_event_workers: usize,
    pub num_shards: usize,
    pub num_event_workers_per_shard: usize,
    pub prefix_depth: usize,
}

#[allow(dead_code)]
impl MooncakeIndexerConfig {
    pub fn radix_tree() -> Self {
        Self {
            kind: MooncakeIndexerKind::RadixTree,
            jump_size: 8,
            num_event_workers: 16,
            num_shards: 2,
            num_event_workers_per_shard: 4,
            prefix_depth: 2,
        }
    }

    pub fn nested_map(jump_size: usize, num_event_workers: usize) -> Self {
        Self {
            kind: MooncakeIndexerKind::NestedMap,
            jump_size,
            num_event_workers,
            ..Self::radix_tree()
        }
    }

    pub fn concurrent_radix_tree_compressed(num_event_workers: usize) -> Self {
        Self {
            kind: MooncakeIndexerKind::ConcurrentRadixTreeCompressed,
            num_event_workers,
            ..Self::radix_tree()
        }
    }

    pub fn rattle(num_event_workers: usize) -> Self {
        Self {
            kind: MooncakeIndexerKind::Rattle,
            num_event_workers,
            ..Self::radix_tree()
        }
    }

    pub fn branch_sharded_crtc(
        num_shards: usize,
        num_event_workers_per_shard: usize,
        prefix_depth: usize,
    ) -> Self {
        Self {
            kind: MooncakeIndexerKind::BranchShardedCrtc,
            num_shards,
            num_event_workers_per_shard,
            prefix_depth,
            ..Self::radix_tree()
        }
    }

    pub fn short_name(&self) -> &'static str {
        match self.kind {
            MooncakeIndexerKind::RadixTree => "radix-tree",
            MooncakeIndexerKind::NestedMap => "nested-map",
            MooncakeIndexerKind::ConcurrentRadixTreeCompressed => {
                "concurrent-radix-tree-compressed"
            }
            MooncakeIndexerKind::BranchShardedCrtc => "branch-sharded-crtc",
            MooncakeIndexerKind::Rattle => "rattle",
        }
    }

    pub fn from_short_name(name: &str, num_event_workers: usize) -> anyhow::Result<Self> {
        let config = match name {
            "radix-tree" => Self::radix_tree(),
            "nested-map" => Self::nested_map(8, num_event_workers),
            "concurrent-radix-tree-compressed" => {
                Self::concurrent_radix_tree_compressed(num_event_workers)
            }
            "branch-sharded-crtc" => Self::branch_sharded_crtc(2, num_event_workers, 2),
            "rattle" => Self::rattle(num_event_workers),
            _ => anyhow::bail!(
                "Unknown indexer '{}'. Valid names: radix-tree, nested-map, concurrent-radix-tree-compressed, branch-sharded-crtc, rattle",
                name
            ),
        };
        Ok(config)
    }

    pub fn build(
        &self,
        block_size: u32,
        metrics: Arc<KvIndexerMetrics>,
    ) -> anyhow::Result<Arc<dyn KvIndexerInterface + Send + Sync>> {
        let indexer: Arc<dyn KvIndexerInterface + Send + Sync> = match self.kind {
            MooncakeIndexerKind::RadixTree => Arc::new(KvIndexer::new(
                CancellationToken::new(),
                block_size,
                metrics,
            )),
            MooncakeIndexerKind::NestedMap => Arc::new(ThreadPoolIndexer::new_with_metrics(
                PositionalIndexer::new(self.jump_size),
                self.num_event_workers,
                block_size,
                Some(metrics),
            )),
            MooncakeIndexerKind::ConcurrentRadixTreeCompressed => {
                Arc::new(ThreadPoolIndexer::new_with_metrics(
                    ConcurrentRadixTreeCompressed::new(),
                    self.num_event_workers,
                    block_size,
                    Some(metrics),
                ))
            }
            MooncakeIndexerKind::BranchShardedCrtc => {
                let shards = (0..self.num_shards)
                    .map(|_| {
                        ThreadPoolIndexer::new_with_metrics(
                            ConcurrentRadixTreeCompressed::new(),
                            self.num_event_workers_per_shard,
                            block_size,
                            Some(Arc::clone(&metrics)),
                        )
                    })
                    .collect();
                Arc::new(BranchShardedIndexer::new(
                    shards,
                    self.prefix_depth,
                    block_size,
                ))
            }
            MooncakeIndexerKind::Rattle => Arc::new(ThreadPoolIndexer::new_with_metrics(
                dynamo_kv_indexer::rattle::RattleIndexer::new(),
                self.num_event_workers,
                block_size,
                Some(metrics),
            )),
        };
        Ok(indexer)
    }

    pub fn build_approximate_with_prune_config(
        &self,
        block_size: u32,
        metrics: Arc<KvIndexerMetrics>,
        prune_config: PruneConfig,
    ) -> anyhow::Result<Arc<dyn KvIndexerInterface + Send + Sync>> {
        let indexer: Arc<dyn KvIndexerInterface + Send + Sync> = match self.kind {
            MooncakeIndexerKind::RadixTree => Arc::new(KvIndexer::new_with_pruning(
                CancellationToken::new(),
                block_size,
                metrics,
                Some(prune_config),
            )),
            MooncakeIndexerKind::NestedMap => {
                Arc::new(ThreadPoolIndexer::new_with_metrics_and_pruning(
                    PositionalIndexer::new(self.jump_size),
                    self.num_event_workers,
                    block_size,
                    Some(metrics),
                    Some(prune_config),
                ))
            }
            MooncakeIndexerKind::ConcurrentRadixTreeCompressed => {
                Arc::new(ThreadPoolIndexer::new_with_metrics_and_pruning(
                    ConcurrentRadixTreeCompressed::new(),
                    self.num_event_workers,
                    block_size,
                    Some(metrics),
                    Some(prune_config),
                ))
            }
            MooncakeIndexerKind::BranchShardedCrtc => {
                anyhow::bail!("branch-sharded-crtc does not support approximate pruning")
            }
            MooncakeIndexerKind::Rattle => {
                anyhow::bail!("rattle does not support approximate pruning")
            }
        };
        Ok(indexer)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MooncakeBenchmarkConfig {
    pub benchmark_duration_ms: u64,
    pub inference_worker_duplication_factor: usize,
}

/// A single entry in a worker's merged benchmark timeline.
#[derive(Clone)]
pub(crate) enum WorkerTraceEntry {
    Request {
        hashes: Vec<LocalBlockHash>,
        /// The prompt's length in tokens: the router derives from it how many blocks the
        /// engine can reuse.
        input_length: usize,
    },
    Event {
        event: KvCacheEvent,
        storage_tier: StorageTier,
        /// Published by the worker's KVCR cache owner rather than the worker itself.
        cache_owner: bool,
    },
    /// A change to a hybrid worker's complete checkpoints.
    Checkpoint {
        event: KvCacheEvent,
        storage_tier: StorageTier,
    },
}

/// A timestamped entry in a worker's benchmark trace, used to replay requests
/// and events at the correct relative timing.
#[derive(Clone)]
pub(crate) struct WorkerTrace {
    pub(crate) entry: WorkerTraceEntry,
    pub(crate) timestamp_us: u64,
}

pub(crate) struct MergedMooncakeBenchmark {
    worker_traces: WorkerTimelines<WorkerTrace>,
    block_size: u32,
}

/// One host-tier stream's events, and the (block, owner) memberships live at its end.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct HostTierTotals {
    pub stored_events: usize,
    pub removed_events: usize,
    pub stored_blocks: usize,
    pub removed_blocks: usize,
    pub live_memberships: usize,
}

impl HostTierTotals {
    fn expanded(self, factor: usize) -> Self {
        Self {
            stored_events: self.stored_events * factor,
            removed_events: self.removed_events * factor,
            stored_blocks: self.stored_blocks * factor,
            removed_blocks: self.removed_blocks * factor,
            live_memberships: self.live_memberships * factor,
        }
    }
}

/// Request and device-tier totals; the host tiers are counted apart, so the device totals and the
/// throughputs built on them mean the same with or without them.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MooncakeTraceTotals {
    pub(crate) requests: usize,
    pub(crate) stored_events: usize,
    pub(crate) removed_events: usize,
    pub(crate) cleared_events: usize,
    pub(crate) request_blocks: usize,
    pub(crate) stored_blocks: usize,
    pub(crate) removed_blocks: usize,
    /// vLLM's CPU offload tier, owned by the worker.
    pub(crate) cpu_tier: HostTierTotals,
    /// KVCR's DRAM tier, owned by the worker's KVCR cache owner.
    pub(crate) kvcr: HostTierTotals,
    /// A hybrid worker's checkpoint stream, on every tier: one event per checkpoint change. The
    /// live memberships are the checkpoints on device at the end.
    pub(crate) checkpoints: HostTierTotals,
}

impl MooncakeTraceTotals {
    pub(crate) fn events(self) -> usize {
        self.stored_events + self.removed_events + self.cleared_events
    }

    pub(crate) fn event_blocks(self) -> usize {
        self.stored_blocks + self.removed_blocks
    }

    pub(crate) fn write_blocks(self) -> usize {
        self.event_blocks()
    }

    pub(crate) fn total_block_ops(self) -> usize {
        self.request_blocks + self.write_blocks()
    }

    pub(crate) fn expanded(self, factor: usize) -> Self {
        Self {
            requests: self.requests * factor,
            stored_events: self.stored_events * factor,
            removed_events: self.removed_events * factor,
            cleared_events: self.cleared_events * factor,
            request_blocks: self.request_blocks * factor,
            stored_blocks: self.stored_blocks * factor,
            removed_blocks: self.removed_blocks * factor,
            cpu_tier: self.cpu_tier.expanded(factor),
            kvcr: self.kvcr.expanded(factor),
            checkpoints: self.checkpoints.expanded(factor),
        }
    }

    pub(crate) fn host_events(self) -> usize {
        self.cpu_tier.stored_events
            + self.cpu_tier.removed_events
            + self.kvcr.stored_events
            + self.kvcr.removed_events
    }
}

#[derive(Clone)]
pub(crate) struct PreparedMooncakeBenchmark {
    pub(crate) worker_traces: WorkerTimelines<WorkerTrace>,
    pub(crate) totals: MooncakeTraceTotals,
    pub(crate) benchmark_duration_ms: u64,
    pub(crate) block_size: u32,
}

fn merge_event_worker_trace(
    worker_idx: usize,
    artifact: WorkerReplayArtifacts,
) -> anyhow::Result<Vec<WorkerTrace>> {
    let WorkerReplayArtifacts {
        requests,
        output_signals: _,
        kv_events,
    } = artifact;
    validate_timestamps(worker_idx, "requests", &requests, |request| {
        request.timestamp_us
    })?;
    validate_timestamps(worker_idx, "kv_events", &kv_events, |event| {
        event.timestamp_us
    })?;

    let mut requests = requests.into_iter().peekable();
    let mut events = kv_events.into_iter().peekable();
    let mut merged = Vec::with_capacity(requests.len() + events.len());
    while requests.peek().is_some() || events.peek().is_some() {
        let take_request = match (requests.peek(), events.peek()) {
            (Some(request), Some(event)) => request.timestamp_us <= event.timestamp_us,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => break,
        };
        if take_request {
            let request = requests.next().expect("peeked request must exist");
            merged.push(WorkerTrace {
                timestamp_us: request.timestamp_us,
                entry: WorkerTraceEntry::Request {
                    hashes: request
                        .replay_hashes
                        .local_block_hashes
                        .into_iter()
                        .map(LocalBlockHash)
                        .collect(),
                    input_length: request.input_length,
                },
            });
        } else {
            let event = events.next().expect("peeked event must exist");
            merged.push(WorkerTrace {
                timestamp_us: event.timestamp_us,
                entry: WorkerTraceEntry::Event {
                    event: event.event,
                    storage_tier: event.storage_tier,
                    cache_owner: false,
                },
            });
        }
    }
    Ok(merged)
}

fn merge_event_worker_traces(
    artifacts: Vec<WorkerReplayArtifacts>,
) -> anyhow::Result<WorkerTimelines<WorkerTrace>> {
    let worker_traces = artifacts
        .into_iter()
        .enumerate()
        .map(|(worker_idx, artifact)| merge_event_worker_trace(worker_idx, artifact))
        .collect::<anyhow::Result<Vec<_>>>()?;

    Ok(WorkerTimelines::new(worker_traces))
}

fn validate_timestamps<T>(
    worker_idx: usize,
    source: &'static str,
    entries: &[T],
    timestamp_of: impl Fn(&T) -> u64,
) -> anyhow::Result<()> {
    for idx in 1..entries.len() {
        let previous = timestamp_of(&entries[idx - 1]);
        let current = timestamp_of(&entries[idx]);
        if current < previous {
            anyhow::bail!(
                "worker {worker_idx} {source} timestamps are not ordered at index {idx}: prev={previous}, curr={current}"
            );
        }
    }
    Ok(())
}

pub(crate) fn merge_worker_traces(
    artifacts: Vec<WorkerReplayArtifacts>,
    block_size: u32,
) -> anyhow::Result<MergedMooncakeBenchmark> {
    Ok(MergedMooncakeBenchmark {
        worker_traces: merge_event_worker_traces(artifacts)?,
        block_size,
    })
}

impl MergedMooncakeBenchmark {
    pub(crate) fn with_kvcr_layer(self, capacity: usize) -> anyhow::Result<Self> {
        let worker_traces = self
            .worker_traces
            .into_inner()
            .into_iter()
            .map(|timeline| derive_kvcr_layer(timeline, capacity))
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(Self {
            worker_traces: WorkerTimelines::new(worker_traces),
            block_size: self.block_size,
        })
    }

    pub(crate) fn with_checkpoint_layer(self, policy: CheckpointPolicy) -> Self {
        let worker_traces = self
            .worker_traces
            .into_inner()
            .into_iter()
            .map(|timeline| derive_checkpoint_layer(timeline, policy))
            .collect();
        Self {
            worker_traces: WorkerTimelines::new(worker_traces),
            block_size: self.block_size,
        }
    }
}

pub(crate) fn prepare_scaled_benchmark(
    merged: MergedMooncakeBenchmark,
    benchmark_duration_ms: u64,
) -> PreparedMooncakeBenchmark {
    let worker_traces = merged.worker_traces.into_rescaled_from_first(
        benchmark_duration_ms,
        |entry| entry.timestamp_us,
        |entry, timestamp_us| WorkerTrace {
            entry: entry.entry,
            timestamp_us,
        },
    );

    let mut totals = MooncakeTraceTotals::default();

    for timeline in worker_traces.iter() {
        let mut cpu_tier_live = HashSet::new();
        let mut kvcr_live = HashSet::new();
        let mut checkpoints_live = HashSet::new();
        for entry in timeline {
            match &entry.entry {
                WorkerTraceEntry::Request { hashes, .. } => {
                    totals.requests += 1;
                    totals.request_blocks += hashes.len();
                }
                WorkerTraceEntry::Event {
                    event,
                    storage_tier,
                    cache_owner,
                } if !storage_tier.is_gpu() => {
                    let (host, live) = if *cache_owner {
                        (&mut totals.kvcr, &mut kvcr_live)
                    } else {
                        (&mut totals.cpu_tier, &mut cpu_tier_live)
                    };
                    match &event.data {
                        KvCacheEventData::Stored(store) => {
                            host.stored_events += 1;
                            host.stored_blocks += store.blocks.len();
                            live.extend(store.blocks.iter().map(|block| block.block_hash.0));
                        }
                        KvCacheEventData::Removed(remove) => {
                            host.removed_events += 1;
                            host.removed_blocks += remove.block_hashes.len();
                            for hash in &remove.block_hashes {
                                live.remove(&hash.0);
                            }
                        }
                        KvCacheEventData::Cleared => live.clear(),
                    }
                }
                WorkerTraceEntry::Event { event, .. } => match &event.data {
                    KvCacheEventData::Stored(store) => {
                        totals.stored_events += 1;
                        totals.stored_blocks += store.blocks.len();
                    }
                    KvCacheEventData::Removed(remove) => {
                        totals.removed_events += 1;
                        totals.removed_blocks += remove.block_hashes.len();
                    }
                    KvCacheEventData::Cleared => {
                        totals.cleared_events += 1;
                        // A worker's clear drops its checkpoints too.
                        checkpoints_live.clear();
                    }
                },
                WorkerTraceEntry::Checkpoint {
                    event,
                    storage_tier,
                } => {
                    let counted = storage_tier.is_gpu();
                    match &event.data {
                        KvCacheEventData::Stored(store) => {
                            totals.checkpoints.stored_events += 1;
                            totals.checkpoints.stored_blocks += store.blocks.len();
                            if counted {
                                checkpoints_live
                                    .extend(store.blocks.iter().map(|block| block.block_hash.0));
                            }
                        }
                        KvCacheEventData::Removed(remove) => {
                            totals.checkpoints.removed_events += 1;
                            totals.checkpoints.removed_blocks += remove.block_hashes.len();
                            if counted {
                                for hash in &remove.block_hashes {
                                    checkpoints_live.remove(&hash.0);
                                }
                            }
                        }
                        KvCacheEventData::Cleared => {}
                    }
                }
            }
        }
        totals.cpu_tier.live_memberships += cpu_tier_live.len();
        totals.kvcr.live_memberships += kvcr_live.len();
        totals.checkpoints.live_memberships += checkpoints_live.len();
    }

    PreparedMooncakeBenchmark {
        worker_traces,
        totals,
        benchmark_duration_ms,
        block_size: merged.block_size,
    }
}
