// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cost of a `router_selection` trace on a composed policy's pick.
//!
//! The `cache_load` policy's scorer declares the cache and load inputs, so each retained trace
//! row also carries the candidate's overlap blocks and booked prefill tokens. The `no_inputs`
//! policy's scorer declares neither, so those fields stay empty. The `off` arm requests no
//! trace, as when `router_selection` capture is disabled; `top16` is the default capture and
//! `all` keeps every candidate.
//!
//! Run with: `cargo bench -p dynamo-worker-selection --bench selection_trace`

use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_slot_tracker::WorkerLoadProjection;
use dynamo_worker_selection::host::{
    CallerHints, WorkerSelectionPolicyHostExt, WorkerSelectionRequestHostExt, request_info,
    worker_load_input,
};
use dynamo_worker_selection::{
    CandidateData, CandidateRank, CandidateRowSource, RankVisitor, SelectionTraceSpec,
    WorkerCacheData, WorkerCandidates, WorkerCapacity, WorkerInputView, WorkerInputs,
    WorkerLoadInput, WorkerPicker, WorkerScorer, WorkerSelectionPolicy, WorkerSelectionPolicyError,
    WorkerSelectionRequest,
};

const BLOCK_SIZE: u32 = 16;
const REQUEST_BLOCKS: u64 = 64;

fn overlap_blocks(worker_id: u64) -> f64 {
    (worker_id * 37 % REQUEST_BLOCKS) as f64
}

fn active_prefill_tokens(worker_id: u64) -> usize {
    (worker_id * 53 % 97) as usize * BLOCK_SIZE as usize
}

fn cost(overlap_blocks: f64, active_prefill_tokens: usize) -> f64 {
    (REQUEST_BLOCKS as f64 - overlap_blocks).max(0.0)
        + active_prefill_tokens as f64 / BLOCK_SIZE as f64
}

struct Rank {
    worker: WorkerWithDpRank,
    cache: WorkerCacheData,
    load: WorkerLoadInput,
}

/// Stands in for the kernel's eligible ranks, with each rank's inputs computed up front.
struct Table {
    ranks: Vec<Rank>,
    capacity: WorkerCapacity,
}

impl Table {
    fn new(worker_count: u64) -> Self {
        let ranks = (0..worker_count)
            .map(|worker_id| {
                let overlap = overlap_blocks(worker_id);
                Rank {
                    worker: WorkerWithDpRank::from_worker_id(worker_id),
                    cache: WorkerCacheData {
                        effective_overlap_blocks: overlap,
                        estimated_cached_tokens: overlap as usize * BLOCK_SIZE as usize,
                        device_overlap_blocks: overlap,
                        ..Default::default()
                    },
                    load: worker_load_input(
                        WorkerLoadProjection {
                            active_prefill_tokens: active_prefill_tokens(worker_id),
                            ..Default::default()
                        },
                        true,
                    ),
                }
            })
            .collect();
        Self {
            ranks,
            capacity: WorkerCapacity::new(Some(8192), Some(16_384)),
        }
    }
}

struct TableRank<'t> {
    rank: &'t Rank,
    capacity: WorkerCapacity,
}

impl CandidateRank for TableRank<'_> {
    fn worker(&self) -> WorkerWithDpRank {
        self.rank.worker
    }

    fn capacity(&self) -> WorkerCapacity {
        self.capacity
    }

    fn row(&self, inputs: WorkerInputs) -> CandidateData {
        CandidateData {
            worker: self.rank.worker,
            inputs,
            raw_cached_tokens: self.rank.cache.estimated_cached_tokens as u32,
            cache: if inputs.contains(WorkerInputs::CACHE) {
                self.rank.cache
            } else {
                WorkerCacheData::default()
            },
            load: if inputs.contains(WorkerInputs::LOAD) {
                self.rank.load
            } else {
                WorkerLoadInput::default()
            },
            transfer: None,
            preferred_taint_multiplier: None,
            dp_size: 0,
        }
    }
}

impl CandidateRowSource for Table {
    fn visit_ranks<V: RankVisitor>(&self, visitor: &mut V) {
        for rank in &self.ranks {
            let rank = TableRank {
                rank,
                capacity: self.capacity,
            };
            if visitor.visit(&rank) {
                return;
            }
        }
    }

    fn capacity(&self, _worker: WorkerWithDpRank) -> WorkerCapacity {
        self.capacity
    }

    fn load(&self, worker: WorkerWithDpRank) -> WorkerLoadInput {
        self.ranks[worker.worker_id as usize].load
    }
}

struct CacheLoadScorer;

impl WorkerScorer for CacheLoadScorer {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::CACHE | WorkerInputs::LOAD
    }

    fn score(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        candidates: WorkerCandidates<'_>,
        costs: &mut [f64],
    ) -> Result<(), WorkerSelectionPolicyError> {
        for (candidate, slot) in candidates.iter().zip(costs) {
            let cache = candidate
                .cache()
                .ok_or_else(|| WorkerSelectionPolicyError::failed("cache input unavailable"))?;
            let load = candidate
                .load()
                .ok_or_else(|| WorkerSelectionPolicyError::failed("load input unavailable"))?;
            *slot = cost(cache.device_overlap_blocks(), load.active_prefill_tokens());
        }
        Ok(())
    }
}

/// Derives `CacheLoadScorer`'s costs from the worker id, so both policies retain the same
/// trace rows and differ only in the inputs those rows carry.
struct NoInputScorer;

impl WorkerScorer for NoInputScorer {
    fn score(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        candidates: WorkerCandidates<'_>,
        costs: &mut [f64],
    ) -> Result<(), WorkerSelectionPolicyError> {
        for (candidate, slot) in candidates.iter().zip(costs) {
            let worker_id = candidate.worker().worker_id;
            *slot = cost(overlap_blocks(worker_id), active_prefill_tokens(worker_id));
        }
        Ok(())
    }
}

struct LowestCostPicker;

impl WorkerPicker for LowestCostPicker {
    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        input
            .candidates()
            .iter()
            .enumerate()
            .min_by(|(_, left), (_, right)| left.cost().total_cmp(&right.cost()))
            .map(|(row, _)| row)
            .ok_or_else(|| WorkerSelectionPolicyError::failed("no candidates"))
    }
}

fn selection_trace(c: &mut Criterion) {
    let request = WorkerSelectionRequest::new(
        request_info(
            Some("bench"),
            (REQUEST_BLOCKS * BLOCK_SIZE as u64) as usize,
            None,
            None,
            &CallerHints::NONE,
        ),
        BLOCK_SIZE,
    );
    let arms = [
        ("off", None),
        ("top16", Some(SelectionTraceSpec { top_k: 16 })),
        ("all", Some(SelectionTraceSpec { top_k: 0 })),
    ];
    for (name, reads_inputs) in [("cache_load", true), ("no_inputs", false)] {
        let mut group = c.benchmark_group(format!("selection_trace/{name}"));
        for worker_count in [8, 64, 512] {
            let table = Table::new(worker_count);
            let scorer: Box<dyn WorkerScorer> = if reads_inputs {
                Box::new(CacheLoadScorer)
            } else {
                Box::new(NoInputScorer)
            };
            let policy =
                WorkerSelectionPolicy::new("prefill", vec![scorer], Box::new(LowestCostPicker));

            let trace = policy
                .select_rows(
                    &request,
                    &table,
                    None,
                    Some(SelectionTraceSpec { top_k: 0 }),
                )
                .unwrap()
                .trace
                .unwrap();
            assert_eq!(trace.rows.len(), worker_count as usize);
            assert!(trace.rows.iter().all(|row| {
                row.overlap_blocks.is_some() == reads_inputs
                    && row.active_prefill_tokens.is_some() == reads_inputs
            }));

            for (arm, spec) in arms {
                group.bench_function(BenchmarkId::new(arm, worker_count), |b| {
                    b.iter(|| black_box(policy.select_rows(&request, &table, None, spec).unwrap()))
                });
            }
        }
        group.finish();
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(1));
    targets = selection_trace
}
criterion_main!(benches);
