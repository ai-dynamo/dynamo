// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-request cost of the shared selection core: one booked selection and its
//! release, swept over catalog size and router-hint capability.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use dynamo_kv_events::event::{
    KvCacheEvent, KvCacheEventData, KvCacheStoreData, KvCacheStoredBlockData, RouterEvent,
};
use dynamo_kv_events::residency::StorageTier;
use dynamo_kv_hashing::ExternalSequenceBlockHash;
use dynamo_kv_hashing::routing::{
    BlockHashOptions, compute_block_hash_for_seq, compute_seq_hash_for_block,
};
use dynamo_kv_indexer::KvIndexerInterface;
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::experimental::hint::{AttachHint, KvFetch};
use dynamo_kv_router::plugins::worker_selection::{
    WorkerCandidates, WorkerInputView, WorkerInputs, WorkerPicker, WorkerScorer,
    WorkerSelectionPolicy, WorkerSelectionPolicyError, WorkerSelectionRequest,
};
use dynamo_kv_router::services::indexer::backend::Indexer;
use dynamo_kv_router::services::selection::local_selection_core_with_host;
use dynamo_router_protocol::identity::RoutingPartitionId;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_scheduler::RoutingConstraints;
use dynamo_scheduler::host::{
    HostLoad, PromptRequest, SelectAndReserveRequest, SelectionCacheConfig, SelectionCore,
    SelectionHost, WorkerRequest,
};
use dynamo_scheduler::{RejectThresholdsProvider, WorkerSelectionPolicyFactory};
use dynamo_slot_tracker::BusyThresholds;
use dynamo_slot_tracker::host::BusyThresholdsHostExt;
use tokio_util::sync::CancellationToken;

const BLOCK_SIZE: u32 = 16;

fn prompt_tokens() -> Vec<u32> {
    (1..=256).collect()
}

/// The kernel's reference policy. It attaches no hints.
fn reference_policy_factory() -> WorkerSelectionPolicyFactory {
    Arc::new(|context| {
        dynamo_worker_selection::WorkerSelectionPolicy::reference(
            context.selection_config().clone(),
            context.worker_type().default_selector_label(),
        )
    })
}

/// Costs uncached blocks and load and, with `copy_credit > 0`, credits the blocks each worker can
/// copy from another worker. Reading `KV_COPY` makes the booked worker's copy the one its cost
/// counted.
struct CopyCreditScorer {
    copy_credit: f64,
}

impl WorkerScorer for CopyCreditScorer {
    fn required_worker_inputs(&self) -> WorkerInputs {
        let inputs = WorkerInputs::CACHE | WorkerInputs::LOAD;
        if self.copy_credit > 0.0 {
            inputs | WorkerInputs::KV_COPY
        } else {
            inputs
        }
    }

    fn score(
        &self,
        request: &WorkerSelectionRequest<'_>,
        candidates: WorkerCandidates<'_>,
        costs: &mut [f64],
    ) -> Result<(), WorkerSelectionPolicyError> {
        for (candidate, cost) in candidates.iter().zip(costs) {
            let cache = candidate
                .cache()
                .ok_or_else(|| WorkerSelectionPolicyError::failed("cache input unavailable"))?;
            let load = candidate
                .load()
                .ok_or_else(|| WorkerSelectionPolicyError::failed("load input unavailable"))?;
            let cached = cache.device_overlap_blocks();
            let copied = candidate
                .kv_copy()
                .and_then(|copy| copy.source_prefix_blocks())
                .map_or(0.0, |blocks| (f64::from(blocks) - cached).max(0.0));
            let uncached = (request.request_blocks() as f64 - cached).max(0.0);
            *cost = uncached - self.copy_credit * copied
                + load.active_prefill_tokens() as f64 / request.block_size() as f64
                + load.active_requests() as f64;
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
            .ok_or_else(|| WorkerSelectionPolicyError::failed("no eligible worker"))
    }
}

/// A policy of [`CopyCreditScorer`] and [`LowestCostPicker`]. `with_hint` attaches the `kv.fetch`
/// hint as the `kvcr` policy does: every booking sends a fetch of the booked worker's copy.
fn copy_credit_policy_factory(copy_credit: f64, with_hint: bool) -> WorkerSelectionPolicyFactory {
    Arc::new(move |context| {
        let picker: Box<dyn WorkerPicker> = if with_hint {
            Box::new(LowestCostPicker.attach_hint(WorkerInputs::NONE, |_, _, _| Some(KvFetch)))
        } else {
            Box::new(LowestCostPicker)
        };
        WorkerSelectionPolicy::new(
            context.worker_type().as_str(),
            vec![Box::new(CopyCreditScorer { copy_credit })],
            picker,
        )
    })
}

fn core_with_copy_credit(
    runtime: &tokio::runtime::Runtime,
    workers: u64,
    copy_credit: f64,
) -> SelectionCore {
    let core = local_selection_core_with_host(
        KvRouterConfig {
            use_kv_events: true,
            router_queue_threshold: None,
            ..Default::default()
        },
        1,
        CancellationToken::new(),
        SelectionCacheConfig::default(),
        copy_credit_policy_factory(copy_credit, true),
        SelectionHost::default(),
    )
    .expect("core");
    upsert_workers(runtime, &core, workers, true, true);
    core
}

fn core_with_workers(
    runtime: &tokio::runtime::Runtime,
    workers: u64,
    hints: bool,
    queue_gate: bool,
    policy: WorkerSelectionPolicyFactory,
) -> SelectionCore {
    core_with_config(
        runtime,
        workers,
        hints,
        policy,
        KvRouterConfig {
            use_kv_events: true,
            // A fractional queue threshold of 1.0 enables the class-queue gate on every
            // admission without ever holding a request: the bench measures the gate's
            // projection, not queueing.
            router_queue_threshold: queue_gate.then_some(1.0),
            ..Default::default()
        },
    )
}

fn core_with_config(
    runtime: &tokio::runtime::Runtime,
    workers: u64,
    hints: bool,
    policy: WorkerSelectionPolicyFactory,
    config: KvRouterConfig,
) -> SelectionCore {
    let core = local_selection_core_with_host(
        config,
        1,
        CancellationToken::new(),
        SelectionCacheConfig::default(),
        policy,
        SelectionHost::default(),
    )
    .expect("core");
    upsert_workers(runtime, &core, workers, hints, true);
    core
}

/// A core whose host supplies reject thresholds that never shed anything, so the bench
/// measures the reject check itself on the selection path. It runs without KV events and
/// its workers register no event endpoint: the check never reads the cache, and in
/// `cargo test` mode every 4096-worker core that listens holds thousands of sockets until
/// the process exits.
fn core_with_reject_thresholds(
    runtime: &tokio::runtime::Runtime,
    workers: u64,
    reject: bool,
) -> SelectionCore {
    let config = KvRouterConfig {
        use_kv_events: false,
        router_queue_threshold: None,
        ..Default::default()
    };
    let reject_thresholds = reject.then(|| {
        Arc::new(|| BusyThresholds::default().with_prefill_busy_threshold_frac(Some(1.0)))
            as RejectThresholdsProvider
    });
    let core = local_selection_core_with_host(
        config,
        1,
        CancellationToken::new(),
        SelectionCacheConfig::default(),
        reference_policy_factory(),
        SelectionHost {
            load: HostLoad {
                reject_thresholds,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .expect("core");
    upsert_workers(runtime, &core, workers, false, false);
    core
}

fn upsert_workers(
    runtime: &tokio::runtime::Runtime,
    core: &SelectionCore,
    workers: u64,
    hints: bool,
    listen_for_kv_events: bool,
) {
    runtime.block_on(async {
        for worker_id in 1..=workers {
            let mut request = WorkerRequest {
                worker_id,
                endpoint: Some(format!("http://worker-{worker_id}:8000")),
                kv_events_endpoint: listen_for_kv_events
                    .then(|| format!("tcp://127.0.0.1:{}", 40_000 + worker_id)),
                block_size: Some(BLOCK_SIZE),
                max_num_batched_tokens: Some(8192),
                ..WorkerRequest::default()
            };
            if hints {
                request.router_hint_worker_type = Some("decode".to_string());
                request.router_hint_source_control_endpoints =
                    HashMap::from([(0, format!("tcp://worker-{worker_id}:9000"))]);
            }
            core.upsert_worker(request).await.expect("upsert");
        }
        if hints {
            seed_prefix_on_worker_one(core).await;
        }
    });
}

/// A runtime for one core. Dropping it drops the core's per-worker ZMQ
/// listener tasks, which otherwise outlive the core and exhaust file
/// descriptors at thousands of workers.
fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime")
}

async fn seed_prefix(core: &SelectionCore, worker_id: u64, blocks: usize) {
    let key = RoutingPartitionId::new("default", "default");
    let local_hashes =
        compute_block_hash_for_seq(&prompt_tokens(), BLOCK_SIZE, BlockHashOptions::default());
    let sequence_hashes = compute_seq_hash_for_block(&local_hashes);
    let blocks = local_hashes
        .iter()
        .zip(sequence_hashes.iter())
        .take(blocks)
        .map(|(&tokens_hash, &sequence_hash)| KvCacheStoredBlockData {
            block_hash: ExternalSequenceBlockHash(sequence_hash),
            tokens_hash,
            mm_extra_info: None,
        })
        .collect();
    let indexer = core.partition(&key).expect("partition").indexer().clone();
    indexer
        .apply_event_routed(RouterEvent::with_storage_tier(
            worker_id,
            KvCacheEvent {
                event_id: 1,
                data: KvCacheEventData::Stored(KvCacheStoreData {
                    parent_hash: None,
                    start_position: None,
                    blocks,
                }),
                dp_rank: 0,
            },
            StorageTier::Device,
        ))
        .await
        .expect("seed index");
    if let Indexer::Single { primary, .. } = &indexer {
        primary.flush().await;
    }
}

async fn seed_prefix_on_worker_one(core: &SelectionCore) {
    seed_prefix(core, 1, usize::MAX).await;
    let mut request = reserve_request("seed".to_string());
    request.pinned_worker = Some(WorkerWithDpRank::new(2, 0));
    let response = core.select_and_reserve(request).await.expect("reserve");
    core.free_reservation("seed").await.expect("free");
    assert!(response.kv_hint.is_some(), "seeded prefix produced no hint");
}

fn reserve_request(selection_id: String) -> SelectAndReserveRequest {
    SelectAndReserveRequest {
        model_name: "default".to_string(),
        routing_group: "default".to_string(),
        selection_id: Some(selection_id),
        prompt: PromptRequest {
            token_ids: Some(prompt_tokens()),
            ..PromptRequest::default()
        },
        router_config_override: None,
        expected_output_tokens: None,
        priority_jump: None,
        strict_priority: None,
        session_id: None,
        session_context: None,
        affinity_target: None,
        pinned_worker: None,
        allowed_worker_ids: None,
        routing_constraints: RoutingConstraints::default(),
    }
}

fn bench_select_and_reserve(c: &mut Criterion) {
    let mut group = c.benchmark_group("selection_core/select_and_reserve_then_free");
    group.measurement_time(Duration::from_secs(5));
    group.throughput(Throughput::Elements(1));
    for &workers in &[8u64, 64, 512] {
        for hints in [false, true] {
            let runtime = runtime();
            // Both arms run one policy, so the gap is the attached `kv.fetch`.
            let policy = copy_credit_policy_factory(0.0, hints);
            let core = core_with_workers(&runtime, workers, hints, false, policy);
            let mut sequence = 0u64;
            group.bench_with_input(
                BenchmarkId::new(if hints { "hints" } else { "no_hints" }, workers),
                &core,
                |b, core| {
                    b.iter(|| {
                        sequence += 1;
                        let id = format!("bench-{sequence}");
                        // `no_hints` sweeps scoring across all workers; `hints`
                        // pins off the seeded worker so every booking computes a hint.
                        let mut request = reserve_request(id.clone());
                        if hints {
                            request.pinned_worker = Some(WorkerWithDpRank::new(2, 0));
                        }
                        runtime.block_on(async {
                            core.select_and_reserve(request).await.expect("reserve");
                            core.free_reservation(&id).await.expect("free");
                        });
                    });
                },
            );
        }
    }
    group.finish();
}

/// Every worker holds a different-length prefix of the prompt, so every
/// worker is a copy source. The workers that hold the whole prompt carry two
/// held reservations, so every unpinned booking goes to a worker one block
/// short and fetches the last block from a holder. `credit0.5` reads `KV_COPY`,
/// so every row reads its copy source; `credit0` finds only the booked worker's
/// copy, at booking. Both send it as a `kv.fetch`.
fn bench_fetch_sources(c: &mut Criterion) {
    let mut group = c.benchmark_group("selection_core/fetch_sources");
    group.measurement_time(Duration::from_secs(5));
    group.throughput(Throughput::Elements(1));
    let prompt_blocks = prompt_tokens().len() / BLOCK_SIZE as usize;
    for &workers in &[256u64, 1024, 4096] {
        for (name, copy_credit) in [("credit0", 0.0), ("credit0.5", 0.5)] {
            let runtime = runtime();
            let core = core_with_copy_credit(&runtime, workers, copy_credit);
            runtime.block_on(async {
                for worker_id in 1..=workers {
                    let blocks = worker_id as usize % prompt_blocks + 1;
                    seed_prefix(&core, worker_id, blocks).await;
                    // `upsert_workers` already gave worker 1 the whole prompt.
                    if blocks == prompt_blocks || worker_id == 1 {
                        for hold in 0..2 {
                            let mut request = reserve_request(format!("hold-{worker_id}-{hold}"));
                            request.pinned_worker = Some(WorkerWithDpRank::new(worker_id, 0));
                            core.select_and_reserve(request).await.expect("hold");
                        }
                    }
                }
                let probe = core
                    .select_and_reserve(reserve_request("probe".to_string()))
                    .await
                    .expect("reserve");
                core.free_reservation("probe").await.expect("free");
                assert!(probe.kv_hint.is_some(), "an unpinned booking sent no fetch");
            });
            let mut sequence = 0u64;
            group.bench_with_input(BenchmarkId::new(name, workers), &core, |b, core| {
                b.iter(|| {
                    sequence += 1;
                    let id = format!("bench-{sequence}");
                    runtime.block_on(async {
                        core.select_and_reserve(reserve_request(id.clone()))
                            .await
                            .expect("reserve");
                        core.free_reservation(&id).await.expect("free");
                    });
                });
            });
        }
    }
    group.finish();
}

/// The class-queue gate on the admission path: `has_room` over a request-agnostic load
/// projection of every worker, before selection projects again for the request.
fn bench_queue_gate(c: &mut Criterion) {
    let mut group = c.benchmark_group("selection_core/select_and_reserve_then_free");
    group.measurement_time(Duration::from_secs(5));
    group.throughput(Throughput::Elements(1));
    for &workers in &[64u64, 512, 4096] {
        let runtime = runtime();
        let core = core_with_workers(&runtime, workers, false, true, reference_policy_factory());
        let mut sequence = 0u64;
        group.bench_with_input(
            BenchmarkId::new("no_hints_queue_gate", workers),
            &core,
            |b, core| {
                b.iter(|| {
                    sequence += 1;
                    let id = format!("gate-{sequence}");
                    let request = reserve_request(id.clone());
                    runtime.block_on(async {
                        core.select_and_reserve(request).await.expect("reserve");
                        core.free_reservation(&id).await.expect("free");
                    });
                });
            },
        );
    }
    group.finish();
}

/// The host's reject thresholds on the selection path: with `reject_on` the queue judges
/// every eligible worker's ranks before selecting; nothing is ever shed.
fn bench_reject_thresholds(c: &mut Criterion) {
    let mut group = c.benchmark_group("selection_core/select_and_reserve_then_free");
    group.measurement_time(Duration::from_secs(5));
    group.throughput(Throughput::Elements(1));
    for &workers in &[64u64, 512, 4096] {
        for reject in [false, true] {
            let runtime = runtime();
            let core = core_with_reject_thresholds(&runtime, workers, reject);
            let mut sequence = 0u64;
            group.bench_with_input(
                BenchmarkId::new(
                    if reject {
                        "no_hints_reject_on"
                    } else {
                        "no_hints_reject_off"
                    },
                    workers,
                ),
                &core,
                |b, core| {
                    b.iter(|| {
                        sequence += 1;
                        let id = format!("reject-{sequence}");
                        let request = reserve_request(id.clone());
                        runtime.block_on(async {
                            core.select_and_reserve(request).await.expect("reserve");
                            core.free_reservation(&id).await.expect("free");
                        });
                    });
                },
            );
        }
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_select_and_reserve,
    bench_fetch_sources,
    bench_queue_gate,
    bench_reject_thresholds
);
criterion_main!(benches);
