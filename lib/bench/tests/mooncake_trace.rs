// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod support;

#[path = "../kv_router/common/dc_ckf_parity.rs"]
mod dc_ckf_parity;
#[allow(dead_code)]
#[path = "../kv_router/mooncake_lower_tier.rs"]
mod mooncake_lower_tier;
#[allow(dead_code)]
#[path = "../kv_router/mooncake_open_loop.rs"]
mod mooncake_open_loop;
#[allow(dead_code)]
#[path = "../kv_router/mooncake_recurrent.rs"]
mod mooncake_recurrent;
#[path = "../kv_router/mooncake_shared.rs"]
mod mooncake_shared;

use std::collections::{BTreeMap, HashSet};
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use clap::Parser;
use dc_ckf_parity::{DirectCkfParityConfig, DirectCkfParityIndexer, DirectCkfParityMatchMode};
use dynamo_bench::kv_router_common::args::CommonArgs;
use dynamo_bench::kv_router_common::replay::{
    WorkerReplayArtifacts, generate_replay_artifacts, generate_replay_artifacts_with_args,
    host_offload_mock_engine_args, process_mooncake_trace,
};
use dynamo_kv_events::event::{
    KvCacheEvent, KvCacheEventData, KvCacheRemoveData, KvCacheStoreData, KvCacheStoredBlockData,
};
use dynamo_kv_events::residency::StorageTier;
use dynamo_kv_hashing::routing::TokensWithHashes;
use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};
use dynamo_kv_indexer::host::{
    ConcurrentRadixTreeCompressed, Indexer, KvIndexerInterface, KvIndexerMetrics,
    LowerTierIndexers, OverlapScores, PruneConfig, SideIndexer, ThreadPoolIndexer,
};
use dynamo_mocker::common::protocols::{EngineType, MockerConfig};
use dynamo_mocker::loadgen::{ReplayRequestHashes, SessionTrace, Trace, TurnTrace};
use dynamo_mocker::replay::{
    ReplayTimedKvEvent, ReplayTimedRequest, ReplayWorkerArtifacts, native_g1_parent_chain_artifact,
};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use mooncake_lower_tier::LowerTierRun;
use mooncake_open_loop::{
    MooncakeOperationPayload, OpenLoopConfig, OpenLoopResult, PreparedMooncakeCorpus, RouterRun,
    prepare_mooncake_corpus, prepare_open_loop_trial, run_open_loop,
};
use mooncake_recurrent::CheckpointPolicy;
use mooncake_shared::{
    MooncakeBenchmarkConfig, MooncakeIndexerConfig, PreparedMooncakeBenchmark, WorkerTraceEntry,
    merge_worker_traces, prepare_scaled_benchmark,
};
use tempfile::NamedTempFile;
use uuid::Uuid;

const BLOCK_SIZE: u32 = 128;
// mooncake_trace_1000.jsonl records one hash per 512-token trace block.
const TRACE_BLOCK_SIZE: u32 = 512;
const NUM_GPU_BLOCKS: usize = 16384;
const NUM_UNIQUE_INFERENCE_WORKERS: usize = 10;
const CKF_PARITY_WORKERS: usize = 16;
const BENCHMARK_DURATION_MS: u64 = 2000;
const NUM_EVENT_WORKERS: usize = 4;
const PARITY_NUM_GPU_BLOCKS: usize = NUM_GPU_BLOCKS;
const SGLANG_PARITY_PREFILL_TOKENS: usize = PARITY_NUM_GPU_BLOCKS * BLOCK_SIZE as usize;
type NormalizedOverlapScores = BTreeMap<WorkerWithDpRank, u32>;

#[derive(Debug, Clone, PartialEq, Eq)]
struct ComparableOverlapScores {
    scores: NormalizedOverlapScores,
    frequencies: Vec<usize>,
    query_len: usize,
}

impl ComparableOverlapScores {
    fn new(overlap: OverlapScores, query_len: usize) -> Self {
        Self {
            scores: overlap.scores.into_iter().collect(),
            frequencies: overlap.frequencies,
            query_len,
        }
    }
}

#[derive(Clone)]
struct MockEngineReplayArtifacts {
    engine_name: &'static str,
    artifacts: Vec<WorkerReplayArtifacts>,
}

#[derive(Clone, Copy, Debug)]
enum MockEngineParityKind {
    Vllm,
    Sglang,
    Trtllm,
}

impl MockEngineParityKind {
    fn name(self) -> &'static str {
        match self {
            Self::Vllm => "vllm",
            Self::Sglang => "sglang",
            Self::Trtllm => "trtllm",
        }
    }

    fn engine_type(self) -> EngineType {
        match self {
            Self::Vllm => EngineType::Vllm,
            Self::Sglang => EngineType::Sglang,
            Self::Trtllm => EngineType::Trtllm,
        }
    }

    fn mock_engine_args(self) -> anyhow::Result<MockerConfig> {
        let mut config = serde_json::json!({
            "engine": {
                "backend": self.engine_type(),
                "num_gpu_blocks": PARITY_NUM_GPU_BLOCKS,
                "block_size": BLOCK_SIZE as usize,
                "speedup_ratio": 10.0,
                "enable_prefix_caching": true,
                "max_num_batched_tokens": usize::MAX,
                "max_num_seqs": usize::MAX
            }
        });
        if matches!(self, Self::Sglang) {
            config["engine"]["sglang"] = serde_json::json!({
                "max_prefill_tokens":SGLANG_PARITY_PREFILL_TOKENS,
                "chunked_prefill_size":SGLANG_PARITY_PREFILL_TOKENS
            });
        }
        MockerConfig::from_value(config)
    }
}

fn count_removed_kv_events(artifacts: &[WorkerReplayArtifacts]) -> usize {
    artifacts
        .iter()
        .flat_map(|artifact| artifact.kv_events.iter())
        .filter(|event| matches!(&event.event.data, KvCacheEventData::Removed(_)))
        .count()
}

fn assert_no_removed_kv_events(engine_name: &str, artifacts: &[WorkerReplayArtifacts]) {
    assert_eq!(
        count_removed_kv_events(artifacts),
        0,
        "{engine_name} parity artifacts should not contain Removed KV events; increase PARITY_NUM_GPU_BLOCKS if the fixture starts evicting cached blocks"
    );
}

async fn generate_mock_engine_parity_artifacts(
    traces: &[Trace],
) -> anyhow::Result<Vec<MockEngineReplayArtifacts>> {
    let mut artifact_sets = Vec::new();

    for engine in [
        MockEngineParityKind::Vllm,
        MockEngineParityKind::Sglang,
        MockEngineParityKind::Trtllm,
    ] {
        let artifacts =
            generate_replay_artifacts_with_args(traces, engine.mock_engine_args()?, None).await?;
        assert_no_removed_kv_events(engine.name(), &artifacts);
        artifact_sets.push(MockEngineReplayArtifacts {
            engine_name: engine.name(),
            artifacts,
        });
    }

    Ok(artifact_sets)
}

fn make_ckf_parity_corpus_quiescent(artifact_sets: &mut [MockEngineReplayArtifacts]) {
    for artifact_set in artifact_sets {
        let first_query_timestamp = artifact_set
            .artifacts
            .iter()
            .map(|artifact| artifact.kv_events.len())
            .max()
            .unwrap_or(0) as u64
            + 1;

        for artifact in &mut artifact_set.artifacts {
            for (ordinal, event) in artifact.kv_events.iter_mut().enumerate() {
                event.timestamp_us = ordinal as u64;
            }
            for (ordinal, request) in artifact.requests.iter_mut().enumerate() {
                request.timestamp_us = first_query_timestamp + ordinal as u64;
            }
        }
    }
}

fn original_prepared_query(
    prepared: &PreparedMooncakeBenchmark,
    benchmark: MooncakeBenchmarkConfig,
    worker_id: u64,
    source_ordinal: usize,
) -> anyhow::Result<&[LocalBlockHash]> {
    let worker_id = usize::try_from(worker_id)?;
    let num_workers = prepared.worker_traces.len();
    let total_workers = num_workers
        .checked_mul(benchmark.inference_worker_duplication_factor)
        .ok_or_else(|| anyhow::anyhow!("prepared worker count overflow"))?;
    if worker_id >= total_workers || num_workers == 0 {
        anyhow::bail!("prepared dispatch references unknown worker {worker_id}");
    }
    let base_worker = worker_id % num_workers;
    let entry = prepared
        .worker_traces
        .iter()
        .nth(base_worker)
        .and_then(|trace| trace.get(source_ordinal))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "prepared dispatch references missing source entry {source_ordinal} for worker {worker_id}"
            )
        })?;
    let WorkerTraceEntry::Request { hashes, .. } = &entry.entry else {
        anyhow::bail!(
            "prepared dispatch query points to non-query source entry {source_ordinal} for worker {worker_id}"
        );
    };
    Ok(hashes)
}

async fn collect_prepared_corpus_scores(
    indexer: Arc<dyn KvIndexerInterface + Send + Sync>,
    prepared: &PreparedMooncakeBenchmark,
    benchmark: MooncakeBenchmarkConfig,
    corpus: &PreparedMooncakeCorpus,
) -> anyhow::Result<Vec<ComparableOverlapScores>> {
    let mut scores = Vec::new();
    let mut idx = 0usize;

    while idx < corpus.operations.len() {
        let deadline_ns = corpus.operations[idx].deadline_ns;
        while idx < corpus.operations.len() && corpus.operations[idx].deadline_ns == deadline_ns {
            let entry = &corpus.operations[idx];
            match &entry.payload {
                MooncakeOperationPayload::Query => {
                    let request = corpus.query_hashes(entry.id)?;
                    let original = original_prepared_query(
                        prepared,
                        benchmark,
                        entry.worker_id,
                        entry.source_ordinal,
                    )?;
                    assert_eq!(
                        request, original,
                        "flattened query slab diverged from source hashes for operation {}",
                        entry.id
                    );
                    let overlap = indexer.find_matches(request.to_vec()).await?;
                    scores.push(ComparableOverlapScores::new(overlap, request.len()));
                }
                MooncakeOperationPayload::Event(event) => indexer.apply_event(event.clone()).await,
            }
            idx += 1;
        }
        indexer.flush().await;
    }

    indexer.shutdown();
    Ok(scores)
}

async fn collect_prepared_corpus_overlap_scores(
    config: &MooncakeIndexerConfig,
    artifacts: &[WorkerReplayArtifacts],
) -> anyhow::Result<Vec<ComparableOverlapScores>> {
    Ok(
        collect_prepared_corpus_overlap_scores_with_metrics(config, artifacts)
            .await?
            .0,
    )
}

async fn collect_prepared_corpus_overlap_scores_with_metrics(
    config: &MooncakeIndexerConfig,
    artifacts: &[WorkerReplayArtifacts],
) -> anyhow::Result<(Vec<ComparableOverlapScores>, Arc<KvIndexerMetrics>)> {
    let benchmark = MooncakeBenchmarkConfig {
        benchmark_duration_ms: BENCHMARK_DURATION_MS,
        inference_worker_duplication_factor: 1,
    };
    let merged = merge_worker_traces(artifacts.to_vec(), BLOCK_SIZE)?;
    let prepared = prepare_scaled_benchmark(merged, benchmark.benchmark_duration_ms);
    let corpus = prepare_mooncake_corpus(
        prepared.clone(),
        benchmark.inference_worker_duplication_factor,
    )?;
    let metrics = Arc::new(KvIndexerMetrics::new_unregistered());
    let indexer = config.build(BLOCK_SIZE, Arc::clone(&metrics))?;

    Ok((
        collect_prepared_corpus_scores(indexer, &prepared, benchmark, &corpus).await?,
        metrics,
    ))
}

fn collect_direct_ckf_overlap_scores(
    artifacts: &[WorkerReplayArtifacts],
    publish_every_n_events: usize,
    match_mode: DirectCkfParityMatchMode,
) -> anyhow::Result<Vec<ComparableOverlapScores>> {
    let benchmark = MooncakeBenchmarkConfig {
        benchmark_duration_ms: BENCHMARK_DURATION_MS,
        inference_worker_duplication_factor: 1,
    };
    let merged = merge_worker_traces(artifacts.to_vec(), BLOCK_SIZE)?;
    let prepared = prepare_scaled_benchmark(merged, benchmark.benchmark_duration_ms);
    let corpus = prepare_mooncake_corpus(
        prepared.clone(),
        benchmark.inference_worker_duplication_factor,
    )?;
    let mut indexer = DirectCkfParityIndexer::new(
        ckf_workers().to_vec(),
        DirectCkfParityConfig {
            expected_blocks_per_pool: NUM_GPU_BLOCKS,
            publish_every_n_events,
            kv_block_size: BLOCK_SIZE,
        },
    )?;
    let expected_ready = u16::MAX;
    let mut scores = Vec::new();
    let mut idx = 0usize;

    while idx < corpus.operations.len() {
        let deadline_ns = corpus.operations[idx].deadline_ns;
        while idx < corpus.operations.len() && corpus.operations[idx].deadline_ns == deadline_ns {
            let entry = &corpus.operations[idx];
            match &entry.payload {
                MooncakeOperationPayload::Query => {
                    let request = corpus.query_hashes(entry.id)?;
                    let original = original_prepared_query(
                        &prepared,
                        benchmark,
                        entry.worker_id,
                        entry.source_ordinal,
                    )?;
                    assert_eq!(request, original);
                    let overlap = indexer.find_matches_with_mode(request, match_mode)?;
                    scores.push(ComparableOverlapScores::new(overlap, request.len()));
                }
                MooncakeOperationPayload::Event(event) => indexer.submit_event(event.clone())?,
            }
            idx += 1;
        }
        let drain = indexer.exact_drain()?;
        assert_eq!(drain.ready_lanes, expected_ready);
    }

    assert_eq!(indexer.ready_lanes(), expected_ready);
    Ok(scores)
}

async fn assert_overlap_score_parity(
    variants: &[MooncakeIndexerConfig],
    artifact_sets: &[MockEngineReplayArtifacts],
    warning_count: Option<&Arc<std::sync::atomic::AtomicUsize>>,
) -> anyhow::Result<()> {
    let mut expected_by_replay = BTreeMap::<String, (String, Vec<ComparableOverlapScores>)>::new();

    for config in variants {
        if let Some(warning_count) = warning_count {
            support::reset_warning_count(warning_count);
        }

        for artifact_set in artifact_sets {
            let replay_name = format!("{} (kv-events)", artifact_set.engine_name);
            let actual_name = format!("{} {replay_name}", config.short_name());
            let actual_scores =
                collect_prepared_corpus_overlap_scores(config, &artifact_set.artifacts).await?;
            let Some((expected_name, expected_scores)) = expected_by_replay.get(&replay_name)
            else {
                expected_by_replay.insert(replay_name, (actual_name, actual_scores));
                continue;
            };

            assert_eq!(
                actual_scores.len(),
                expected_scores.len(),
                "{} produced a different number of request overlap results than {}",
                actual_name,
                expected_name
            );

            for (request_idx, (actual, expected)) in
                actual_scores.iter().zip(expected_scores.iter()).enumerate()
            {
                assert_eq!(
                    actual, expected,
                    "{} overlap scores diverged from {} at replay request {request_idx}",
                    actual_name, expected_name
                );
            }
        }

        tokio::time::sleep(Duration::from_millis(50)).await;
        if let Some(warning_count) = warning_count {
            assert_eq!(
                warning_count.load(Ordering::Relaxed),
                0,
                "{} parity replay emitted warn/error logs from dynamo_kv_indexer or dynamo_mocker",
                config.short_name()
            );
        }
    }

    Ok(())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CkfParityStats {
    queries: u64,
    lane_observations: u64,
    under_reports: u64,
    under_report_magnitude: u64,
    over_reports: u64,
    total_inflation: u64,
    maximum_inflation: u32,
    full_map_mismatches: u64,
    wrong_best: u64,
}

impl CkfParityStats {
    fn merge(&mut self, other: Self) {
        self.queries += other.queries;
        self.lane_observations += other.lane_observations;
        self.under_reports += other.under_reports;
        self.under_report_magnitude += other.under_report_magnitude;
        self.over_reports += other.over_reports;
        self.total_inflation += other.total_inflation;
        self.maximum_inflation = self.maximum_inflation.max(other.maximum_inflation);
        self.full_map_mismatches += other.full_map_mismatches;
        self.wrong_best += other.wrong_best;
    }
}

#[derive(Clone, Copy, Debug)]
struct CkfParityBudget {
    over_reports: u64,
    total_inflation: u64,
    maximum_inflation: u32,
    full_map_mismatches: u64,
    wrong_best: u64,
}

const CKF_PARITY_ENGINE_BUDGETS: [(&str, CkfParityBudget); 3] = [
    (
        "vllm",
        CkfParityBudget {
            over_reports: 0,
            total_inflation: 0,
            maximum_inflation: 0,
            full_map_mismatches: 0,
            wrong_best: 0,
        },
    ),
    (
        "sglang",
        CkfParityBudget {
            over_reports: 0,
            total_inflation: 0,
            maximum_inflation: 0,
            full_map_mismatches: 0,
            wrong_best: 0,
        },
    ),
    (
        "trtllm",
        CkfParityBudget {
            over_reports: 0,
            total_inflation: 0,
            maximum_inflation: 0,
            full_map_mismatches: 0,
            wrong_best: 0,
        },
    ),
];

const CKF_PARITY_GLOBAL_BUDGET: CkfParityBudget = CkfParityBudget {
    over_reports: 0,
    total_inflation: 0,
    maximum_inflation: 0,
    full_map_mismatches: 0,
    wrong_best: 0,
};

fn ckf_workers() -> [WorkerWithDpRank; CKF_PARITY_WORKERS] {
    std::array::from_fn(|lane| WorkerWithDpRank::new(lane as u64, 0))
}

fn best_configured_lane(
    scores: &NormalizedOverlapScores,
    workers: &[WorkerWithDpRank; CKF_PARITY_WORKERS],
) -> Option<usize> {
    workers
        .iter()
        .enumerate()
        .filter_map(|(lane, worker)| scores.get(worker).copied().map(|depth| (lane, depth)))
        .filter(|(_, depth)| *depth > 0)
        .max_by(|(left_lane, left), (right_lane, right)| {
            left.cmp(right).then_with(|| right_lane.cmp(left_lane))
        })
        .map(|(lane, _)| lane)
}

fn max_depth_tie_projection(
    scores: &NormalizedOverlapScores,
    workers: &[WorkerWithDpRank; CKF_PARITY_WORKERS],
) -> NormalizedOverlapScores {
    let best = workers
        .iter()
        .filter_map(|worker| scores.get(worker).copied())
        .max()
        .unwrap_or(0);
    if best == 0 {
        return NormalizedOverlapScores::new();
    }

    workers
        .iter()
        .filter_map(|worker| (scores.get(worker).copied() == Some(best)).then_some((*worker, best)))
        .collect()
}

fn assert_max_depth_matches_project_full_ckf(
    engine_name: &str,
    actual: &[ComparableOverlapScores],
    full: &[ComparableOverlapScores],
) {
    assert_eq!(
        actual.len(),
        full.len(),
        "{engine_name} maximum-depth CKF produced a different number of query results"
    );
    let workers = ckf_workers();
    for (query_idx, (actual, full)) in actual.iter().zip(full).enumerate() {
        assert_eq!(actual.query_len, full.query_len);
        assert!(
            actual.frequencies.is_empty(),
            "{engine_name} maximum-depth CKF frequencies must remain empty at query {query_idx}"
        );
        assert_eq!(
            actual.scores,
            max_depth_tie_projection(&full.scores, &workers),
            "{engine_name} maximum-depth CKF diverged from the full CKF tie-set projection at query {query_idx}"
        );
    }
}

fn compare_ckf_scores(
    engine_name: &str,
    actual: &[ComparableOverlapScores],
    expected: &[ComparableOverlapScores],
) -> CkfParityStats {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{engine_name} CKF produced a different number of query results than the exact baseline"
    );

    let workers = ckf_workers();
    let configured: HashSet<_> = workers.into_iter().collect();
    let mut stats = CkfParityStats::default();
    for (query_idx, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual.query_len, expected.query_len,
            "{engine_name} query length diverged at query {query_idx}"
        );
        assert!(
            actual.frequencies.is_empty(),
            "{engine_name} CKF frequencies must remain empty at query {query_idx}"
        );
        assert!(
            actual
                .scores
                .keys()
                .all(|worker| configured.contains(worker)),
            "{engine_name} CKF returned an unconfigured identity at query {query_idx}: {:?}",
            actual.scores
        );
        assert!(
            actual.scores.values().all(|&depth| depth > 0),
            "{engine_name} CKF must omit zero-depth scores at query {query_idx}: {:?}",
            actual.scores
        );
        assert!(
            actual
                .scores
                .values()
                .all(|&depth| depth as usize <= actual.query_len),
            "{engine_name} CKF depth exceeds query length at query {query_idx}: len={} scores={:?}",
            actual.query_len,
            actual.scores
        );

        stats.queries += 1;
        stats.lane_observations += CKF_PARITY_WORKERS as u64;
        let mut full_map_mismatch = false;
        for worker in workers {
            let expected_depth = expected.scores.get(&worker).copied().unwrap_or(0);
            let actual_depth = actual.scores.get(&worker).copied().unwrap_or(0);
            match actual_depth.cmp(&expected_depth) {
                std::cmp::Ordering::Less => {
                    stats.under_reports += 1;
                    stats.under_report_magnitude += u64::from(expected_depth - actual_depth);
                    full_map_mismatch = true;
                }
                std::cmp::Ordering::Greater => {
                    let inflation = actual_depth - expected_depth;
                    stats.over_reports += 1;
                    stats.total_inflation += u64::from(inflation);
                    stats.maximum_inflation = stats.maximum_inflation.max(inflation);
                    full_map_mismatch = true;
                }
                std::cmp::Ordering::Equal => {}
            }
        }
        stats.full_map_mismatches += u64::from(full_map_mismatch);
        stats.wrong_best += u64::from(
            best_configured_lane(&actual.scores, &workers)
                != best_configured_lane(&expected.scores, &workers),
        );
    }

    stats
}

fn assert_ckf_parity_budget(scope: &str, stats: CkfParityStats, budget: CkfParityBudget) {
    assert_eq!(stats.under_reports, 0, "{scope} CKF under-reported");
    assert_eq!(
        stats.under_report_magnitude, 0,
        "{scope} CKF under-report magnitude must be zero"
    );
    assert!(
        stats.over_reports <= budget.over_reports,
        "{scope} CKF over-reports {} exceed budget {}",
        stats.over_reports,
        budget.over_reports
    );
    assert!(
        stats.total_inflation <= budget.total_inflation,
        "{scope} CKF total inflation {} exceeds budget {}",
        stats.total_inflation,
        budget.total_inflation
    );
    assert!(
        stats.maximum_inflation <= budget.maximum_inflation,
        "{scope} CKF maximum inflation {} exceeds budget {}",
        stats.maximum_inflation,
        budget.maximum_inflation
    );
    assert!(
        stats.full_map_mismatches <= budget.full_map_mismatches,
        "{scope} CKF full-map mismatches {} exceed budget {}",
        stats.full_map_mismatches,
        budget.full_map_mismatches
    );
    assert!(
        stats.wrong_best <= budget.wrong_best,
        "{scope} CKF wrong-best selections {} exceed budget {}",
        stats.wrong_best,
        budget.wrong_best
    );
}

async fn measure_ckf_parity(
    artifact_sets: &[MockEngineReplayArtifacts],
    warning_count: &Arc<std::sync::atomic::AtomicUsize>,
    enforce_budgets: bool,
    publish_every_n_events: usize,
) -> anyhow::Result<CkfParityStats> {
    let exact = MooncakeIndexerConfig::concurrent_radix_tree_compressed(NUM_EVENT_WORKERS);
    let mut global = CkfParityStats::default();

    for artifact_set in artifact_sets {
        let expected =
            collect_prepared_corpus_overlap_scores(&exact, &artifact_set.artifacts).await?;
        support::reset_warning_count(warning_count);
        let actual = collect_direct_ckf_overlap_scores(
            &artifact_set.artifacts,
            publish_every_n_events,
            DirectCkfParityMatchMode::FullMap,
        )?;
        tokio::time::sleep(Duration::from_millis(50)).await;

        assert_eq!(
            warning_count.load(Ordering::Relaxed),
            0,
            "{} CKF parity replay emitted warning/error logs",
            artifact_set.engine_name
        );

        support::reset_warning_count(warning_count);
        let max_depth = collect_direct_ckf_overlap_scores(
            &artifact_set.artifacts,
            publish_every_n_events,
            DirectCkfParityMatchMode::MaxDepthMatches,
        )?;
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            warning_count.load(Ordering::Relaxed),
            0,
            "{} maximum-depth CKF parity replay emitted warning/error logs",
            artifact_set.engine_name
        );
        assert_max_depth_matches_project_full_ckf(artifact_set.engine_name, &max_depth, &actual);

        let stats = compare_ckf_scores(artifact_set.engine_name, &actual, &expected);
        println!(
            "CKF_PARITY publish_every_n_events={} engine={} {stats:?}",
            publish_every_n_events, artifact_set.engine_name
        );
        assert_eq!(stats.under_reports, 0);
        assert_eq!(stats.under_report_magnitude, 0);
        if enforce_budgets {
            let budget = CKF_PARITY_ENGINE_BUDGETS
                .iter()
                .find_map(|(engine, budget)| {
                    (*engine == artifact_set.engine_name).then_some(*budget)
                })
                .expect("every parity engine must have a fixed CKF budget");
            assert_ckf_parity_budget(artifact_set.engine_name, stats, budget);
        }
        global.merge(stats);
    }

    println!(
        "CKF_PARITY publish_every_n_events={} global {global:?}",
        publish_every_n_events
    );
    if enforce_budgets {
        assert_ckf_parity_budget("global", global, CKF_PARITY_GLOBAL_BUDGET);
    }
    Ok(global)
}

fn approx_tokens(seed: u32, num_blocks: usize) -> Vec<u32> {
    (0..num_blocks)
        .flat_map(|block_idx| {
            let token = seed + block_idx as u32;
            (0..BLOCK_SIZE as usize).map(move |_| token)
        })
        .collect()
}

async fn route_approx_writes(
    indexer: &(dyn KvIndexerInterface + Send + Sync),
) -> anyhow::Result<()> {
    let writes = [
        (WorkerWithDpRank::new(0, 0), approx_tokens(10, 1)),
        (WorkerWithDpRank::new(1, 0), approx_tokens(20, 2)),
        (WorkerWithDpRank::new(0, 1), approx_tokens(30, 3)),
    ];

    for (worker, tokens) in writes {
        let mut tokens_with_hashes = TokensWithHashes::new(tokens, BLOCK_SIZE);
        indexer
            .process_routing_decision_for_request(&mut tokens_with_hashes, worker)
            .await?;
    }

    Ok(())
}

#[test]
fn process_mooncake_trace_expands_and_duplicates_hash_space() -> anyhow::Result<()> {
    let mut file = NamedTempFile::new()?;
    for (i, (hash_ids, output_length)) in [(&[0u64, 1, 2] as &[u64], 10u64), (&[0, 1, 3, 4], 10)]
        .iter()
        .enumerate()
    {
        writeln!(
            file,
            "{}",
            serde_json::json!({
                "timestamp": i as u64,
                "input_length": hash_ids.len(),
                "hash_ids": hash_ids,
                "output_length": output_length,
            })
        )?;
    }

    let traces = process_mooncake_trace(
        file.path().to_str().expect("temp path should be UTF-8"),
        512,
        2,
        2,
        2,
        42,
    )?;

    let mut all_hashes: Vec<Vec<u32>> = traces
        .into_iter()
        .flat_map(|worker| worker.sessions.into_iter())
        .flat_map(|session| session.turns.into_iter().map(|turn| turn.hash_ids))
        .collect();
    all_hashes.sort();

    let mut expected = vec![
        vec![0, 1, 2, 3, 4, 5],
        vec![10, 11, 12, 13, 14, 15],
        vec![0, 1, 2, 3, 6, 7, 8, 9],
        vec![10, 11, 12, 13, 16, 17, 18, 19],
    ];
    expected.sort();
    assert_eq!(all_hashes, expected, "hash_ids mismatch");

    let copy0: Vec<&Vec<u32>> = all_hashes.iter().filter(|hashes| hashes[0] == 0).collect();
    let copy1: Vec<&Vec<u32>> = all_hashes.iter().filter(|hashes| hashes[0] == 10).collect();
    assert_eq!(copy0.len(), 2);
    assert_eq!(copy1.len(), 2);
    assert_eq!(copy0[0][..4], copy0[1][..4], "copy 0 shared prefix broken");
    assert_eq!(copy1[0][..4], copy1[1][..4], "copy 1 shared prefix broken");

    let set0: HashSet<u32> = copy0
        .iter()
        .flat_map(|hashes| hashes.iter().copied())
        .collect();
    let set1: HashSet<u32> = copy1
        .iter()
        .flat_map(|hashes| hashes.iter().copied())
        .collect();
    assert!(set0.is_disjoint(&set1), "copies are not hash-disjoint");

    Ok(())
}

#[derive(Parser)]
struct CommonArgsCli {
    #[clap(flatten)]
    common: CommonArgs,
}

#[test]
fn default_cli_args_load_the_canonical_512_token_fixture() -> anyhow::Result<()> {
    let fixture = support::fixture_path("mooncake_trace_1000.jsonl")?;
    let parse = |extra: &[&str]| {
        let mut argv = vec![
            "mooncake_bench",
            fixture.as_str(),
            "--num-unique-inference-workers",
            "2",
        ];
        argv.extend_from_slice(extra);
        CommonArgsCli::try_parse_from(argv).map(|cli| cli.common)
    };

    // The Mooncake, Active Sequences, and approximate-LRU benches all load traces
    // through `load_mooncake_trace`; default arguments must expand 512-token hash_ids.
    assert!(!parse(&[])?.load_mooncake_trace(&fixture)?.is_empty());
    // The 128-token engine block size cannot expand this fixture's prompts.
    assert!(
        parse(&["--trace-block-size", "128"])?
            .load_mooncake_trace(&fixture)
            .is_err()
    );
    Ok(())
}

#[test]
fn unknown_indexer_name_is_rejected_with_the_valid_names() {
    let error = MooncakeIndexerConfig::from_short_name("no-such-indexer", 4).unwrap_err();

    assert_eq!(
        error.to_string(),
        "Unknown indexer 'no-such-indexer'. Valid names: radix-tree, nested-map, \
         concurrent-radix-tree-compressed, branch-sharded-crtc"
    );
}

#[test]
fn open_loop_preparation_preserves_query_first_ties_and_removed_blocks() -> anyhow::Result<()> {
    let artifacts = vec![ReplayWorkerArtifacts {
        requests: vec![ReplayTimedRequest {
            uuid: Uuid::nil(),
            timestamp_us: 100,
            scheduled_ready_at_ms: 0.0,
            input_length: 2,
            output_length: 1,
            replay_hashes: ReplayRequestHashes {
                local_block_hashes: vec![1, 2],
                sequence_hashes: Vec::new(),
            },
        }],
        output_signals: Vec::new(),
        kv_events: vec![
            ReplayTimedKvEvent {
                event: KvCacheEvent {
                    event_id: 7,
                    data: KvCacheEventData::Removed(KvCacheRemoveData {
                        block_hashes: vec![
                            ExternalSequenceBlockHash(11),
                            ExternalSequenceBlockHash(12),
                            ExternalSequenceBlockHash(13),
                        ],
                    }),
                    dp_rank: 0,
                },
                storage_tier: StorageTier::Device,
                timestamp_us: 100,
            },
            ReplayTimedKvEvent {
                event: KvCacheEvent {
                    event_id: 8,
                    data: KvCacheEventData::Stored(KvCacheStoreData {
                        parent_hash: None,
                        start_position: Some(0),
                        blocks: vec![
                            KvCacheStoredBlockData {
                                block_hash: ExternalSequenceBlockHash(21),
                                tokens_hash: LocalBlockHash(101),
                                mm_extra_info: None,
                                lookahead_tokens_hash: None,
                            },
                            KvCacheStoredBlockData {
                                block_hash: ExternalSequenceBlockHash(22),
                                tokens_hash: LocalBlockHash(102),
                                mm_extra_info: None,
                                lookahead_tokens_hash: None,
                            },
                        ],
                    }),
                    dp_rank: 0,
                },
                storage_tier: StorageTier::Device,
                timestamp_us: 100,
            },
        ],
    }];
    let benchmark = MooncakeBenchmarkConfig {
        benchmark_duration_ms: 1_000,
        inference_worker_duplication_factor: 1,
    };
    let merged = merge_worker_traces(artifacts, BLOCK_SIZE)?;
    let prepared = prepare_scaled_benchmark(merged, benchmark.benchmark_duration_ms);
    let corpus = prepare_mooncake_corpus(prepared, benchmark.inference_worker_duplication_factor)?;

    assert_eq!(corpus.operations.len(), 3);
    assert!(
        matches!(
            corpus.operations[0].payload,
            MooncakeOperationPayload::Query
        ),
        "query must be accepted before an equal-time event"
    );
    assert!(matches!(
        corpus.operations[1].payload,
        MooncakeOperationPayload::Event(_)
    ));
    assert!(matches!(
        corpus.operations[2].payload,
        MooncakeOperationPayload::Event(_)
    ));
    assert_eq!(corpus.test_block_totals(), (2, 5));
    Ok(())
}

#[test]
fn mooncake_preparation_normalizes_each_workers_first_entry_before_rescaling() -> anyhow::Result<()>
{
    let worker = |first_timestamp_us| ReplayWorkerArtifacts {
        requests: [first_timestamp_us, first_timestamp_us + 100]
            .into_iter()
            .map(|timestamp_us| ReplayTimedRequest {
                uuid: Uuid::nil(),
                timestamp_us,
                scheduled_ready_at_ms: 0.0,
                input_length: 1,
                output_length: 1,
                replay_hashes: ReplayRequestHashes {
                    local_block_hashes: vec![timestamp_us],
                    sequence_hashes: Vec::new(),
                },
            })
            .collect(),
        output_signals: Vec::new(),
        kv_events: Vec::new(),
    };
    let merged = merge_worker_traces(vec![worker(10), worker(1_000)], BLOCK_SIZE)?;
    let prepared = prepare_scaled_benchmark(merged, 1_000);

    for trace in prepared.worker_traces.iter() {
        assert_eq!(trace.first().map(|entry| entry.timestamp_us), Some(0));
        assert_eq!(
            trace.last().map(|entry| entry.timestamp_us),
            Some(1_000_000)
        );
    }
    Ok(())
}

#[test]
fn open_loop_cpu_list_parser_accepts_ranges() {
    assert_eq!(
        mooncake_open_loop::parse_cpu_list("0-2,5,7-8").unwrap(),
        [0, 1, 2, 5, 7, 8]
    );
    assert!(mooncake_open_loop::parse_cpu_list("4-2").is_err());
}

#[tokio::test(flavor = "current_thread")]
async fn generate_replay_artifacts_waits_for_completion_delay() -> anyhow::Result<()> {
    let trace = Trace {
        block_size: 2,
        sessions: vec![SessionTrace {
            session_id: "session-a".to_string(),
            first_arrival_timestamp_ms: Some(0.0),
            turns: vec![
                TurnTrace {
                    input_length: 4,
                    max_output_tokens: 2,
                    hash_ids: vec![1, 2],
                    delay_after_previous_ms: 0.0,
                    ..Default::default()
                },
                TurnTrace {
                    input_length: 4,
                    max_output_tokens: 2,
                    hash_ids: vec![3, 4],
                    delay_after_previous_ms: 5.0,
                    ..Default::default()
                },
            ],
        }],
    };

    let artifacts = generate_replay_artifacts(&[trace], 1024, 2, None).await?;
    assert_eq!(artifacts.len(), 1);
    assert_eq!(artifacts[0].requests.len(), 2);

    let first_uuid = artifacts[0].requests[0].uuid;
    let first_completion_ms = artifacts[0]
        .output_signals
        .iter()
        .find(|signal| signal.signal.uuid == first_uuid && signal.signal.completed)
        .expect("first request must complete")
        .timestamp_us as f64
        / 1000.0;

    assert!(
        artifacts[0].requests[1].scheduled_ready_at_ms + 0.1 >= first_completion_ms + 5.0,
        "expected second request to wait for completion plus delay"
    );

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mooncake_open_loop_smoke_completes_exact_ids_and_drains() -> anyhow::Result<()> {
    let fixture = support::fixture_path("mooncake_trace_1000.jsonl")?;
    let traces = process_mooncake_trace(&fixture, TRACE_BLOCK_SIZE, 1, 1, 2, 42)?;
    let artifacts = generate_replay_artifacts(&traces, NUM_GPU_BLOCKS, BLOCK_SIZE, None).await?;
    let benchmark = MooncakeBenchmarkConfig {
        benchmark_duration_ms: 5_000,
        inference_worker_duplication_factor: 1,
    };
    let merged = merge_worker_traces(artifacts, BLOCK_SIZE)?;
    let prepared = prepare_scaled_benchmark(merged, benchmark.benchmark_duration_ms);
    let corpus = prepare_mooncake_corpus(prepared, benchmark.inference_worker_duplication_factor)?;
    let trial = prepare_open_loop_trial(corpus, 2)?;
    let indexer = Arc::new(ThreadPoolIndexer::new(
        ConcurrentRadixTreeCompressed::new(),
        2,
        BLOCK_SIZE,
    ));

    let result = run_open_loop(
        "concurrent-radix-tree-compressed",
        indexer,
        None,
        None,
        trial,
        OpenLoopConfig {
            query_lanes: 2,
            issuer_threads: 3,
            spin_us: 50,
            issue_lag_diagnostic_threshold_us: 250,
            pre_run_quiescence_ms: 0,
            issuer_cpus: Vec::new(),
            query_issuer_cpu: None,
            backend_cpus: Vec::new(),
        },
    )
    .await?;

    assert!(result.total_requests > 0);
    assert!(result.total_events > 0);
    assert!(
        result.failure_reasons.is_empty(),
        "{:?}",
        result.failure_reasons
    );
    assert_eq!(result.queue_depth_at_stop.len(), 2);
    assert!(result.update_scheduled_to_finished.max_ns > 0);
    Ok(())
}

fn host_store(
    event_id: u64,
    parent: Option<u64>,
    start: u32,
    hashes: &[u64],
    timestamp_us: u64,
) -> ReplayTimedKvEvent {
    ReplayTimedKvEvent {
        event: KvCacheEvent {
            event_id,
            data: KvCacheEventData::Stored(KvCacheStoreData {
                parent_hash: parent.map(ExternalSequenceBlockHash),
                start_position: Some(start),
                blocks: hashes
                    .iter()
                    .map(|&hash| KvCacheStoredBlockData {
                        block_hash: ExternalSequenceBlockHash(hash),
                        tokens_hash: LocalBlockHash(hash + 100),
                        mm_extra_info: None,
                        lookahead_tokens_hash: None,
                    })
                    .collect(),
            }),
            dp_rank: 0,
        },
        storage_tier: StorageTier::HostPinned,
        timestamp_us,
    }
}

#[test]
fn kvcr_layer_copies_cpu_tier_stores_and_evicts_tails_first() -> anyhow::Result<()> {
    // A KVCR tier of 3 blocks behind four CPU-tier stores: [1, 2, 3], then [4] after 3, then
    // [1, 5], then [1, 5, 6, 7]. Copies touch tail to head, so 3 (the tail of the first chain)
    // goes before 1, and the last store, longer than the tier, copies only [1, 5, 6].
    let artifacts = vec![ReplayWorkerArtifacts {
        requests: Vec::new(),
        output_signals: Vec::new(),
        kv_events: vec![
            host_store(0, None, 0, &[1, 2, 3], 10),
            host_store(1, Some(3), 3, &[4], 20),
            host_store(2, None, 0, &[1, 5], 30),
            host_store(3, None, 0, &[1, 5, 6, 7], 40),
        ],
    }];
    let merged = merge_worker_traces(artifacts, BLOCK_SIZE)?.with_kvcr_layer(3)?;
    let prepared = prepare_scaled_benchmark(merged, 1_000);

    let kvcr: Vec<(u64, KvCacheEventData)> = prepared
        .worker_traces
        .iter()
        .next()
        .unwrap()
        .iter()
        .filter_map(|entry| match &entry.entry {
            WorkerTraceEntry::Event {
                event,
                cache_owner: true,
                ..
            } => Some((event.event_id, event.data.clone())),
            _ => None,
        })
        .collect();
    let stored = |parent: Option<u64>, start: u32, hashes: &[u64]| {
        let KvCacheEventData::Stored(store) = host_store(0, parent, start, hashes, 0).event.data
        else {
            unreachable!()
        };
        KvCacheEventData::Stored(store)
    };
    let removed = |hash: u64| {
        KvCacheEventData::Removed(KvCacheRemoveData {
            block_hashes: vec![ExternalSequenceBlockHash(hash)],
        })
    };
    assert_eq!(
        kvcr,
        vec![
            (0, stored(None, 0, &[1, 2, 3])),
            (1, removed(3)),
            (2, stored(Some(3), 3, &[4])),
            (3, removed(2)),
            (4, stored(Some(1), 1, &[5])),
            (5, removed(4)),
            (6, stored(Some(5), 2, &[6])),
        ]
    );
    let (cpu_tier, kvcr) = (prepared.totals.cpu_tier, prepared.totals.kvcr);
    assert_eq!(
        (
            cpu_tier.stored_events,
            cpu_tier.stored_blocks,
            cpu_tier.live_memberships
        ),
        (4, 10, 7)
    );
    assert_eq!(
        (
            kvcr.stored_blocks,
            kvcr.removed_blocks,
            kvcr.live_memberships
        ),
        (6, 3, 3)
    );
    assert_eq!(
        prepared.totals.events(),
        0,
        "host-tier events stay out of the device totals"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mooncake_lower_tier_open_loop_routes_both_host_streams() -> anyhow::Result<()> {
    let fixture = support::fixture_path("mooncake_trace_1000.jsonl")?;
    let traces = process_mooncake_trace(&fixture, TRACE_BLOCK_SIZE, 1, 1, 2, 42)?;
    // Small device and KVCR tiers, so both evict.
    let engine = host_offload_mock_engine_args(1024, BLOCK_SIZE as usize, 2048, 131072)?;
    let artifacts = generate_replay_artifacts_with_args(&traces, engine, None).await?;
    let merged = merge_worker_traces(artifacts, BLOCK_SIZE)?.with_kvcr_layer(1024)?;
    let prepared = prepare_scaled_benchmark(merged, 1_000);
    let corpus = prepare_mooncake_corpus(prepared, 1)?;
    let trial = prepare_open_loop_trial(corpus, 2)?;
    let indexer = Arc::new(ThreadPoolIndexer::new(
        ConcurrentRadixTreeCompressed::new(),
        2,
        BLOCK_SIZE,
    ));

    let result = run_open_loop(
        "concurrent-radix-tree-compressed",
        indexer,
        Some(LowerTierRun::crtc(2, BLOCK_SIZE, None, true)),
        None,
        trial,
        OpenLoopConfig {
            query_lanes: 2,
            issuer_threads: 3,
            spin_us: 50,
            issue_lag_diagnostic_threshold_us: 250,
            pre_run_quiescence_ms: 0,
            issuer_cpus: Vec::new(),
            query_issuer_cpu: None,
            backend_cpus: Vec::new(),
        },
    )
    .await?;

    assert!(
        result.failure_reasons.is_empty(),
        "{:?}",
        result.failure_reasons
    );
    assert!(result.total_events > 0 && result.update_scheduled_to_finished.max_ns > 0);
    let lower = result
        .lower_tier
        .expect("a lower-tier run reports its lower tier");
    assert!(lower.cpu_tier.stored_events > 0 && lower.kvcr.removed_events > 0);
    // Each stream lands in its own domain: the worker's, or its KVCR cache owner's.
    assert_eq!(
        lower.cpu_tier_indexed_memberships,
        lower.cpu_tier.live_memberships
    );
    assert_eq!(lower.kvcr_indexed_memberships, lower.kvcr.live_memberships);
    assert!(lower.query_service.max_ns > 0);
    Ok(())
}

#[test]
fn checkpoint_layer_follows_store_ends_and_removals() -> anyhow::Result<()> {
    // Stores [1, 2, 3] and [4] put checkpoints on 3 and 4. Removing 3 takes its checkpoint;
    // removing 2 takes none.
    let device = |event_id: u64, data: KvCacheEventData, timestamp_us: u64| ReplayTimedKvEvent {
        event: KvCacheEvent {
            event_id,
            data,
            dp_rank: 0,
        },
        storage_tier: StorageTier::Device,
        timestamp_us,
    };
    let stored = |hashes: &[u64]| host_store(0, None, 0, hashes, 0).event.data;
    let removed = |hash: u64| {
        KvCacheEventData::Removed(KvCacheRemoveData {
            block_hashes: vec![ExternalSequenceBlockHash(hash)],
        })
    };
    let artifacts = vec![ReplayWorkerArtifacts {
        requests: Vec::new(),
        output_signals: Vec::new(),
        kv_events: vec![
            device(0, stored(&[1, 2, 3]), 10),
            device(1, stored(&[4]), 20),
            device(2, removed(3), 30),
            device(3, removed(2), 40),
        ],
    }];
    let merged = merge_worker_traces(artifacts, BLOCK_SIZE)?
        .with_checkpoint_layer(CheckpointPolicy::StoreEnd);
    let prepared = prepare_scaled_benchmark(merged, 1_000);

    let checkpoints: Vec<(u64, bool)> = prepared
        .worker_traces
        .iter()
        .next()
        .unwrap()
        .iter()
        .filter_map(|entry| match &entry.entry {
            WorkerTraceEntry::Checkpoint {
                event,
                storage_tier,
            } if storage_tier.is_gpu() => Some(match &event.data {
                KvCacheEventData::Stored(store) => (store.blocks[0].block_hash.0, true),
                KvCacheEventData::Removed(remove) => (remove.block_hashes[0].0, false),
                KvCacheEventData::Cleared => unreachable!(),
            }),
            _ => None,
        })
        .collect();
    // One event per checkpoint change, as a worker publishes them.
    assert_eq!(checkpoints, vec![(3, true), (4, true), (3, false)]);
    let totals = prepared.totals.checkpoints;
    assert_eq!(
        (
            totals.stored_events,
            totals.removed_events,
            totals.live_memberships
        ),
        (2, 1, 1)
    );
    assert_eq!(
        prepared.totals.events(),
        4,
        "checkpoint events stay out of the device totals"
    );
    Ok(())
}

/// The smoke replay through the router's lookup, with dense workers or hybrid ones. With
/// `predicted_ttl` the router has a predict-on-route side indexer and records every request.
async fn routed_open_loop(
    policy: Option<CheckpointPolicy>,
    predicted_ttl: Option<Duration>,
) -> anyhow::Result<OpenLoopResult> {
    let fixture = support::fixture_path("mooncake_trace_1000.jsonl")?;
    let traces = process_mooncake_trace(&fixture, TRACE_BLOCK_SIZE, 1, 1, 2, 42)?;
    let artifacts = generate_replay_artifacts(&traces, NUM_GPU_BLOCKS, BLOCK_SIZE, None).await?;
    let mut merged = merge_worker_traces(artifacts, BLOCK_SIZE)?;
    if let Some(policy) = policy {
        merged = merged.with_checkpoint_layer(policy);
    }
    let prepared = prepare_scaled_benchmark(merged, 1_000);
    let corpus = prepare_mooncake_corpus(prepared, 1)?;
    let trial = prepare_open_loop_trial(corpus, 2)?;
    let indexer = Arc::new(ThreadPoolIndexer::new(
        ConcurrentRadixTreeCompressed::new(),
        2,
        BLOCK_SIZE,
    ));
    let side = predicted_ttl.map(|ttl| {
        SideIndexer::new(
            ttl,
            BLOCK_SIZE,
            2,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            tokio_util::sync::CancellationToken::new(),
        )
    });
    let router = RouterRun {
        records_decisions: side.is_some(),
        indexer: Indexer::Concurrent {
            primary: Arc::clone(&indexer),
            lower_tier: LowerTierIndexers::new(2, BLOCK_SIZE),
            approx: side,
            primary_records_routing_decisions: false,
            session_updates: None,
        },
        retain_kv_transfer_chain: false,
        hybrid: policy.is_some(),
    };
    run_open_loop(
        "concurrent-radix-tree-compressed",
        indexer,
        None,
        Some(router),
        trial,
        OpenLoopConfig {
            query_lanes: 2,
            issuer_threads: 3,
            spin_us: 50,
            issue_lag_diagnostic_threshold_us: 250,
            pre_run_quiescence_ms: 0,
            issuer_cpus: Vec::new(),
            query_issuer_cpu: None,
            backend_cpus: Vec::new(),
        },
    )
    .await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mooncake_hybrid_open_loop_credits_only_checkpointed_prefixes() -> anyhow::Result<()> {
    // Dense workers are credited their attention match. Hybrid workers are credited up to a
    // checkpoint, so with no checkpoint they are credited nothing.
    for (policy, credited) in [
        (None, true),
        (Some(CheckpointPolicy::None), false),
        (Some(CheckpointPolicy::StoreEnd), true),
        (Some(CheckpointPolicy::EveryBlock), true),
    ] {
        let result = routed_open_loop(policy, None).await?;
        assert!(
            result.failure_reasons.is_empty(),
            "{policy:?}: {:?}",
            result.failure_reasons
        );
        let router = result
            .router_lookup
            .expect("a routed run reports its lookups");
        assert!(!router.records_decisions);
        // A hybrid run reports its filter: built with the first Device checkpoint.
        let published_device = matches!(
            policy,
            Some(CheckpointPolicy::StoreEnd | CheckpointPolicy::EveryBlock)
        );
        assert_eq!(
            router.device_filter_slots,
            policy.map(|_| if published_device { 1 << 18 } else { 0 }),
            "{policy:?}"
        );
        assert_eq!(router.device_blocks > 0, credited, "{policy:?}");
        assert_eq!(router.device_hit_queries > 0, credited, "{policy:?}");
        let published = router
            .checkpoints
            .is_some_and(|checkpoints| checkpoints.stored_events > 0);
        assert_eq!(
            published,
            matches!(
                policy,
                Some(CheckpointPolicy::StoreEnd | CheckpointPolicy::EveryBlock)
            ),
            "{policy:?}"
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mooncake_routed_open_loop_credits_predicted_checkpoints() -> anyhow::Result<()> {
    // Hybrid workers that publish no checkpoint are credited nothing (the test above). With
    // every request recorded as a routing decision, a later turn of a session is credited up to
    // the checkpoint its earlier turn predicted.
    let result =
        routed_open_loop(Some(CheckpointPolicy::None), Some(Duration::from_secs(60))).await?;
    assert!(
        result.failure_reasons.is_empty(),
        "{:?}",
        result.failure_reasons
    );
    let router = result
        .router_lookup
        .expect("a routed run reports its lookups");
    assert!(router.records_decisions);
    assert!(router.device_blocks > 0);
    assert!(router.device_hit_queries > 0);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_g1_parent_chain_replays_across_indexer_variants() -> anyhow::Result<()> {
    let artifacts = vec![native_g1_parent_chain_artifact(BLOCK_SIZE as usize)];
    let stored = artifacts[0]
        .kv_events
        .iter()
        .filter_map(|event| match &event.event.data {
            KvCacheEventData::Stored(stored) => Some(stored),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(stored.len(), 2);
    assert_eq!(
        stored.iter().map(|event| event.blocks.len()).sum::<usize>(),
        3,
        "fixture must publish two prefix blocks plus the promoted tail"
    );

    let variants = [
        MooncakeIndexerConfig::radix_tree(),
        MooncakeIndexerConfig::nested_map(8, NUM_EVENT_WORKERS),
        MooncakeIndexerConfig::concurrent_radix_tree_compressed(NUM_EVENT_WORKERS),
        MooncakeIndexerConfig::branch_sharded_crtc(2, NUM_EVENT_WORKERS, 2),
    ];

    for config in &variants {
        let label = config.short_name();
        let (scores, metrics) =
            collect_prepared_corpus_overlap_scores_with_metrics(config, &artifacts).await?;

        assert_eq!(
            support::stored_parent_not_found_count(metrics.as_ref()),
            0,
            "{label} rejected a Native G1 Stored event before its parent was visible"
        );
        assert_eq!(scores.len(), 1, "{label} should resolve the fixture query");
        assert_eq!(scores[0].query_len, 3);
        assert_eq!(
            scores[0].scores.values().copied().max(),
            Some(3),
            "{label} should index the complete three-block parent chain"
        );
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mooncake_approx_ttl_drain_leaves_indexer_dumps_empty() -> anyhow::Result<()> {
    let warning_count = support::warning_counter(&["dynamo_kv_indexer", "dynamo_mocker"]);
    let ttl = Duration::from_millis(250);
    let variants = [
        MooncakeIndexerConfig::radix_tree(),
        MooncakeIndexerConfig::nested_map(8, NUM_EVENT_WORKERS),
        MooncakeIndexerConfig::concurrent_radix_tree_compressed(NUM_EVENT_WORKERS),
    ];

    for config in &variants {
        let label = config.short_name();
        support::reset_warning_count(&warning_count);
        let indexer = config.build_approximate_with_prune_config(
            BLOCK_SIZE,
            Arc::new(KvIndexerMetrics::new_unregistered()),
            PruneConfig { ttl },
        )?;

        route_approx_writes(indexer.as_ref()).await?;
        indexer.flush().await;

        assert!(
            !indexer.dump_events().await?.is_empty(),
            "{label} test setup should populate approximate blocks"
        );

        tokio::time::sleep(ttl + Duration::from_millis(100)).await;
        indexer.flush().await;

        assert!(
            indexer.dump_events().await?.is_empty(),
            "{label} should not dump any visible store events after TTL drain"
        );

        indexer.shutdown();
        tokio::time::sleep(Duration::from_millis(50)).await;

        assert_eq!(
            warning_count.load(Ordering::Relaxed),
            0,
            "{label} emitted warn/error logs from dynamo_kv_indexer or dynamo_mocker"
        );
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mooncake_trace_replays_without_warnings_across_indexer_variants() -> anyhow::Result<()> {
    let warning_count = support::warning_counter(&["dynamo_kv_indexer", "dynamo_mocker"]);

    let fixture = support::fixture_path("mooncake_trace_1000.jsonl")?;
    let traces = process_mooncake_trace(
        &fixture,
        TRACE_BLOCK_SIZE,
        1,
        1,
        NUM_UNIQUE_INFERENCE_WORKERS,
        42,
    )?;
    let artifact_sets = generate_mock_engine_parity_artifacts(&traces).await?;

    let variants = [
        MooncakeIndexerConfig::radix_tree(),
        MooncakeIndexerConfig::nested_map(8, NUM_EVENT_WORKERS),
        MooncakeIndexerConfig::concurrent_radix_tree_compressed(NUM_EVENT_WORKERS),
        MooncakeIndexerConfig::branch_sharded_crtc(2, NUM_EVENT_WORKERS, 2),
    ];

    for config in &variants {
        for artifact_set in &artifact_sets {
            let label = format!(
                "{} {} ({})",
                config.short_name(),
                artifact_set.engine_name,
                "kv-events"
            );
            support::reset_warning_count(&warning_count);
            let (scores, metrics) = collect_prepared_corpus_overlap_scores_with_metrics(
                config,
                &artifact_set.artifacts,
            )
            .await?;

            tokio::time::sleep(Duration::from_millis(50)).await;

            assert!(!scores.is_empty(), "{label} should resolve queries");
            assert_eq!(
                warning_count.load(Ordering::Relaxed),
                0,
                "{label} emitted warn/error logs from dynamo_kv_indexer or dynamo_mocker"
            );
            assert_eq!(
                support::duplicate_store_warning_count(metrics.as_ref()),
                0,
                "{label} recorded duplicate-store warning metrics"
            );
        }
    }

    assert_overlap_score_parity(&variants, &artifact_sets, Some(&warning_count)).await?;

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mooncake_trace_replays_through_fixed_d16_ckf() -> anyhow::Result<()> {
    let warning_count = support::warning_counter(&["dynamo_kv_indexer", "dynamo_mocker"]);
    let fixture = support::fixture_path("mooncake_trace_1000.jsonl")?;
    let traces = process_mooncake_trace(&fixture, TRACE_BLOCK_SIZE, 1, 1, CKF_PARITY_WORKERS, 42)?;
    let mut artifact_sets = generate_mock_engine_parity_artifacts(&traces).await?;
    make_ckf_parity_corpus_quiescent(&mut artifact_sets);
    let stats = measure_ckf_parity(&artifact_sets, &warning_count, true, 1).await?;
    assert!(stats.queries > 0);
    assert_eq!(
        stats.lane_observations,
        stats.queries * CKF_PARITY_WORKERS as u64
    );
    let batched = measure_ckf_parity(&artifact_sets, &warning_count, true, 16).await?;
    assert_eq!(batched.lane_observations, stats.lane_observations);

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "authoritative CKF false-positive tolerance measurement"]
async fn mooncake_trace_measures_fixed_d16_ckf_tolerance() -> anyhow::Result<()> {
    let warning_count = support::warning_counter(&["dynamo_kv_indexer", "dynamo_mocker"]);
    let fixture = support::fixture_path("mooncake_trace_1000.jsonl")?;
    let traces = process_mooncake_trace(&fixture, TRACE_BLOCK_SIZE, 1, 1, CKF_PARITY_WORKERS, 42)?;
    let mut artifact_sets = generate_mock_engine_parity_artifacts(&traces).await?;
    make_ckf_parity_corpus_quiescent(&mut artifact_sets);
    let stats = measure_ckf_parity(&artifact_sets, &warning_count, false, 1).await?;
    assert!(stats.queries > 0);
    assert_eq!(
        stats.lane_observations,
        stats.queries * CKF_PARITY_WORKERS as u64
    );

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mooncake_trace_branch_sharded_depth4_matches_baseline() -> anyhow::Result<()> {
    let fixture = support::fixture_path("mooncake_trace_1000.jsonl")?;
    let traces = process_mooncake_trace(
        &fixture,
        TRACE_BLOCK_SIZE,
        1,
        1,
        NUM_UNIQUE_INFERENCE_WORKERS,
        42,
    )?;
    let artifact_sets = generate_mock_engine_parity_artifacts(&traces).await?;
    let variants = [
        MooncakeIndexerConfig::radix_tree(),
        MooncakeIndexerConfig::branch_sharded_crtc(2, NUM_EVENT_WORKERS, 4),
    ];

    assert_overlap_score_parity(&variants, &artifact_sets, None).await
}
