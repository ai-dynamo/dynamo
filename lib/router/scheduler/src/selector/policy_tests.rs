// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Drive `WorkerSelectionPolicy` through the kernel's `WorkerSelector` with a scheduling
//! request, worker configs, and eligibility: the stage and its adapter together.

use crate::types::SessionContext;
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};
use dynamo_slot_tracker::WorkerLoadProjection;
use dynamo_worker_selection::WorkerInputView;
use dynamo_worker_selection::host::CallerHints;
use std::{
    cell::Cell,
    collections::{HashMap, HashSet},
};

use rustc_hash::FxHashMap;

use super::test_support::*;
use super::{CandidatePreparerExt, WorkerSelectionInput, WorkerSelector};
use crate::protocols::WorkerConfigLike;
use crate::types::WorkerSelectionInputTrigger;
use crate::types::{KvSchedulerError, SchedulingRequest};
use dynamo_worker_selection::*;

fn uses_exclusive_affinity(selector: &impl WorkerSelector<TaintedWorkerConfig>) -> bool {
    selector.uses_exclusive_affinity_target()
}

struct FirstPicker;

impl WorkerPicker for FirstPicker {
    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        _input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        Ok(0)
    }
}

#[test]
fn custom_picker_counts_tracked_blocks_without_worker_projection() {
    struct LoadPicker;

    impl WorkerPicker for LoadPicker {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::LOAD
        }

        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            let load = &input.load().expect("requested load inputs")[0];
            assert!(!load.is_available());
            assert_eq!(load.decode_cost_blocks(), 2.0);
            assert_eq!(load.active_prefill_tokens(), 0);
            assert_eq!(load.active_requests(), 0);
            Ok(0)
        }
    }

    let workers = HashMap::from([(0, TaintedWorkerConfig::default())]);
    let mut request = base_request(33);
    request.token_seq = Some(vec![0, 1]);
    let policy = WorkerSelectionPolicy::new("test", Vec::new(), Box::new(LoadPicker));

    policy
        .select_worker(WorkerSelectionInput::configured(
            &workers,
            &request,
            request.eligibility(),
            16,
        ))
        .unwrap();
}

#[test]
fn selection_trace_is_captured_only_when_requested() {
    struct DecodeLoadScorer;

    impl WorkerScorer for DecodeLoadScorer {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::LOAD
        }

        fn score(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            candidates: WorkerCandidates<'_>,
            costs: &mut [f64],
        ) -> Result<(), WorkerSelectionPolicyError> {
            for (candidate, cost) in candidates.iter().zip(costs) {
                *cost = candidate.load().unwrap().decode_cost_blocks();
            }
            Ok(())
        }
    }

    /// Picks the costliest candidate so the selected row falls outside the top-k.
    struct HighestCostPicker;

    impl WorkerPicker for HighestCostPicker {
        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            Ok(input
                .candidates()
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.cost().total_cmp(&b.1.cost()))
                .map(|(row, _)| row)
                .unwrap())
        }
    }

    let workers: HashMap<_, _> = (0..8u64)
        .map(|id| (id, TaintedWorkerConfig::default()))
        .collect();
    let mut request = base_request(16);
    request.worker_loads = worker_loads_with_active_decode(FxHashMap::from_iter(
        (0..8u64).map(|id| (WorkerWithDpRank::from_worker_id(id), id as usize)),
    ));
    let policy = WorkerSelectionPolicy::new(
        "test",
        vec![Box::new(DecodeLoadScorer)],
        Box::new(HighestCostPicker),
    );

    let input = || WorkerSelectionInput::configured(&workers, &request, request.eligibility(), 16);
    let (untraced, no_trace) = policy.select_worker_traced(input(), None).unwrap();
    assert_eq!(untraced.worker.worker_id, 7);
    assert!(no_trace.is_none());

    let (traced, trace) = policy
        .select_worker_traced(
            input(),
            Some(dynamo_worker_selection::SelectionTraceSpec { top_k: 3 }),
        )
        .unwrap();
    assert_eq!(traced.worker.worker_id, 7);
    let trace = trace.expect("trace requested");
    assert_eq!(trace.candidate_count, 8);
    assert!(!trace.pinned);
    let mut rows = trace.rows.clone();
    rows.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    let ids: Vec<u64> = rows.iter().map(|row| row.worker.worker_id).collect();
    assert_eq!(
        ids,
        vec![0, 1, 2, 7],
        "three cheapest plus the selected worker"
    );
    assert_eq!(rows[3].cost, 7.0);
}

#[test]
fn custom_picker_receives_requested_cache_inputs() {
    struct HighestOverlapPicker;

    impl WorkerPicker for HighestOverlapPicker {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::CACHE
        }

        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            Ok(input
                .cache()
                .expect("requested cache inputs")
                .iter()
                .enumerate()
                .max_by(|(_, left), (_, right)| {
                    left.device_overlap_blocks()
                        .total_cmp(&right.device_overlap_blocks())
                })
                .map(|(row, _)| row)
                .expect("eligible candidate"))
        }
    }

    let worker0 = WorkerWithDpRank::from_worker_id(0);
    let worker1 = WorkerWithDpRank::from_worker_id(1);
    let workers = HashMap::from([
        (0, TaintedWorkerConfig::default()),
        (1, TaintedWorkerConfig::default()),
    ]);
    let mut request = base_request(16);
    request.overlap.tier_overlap_blocks.device = FxHashMap::from_iter([(worker0, 1), (worker1, 3)]);
    let policy = WorkerSelectionPolicy::new("test", Vec::new(), Box::new(HighestOverlapPicker));

    let selected = policy
        .select_worker(WorkerSelectionInput::configured(
            &workers,
            &request,
            request.eligibility(),
            16,
        ))
        .unwrap();
    assert_eq!(selected.worker, worker1);
}

#[test]
fn prefill_picker_sees_overloaded_capacity_within_hard_constraints() {
    use crate::test_utils::SimpleWorkerConfig;
    use crate::types::WorkerIdSet;
    use dynamo_router_protocol::worker::WorkerCapacity;
    use dynamo_slot_tracker::host::BusyThresholdsHostExt;
    use dynamo_slot_tracker::{BusyThresholds, FullRankCounts};
    use dynamo_worker_selection::experimental::prefill_ranks::prefill_ranks;

    const READY: WorkerWithDpRank = WorkerWithDpRank {
        worker_id: 10,
        dp_rank: 2,
    };
    const OVERLOADED: WorkerWithDpRank = WorkerWithDpRank {
        worker_id: 20,
        dp_rank: 2,
    };

    struct InspectCapacity(WorkerInputs);

    impl WorkerPicker for InspectCapacity {
        fn required_worker_inputs(&self) -> WorkerInputs {
            self.0
        }

        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            assert_eq!(input.len(), 1);
            assert_eq!(input.candidates()[0].worker(), READY);

            let ranks = prefill_ranks(input);
            if self.0.contains(WorkerInputs::PREFILL_RANKS) {
                let ranks = ranks.expect("declared prefill rank inputs");
                assert_eq!(ranks.len(), 2);
                let ready = &ranks[&READY];
                let overloaded = &ranks[&OVERLOADED];
                assert!(overloaded.taints().contains("zone-a"));
                assert_eq!(ready.load(), None);
                assert_eq!(
                    overloaded
                        .load()
                        .map(|(active, budget)| (active, budget.get())),
                    self.0.contains(WorkerInputs::LOAD).then_some((840, 1024)),
                );
                let cache = self.0.contains(WorkerInputs::CACHE);
                assert_eq!(ready.gpu_cached_tokens(), cache.then_some(0));
                assert_eq!(overloaded.gpu_cached_tokens(), cache.then_some(32));
            } else {
                assert!(ranks.is_none());
            }
            Ok(0)
        }
    }

    let unavailable = 30;
    let disallowed = 40;
    let wrong_zone = 50;
    let zone_a = SimpleWorkerConfig {
        data_parallel_start_rank: 2,
        max_num_batched_tokens: Some(1024),
        taints: HashSet::from(["zone-a".into()]),
        ..Default::default()
    };
    let workers = HashMap::from([
        (READY.worker_id, zone_a.clone()),
        (OVERLOADED.worker_id, zone_a.clone()),
        (unavailable, zone_a.clone()),
        (disallowed, zone_a),
        (wrong_zone, SimpleWorkerConfig::default()),
    ]);
    let mut request = base_request(128);
    request.allowed_worker_ids = Some(HashSet::from([
        READY.worker_id,
        OVERLOADED.worker_id,
        unavailable,
        wrong_zone,
    ]));
    request
        .routing_constraints
        .required_taints
        .insert("zone-a".into());
    request.worker_loads.insert(
        OVERLOADED,
        WorkerLoadProjection {
            active_prefill_tokens: 840,
            ..Default::default()
        },
    );
    request
        .overlap
        .tier_overlap_blocks
        .device
        .insert(OVERLOADED, 2);
    request
        .overlap
        .tier_overlap_blocks
        .host_pinned
        .insert(OVERLOADED, 3);
    let available = WorkerIdSet::from_iter([
        READY.worker_id,
        OVERLOADED.worker_id,
        disallowed,
        wrong_zone,
    ]);
    let overloaded = HashSet::from([OVERLOADED.worker_id]);
    let mut full_ranks = FullRankCounts::default();
    full_ranks.reset(BusyThresholds::default().with_prefill_busy_threshold(Some(800)));
    full_ranks.record(
        OVERLOADED,
        WorkerCapacity::default(),
        &request.worker_loads[&OVERLOADED],
    );
    let externally_overloaded = request.eligibility_with_overloaded(Some(&overloaded));
    let projected_full = request.eligibility().with_full_worker_ranks(&full_ranks);

    let ranks = WorkerInputs::PREFILL_RANKS;
    let cache = WorkerInputs::CACHE;
    let load = WorkerInputs::LOAD;
    for inputs in [
        cache | load,
        ranks,
        ranks | cache,
        ranks | load,
        ranks | cache | load,
    ] {
        let policy =
            WorkerSelectionPolicy::new("test", Vec::new(), Box::new(InspectCapacity(inputs)));
        for eligibility in [externally_overloaded, projected_full] {
            let selected = policy
                .select_worker(WorkerSelectionInput::configured(
                    &workers,
                    &request,
                    eligibility.with_available_workers(Some(&available)),
                    16,
                ))
                .unwrap();
            assert_eq!(selected.worker, READY);
        }
    }
}

#[test]
fn picker_no_capacity_maps_to_overload_but_failure_remains_policy_error() {
    struct RejectingPicker(bool);

    impl WorkerPicker for RejectingPicker {
        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            assert_eq!(input.len(), 1);
            if self.0 {
                Err(WorkerSelectionPolicyError::NoCapacity)
            } else {
                Err(WorkerSelectionPolicyError::failed("policy failed"))
            }
        }
    }

    let workers = HashMap::from([(10, TaintedWorkerConfig::default())]);
    let request = base_request(128);
    let select = |no_capacity| {
        WorkerSelectionPolicy::new("test", Vec::new(), Box::new(RejectingPicker(no_capacity)))
            .select_worker(WorkerSelectionInput::configured(
                &workers,
                &request,
                request.eligibility(),
                16,
            ))
    };
    assert!(matches!(
        select(true),
        Err(KvSchedulerError::AllEligibleWorkersOverloaded)
    ));
    assert!(matches!(
        select(false),
        Err(KvSchedulerError::WorkerSelectionPolicy(WorkerSelectionPolicyError::Failed(message)))
            if message == "policy failed"
    ));
}

#[test]
fn components_read_fetchable_prefixes_only_when_declared() {
    use crate::kv_hints::KvTransferCandidates;
    use dynamo_kv_hashing::ExternalSequenceBlockHash;
    use dynamo_kv_hints::KvHintTransferWorkerMetadata;
    use std::sync::{Arc, Mutex};

    struct HintWorker;

    impl WorkerConfigLike for HintWorker {
        fn data_parallel_start_rank(&self) -> u32 {
            0
        }

        fn data_parallel_size(&self) -> u32 {
            1
        }

        fn max_num_batched_tokens(&self) -> Option<u64> {
            None
        }

        fn total_kv_blocks(&self) -> Option<u64> {
            None
        }

        fn kv_hint_transfer_metadata_for_dp_rank(
            &self,
            _dp_rank: u32,
        ) -> Option<KvHintTransferWorkerMetadata<'_>> {
            Some(KvHintTransferWorkerMetadata {
                worker_type: "prefill",
                source_control_endpoint: Some("tcp://worker:23280"),
            })
        }
    }

    type Seen = Arc<Mutex<Vec<(u64, Option<Option<u32>>)>>>;

    struct TransferScorer {
        inputs: WorkerInputs,
        seen: Seen,
    }

    impl WorkerScorer for TransferScorer {
        fn required_worker_inputs(&self) -> WorkerInputs {
            self.inputs
        }

        fn score(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            candidates: WorkerCandidates<'_>,
            costs: &mut [f64],
        ) -> Result<(), WorkerSelectionPolicyError> {
            for (candidate, cost) in candidates.iter().zip(costs) {
                let transfer = candidate
                    .kv_copy()
                    .map(|transfer| transfer.source_prefix_blocks());
                self.seen
                    .lock()
                    .unwrap()
                    .push((candidate.worker().worker_id, transfer));
                *cost = 0.0;
            }
            Ok(())
        }
    }

    struct TransferFilter;

    impl WorkerFilter for TransferFilter {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::KV_COPY
        }

        fn keep(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            candidate: WorkerCandidate<'_>,
        ) -> Result<bool, WorkerSelectionPolicyError> {
            // Only scorers receive fetch inputs.
            assert_eq!(candidate.kv_copy(), None);
            Ok(true)
        }
    }

    let warm = WorkerWithDpRank::from_worker_id(0);
    let workers = HashMap::from([(0, HintWorker), (1, HintWorker)]);
    let select = |candidates: Option<KvTransferCandidates>| {
        let (declared, undeclared) = (Seen::default(), Seen::default());
        let mut request = base_request(64);
        request.overlap.tier_overlap_blocks.device = FxHashMap::from_iter([(warm, 3)]);
        request.kv_transfer_candidates = candidates;
        let policy = WorkerSelectionPolicy::new_with_filters(
            "test",
            vec![Box::new(TransferFilter)],
            vec![
                Box::new(TransferScorer {
                    inputs: WorkerInputs::KV_COPY,
                    seen: declared.clone(),
                }),
                Box::new(TransferScorer {
                    inputs: WorkerInputs::CACHE,
                    seen: undeclared.clone(),
                }),
            ],
            Box::new(FirstPicker),
        );
        policy
            .select_worker(WorkerSelectionInput::configured(
                &workers,
                &request,
                request.eligibility(),
                16,
            ))
            .unwrap();
        let sorted = |seen: Seen| {
            let mut seen = seen.lock().unwrap().clone();
            seen.sort_unstable();
            seen
        };
        (sorted(declared), sorted(undeclared))
    };

    let (declared, undeclared) = select(Some(KvTransferCandidates {
        block_hashes: (101..=104).map(ExternalSequenceBlockHash).collect(),
        owner_prefix_blocks: vec![(warm.into(), 3)],
        source_intervals: Vec::new(),
        routing_snapshot: None,
    }));
    // The warm worker holds the whole fetchable prefix; the cold one can fetch it.
    assert_eq!(declared, vec![(0, Some(None)), (1, Some(Some(3)))]);
    assert_eq!(undeclared, vec![(0, None), (1, None)]);
    // Without transfer candidates the host has nothing to report.
    let (declared, _) = select(None);
    assert_eq!(declared, vec![(0, None), (1, None)]);
}

#[test]
fn worker_info_reaches_every_component_without_declaration() {
    struct ReportedKvFilter;
    impl WorkerFilter for ReportedKvFilter {
        fn keep(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            candidate: WorkerCandidate<'_>,
        ) -> Result<bool, WorkerSelectionPolicyError> {
            let info = candidate.info();
            assert_eq!(info.worker(), candidate.worker());
            Ok(info.total_kv_blocks().is_some())
        }
    }

    struct BatchBudgetScorer;
    impl WorkerScorer for BatchBudgetScorer {
        fn score(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            candidates: WorkerCandidates<'_>,
            costs: &mut [f64],
        ) -> Result<(), WorkerSelectionPolicyError> {
            for (candidate, cost) in candidates.iter().zip(costs) {
                let info = candidate.info();
                assert_eq!(info.worker(), candidate.worker());
                *cost = info.max_num_batched_tokens().unwrap_or(0) as f64;
            }
            Ok(())
        }
    }

    struct LargestKvPicker;
    impl WorkerPicker for LargestKvPicker {
        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            let rows = input.candidates().len();
            assert!(input.info(rows).is_none());
            for (row, candidate) in input.candidates().iter().enumerate() {
                let info = input.info(row).expect("in-range row");
                assert_eq!(info.worker(), candidate.worker());
                assert_eq!(
                    info.max_num_batched_tokens().unwrap_or(0) as f64,
                    candidate.cost()
                );
            }
            Ok((0..rows)
                .max_by_key(|&row| input.info(row).and_then(|info| info.total_kv_blocks()))
                .expect("eligible candidate"))
        }
    }

    let config = |max_num_batched_tokens, total_kv_blocks| crate::test_utils::SimpleWorkerConfig {
        max_num_batched_tokens,
        total_kv_blocks,
        ..Default::default()
    };
    // Worker 2 reports no KV capacity, so the filter drops it.
    let workers = HashMap::from([
        (0, config(Some(64), Some(10))),
        (1, config(None, Some(20))),
        (2, config(Some(64), None)),
    ]);
    let request = base_request(16);
    let policy = WorkerSelectionPolicy::new_with_filters(
        "test",
        vec![Box::new(ReportedKvFilter)],
        vec![Box::new(BatchBudgetScorer)],
        Box::new(LargestKvPicker),
    );

    let selected = policy
        .select_worker(WorkerSelectionInput::configured(
            &workers,
            &request,
            request.eligibility(),
            16,
        ))
        .unwrap();
    assert_eq!(selected.worker, WorkerWithDpRank::from_worker_id(1));
}

#[test]
fn prepared_candidates_select_like_rows_built_at_selection() {
    use crate::ScheduleMode;
    use crate::kv_hints::KvTransferCandidates;
    use dynamo_kv_hashing::ExternalSequenceBlockHash;
    use dynamo_kv_hints::KvHintTransferWorkerMetadata;

    struct Worker {
        dp_size: u32,
        taints: HashSet<String>,
    }

    impl WorkerConfigLike for Worker {
        fn data_parallel_start_rank(&self) -> u32 {
            0
        }

        fn data_parallel_size(&self) -> u32 {
            self.dp_size
        }

        fn max_num_batched_tokens(&self) -> Option<u64> {
            None
        }

        fn total_kv_blocks(&self) -> Option<u64> {
            None
        }

        fn taints(&self) -> &HashSet<String> {
            &self.taints
        }

        fn kv_hint_transfer_metadata_for_dp_rank(
            &self,
            _dp_rank: u32,
        ) -> Option<KvHintTransferWorkerMetadata<'_>> {
            Some(KvHintTransferWorkerMetadata {
                worker_type: "prefill",
                source_control_endpoint: Some("tcp://worker:23280"),
            })
        }
    }

    struct EveryInputScorer;

    impl WorkerScorer for EveryInputScorer {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::CACHE
                | WorkerInputs::LOAD
                | WorkerInputs::PREFERRED_TAINT
                | WorkerInputs::KV_COPY
        }

        fn score(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            candidates: WorkerCandidates<'_>,
            costs: &mut [f64],
        ) -> Result<(), WorkerSelectionPolicyError> {
            for (candidate, cost) in candidates.iter().zip(costs) {
                let load = candidate.load().unwrap();
                let cache = candidate.cache().unwrap();
                let fetchable = candidate
                    .kv_copy()
                    .and_then(|transfer| transfer.source_prefix_blocks())
                    .unwrap_or(0);
                *cost = (load.decode_cost_blocks() + load.active_prefill_tokens() as f64
                    - cache.device_overlap_blocks()
                    - 0.5 * f64::from(fetchable))
                    * candidate.preferred_taint_multiplier().unwrap_or(1.0);
            }
            Ok(())
        }
    }

    let workers: HashMap<_, _> = (0..6)
        .map(|worker_id| {
            let taints = if worker_id % 2 == 0 {
                HashSet::from(["fast".to_string()])
            } else {
                HashSet::new()
            };
            let dp_size = if worker_id == 5 { 2 } else { 1 };
            (worker_id, Worker { dp_size, taints })
        })
        .collect();
    let policy = WorkerSelectionPolicy::new(
        "test",
        vec![Box::new(EveryInputScorer)],
        Box::new(FirstPicker),
    );
    let preparer = WorkerSelector::<Worker>::candidate_preparer(&policy).unwrap();
    // The trace keeps every candidate's cost, so it compares every row.
    let trace = Some(SelectionTraceSpec { top_k: 0 });
    let loads = |shift: u64| {
        (0..6)
            .flat_map(|worker_id| {
                let ranks = if worker_id == 5 { 0..2 } else { 0..1 };
                ranks.map(move |rank| WorkerWithDpRank::new(worker_id, rank))
            })
            .map(|worker| {
                let blocks = ((worker.worker_id + shift) * 7 % 11) as usize;
                (worker, blocks)
            })
            .collect()
    };

    let mut base = base_request(256);
    for (worker, blocks) in [(0, 9), (1, 4), (3, 12), (5, 6)] {
        let worker = WorkerWithDpRank::from_worker_id(worker);
        base.overlap
            .effective_overlap_blocks
            .insert(worker, blocks as f64);
        base.overlap
            .tier_overlap_blocks
            .device
            .insert(worker, blocks);
    }
    for case in ["tracked", "preferred_taint", "fetch"] {
        let mut request = base_request(256);
        request.overlap = base.overlap.clone();
        request.worker_loads = worker_loads_with_active_decode(loads(0));
        match case {
            "tracked" => {
                request.mode = ScheduleMode::Tracked {
                    request_id: "tracked".into(),
                }
            }
            "preferred_taint" => {
                request.routing_constraints.preferred_taints =
                    HashMap::from([("fast".to_string(), 1.0)])
            }
            "fetch" => {
                request.kv_transfer_candidates = Some(KvTransferCandidates {
                    block_hashes: (101..=112).map(ExternalSequenceBlockHash).collect(),
                    owner_prefix_blocks: vec![(WorkerWithDpRank::from_worker_id(3).into(), 12)],
                    source_intervals: Vec::new(),
                    routing_snapshot: None,
                })
            }
            _ => {}
        }
        fn input<'a>(
            workers: &'a HashMap<u64, Worker>,
            request: &'a SchedulingRequest,
        ) -> WorkerSelectionInput<'a, Worker> {
            WorkerSelectionInput::configured(workers, request, request.eligibility(), 16)
        }
        let prepared = preparer.prepare(input(&workers, &request)).unwrap();
        // Loads are read at selection, after any booking since preparation.
        request.worker_loads = worker_loads_with_active_decode(loads(3));

        let expected = policy
            .select_worker_traced(input(&workers, &request), trace)
            .unwrap();
        let actual = policy
            .select_worker_prepared(input(&workers, &request), Some(prepared), trace)
            .unwrap();
        assert_eq!(format!("{actual:?}"), format!("{expected:?}"), "{case}");
    }
}

#[test]
fn preferred_taints_are_materialized_only_when_requested() {
    struct PreferenceScorer;

    impl WorkerScorer for PreferenceScorer {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::PREFERRED_TAINT
        }

        fn score(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            candidates: WorkerCandidates<'_>,
            costs: &mut [f64],
        ) -> Result<(), WorkerSelectionPolicyError> {
            for (candidate, cost) in candidates.iter().zip(costs) {
                assert!(candidate.preferred_taint_multiplier().is_some());
                *cost = 0.0;
            }
            Ok(())
        }
    }

    struct PreferencePicker;

    impl WorkerPicker for PreferencePicker {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::PREFERRED_TAINT
        }

        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            assert!(input.candidates()[0].preferred_taint_multiplier().is_some());
            Ok(0)
        }
    }

    let workers = HashMap::from([(
        0,
        TaintedWorkerConfig {
            taints: HashSet::from(["preferred".to_string()]),
        },
    )]);
    let mut request = base_request(16);
    request.routing_constraints.preferred_taints = HashMap::from([("preferred".to_string(), 0.5)]);
    let policy = WorkerSelectionPolicy::new(
        "test",
        vec![Box::new(PreferenceScorer)],
        Box::new(PreferencePicker),
    );

    assert_eq!(
        <WorkerSelectionPolicy as WorkerSelector<TaintedWorkerConfig>>::required_worker_inputs(
            &policy,
        ),
        WorkerInputs::PREFERRED_TAINT
    );
    policy
        .select_worker(WorkerSelectionInput::configured(
            &workers,
            &request,
            request.eligibility(),
            16,
        ))
        .unwrap();
}

#[test]
fn custom_policy_skips_undeclared_preferred_taints() {
    struct CountingTaintConfig {
        taints: HashSet<String>,
        taint_reads: Cell<usize>,
    }

    impl WorkerConfigLike for CountingTaintConfig {
        fn data_parallel_start_rank(&self) -> u32 {
            0
        }

        fn data_parallel_size(&self) -> u32 {
            1
        }

        fn max_num_batched_tokens(&self) -> Option<u64> {
            None
        }

        fn total_kv_blocks(&self) -> Option<u64> {
            None
        }

        fn taints(&self) -> &HashSet<String> {
            self.taint_reads.set(self.taint_reads.get() + 1);
            &self.taints
        }
    }

    struct NoPreferencePicker;

    impl WorkerPicker for NoPreferencePicker {
        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            assert!(input.candidates()[0].preferred_taint_multiplier().is_none());
            Ok(0)
        }
    }

    let workers = HashMap::from([(
        0,
        CountingTaintConfig {
            taints: HashSet::from(["preferred".to_string()]),
            taint_reads: Cell::new(0),
        },
    )]);
    let mut request = base_request(16);
    request.routing_constraints.preferred_taints = HashMap::from([("preferred".to_string(), 0.5)]);
    let policy = WorkerSelectionPolicy::new("test", Vec::new(), Box::new(NoPreferencePicker));

    policy
        .select_worker(WorkerSelectionInput::configured(
            &workers,
            &request,
            request.eligibility(),
            16,
        ))
        .unwrap();
    // Eligibility checks required taints once. The preference multiplier must not perform a
    // second lookup when no policy component declares it.
    assert_eq!(workers[&0].taint_reads.get(), 1);
}

#[test]
fn resident_blocks_reach_only_declaring_components() {
    use dynamo_kv_indexer::ResidentBlockCountsHandle;
    use dynamo_worker_selection::experimental::resident_blocks::{
        ResidentBlocks, ResidentBlocksByRow,
    };

    // Worker 8 is tracked with no blocks, which reads as 0 rather than None. Worker ids differ
    // from row indices, so a row-for-worker mix-up fails.
    fn held(worker: WorkerWithDpRank) -> u64 {
        if worker.worker_id == 3 { 12 } else { 0 }
    }

    struct ResidencyProbe(WorkerInputs);

    impl ResidencyProbe {
        fn check(&self, candidate: WorkerCandidate<'_>) {
            let expected = self
                .0
                .contains(WorkerInputs::RESIDENT_BLOCKS)
                .then_some(held(candidate.worker()));
            assert_eq!(candidate.resident_blocks(), expected);
        }
    }

    impl WorkerFilter for ResidencyProbe {
        fn required_worker_inputs(&self) -> WorkerInputs {
            self.0
        }

        fn keep(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            candidate: WorkerCandidate<'_>,
        ) -> Result<bool, WorkerSelectionPolicyError> {
            self.check(candidate);
            Ok(true)
        }
    }

    impl WorkerScorer for ResidencyProbe {
        fn required_worker_inputs(&self) -> WorkerInputs {
            self.0
        }

        fn score(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            candidates: WorkerCandidates<'_>,
            costs: &mut [f64],
        ) -> Result<(), WorkerSelectionPolicyError> {
            for (candidate, cost) in candidates.iter().zip(costs) {
                self.check(candidate);
                *cost = 0.0;
            }
            Ok(())
        }
    }

    /// Picks the fewest resident blocks; an undeclared picker reads None and takes row 0.
    struct ResidencyPicker(WorkerInputs);

    impl WorkerPicker for ResidencyPicker {
        fn required_worker_inputs(&self) -> WorkerInputs {
            self.0
        }

        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            let rows = input.candidates().len();
            assert_eq!(input.resident_blocks(rows), None);
            let declared = self.0.contains(WorkerInputs::RESIDENT_BLOCKS);
            for (row, candidate) in input.candidates().iter().enumerate() {
                let expected = declared.then_some(held(candidate.worker()));
                assert_eq!(input.resident_blocks(row), expected);
            }
            Ok((0..rows)
                .min_by_key(|&row| input.resident_blocks(row).unwrap_or(0))
                .unwrap())
        }
    }

    let workers = HashMap::from([
        (3, TaintedWorkerConfig::default()),
        (8, TaintedWorkerConfig::default()),
    ]);
    let request = base_request(16);
    let counts = ResidentBlockCountsHandle::fixed([
        (WorkerWithDpRank::new(3, 0), 12),
        (WorkerWithDpRank::new(8, 0), 0),
    ]);
    let probes = || -> Vec<Box<ResidencyProbe>> {
        vec![
            Box::new(ResidencyProbe(WorkerInputs::RESIDENT_BLOCKS)),
            Box::new(ResidencyProbe(WorkerInputs::NONE)),
        ]
    };
    for picker_inputs in [WorkerInputs::RESIDENT_BLOCKS, WorkerInputs::NONE] {
        let policy = WorkerSelectionPolicy::new_with_filters(
            "test",
            probes()
                .into_iter()
                .map(|probe| probe as Box<dyn WorkerFilter>)
                .collect(),
            probes()
                .into_iter()
                .map(|probe| probe as Box<dyn WorkerScorer>)
                .collect(),
            Box::new(ResidencyPicker(picker_inputs)),
        );

        // The kernel lends one load of the counts to each selection, as the queue actor does.
        let counts = counts.load();
        let selected = policy
            .select_worker(
                WorkerSelectionInput::configured(&workers, &request, request.eligibility(), 16)
                    .with_resident_blocks(Some(&**counts)),
            )
            .unwrap();
        if picker_inputs.contains(WorkerInputs::RESIDENT_BLOCKS) {
            assert_eq!(selected.worker, WorkerWithDpRank::new(8, 0));
        }
    }
}

#[test]
fn resident_blocks_are_none_without_published_counts() {
    use dynamo_kv_indexer::ResidentBlockCountsHandle;
    use dynamo_worker_selection::experimental::resident_blocks::ResidentBlocksByRow;

    struct ExpectNoCounts;

    impl WorkerPicker for ExpectNoCounts {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::RESIDENT_BLOCKS
        }

        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            assert_eq!(input.resident_blocks(0), None);
            Ok(0)
        }
    }

    let workers = HashMap::from([(0, TaintedWorkerConfig::default())]);
    let request = base_request(16);
    let policy = WorkerSelectionPolicy::new("test", Vec::new(), Box::new(ExpectNoCounts));
    let input = || WorkerSelectionInput::configured(&workers, &request, request.eligibility(), 16);
    // No counts lent, then counts with no tracked ranks yet.
    policy.select_worker(input()).unwrap();
    let empty = ResidentBlockCountsHandle::default();
    let counts = empty.load();
    policy
        .select_worker(input().with_resident_blocks(Some(&**counts)))
        .unwrap();
}

#[test]
fn custom_policy_does_not_receive_effective_overlap_as_device_overlap() {
    struct RawDeviceOverlapPicker;

    impl WorkerPicker for RawDeviceOverlapPicker {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::CACHE
        }

        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            assert_eq!(
                input
                    .cache()
                    .expect("cache input")
                    .get(0)
                    .unwrap()
                    .device_overlap_blocks(),
                0.0
            );
            Ok(0)
        }
    }

    let worker = WorkerWithDpRank::from_worker_id(0);
    let workers = HashMap::from([(worker.worker_id, TaintedWorkerConfig::default())]);
    let mut request = base_request(16);
    request.overlap.effective_overlap_blocks.insert(worker, 3.5);
    let policy = WorkerSelectionPolicy::new("test", Vec::new(), Box::new(RawDeviceOverlapPicker));

    policy
        .select_worker(WorkerSelectionInput::configured(
            &workers,
            &request,
            request.eligibility(),
            16,
        ))
        .unwrap();
}

#[test]
fn custom_picker_receives_session_metadata() {
    struct ContextPicker;

    impl WorkerPicker for ContextPicker {
        fn pick(
            &self,
            request: &WorkerSelectionRequest<'_>,
            _input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            let session = request.info().session_context().expect("session context");
            assert_eq!(session.session_id(), "session-1");
            assert_eq!(session.parent_session_id(), Some("root"));
            assert_eq!(session.session_final(), Some(false));
            assert_eq!(
                session.agent_headers()["x-codex-turn-metadata"],
                ["{future schema}"]
            );
            assert_eq!(
                session.agent_headers()["x-claude-code-future"],
                ["first", "second"]
            );
            assert_eq!(
                session.input_trigger(),
                Some(WorkerSelectionInputTrigger::ToolResult)
            );
            assert_eq!(request.info().expected_output_tokens(), Some(128));
            assert_eq!(request.info().priority_jump(), 3.0);
            assert_eq!(request.info().strict_priority(), 2);
            Ok(0)
        }
    }

    let workers = HashMap::from([(0, TaintedWorkerConfig::default())]);
    let mut request = base_request(16);
    assert!(
        SessionContext::new("root".into(), None, None, None)
            .agent_headers()
            .is_empty()
    );
    let headers = std::sync::Arc::new(std::collections::BTreeMap::from([
        (
            "x-codex-turn-metadata".into(),
            vec!["{future schema}".into()],
        ),
        (
            "x-claude-code-future".into(),
            vec!["first".into(), "second".into()],
        ),
    ]));
    request.session_context = Some(
        SessionContext::new(
            "session-1".into(),
            Some("root".into()),
            Some(false),
            Some(WorkerSelectionInputTrigger::ToolResult),
        )
        .with_agent_headers(headers.clone()),
    );
    assert!(std::ptr::eq(
        request.session_context.as_ref().unwrap().agent_headers(),
        headers.as_ref()
    ));
    let cloned = request.session_context.clone().unwrap();
    assert!(std::ptr::eq(cloned.agent_headers(), headers.as_ref()));
    request.caller_hints = CallerHints {
        expected_output_tokens: Some(128),
        priority_jump: 3.0,
        strict_priority: 2,
    };
    let policy = WorkerSelectionPolicy::new("test", Vec::new(), Box::new(ContextPicker));

    policy
        .select_worker(WorkerSelectionInput::configured(
            &workers,
            &request,
            request.eligibility(),
            16,
        ))
        .unwrap();
}

#[test]
fn custom_picker_receives_affinity_target_without_narrowing_candidates() {
    struct AffinityPicker;

    impl WorkerPicker for AffinityPicker {
        fn pick(
            &self,
            request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            let target = request.affinity_target().expect("affinity target");
            assert_eq!(input.candidates().len(), 2);
            input
                .candidates()
                .iter()
                .position(|candidate| {
                    candidate.worker().worker_id == target.worker_id
                        && target
                            .dp_rank
                            .is_none_or(|rank| candidate.worker().dp_rank == rank)
                })
                .ok_or_else(|| WorkerSelectionPolicyError::failed("affinity target unavailable"))
        }
    }

    let worker1 = WorkerWithDpRank::from_worker_id(1);
    let workers = HashMap::from([
        (0, TaintedWorkerConfig::default()),
        (1, TaintedWorkerConfig::default()),
    ]);
    let mut request = base_request(16);
    request.affinity_target = Some(worker1.into());
    let policy = WorkerSelectionPolicy::new("test", Vec::new(), Box::new(AffinityPicker));
    assert!(!uses_exclusive_affinity(&policy));

    let selected = policy
        .select_worker(WorkerSelectionInput::configured(
            &workers,
            &request,
            request.eligibility(),
            16,
        ))
        .unwrap();
    assert_eq!(selected.worker, worker1);
}

#[test]
fn picker_reads_the_callers_pin_and_no_pin_for_an_exclusive_affinity_target() {
    use dynamo_session_affinity::WorkerAffinityTarget;

    /// Picks the only row, after checking the pin and the affinity target the request shows.
    struct ExpectPin {
        pin: Option<WorkerWithDpRank>,
        affinity_target: Option<WorkerAffinityTarget>,
    }

    impl WorkerPicker for ExpectPin {
        fn pick(
            &self,
            request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            assert_eq!(request.info().pinned_worker(), self.pin);
            assert_eq!(request.affinity_target(), self.affinity_target);
            assert_eq!(input.candidates().len(), 1);
            Ok(0)
        }
    }

    let worker1 = WorkerWithDpRank::from_worker_id(1);
    let workers = HashMap::from([
        (0, TaintedWorkerConfig::default()),
        (1, TaintedWorkerConfig::default()),
    ]);
    let trace = Some(SelectionTraceSpec { top_k: 1 });

    // The caller's pin reaches the policy, and the trace records it.
    let mut pinned = base_request(16);
    pinned.pinned_worker = Some(worker1);
    let policy = WorkerSelectionPolicy::new(
        "test",
        Vec::new(),
        Box::new(ExpectPin {
            pin: Some(worker1),
            affinity_target: None,
        }),
    );
    let (selected, pinned_trace) = policy
        .select_worker_traced(
            WorkerSelectionInput::configured(&workers, &pinned, pinned.eligibility(), 16),
            trace,
        )
        .unwrap();
    assert_eq!(selected.worker, worker1);
    assert!(pinned_trace.expect("trace requested").pinned);

    // An eligible exclusive affinity target narrows the rows to the target, as the queue
    // actor's eligibility does, but it is not a pin: the policy reads it as the affinity target.
    let target = WorkerAffinityTarget::from(worker1);
    let mut bound = base_request(16);
    bound.affinity_target = Some(target);
    let policy = WorkerSelectionPolicy::new(
        "test",
        Vec::new(),
        Box::new(ExpectPin {
            pin: None,
            affinity_target: Some(target),
        }),
    )
    .with_exclusive_affinity(true);
    assert!(uses_exclusive_affinity(&policy));
    let (selected, bound_trace) = policy
        .select_worker_traced(
            WorkerSelectionInput::configured(
                &workers,
                &bound,
                bound.eligibility().with_affinity_target(target),
                16,
            ),
            trace,
        )
        .unwrap();
    assert_eq!(selected.worker, worker1);
    assert!(!bound_trace.expect("trace requested").pinned);
}

#[test]
fn rejected_filters_do_not_materialize_scorer_inputs() {
    struct RejectWithoutSignals;

    impl WorkerFilter for RejectWithoutSignals {
        fn keep(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            candidate: WorkerCandidate<'_>,
        ) -> Result<bool, WorkerSelectionPolicyError> {
            assert!(candidate.cache().is_none());
            assert!(candidate.load().is_none());
            assert!(candidate.preferred_taint_multiplier().is_none());
            Ok(false)
        }
    }

    struct CacheScorer;

    impl WorkerScorer for CacheScorer {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::CACHE
        }

        fn score(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            _candidates: WorkerCandidates<'_>,
            _costs: &mut [f64],
        ) -> Result<(), WorkerSelectionPolicyError> {
            unreachable!("rejected worker must not reach scorers")
        }
    }

    let workers = HashMap::from([(0, TaintedWorkerConfig::default())]);
    let request = base_request(16);
    let policy = WorkerSelectionPolicy::new_with_filters(
        "test",
        vec![Box::new(RejectWithoutSignals)],
        vec![Box::new(CacheScorer)],
        Box::new(FirstPicker),
    );

    assert!(matches!(
        policy.select_worker(WorkerSelectionInput::configured(
            &workers,
            &request,
            request.eligibility(),
            16
        )),
        Err(KvSchedulerError::AllEligibleWorkersFiltered)
    ));
}

#[test]
fn best_eligible_cache_reuse_skips_filtered_workers() {
    struct RejectWorker(WorkerWithDpRank);
    impl WorkerFilter for RejectWorker {
        fn keep(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            candidate: WorkerCandidate<'_>,
        ) -> Result<bool, WorkerSelectionPolicyError> {
            Ok(candidate.worker() != self.0)
        }
    }

    struct ZeroScorer;
    impl WorkerScorer for ZeroScorer {
        fn score(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            _candidates: WorkerCandidates<'_>,
            costs: &mut [f64],
        ) -> Result<(), WorkerSelectionPolicyError> {
            costs.fill(0.0);
            Ok(())
        }
    }

    let rejected = WorkerWithDpRank::from_worker_id(0);
    let kept = WorkerWithDpRank::from_worker_id(1);
    let workers = HashMap::from([
        (0, TaintedWorkerConfig::default()),
        (1, TaintedWorkerConfig::default()),
    ]);
    let mut request = base_request(128);
    request.mode = crate::ScheduleMode::Tracked {
        request_id: "test".into(),
    };
    request
        .overlap
        .tier_overlap_blocks
        .device
        .insert(rejected, 6);
    request.overlap.tier_overlap_blocks.device.insert(kept, 1);
    let policy = WorkerSelectionPolicy::new_with_filters(
        "test",
        vec![Box::new(RejectWorker(rejected))],
        vec![Box::new(ZeroScorer)],
        Box::new(FirstPicker),
    );

    let selected = policy
        .select_worker(WorkerSelectionInput::configured(
            &workers,
            &request,
            request.eligibility(),
            16,
        ))
        .unwrap();

    assert!(<WorkerSelectionPolicy as WorkerSelector<
        TaintedWorkerConfig,
    >>::applies_worker_filters(&policy));
    assert!(!<WorkerSelectionPolicy as WorkerSelector<
        TaintedWorkerConfig,
    >>::applies_worker_filters(&WorkerSelectionPolicy::new(
        "test",
        vec![Box::new(ZeroScorer)],
        Box::new(FirstPicker),
    )));
    assert_eq!(selected.worker, kept);
    // The rejected worker's 96 cached tokens must not count as available reuse.
    assert_eq!(selected.max_raw_cached_tokens, Some(16));
    assert_eq!(selected.selected_raw_cached_tokens, Some(16));
}

#[test]
fn policy_requirements_union_all_components() {
    struct CacheFilter;
    impl WorkerFilter for CacheFilter {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::CACHE
        }

        fn keep(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            _candidate: WorkerCandidate<'_>,
        ) -> Result<bool, WorkerSelectionPolicyError> {
            Ok(true)
        }
    }

    struct LoadScorer;
    impl WorkerScorer for LoadScorer {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::LOAD
        }

        fn score(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            candidates: WorkerCandidates<'_>,
            costs: &mut [f64],
        ) -> Result<(), WorkerSelectionPolicyError> {
            for (_candidate, cost) in candidates.iter().zip(costs) {
                *cost = 0.0;
            }
            Ok(())
        }
    }

    let policy = WorkerSelectionPolicy::new_with_filters(
        "test",
        vec![Box::new(CacheFilter)],
        vec![Box::new(LoadScorer)],
        Box::new(FirstPicker),
    );
    let inputs =
        <WorkerSelectionPolicy as WorkerSelector<TaintedWorkerConfig>>::required_worker_inputs(
            &policy,
        );

    assert!(inputs.contains(WorkerInputs::CACHE));
    assert!(inputs.contains(WorkerInputs::LOAD));
}

fn active_requests_workers() -> HashMap<WorkerId, TaintedWorkerConfig> {
    HashMap::from([
        (0, TaintedWorkerConfig::default()),
        (1, TaintedWorkerConfig::default()),
    ])
}

fn row_of(input: WorkerInputView<'_>, worker_id: WorkerId) -> usize {
    input
        .candidates()
        .iter()
        .position(|candidate| candidate.worker().worker_id == worker_id)
        .expect("worker is a candidate")
}

#[test]
fn kv_picker_reads_active_requests_from_load_projection_when_declared() {
    struct LeastActivePicker;

    impl WorkerPicker for LeastActivePicker {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::ACTIVE_REQUESTS
        }

        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            assert_eq!(input.active_requests(row_of(input, 0)), Some(5));
            assert_eq!(input.active_requests(row_of(input, 1)), Some(2));
            Ok((0..input.len())
                .min_by_key(|&row| input.active_requests(row))
                .unwrap())
        }
    }

    let worker0 = WorkerWithDpRank::from_worker_id(0);
    let worker1 = WorkerWithDpRank::from_worker_id(1);
    let mut request = base_request(16);
    request.worker_loads = FxHashMap::from_iter([
        (
            worker0,
            WorkerLoadProjection {
                active_requests: 5,
                ..Default::default()
            },
        ),
        (
            worker1,
            WorkerLoadProjection {
                active_requests: 2,
                ..Default::default()
            },
        ),
    ]);
    let workers = active_requests_workers();
    let selected = WorkerSelectionPolicy::new("test", Vec::new(), Box::new(LeastActivePicker))
        .select_worker(WorkerSelectionInput::configured(
            &workers,
            &request,
            request.eligibility(),
            16,
        ))
        .unwrap();
    assert_eq!(selected.worker, worker1);
}

#[test]
fn kv_active_requests_missing_projection_uses_unobserved_fallback() {
    struct UnobservedPicker;

    impl WorkerPicker for UnobservedPicker {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::ACTIVE_REQUESTS
        }

        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            let observed = row_of(input, 0);
            let unobserved = row_of(input, 1);
            assert_eq!(input.active_requests(observed), Some(4));
            assert_eq!(input.active_requests(unobserved), Some(0));
            assert_eq!(input.active_requests(input.len()), None);
            Ok(unobserved)
        }
    }

    let mut request = base_request(16);
    request.worker_loads = FxHashMap::from_iter([(
        WorkerWithDpRank::from_worker_id(0),
        WorkerLoadProjection {
            active_requests: 4,
            ..Default::default()
        },
    )]);
    let workers = active_requests_workers();
    let selected = WorkerSelectionPolicy::new("test", Vec::new(), Box::new(UnobservedPicker))
        .select_worker(WorkerSelectionInput::configured(
            &workers,
            &request,
            request.eligibility(),
            16,
        ))
        .unwrap();
    assert_eq!(selected.worker, WorkerWithDpRank::from_worker_id(1));
}

#[test]
fn active_requests_declared_by_filters_and_scorers_is_stripped() {
    struct ActiveRequestsFilter;

    impl WorkerFilter for ActiveRequestsFilter {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::ACTIVE_REQUESTS
        }

        fn keep(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            _candidate: WorkerCandidate<'_>,
        ) -> Result<bool, WorkerSelectionPolicyError> {
            Ok(true)
        }
    }

    struct ActiveRequestsScorer;

    impl WorkerScorer for ActiveRequestsScorer {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::ACTIVE_REQUESTS
        }

        fn score(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            _candidates: WorkerCandidates<'_>,
            costs: &mut [f64],
        ) -> Result<(), WorkerSelectionPolicyError> {
            costs.fill(0.0);
            Ok(())
        }
    }

    struct UndeclaredPicker;

    impl WorkerPicker for UndeclaredPicker {
        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            assert_eq!(input.active_requests(0), None);
            Ok(0)
        }
    }

    let policy = WorkerSelectionPolicy::new_with_filters(
        "test",
        vec![Box::new(ActiveRequestsFilter)],
        vec![Box::new(ActiveRequestsScorer)],
        Box::new(UndeclaredPicker),
    );
    assert!(
        !WorkerSelector::<TaintedWorkerConfig>::required_worker_inputs(&policy)
            .contains(WorkerInputs::ACTIVE_REQUESTS)
    );
    let workers = active_requests_workers();
    let request = base_request(16);
    policy
        .select_worker(WorkerSelectionInput::configured(
            &workers,
            &request,
            request.eligibility(),
            16,
        ))
        .unwrap();
}

/// A policy `into_hosted_picker` hands back keeps its declaration and still selects through
/// the kernel with a scheduling request.
#[test]
fn hosted_rejected_kv_policies_select_through_the_kernel() {
    struct RowPicker(WorkerInputs);

    impl WorkerPicker for RowPicker {
        fn required_worker_inputs(&self) -> WorkerInputs {
            self.0
        }

        fn pick(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            _input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            Ok(0)
        }
    }

    struct KeepAll;

    impl WorkerFilter for KeepAll {
        fn keep(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            _candidate: WorkerCandidate<'_>,
        ) -> Result<bool, WorkerSelectionPolicyError> {
            Ok(true)
        }
    }

    struct ZeroScorer;

    impl WorkerScorer for ZeroScorer {
        fn score(
            &self,
            _request: &WorkerSelectionRequest<'_>,
            _candidates: WorkerCandidates<'_>,
            costs: &mut [f64],
        ) -> Result<(), WorkerSelectionPolicyError> {
            costs.fill(0.0);
            Ok(())
        }
    }

    let policy = |filters: Vec<Box<dyn WorkerFilter>>,
                  scorers: Vec<Box<dyn WorkerScorer>>,
                  inputs: WorkerInputs| {
        WorkerSelectionPolicy::new_with_filters(
            "test",
            filters,
            scorers,
            Box::new(RowPicker(inputs)),
        )
    };
    let cases: Vec<(&str, WorkerSelectionPolicy)> = vec![
        (
            "filter",
            policy(vec![Box::new(KeepAll)], Vec::new(), WorkerInputs::NONE),
        ),
        (
            "scorer",
            policy(Vec::new(), vec![Box::new(ZeroScorer)], WorkerInputs::NONE),
        ),
        ("CACHE", policy(Vec::new(), Vec::new(), WorkerInputs::CACHE)),
        ("LOAD", policy(Vec::new(), Vec::new(), WorkerInputs::LOAD)),
        (
            "PREFERRED_TAINT",
            policy(Vec::new(), Vec::new(), WorkerInputs::PREFERRED_TAINT),
        ),
        // Stripped from the picker's effective inputs, but still a KV-only declaration.
        (
            "KV_COPY",
            policy(Vec::new(), Vec::new(), WorkerInputs::KV_COPY),
        ),
    ];
    let workers = HashMap::from([(0, TaintedWorkerConfig::default())]);
    let kv_request = base_request(32);
    for (case, policy) in cases {
        let inputs = WorkerSelector::<TaintedWorkerConfig>::required_worker_inputs(&policy);
        let Err(policy) =
            dynamo_worker_selection::host::WorkerSelectionPolicyHostExt::into_hosted_picker(policy)
        else {
            panic!("{case}: a KV policy must not run hosted");
        };
        assert_eq!(
            WorkerSelector::<TaintedWorkerConfig>::required_worker_inputs(&policy),
            inputs,
            "{case}"
        );
        let selected = policy
            .select_worker(WorkerSelectionInput::configured(
                &workers,
                &kv_request,
                kv_request.eligibility(),
                16,
            ))
            .unwrap_or_else(|error| panic!("{case}: {error}"));
        assert_eq!(
            selected.worker,
            WorkerWithDpRank::from_worker_id(0),
            "{case}"
        );
    }
}
