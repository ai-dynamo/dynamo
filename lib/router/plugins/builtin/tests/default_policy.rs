// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
mod support;
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
use dynamo_kv_router::plugins::worker_selection::*;
use dynamo_router_policies::{default_policy, default_policy_with_rng, default_registry};
use dynamo_scheduler::host::WorkerIdSet;
use dynamo_scheduler::host::WorkerSelectionInput;
use dynamo_scheduler::host::WorkerSelector;
use parking_lot::Mutex;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use support::*;

/// The default policy on a seeded random stream, driven as a `WorkerSelector`.
fn seeded(config: &KvRouterConfig, worker_label: &'static str, seed: u64) -> WorkerSelectionPolicy {
    default_policy_with_rng(
        SelectionConfig::from(config),
        worker_label,
        Some(Arc::new(Mutex::new(fastrand::Rng::with_seed(seed)))),
    )
}

#[test]
fn runtime_parameters_change_selection_and_reset_to_resolved_startup_values() {
    use dynamo_kv_router::plugins::worker_selection::*;
    use serde_json::json;

    let (workers, mut request) = fixture(2, 160);
    for (worker, load) in &mut request.worker_loads {
        load.active_prefill_tokens = 0;
        load.active_requests = 0;
        load.active_decode_blocks = if worker.worker_id == 0 { 8 } else { 0 };
        load.additional_active_blocks = 0;
        request
            .overlap
            .tier_overlap_blocks
            .device
            .insert(*worker, if worker.worker_id == 0 { 10 } else { 0 });
    }
    let config = KvRouterConfig {
        overlap_score_credit: 2.0,
        host_cache_hit_weight: 0.0,
        disk_cache_hit_weight: 0.0,
        router_temperature: 0.0,
        ..Default::default()
    };
    let mut policy = default_policy(SelectionConfig::from(&config), "prefill");
    let select = |policy: &WorkerSelectionPolicy| {
        policy
            .select_worker(selection_input(&workers, &request, 16))
            .unwrap()
            .worker
            .worker_id
    };
    assert_eq!(select(&policy), 0);
    let initial = policy.runtime_config().unwrap();
    let patch = json!({"overlap_score_credit": 0.0})
        .as_object()
        .unwrap()
        .clone();
    let changed = policy
        .update_runtime_config(RuntimePolicyUpdate::patch(
            initial.revision(),
            patch.clone(),
        ))
        .unwrap();
    assert_eq!(select(&policy), 1);
    assert_eq!(changed.revision(), 1);
    assert!(matches!(
        policy.update_runtime_config(RuntimePolicyUpdate::patch(0, patch)),
        Err(RuntimePolicyError::Conflict { .. })
    ));
    for invalid in [
        json!({"overlap_score_credit": 2.0, "router_temperature": -1.0}),
        json!({"router_temperature": "1"}),
        json!({"tp": 2}),
    ] {
        assert!(
            policy
                .update_runtime_config(RuntimePolicyUpdate::patch(
                    1,
                    invalid.as_object().unwrap().clone()
                ))
                .is_err()
        );
        assert_eq!(policy.runtime_config().unwrap(), changed);
        assert_eq!(select(&policy), 1);
    }
    policy
        .update_runtime_config(RuntimePolicyUpdate::patch(
            1,
            json!({"overlap_score_credit": null})
                .as_object()
                .unwrap()
                .clone(),
        ))
        .unwrap();
    assert_eq!(select(&policy), 0);
    policy
        .update_runtime_config(RuntimePolicyUpdate::patch(
            2,
            json!({"overlap_score_credit": 0.0, "prefill_load_scale": 3.0})
                .as_object()
                .unwrap()
                .clone(),
        ))
        .unwrap();
    assert_eq!(select(&policy), 1);
    let reset = policy
        .update_runtime_config(RuntimePolicyUpdate::reset(3))
        .unwrap();
    assert_eq!(reset.parameters(), initial.parameters());
    assert_eq!(reset.revision(), 4);
    assert_eq!(select(&policy), 0);
}

/// Issue 16194: a resumed turn whose prefix is cached on one worker. The overlap credit is
/// capped at the request's own prefill, so slightly higher decode load on the cache holder
/// sends the turn to a cold worker unless `prefix_affinity_weight` charges the missing blocks.
#[test]
fn prefix_affinity_weight_keeps_resumed_prefix_on_cache_holder() {
    use dynamo_kv_router::plugins::worker_selection::RuntimePolicyUpdate;
    use serde_json::json;

    let (workers, mut request) = fixture(2, 47 * 64);
    for (worker, load) in &mut request.worker_loads {
        let holder = worker.worker_id == 0;
        load.active_prefill_tokens = 0;
        load.active_requests = 0;
        load.active_decode_blocks = if holder { 143 } else { 95 };
        load.additional_active_blocks = 0;
        request
            .overlap
            .tier_overlap_blocks
            .device
            .insert(*worker, if holder { 46 } else { 0 });
    }
    let select = |config: KvRouterConfig| {
        let policy = default_policy(SelectionConfig::from(&config), "prefill");
        policy
            .select_worker(selection_input(&workers, &request, 64))
            .unwrap()
            .worker
            .worker_id
    };
    let base = KvRouterConfig {
        host_cache_hit_weight: 0.0,
        disk_cache_hit_weight: 0.0,
        ..Default::default()
    };
    assert_eq!(select(base.clone()), 1, "default weights move the session");
    assert_eq!(
        select(KvRouterConfig {
            prefix_affinity_weight: 0.25,
            ..base.clone()
        }),
        0
    );
    let mut policy = default_policy(SelectionConfig::from(&base), "prefill");
    let revision = policy.runtime_config().unwrap().revision();
    let patch = json!({"prefix_affinity_weight": 0.25})
        .as_object()
        .unwrap()
        .clone();
    policy
        .update_runtime_config(RuntimePolicyUpdate::patch(revision, patch))
        .unwrap();
    assert_eq!(
        policy
            .select_worker(selection_input(&workers, &request, 64))
            .unwrap()
            .worker
            .worker_id,
        0
    );
    let negative = json!({"prefix_affinity_weight": -1.0})
        .as_object()
        .unwrap()
        .clone();
    assert!(
        policy
            .update_runtime_config(RuntimePolicyUpdate::patch(revision + 1, negative))
            .is_err()
    );

    // A large enough load gap still wins, so the weight is a bias, not a pin.
    for (worker, load) in &mut request.worker_loads {
        if worker.worker_id == 0 {
            load.active_decode_blocks = 400;
        }
    }
    assert_eq!(
        policy
            .select_worker(selection_input(&workers, &request, 64))
            .unwrap()
            .worker
            .worker_id,
        1
    );
}

/// Cache-aware decode scoring subtracts the overlap credit from decode load instead of
/// prefill, so the credit has the same cap there. Conditional disaggregation and aggregated
/// serving without prefill tracking both take that path and must charge missing blocks too.
/// Plain decode routing stays load-only and never asks for cache inputs.
#[test]
fn prefix_affinity_weight_applies_to_cache_aware_decode_scoring() {
    let (workers, mut request) = fixture(2, 47 * 64);
    request.track_prefill_tokens = false;
    for (worker, load) in &mut request.worker_loads {
        let holder = worker.worker_id == 0;
        *load = Default::default();
        load.active_decode_blocks = if holder { 50 } else { 0 };
        request
            .overlap
            .tier_overlap_blocks
            .device
            .insert(*worker, if holder { 46 } else { 0 });
    }
    for (role, conditional_disagg_enabled) in
        [(WorkerType::Decode, true), (WorkerType::Aggregated, false)]
    {
        let select = |prefix_affinity_weight: f64| {
            let config = KvRouterConfig {
                conditional_disagg_enabled,
                host_cache_hit_weight: 0.0,
                disk_cache_hit_weight: 0.0,
                router_temperature: 0.0,
                prefix_affinity_weight,
                ..Default::default()
            };
            dynamo_router_policies::default_factory()(WorkerSelectionPolicyContext::new(
                &SelectionConfig::from(&config),
                role,
                RoutingPartitionRef::new("model", "default"),
            ))
            .select_worker(selection_input(&workers, &request, 64))
            .unwrap()
            .worker
            .worker_id
        };
        assert_eq!(select(0.0), 1, "{role:?}: default weights move the session");
        assert_eq!(select(1.0), 0, "{role:?}: affinity keeps the cache holder");
    }

    let plain_decode =
        dynamo_router_policies::default_factory()(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&KvRouterConfig {
                prefix_affinity_weight: 1.0,
                ..Default::default()
            }),
            WorkerType::Decode,
            RoutingPartitionRef::new("model", "default"),
        ));
    assert!(
        !<WorkerSelectionPolicy as WorkerSelector<TestWorker>>::required_worker_inputs(
            &plain_decode
        )
        .contains(WorkerInputs::CACHE)
    );
    assert_eq!(
        plain_decode.runtime_config().unwrap().parameters()["prefix_affinity_weight"],
        0.0
    );
}

#[test]
fn runtime_parameters_cannot_enable_worker_signals_missing_at_startup() {
    use dynamo_kv_router::plugins::worker_selection::*;
    for (config, role) in [
        (
            KvRouterConfig {
                overlap_score_credit: 0.0,
                host_cache_hit_weight: 0.0,
                disk_cache_hit_weight: 0.0,
                shared_cache_multiplier: Some(0.0),
                ..Default::default()
            },
            WorkerType::Prefill,
        ),
        // Legacy load-only configs retain nonzero tier weights in host accounting.
        (
            KvRouterConfig {
                overlap_score_credit: 0.0,
                shared_cache_multiplier: Some(0.5),
                ..Default::default()
            },
            WorkerType::Aggregated,
        ),
        (KvRouterConfig::default(), WorkerType::Decode),
    ] {
        let mut policy =
            dynamo_router_policies::default_factory()(WorkerSelectionPolicyContext::new(
                &SelectionConfig::from(&config),
                role,
                RoutingPartitionRef::new("model", "default"),
            ));
        assert!(
            !<WorkerSelectionPolicy as WorkerSelector<TestWorker>>::required_worker_inputs(&policy)
                .contains(WorkerInputs::CACHE)
        );
        let initial = policy.runtime_config().unwrap();
        for name in [
            "overlap_score_credit",
            "host_cache_hit_weight",
            "disk_cache_hit_weight",
            "shared_cache_multiplier",
            "prefix_affinity_weight",
        ] {
            assert_eq!(initial.parameters()[name], 0.0);
            assert!(
                matches!(
                    policy.update_runtime_config(RuntimePolicyUpdate::patch(
                        0,
                        serde_json::Map::from_iter([(name.to_owned(), 1.0.into())]),
                    )),
                    Err(RuntimePolicyError::InvalidParameters(_))
                ),
                "role={role:?} parameter={name}"
            );
            assert_eq!(policy.runtime_config().unwrap(), initial);
        }
    }
}

#[test]
fn runtime_cache_tier_weights_change_selection_without_device_credit() {
    use dynamo_kv_router::plugins::worker_selection::*;

    for role in [WorkerType::Prefill, WorkerType::Decode] {
        for name in [
            "host_cache_hit_weight",
            "disk_cache_hit_weight",
            "shared_cache_multiplier",
        ] {
            let (workers, mut request) = fixture(2, 160);
            request.overlap = Default::default();
            request.track_prefill_tokens = role != WorkerType::Decode;
            for (worker, load) in &mut request.worker_loads {
                *load = Default::default();
                load.active_decode_blocks = if worker.worker_id == 0 { 14 } else { 8 };
                let overlap = if worker.worker_id == 0 { 10 } else { 0 };
                match name {
                    "host_cache_hit_weight" => {
                        request
                            .overlap
                            .tier_overlap_blocks
                            .host_pinned
                            .insert(*worker, overlap);
                    }
                    "disk_cache_hit_weight" => {
                        request
                            .overlap
                            .tier_overlap_blocks
                            .disk
                            .insert(*worker, overlap);
                    }
                    _ => {
                        request
                            .overlap
                            .tier_overlap_blocks
                            .device
                            .insert(*worker, 10 - overlap);
                    }
                }
            }
            if name == "shared_cache_multiplier" {
                request.shared_cache_hits = Some(SharedCacheHits::from_ranges(
                    std::iter::once(0..10).collect(),
                ));
            }
            // A nonzero multiplier also reads fetch inputs, which updates cannot add, so the
            // shared case starts with a credit too small to change the choice.
            let config = KvRouterConfig {
                conditional_disagg_enabled: role == WorkerType::Decode,
                overlap_score_credit: 1.0,
                host_cache_hit_weight: 0.0,
                disk_cache_hit_weight: 0.0,
                shared_cache_multiplier: Some(if name == "shared_cache_multiplier" {
                    0.5
                } else {
                    0.0
                }),
                ..Default::default()
            };
            let mut policy =
                dynamo_router_policies::default_factory()(WorkerSelectionPolicyContext::new(
                    &SelectionConfig::from(&config),
                    role,
                    RoutingPartitionRef::new("model", "default"),
                ));
            let select = |policy: &WorkerSelectionPolicy| {
                policy
                    .select_worker(selection_input(&workers, &request, 16))
                    .unwrap()
                    .worker
                    .worker_id
            };
            assert_eq!(select(&policy), 1, "{name}");
            policy
                .update_runtime_config(RuntimePolicyUpdate::patch(
                    0,
                    serde_json::Map::from_iter([
                        ("overlap_score_credit".to_owned(), 0.0.into()),
                        (name.to_owned(), 1.0.into()),
                    ]),
                ))
                .unwrap();
            assert_eq!(select(&policy), 0, "{name}");
            policy
                .update_runtime_config(RuntimePolicyUpdate::reset(1))
                .unwrap();
            assert_eq!(select(&policy), 1, "{name}");
        }
    }
}

/// The default picker's sampling buffers live in one thread-local slot per thread, shared by
/// every instance. Instances on many threads, and two roles interleaved on one thread, must
/// each pick exactly what the single-threaded reference picks with the same seed.
#[test]
fn default_picker_sampling_buffers_are_safe_across_threads_and_roles() {
    const SELECTIONS: usize = 64;
    let config = KvRouterConfig {
        router_temperature: 0.7,
        ..Default::default()
    };
    let reference_picks = |seed: u64| {
        let (workers, request) = fixture(16, 127);
        let reference = dynamo_scheduler::host::DefaultWorkerSelector::new_seeded(
            Some(SelectionConfig::from(&config)),
            "test",
            seed,
        );
        (0..SELECTIONS)
            .map(|_| {
                reference
                    .select_worker(support::selection_input(&workers, &request, 16))
                    .unwrap()
                    .worker
            })
            .collect::<Vec<_>>()
    };
    let expected_42 = reference_picks(42);
    let expected_7 = reference_picks(7);

    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                let (workers, request) = fixture(16, 127);
                let plugin = seeded(&config, "test", 42);
                for expected in &expected_42 {
                    let actual = plugin
                        .select_worker(support::selection_input(&workers, &request, 16))
                        .unwrap();
                    assert_eq!(actual.worker, *expected);
                }
            });
        }
    });

    let (workers, request) = fixture(16, 127);
    let first = seeded(&config, "test", 42);
    let second = seeded(&config, "test", 7);
    for (expected_first, expected_second) in expected_42.iter().zip(&expected_7) {
        let input = support::selection_input(&workers, &request, 16);
        assert_eq!(first.select_worker(input).unwrap().worker, *expected_first);
        assert_eq!(
            second.select_worker(input).unwrap().worker,
            *expected_second
        );
    }
}

#[derive(Clone, Copy)]
struct SingleRank;
impl dynamo_kv_router::protocols::WorkerConfigLike for SingleRank {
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
        Some(16384)
    }
}

/// Picks between two workers for a 10-block prompt. Each worker is
/// `(device blocks, host blocks, active prefill tokens, active decode blocks)`.
fn pick_with_shared_hits(
    hits: SharedCacheHits,
    shared_cache_multiplier: f64,
    shapes: [(usize, usize, usize, usize); 2],
) -> u64 {
    let (_, mut request) = fixture(1, 160);
    request.overlap = Default::default();
    request.worker_loads.clear();
    request.shared_cache_hits = Some(hits);
    for (id, (device, host, prefill_tokens, decode_blocks)) in (0..).zip(shapes) {
        let worker = WorkerWithDpRank::new(id, 0);
        let tiers = &mut request.overlap.tier_overlap_blocks;
        tiers.device.insert(worker, device);
        tiers.host_pinned.insert(worker, host);
        request
            .overlap
            .effective_overlap_blocks
            .insert(worker, device as f64);
        request
            .overlap
            .effective_cached_tokens
            .insert(worker, device * 16);
        let load = request.worker_loads.entry(worker).or_default();
        load.active_prefill_tokens = prefill_tokens;
        load.active_decode_blocks = decode_blocks;
    }
    let config = KvRouterConfig {
        overlap_score_credit: 1.0,
        host_cache_hit_weight: 0.75,
        disk_cache_hit_weight: 0.0,
        shared_cache_multiplier: Some(shared_cache_multiplier),
        ..Default::default()
    };
    let workers: HashMap<u64, SingleRank> = (0..2).map(|id| (id, SingleRank)).collect();
    seeded(&config, "test", 42)
        .select_worker(selection_input(&workers, &request, 16))
        .unwrap()
        .worker
        .worker_id
}

#[test]
fn shared_cache_credit_counts_only_the_run_a_worker_can_load() {
    // Block 2 is missing from the shared cache, so idle worker 0 can load only
    // blocks 0-1, while worker 1 holds 0-3 on GPU and can load 4-9.
    let gap = SharedCacheHits::from_ranges(vec![0..2, 3..10]);
    assert_eq!(
        pick_with_shared_hits(gap, 0.5, [(0, 0, 0, 0), (4, 0, 0, 4)]),
        1
    );

    // Worker 0's host blocks 0-7 earn host credit only, not shared credit again.
    #[allow(clippy::single_range_in_vec_init)]
    let full = SharedCacheHits::from_ranges(vec![0..10]);
    assert_eq!(
        pick_with_shared_hits(full, 0.5, [(0, 8, 80, 0), (0, 0, 0, 0)]),
        1
    );

    // The engine skips runs shorter than four blocks.
    #[allow(clippy::single_range_in_vec_init)]
    let short = SharedCacheHits::from_ranges(vec![0..3]).with_min_load_blocks(4);
    assert_eq!(
        pick_with_shared_hits(short, 1.0, [(0, 0, 0, 0), (2, 0, 0, 1)]),
        1
    );
}

#[derive(Clone)]
struct TaintedWorker(HashSet<String>);
impl dynamo_kv_router::protocols::WorkerConfigLike for TaintedWorker {
    fn data_parallel_start_rank(&self) -> u32 {
        0
    }
    fn data_parallel_size(&self) -> u32 {
        2
    }
    fn max_num_batched_tokens(&self) -> Option<u64> {
        None
    }
    fn total_kv_blocks(&self) -> Option<u64> {
        Some(16384)
    }
    fn taints(&self) -> &HashSet<String> {
        &self.0
    }
}

/// An empty prompt has no prefix to miss, so the affinity weight must not charge a block.
/// The preferred-taint multiplier scales that phantom charge differently per worker, which
/// would flip the pick toward the worker with more decode load but a smaller multiplier.
#[test]
fn prefix_affinity_weight_charges_nothing_for_empty_prompt() {
    let (_, mut request) = fixture(2, 0);
    request
        .routing_constraints
        .preferred_taints
        .insert("slow".into(), -1.0);
    let workers: HashMap<u64, TaintedWorker> = HashMap::from([
        (0, TaintedWorker(HashSet::from(["slow".to_owned()]))),
        (1, TaintedWorker(HashSet::new())),
    ]);
    for (worker, load) in &mut request.worker_loads {
        load.active_prefill_tokens = 0;
        load.active_requests = 0;
        load.active_decode_blocks = if worker.worker_id == 0 { 1 } else { 3 };
        load.additional_active_blocks = 0;
        request
            .overlap
            .tier_overlap_blocks
            .device
            .insert(*worker, 0);
    }
    for label in ["prefill", "decode"] {
        for track_prefill_tokens in [true, false] {
            request.track_prefill_tokens = track_prefill_tokens;
            for weight in [0.0, 4.0] {
                let config = KvRouterConfig {
                    host_cache_hit_weight: 0.0,
                    disk_cache_hit_weight: 0.0,
                    router_temperature: 0.0,
                    prefix_affinity_weight: weight,
                    ..Default::default()
                };
                let input = || support::selection_input(&workers, &request, 16);
                let reference = dynamo_scheduler::host::DefaultWorkerSelector::new_seeded(
                    Some(SelectionConfig::from(&config)),
                    label,
                    42,
                );
                let plugin = seeded(&config, label, 42);
                let expected = reference.select_worker(input()).unwrap().worker;
                let actual = plugin.select_worker(input()).unwrap().worker;
                let case = format!("label={label} track={track_prefill_tokens} weight={weight}");
                assert_eq!(actual, expected, "{case}");
                assert_eq!(actual.worker_id, 0, "{case}");
            }
        }
    }
}

#[test]
fn seeded_selection_matches_reference_across_cache_and_load_shapes() {
    // "decode" also covers the cache-aware decode subtraction path when prefill tracking is off.
    for label in ["test", "decode"] {
        for temperature in [0.0, 0.7] {
            for prompt in [1, 17, 127, 2048] {
                for mode in 0..64 {
                    if label == "decode" && mode % 4 != 3 {
                        continue;
                    }
                    let (workers, mut request) = fixture(16, prompt);
                    let config = KvRouterConfig {
                        router_temperature: temperature,
                        overlap_score_credit_decay: 0.6,
                        host_cache_hit_weight: 0.25,
                        disk_cache_hit_weight: 0.1,
                        decode_active_request_weight: if mode & 8 == 0 { 0.0 } else { 0.7 },
                        shared_cache_multiplier: Some(if mode & 16 == 0 { 0.0 } else { 0.6 }),
                        prefix_affinity_weight: if mode & 32 == 0 { 0.0 } else { 0.9 },
                        ..Default::default()
                    };
                    if mode % 8 >= 4 {
                        request.shared_cache_hits =
                            Some(SharedCacheHits::from_ranges(vec![1..3, 5..12]));
                    }
                    match mode % 4 {
                        1 => request.overlap.tier_overlap_blocks = Default::default(),
                        2 => request.worker_loads.clear(),
                        3 => request.track_prefill_tokens = false,
                        _ => {}
                    }
                    let reference = dynamo_scheduler::host::DefaultWorkerSelector::new_seeded(
                        Some(SelectionConfig::from(&config)),
                        label,
                        42,
                    );
                    let plugin = seeded(&config, label, 42);
                    for _ in 0..64 {
                        let input = support::selection_input(&workers, &request, 16);
                        let expected = reference.select_worker(input).unwrap();
                        let actual = plugin.select_worker(input).unwrap();
                        assert_eq!(
                            actual.worker, expected.worker,
                            "label={label} temperature={temperature} prompt={prompt} mode={mode}"
                        );
                        assert_eq!(actual.cached_tokens, expected.cached_tokens);
                        assert_eq!(
                            actual.potential_decode_blocks,
                            expected.potential_decode_blocks
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn sparse_eligibility_preserves_seeded_scoring_and_sampling() {
    let allowed = HashSet::from([1, 3, 5, 1000]);
    let available = WorkerIdSet::from_iter([1, 5, 7, 1001]);
    for temperature in [0.0, 0.7] {
        for equal_costs in [false, true] {
            for (has_allowed, has_available) in [(true, false), (false, true), (true, true)] {
                let (workers, mut request) = fixture(64, 2048);
                request.allowed_worker_ids = has_allowed.then(|| allowed.clone());
                let available = has_available.then_some(&available);
                if equal_costs {
                    request.worker_loads.clear();
                    request.overlap = Default::default();
                }
                let compact: HashMap<_, _> = workers
                    .iter()
                    .filter(|(id, _)| {
                        request
                            .allowed_worker_ids
                            .as_ref()
                            .is_none_or(|ids| ids.contains(*id))
                            && available.is_none_or(|ids| ids.contains(*id))
                    })
                    .map(|(&id, &config)| (id, config))
                    .collect();
                let config = KvRouterConfig {
                    router_temperature: temperature,
                    overlap_score_credit_decay: 0.6,
                    ..Default::default()
                };
                let reference = dynamo_scheduler::host::DefaultWorkerSelector::new_seeded(
                    Some(SelectionConfig::from(&config)),
                    "prefill",
                    42,
                );
                let plugin = seeded(&config, "prefill", 42);
                for _ in 0..32 {
                    let eligibility = request.eligibility().with_available_workers(available);
                    let expected = reference
                        .select_worker(WorkerSelectionInput::configured(
                            &compact,
                            &request,
                            eligibility,
                            16,
                        ))
                        .unwrap();
                    let actual = plugin
                        .select_worker(WorkerSelectionInput::configured(
                            &workers,
                            &request,
                            eligibility,
                            16,
                        ))
                        .unwrap();
                    assert_eq!(actual.worker, expected.worker);
                    assert_eq!(actual.cached_tokens, expected.cached_tokens);
                    assert_eq!(
                        actual.potential_decode_blocks,
                        expected.potential_decode_blocks
                    );
                }
            }
        }
    }
}

#[test]
fn empty_prompt_routes_by_load() {
    // Workers 0 and 1 sit on the prefill floor with decode backlog. Worker 2 is one
    // prefill block above the floor with no decode backlog, so it must win.
    let (workers, mut request) = fixture(3, 0);
    request.overlap = Default::default();
    for (worker, load) in &mut request.worker_loads {
        let unloaded = worker.worker_id == 2;
        *load = dynamo_slot_tracker::WorkerLoadProjection {
            active_prefill_tokens: if unloaded { 1616 } else { 1600 },
            active_decode_blocks: if unloaded { 0 } else { 50 },
            ..Default::default()
        };
    }
    for overlap_score_credit_decay in [0.0, 1.0] {
        let config = KvRouterConfig {
            router_temperature: 0.0,
            overlap_score_credit_decay,
            ..Default::default()
        };
        let plugin = seeded(&config, "test", 42);
        let result = plugin
            .select_worker(support::selection_input(&workers, &request, 16))
            .unwrap();
        assert_eq!(
            result.worker.worker_id, 2,
            "decay={overlap_score_credit_decay}"
        );
    }
}

#[test]
fn unseeded_sampling_matches_reference_with_the_same_random_draw() {
    for (count, is_sparse) in [(1, false), (8, false), (64, false), (64, true)] {
        for temperature in [0.1, 0.7, 1.0, 2.0] {
            for equal_costs in [false, true] {
                let (workers, mut request) = fixture(count, 2048);
                let available =
                    is_sparse.then(|| WorkerIdSet::from_iter([1, count as u64 - 1, 1000]));
                if is_sparse {
                    request.allowed_worker_ids = Some(HashSet::from([1, count as u64 - 1]));
                }
                if equal_costs {
                    request.worker_loads.clear();
                    request.overlap = Default::default();
                }
                let config = KvRouterConfig {
                    router_temperature: temperature,
                    ..Default::default()
                };
                let reference = dynamo_scheduler::host::DefaultWorkerSelector::new(
                    Some(SelectionConfig::from(&config)),
                    "prefill",
                );
                let plugin = default_policy(SelectionConfig::from(&config), "prefill");
                for seed in 0..64 {
                    let input = WorkerSelectionInput::configured(
                        &workers,
                        &request,
                        request
                            .eligibility()
                            .with_available_workers(available.as_ref()),
                        16,
                    );
                    fastrand::seed(seed);
                    let expected = reference.select_worker(input).unwrap();
                    let next_random = fastrand::u64(..);
                    fastrand::seed(seed);
                    let actual = plugin.select_worker(input).unwrap();
                    assert_eq!(actual.worker, expected.worker);
                    assert_eq!(actual.cached_tokens, expected.cached_tokens);
                    assert_eq!(fastrand::u64(..), next_random);
                }
            }
        }
    }
}

#[test]
fn unseeded_minimum_picker_only_selects_workers_tied_for_lowest_cost() {
    let (workers, mut request) = fixture(8, 17);
    let policy = default_policy(
        SelectionConfig::from(&KvRouterConfig {
            overlap_score_credit: 0.0,
            prefill_load_scale: 0.0,
            decode_active_request_weight: 1.0,
            ..Default::default()
        }),
        "prefill",
    );
    for best in [[0, 1], [2, 5], [6, 7]] {
        for (worker, load) in &mut request.worker_loads {
            load.active_requests = if best.contains(&worker.worker_id) {
                0
            } else {
                10
            };
            load.active_decode_blocks = 0;
            load.additional_active_blocks = 0;
        }
        for _ in 0..32 {
            let selected = policy
                .select_worker(support::selection_input(&workers, &request, 16))
                .unwrap();
            assert!(best.contains(&selected.worker.worker_id));
        }
    }
}

#[test]
fn prepared_values_follow_each_request_when_reusing_a_policy() {
    for label in ["prefill", "decode"] {
        for temperature in [0.0, 0.7] {
            let config = KvRouterConfig {
                router_temperature: temperature,
                overlap_score_credit_decay: 0.6,
                host_cache_hit_weight: 0.25,
                disk_cache_hit_weight: 0.1,
                ..Default::default()
            };
            let reference = dynamo_scheduler::host::DefaultWorkerSelector::new_seeded(
                Some(SelectionConfig::from(&config)),
                label,
                42,
            );
            let plugin = seeded(&config, label, 42);
            for round in 0..64 {
                let prompt = [1, 17, 127, 2048][round % 4];
                let block_size = [8, 16, 32, 17, 3][round % 5];
                let (workers, mut request) = fixture(16, prompt);
                request.track_prefill_tokens = round % 2 == 0;
                if round % 3 == 0 {
                    request.overlap.tier_overlap_blocks = Default::default();
                }
                if round % 5 == 0 {
                    request.worker_loads.clear();
                } else {
                    for load in request.worker_loads.values_mut() {
                        load.active_prefill_tokens += round * 19;
                    }
                }
                let input = support::selection_input(&workers, &request, block_size);
                let expected = reference.select_worker(input).unwrap();
                let actual = plugin.select_worker(input).unwrap();
                assert_eq!(
                    actual.worker, expected.worker,
                    "label={label} temperature={temperature} round={round}"
                );
                assert_eq!(actual.cached_tokens, expected.cached_tokens);
                assert_eq!(
                    actual.potential_decode_blocks,
                    expected.potential_decode_blocks
                );
            }
        }
    }
}

#[test]
fn exact_prompt_and_accounting_inputs_are_available_to_external_pickers() {
    struct Inspect;
    impl WorkerPicker for Inspect {
        fn required_worker_inputs(&self) -> WorkerInputs {
            WorkerInputs::CACHE | WorkerInputs::LOAD
        }
        fn pick(
            &self,
            request: &WorkerSelectionRequest<'_>,
            input: WorkerInputView<'_>,
        ) -> Result<usize, WorkerSelectionPolicyError> {
            assert_eq!(request.info().isl_tokens(), 17);
            assert_eq!(request.request_blocks(), 2);
            assert!(input.load().unwrap().iter().all(|load| load.is_available()));
            for cache in input.cache().unwrap().iter() {
                assert!(cache.has_tier_matches());
                let (blocks, tokens) = cache.accounting_cache_estimate();
                assert_eq!((blocks * 16.0) as usize, tokens);
            }
            Ok(0)
        }
    }
    let (workers, mut request) = fixture(2, 17);
    // Tier availability belongs to the lookup, even when its only entry is ineligible.
    request.overlap.tier_overlap_blocks = Default::default();
    request
        .overlap
        .tier_overlap_blocks
        .disk
        .insert(WorkerWithDpRank::from_worker_id(999), 1);
    WorkerSelectionPolicy::new("test", vec![], Box::new(Inspect))
        .select_worker(support::selection_input(&workers, &request, 16))
        .unwrap();
}

#[test]
fn configured_default_resolves_for_every_role_and_uses_exclusive_affinity() {
    let registry = default_registry();
    for conditional_disagg_enabled in [false, true] {
        for role in [
            WorkerType::Aggregated,
            WorkerType::Prefill,
            WorkerType::Decode,
            WorkerType::Encode,
        ] {
            let config = KvRouterConfig {
                conditional_disagg_enabled,
                ..Default::default()
            };
            let factory = registry
                .resolve_for_worker_type(&config, role)
                .unwrap()
                .unwrap();
            let policy = factory(WorkerSelectionPolicyContext::new(
                &SelectionConfig::from(&config),
                role,
                RoutingPartitionRef::new("model", "default"),
            ));
            let inputs =
                <WorkerSelectionPolicy as WorkerSelector<TestWorker>>::required_worker_inputs(
                    &policy,
                );
            assert_eq!(
                inputs.contains(WorkerInputs::CACHE),
                role != WorkerType::Decode || conditional_disagg_enabled
            );
            assert!(
                <WorkerSelectionPolicy as WorkerSelector<TestWorker>>::uses_exclusive_affinity_target(
                    &policy
                )
            );
        }
    }
}

#[test]
fn mandatory_pin_is_preserved() {
    let (workers, mut request) = fixture(4, 17);
    request.pinned_worker = Some(WorkerWithDpRank::new(3, 1));
    let selected = default_policy(SelectionConfig::default(), "test")
        .select_worker(support::selection_input(&workers, &request, 16))
        .unwrap();
    assert_eq!(Some(selected.worker), request.pinned_worker);
}

#[test]
fn configured_parameters_replace_request_score_overrides() {
    use dynamo_scheduler::host::RouterConfigOverride;
    let (workers, mut request) = fixture(2, 160);
    for (worker, load) in &mut request.worker_loads {
        load.active_prefill_tokens = 0;
        load.active_requests = 0;
        load.active_decode_blocks = if worker.worker_id == 0 { 8 } else { 0 };
        load.additional_active_blocks = 0;
        request
            .overlap
            .tier_overlap_blocks
            .device
            .insert(*worker, if worker.worker_id == 0 { 10 } else { 0 });
    }
    request.router_config_override = Some(RouterConfigOverride {
        overlap_score_credit: Some(0.0),
        router_temperature: Some(10.0),
        ..Default::default()
    });
    let config = KvRouterConfig {
        overlap_score_credit: 2.0,
        host_cache_hit_weight: 0.0,
        disk_cache_hit_weight: 0.0,
        router_temperature: 0.0,
        ..Default::default()
    };
    let policy = default_policy(SelectionConfig::from(&config), "prefill");
    for _ in 0..32 {
        let result = policy
            .select_worker(support::selection_input(&workers, &request, 16))
            .unwrap();
        assert_eq!(result.worker.worker_id, 0);
    }
}

#[test]
fn named_default_parameters_resolve_and_reject_invalid_values() {
    use std::io::Write;
    for (parameter, succeeds) in [
        ("overlap_score_credit: 2.0", true),
        ("overlap_score_credit: -1.0", false),
        ("router_temperature: .inf", false),
        ("router_temperature: .nan", false),
        ("unknown: 1", false),
    ] {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        write!(file, "worker_selection:\n  aggregated:\n    type: dynamo-default-cost-fn\n    parameters:\n      {parameter}\n").unwrap();
        let config = KvRouterConfig {
            router_policy_config: Some(file.path().display().to_string()),
            ..Default::default()
        };
        let mut registry = default_registry();
        dynamo_router_policies::register(&mut registry).unwrap();
        assert_eq!(registry.resolve(&config).is_ok(), succeeds);
    }
}

#[test]
fn pin_does_not_advance_seeded_random_stream() {
    let (workers, mut request) = fixture(8, 127);
    let config = KvRouterConfig {
        router_temperature: 0.7,
        ..Default::default()
    };
    let reference = dynamo_scheduler::host::DefaultWorkerSelector::new_seeded(
        Some(SelectionConfig::from(&config)),
        "prefill",
        42,
    );
    let plugin = seeded(&config, "prefill", 42);
    for pinned in [true, false, true, false, false] {
        request.pinned_worker = pinned.then_some(WorkerWithDpRank::new(3, 1));
        let input = support::selection_input(&workers, &request, 16);
        assert_eq!(
            reference.select_worker(input).unwrap().worker,
            plugin.select_worker(input).unwrap().worker
        );
    }
}

#[test]
fn yaml_parameters_override_legacy_config_and_omissions_inherit_it() {
    let (workers, mut request) = fixture(2, 160);
    for (worker, load) in &mut request.worker_loads {
        load.active_prefill_tokens = 0;
        load.active_requests = 0;
        load.active_decode_blocks = if worker.worker_id == 0 { 8 } else { 0 };
        load.additional_active_blocks = 0;
        request
            .overlap
            .tier_overlap_blocks
            .device
            .insert(*worker, if worker.worker_id == 0 { 10 } else { 0 });
    }
    let mut registry = default_registry();
    dynamo_router_policies::register(&mut registry).unwrap();
    for (parameters, expected_worker, expects_cache) in [
        ("{}", 0, true),
        (
            "{overlap_score_credit: 0, host_cache_hit_weight: 1}",
            1,
            true,
        ),
        (
            "{overlap_score_credit: 0, shared_cache_multiplier: 0}",
            1,
            false,
        ),
    ] {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), format!(
            "worker_selection:\n  aggregated:\n    type: dynamo-default-cost-fn\n    parameters: {parameters}\n"
        )).unwrap();
        let config = KvRouterConfig {
            router_policy_config: Some(file.path().display().to_string()),
            overlap_score_credit: 2.0,
            host_cache_hit_weight: 0.0,
            disk_cache_hit_weight: 0.0,
            router_temperature: 0.0,
            ..Default::default()
        };
        let factory = registry.resolve(&config).unwrap().unwrap();
        let policy = factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&config),
            WorkerType::Aggregated,
            RoutingPartitionRef::new("model", "default"),
        ));
        assert_eq!(
            <WorkerSelectionPolicy as WorkerSelector<TestWorker>>::required_worker_inputs(&policy)
                .contains(WorkerInputs::CACHE),
            expects_cache,
        );
        let selected = policy
            .select_worker(support::selection_input(&workers, &request, 16))
            .unwrap();
        assert_eq!(selected.worker.worker_id, expected_worker);
    }
}

#[test]
fn shared_cache_credit_defaults_and_legacy_precedence_apply_to_selection() {
    let (workers, mut request) = fixture(2, 64);
    request.overlap = Default::default();
    for (worker, load) in &mut request.worker_loads {
        // With no shared credit, the warm worker costs 3 blocks versus 4.
        // At the default 0.5 credit, it costs 2.5 versus the cold worker's 2.
        *load = Default::default();
        load.active_decode_blocks = if worker.worker_id == 0 { 2 } else { 0 };
        request
            .overlap
            .tier_overlap_blocks
            .device
            .insert(*worker, if worker.worker_id == 0 { 3 } else { 0 });
    }
    #[allow(clippy::single_range_in_vec_init)]
    let hits = SharedCacheHits::from_ranges(vec![0..4]);
    request.shared_cache_hits = Some(hits);

    let mut registry = default_registry();
    dynamo_router_policies::register(&mut registry).unwrap();
    for (cache_type, legacy, parameters, expected_worker) in [
        ("none", None, "{}", 0),
        ("hicache", None, "{}", 1),
        ("hicache", Some(0.0), "{}", 0),
        ("hicache", Some(0.3), "{}", 0),
        ("hicache", Some(0.0), "{shared_cache_multiplier: 0.5}", 1),
        ("hicache", Some(0.5), "{shared_cache_multiplier: 0}", 0),
    ] {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), format!(
            "router:\n  shared_cache_type: {cache_type}\nworker_selection:\n  aggregated:\n    type: dynamo-default-cost-fn\n    parameters: {parameters}\n"
        )).unwrap();
        let mut config = KvRouterConfig {
            router_policy_config: Some(file.path().display().to_string()),
            shared_cache_multiplier: legacy,
            ..Default::default()
        };
        config.apply_policy_config().unwrap();
        let factory = registry.resolve(&config).unwrap().unwrap();
        let policy = factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::from(&config),
            WorkerType::Aggregated,
            RoutingPartitionRef::new("model", "default"),
        ));
        let select = |policy: WorkerSelectionPolicy| {
            policy
                .select_worker(support::selection_input(&workers, &request, 16))
                .unwrap()
                .worker
                .worker_id
        };
        assert_eq!(
            select(policy),
            expected_worker,
            "cache={cache_type} legacy={legacy:?} parameters={parameters}"
        );
        if parameters == "{}" {
            assert_eq!(
                select(default_policy(SelectionConfig::from(&config), "prefill")),
                expected_worker
            );
        }
    }
}

fn patch(parameters: serde_json::Value) -> serde_json::Map<String, serde_json::Value> {
    parameters.as_object().unwrap().clone()
}

#[test]
fn selector_runtime_update_keeps_the_seeded_random_stream() {
    let (workers, request) = fixture(16, 2048);
    let config = KvRouterConfig {
        router_temperature: 0.7,
        overlap_score_credit_decay: 0.6,
        ..Default::default()
    };
    let fixed = seeded(&config, "prefill", 42);
    let mut updated = seeded(&config, "prefill", 42);
    // Advance both streams before the update: a rebuild that restarted the stream from its seed
    // would otherwise match a selector that had drawn nothing.
    for round in 0..8 {
        let input = selection_input(&workers, &request, 16);
        assert_eq!(
            updated.select_worker(input).unwrap().worker,
            fixed.select_worker(input).unwrap().worker,
            "round={round} before the update"
        );
    }
    // Sampling at a nonzero temperature draws from the seeded stream on every selection, so the
    // rebuilt policy must keep drawing from the same stream to stay in lockstep.
    let applied = updated
        .update_runtime_config(RuntimePolicyUpdate::patch(
            0,
            patch(serde_json::json!({"router_temperature": 0.7})),
        ))
        .unwrap();
    assert_eq!(applied.revision(), 1);
    for round in 0..64 {
        let input = selection_input(&workers, &request, 16);
        assert_eq!(
            updated.select_worker(input).unwrap().worker,
            fixed.select_worker(input).unwrap().worker,
            "round={round}"
        );
    }
}

#[test]
fn startup_policy_parameters_match_the_default_factory_for_every_role() {
    use dynamo_router_policies::startup_policy_parameters;

    for conditional_disagg_enabled in [false, true] {
        for config in [
            KvRouterConfig::default(),
            KvRouterConfig {
                overlap_score_credit: 1.5,
                overlap_score_credit_decay: 0.3,
                prefill_load_scale: 2.0,
                decode_active_request_weight: 0.4,
                host_cache_hit_weight: 0.5,
                disk_cache_hit_weight: 0.2,
                shared_cache_multiplier: Some(0.3),
                prefix_affinity_weight: 0.25,
                router_temperature: 0.7,
                ..Default::default()
            },
            // Zero credit zeroes the inherited cache-tier weights.
            KvRouterConfig {
                overlap_score_credit: 0.0,
                shared_cache_multiplier: Some(0.5),
                ..Default::default()
            },
        ] {
            let config = KvRouterConfig {
                conditional_disagg_enabled,
                ..config
            };
            for role in [
                WorkerType::Aggregated,
                WorkerType::Prefill,
                WorkerType::Decode,
            ] {
                let policy =
                    dynamo_router_policies::default_factory()(WorkerSelectionPolicyContext::new(
                        &SelectionConfig::from(&config),
                        role,
                        RoutingPartitionRef::new("model", "default"),
                    ));
                let expected = policy.runtime_config().unwrap();
                let startup = startup_policy_parameters(&SelectionConfig::from(&config), role);
                assert_eq!(
                    &startup,
                    expected.parameters(),
                    "role={role:?} conditional_disagg={conditional_disagg_enabled}"
                );
                assert_eq!(startup.len(), 9);
                assert!(startup.values().all(serde_json::Value::is_number));
            }
        }
    }
}
