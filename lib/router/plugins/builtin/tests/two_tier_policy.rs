// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The two-tier policy as the host's default: what each role reads, its startup parameters,
//! preferred taints, and seeded ties.

mod support;
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
use dynamo_kv_router::plugins::worker_selection::*;
use dynamo_router_policies::default_registry;
use dynamo_scheduler::host::WorkerSelector;
use parking_lot::Mutex;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use support::*;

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
                assert_eq!(startup.len(), 3);
                assert!(startup.values().all(serde_json::Value::is_number));
            }
        }
    }
}

#[test]
fn default_policy_respects_preferred_taints_on_idle_decode_workers() {
    use dynamo_scheduler::host::WorkerConfigLike;
    struct TaintedWorker(HashSet<String>);

    impl WorkerConfigLike for TaintedWorker {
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
            Some(1024)
        }

        fn taints(&self) -> &HashSet<String> {
            &self.0
        }
    }

    let workers = HashMap::from([
        (0, TaintedWorker(HashSet::new())),
        (1, TaintedWorker(HashSet::from(["fast".to_string()]))),
    ]);
    let (_, mut request) = fixture(2, 160);
    request.worker_loads.retain(|worker, _| worker.dp_rank == 0);
    for load in request.worker_loads.values_mut() {
        load.active_requests = 0;
    }
    request
        .routing_constraints
        .preferred_taints
        .insert("fast".into(), 1.0);
    let policy = dynamo_router_policies::default_factory()(WorkerSelectionPolicyContext::new(
        &SelectionConfig::from(&KvRouterConfig::default()),
        WorkerType::Decode,
        RoutingPartitionRef::new("model", "default"),
    ));
    for _ in 0..32 {
        let selected = policy
            .select_worker(selection_input(&workers, &request, 16))
            .unwrap();
        assert_eq!(selected.worker.worker_id, 1);
    }
}

#[test]
fn seeded_default_keeps_canonical_ties_across_runtime_updates() {
    let (workers, mut request) = fixture(8, 160);
    for load in request.worker_loads.values_mut() {
        load.active_requests = 0;
    }
    let factory = dynamo_router_policies::default_factory_with_rng(Some(Arc::new(Mutex::new(
        fastrand::Rng::with_seed(42),
    ))));
    let mut policy = factory(WorkerSelectionPolicyContext::new(
        &SelectionConfig::default(),
        WorkerType::Decode,
        RoutingPartitionRef::new("model", "default"),
    ));
    let mut expected = fastrand::Rng::with_seed(42);
    for index in 0..32 {
        if index == 16 {
            let patch = serde_json::json!({"cache_threshold": 0.75});
            policy
                .update_runtime_config(RuntimePolicyUpdate::patch(
                    0,
                    patch.as_object().unwrap().clone(),
                ))
                .unwrap();
        }
        let selected = policy
            .select_worker(selection_input(&workers, &request, 16))
            .unwrap();
        let row = expected.usize(0..16);
        assert_eq!(
            selected.worker,
            WorkerWithDpRank::new((row / 2) as u64, (row % 2) as u32)
        );
    }
}
