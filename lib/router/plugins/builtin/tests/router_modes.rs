// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod support;

use std::collections::HashSet;

use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::host::{
    HostedSelectionRequest, PluginConfigError, RoleHintPolicies, RouterPluginRegistryHostExt,
    WorkerSelectionPolicyHostExt, check_role,
};
use dynamo_kv_router::plugins::worker_selection::*;
use dynamo_router_policies::router_modes::{
    DEVICE_AWARE_WEIGHTED, LEAST_LOADED, RANDOM, ROUND_ROBIN,
};
use dynamo_router_policies::{default_registry, register, with_defaults};
use dynamo_scheduler::host::WorkerSelector;
use support::*;

const MODES: [&str; 4] = [RANDOM, ROUND_ROBIN, LEAST_LOADED, DEVICE_AWARE_WEIGHTED];

fn policy(policy_type: &str) -> WorkerSelectionPolicy {
    let factory = default_registry().resolve_type(policy_type).unwrap();
    factory(WorkerSelectionPolicyContext::new(
        &SelectionConfig::default(),
        WorkerType::Decode,
        RoutingPartitionRef::new("model", "group"),
    ))
}

#[test]
fn routing_modes_resolve_by_name_and_run_without_kv_state() {
    for policy_type in MODES {
        assert!(
            policy(policy_type).into_hosted_picker().is_ok(),
            "{policy_type} should need no KV state"
        );
    }
}

/// A host installs `with_defaults` of whatever catalog it was given, so `--router-mode`
/// resolves even when that catalog was built without `default_registry`, and a catalog that
/// already holds the modes keeps them.
#[test]
fn every_installed_catalog_resolves_the_routing_modes() {
    let mut custom_only = RouterPluginRegistry::default();
    register(&mut custom_only).unwrap();
    let mut from_default = default_registry();
    register(&mut from_default).unwrap();

    for registry in [
        with_defaults(RouterPluginRegistry::default()),
        with_defaults(custom_only),
        with_defaults(from_default),
    ] {
        for policy_type in MODES {
            assert!(
                registry.resolve_type(policy_type).is_ok(),
                "{policy_type} should resolve"
            );
        }
    }
}

/// A policy file can name a routing mode on the KV path too. It then selects over the
/// scheduler's candidate rows, so every pick must still be an eligible worker. The KV path
/// supplies no worker devices, so its role check rejects device-aware-weighted.
#[test]
fn routing_modes_select_eligible_workers_on_the_kv_path() {
    let (workers, request) = fixture(4, 64);
    let config = KvRouterConfig::default();
    let check = |policy: &WorkerSelectionPolicy| {
        check_role(
            WorkerType::Decode,
            policy,
            RoleHintPolicies::none(),
            &config,
        )
    };
    let error = check(&policy(DEVICE_AWARE_WEIGHTED)).unwrap_err();
    assert!(
        matches!(error, PluginConfigError::DevicesUnavailable { .. }),
        "{error}"
    );
    for policy_type in [RANDOM, ROUND_ROBIN, LEAST_LOADED] {
        let policy = policy(policy_type);
        check(&policy).unwrap_or_else(|error| panic!("{policy_type}: {error}"));
        let mut seen = HashSet::new();
        for _ in 0..64 {
            let selected = policy
                .select_worker(selection_input(&workers, &request, 16))
                .unwrap_or_else(|error| panic!("{policy_type}: {error}"));
            assert!(
                workers.contains_key(&selected.worker.worker_id),
                "{policy_type} picked an unknown worker"
            );
            seen.insert(selected.worker.worker_id);
        }
        if policy_type == ROUND_ROBIN {
            assert_eq!(
                seen.len(),
                workers.len(),
                "round-robin reaches every worker"
            );
        }
    }
}

#[test]
fn sticky_min_load_picks_from_active_request_counts() {
    let mut registry = default_registry();
    register(&mut registry).unwrap();
    let factory = registry.resolve_type("dynamo-sticky-min-load").unwrap();
    let policy = || {
        factory(WorkerSelectionPolicyContext::new(
            &SelectionConfig::default(),
            WorkerType::Decode,
            RoutingPartitionRef::new("model", "group"),
        ))
    };

    // The fixture gives worker 0 the fewest active requests on both ranks.
    let (workers, request) = fixture(4, 64);
    let selected = policy()
        .select_worker(selection_input(&workers, &request, 16))
        .unwrap();
    assert_eq!(selected.worker.worker_id, 0);

    // A policy whose picker declares `LOAD` stays on the KV path.
    let Ok(picker) = policy().into_hosted_picker() else {
        panic!("sticky min-load should declare no KV-only inputs");
    };
    let active_requests = |worker_id: u64| [3, 1, 4][worker_id as usize];
    let selected = picker
        .select(
            &[0, 1, 2],
            Some(&active_requests),
            &HostedSelectionRequest::new(16),
        )
        .unwrap();
    assert_eq!(selected, 1);
}
