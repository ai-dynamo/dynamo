// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::experimental::worker_metrics::WORKER_METRICS;
use dynamo_kv_router::plugins::host::{
    HostedSelectionRequest, HostedWorkerPicker, RouterPluginRegistryHostExt,
    WorkerSelectionPolicyHostExt,
};
use dynamo_kv_router::plugins::worker_selection::*;

fn resolve_yaml(yaml: &str) -> Result<HostedWorkerPicker, WorkerSelectionPolicyRegistryError> {
    let file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(file.path(), yaml).unwrap();
    let cfg = KvRouterConfig {
        router_policy_config: Some(file.path().display().to_string()),
        ..Default::default()
    };
    let mut reg = dynamo_router_policies::default_registry();
    dynamo_router_policies::register(&mut reg).unwrap();
    let factory = reg.resolve(&cfg)?.expect("policy must resolve");
    let policy = factory(WorkerSelectionPolicyContext::new(
        &SelectionConfig::from(&cfg),
        WorkerType::Aggregated,
        RoutingPartitionRef::new("policy", "default"),
    ));
    Ok(policy
        .into_hosted_picker()
        .ok()
        .expect("dynamo-metric-load must run hosted"))
}

#[test]
fn picks_lowest_metric_and_combines_active_weight() {
    let pure = resolve_yaml(
        "worker_selection:\n  aggregated:\n    type: dynamo-metric-load\n    parameters:\n      metric: estimated_finish_ms\n",
    )
    .unwrap();
    assert_eq!(pure.inputs(), WORKER_METRICS);
    let metrics = |id: WorkerId, key: &str| {
        assert_eq!(key, "estimated_finish_ms");
        Some(match id {
            1 => 120,
            2 => 30,
            _ => 80,
        })
    };
    assert_eq!(
        pure.select_with_worker_metrics(
            &[1, 2, 3],
            None,
            None,
            Some(&metrics),
            &HostedSelectionRequest::new(0),
        )
        .unwrap(),
        2
    );

    let hybrid = resolve_yaml(
        "worker_selection:\n  aggregated:\n    type: dynamo-metric-load\n    parameters:\n      metric: estimated_finish_ms\n      active_weight: 100\n",
    )
    .unwrap();
    assert_eq!(
        hybrid.inputs(),
        WorkerInputs::ACTIVE_REQUESTS | WORKER_METRICS
    );
    // Worker 1: 20 + 2*100 = 220; Worker 2: 80 + 0*100 = 80.
    let active = |id: WorkerId| if id == 1 { 2 } else { 0 };
    let metrics = |id: WorkerId, _: &str| Some(if id == 1 { 20 } else { 80 });
    assert_eq!(
        hybrid
            .select_with_worker_metrics(
                &[1, 2],
                Some(&active),
                None,
                Some(&metrics),
                &HostedSelectionRequest::new(0),
            )
            .unwrap(),
        2
    );
}

#[test]
fn missing_metric_loses_to_reported_and_degrades_to_active_requests() {
    let picker = resolve_yaml(
        "worker_selection:\n  aggregated:\n    type: dynamo-metric-load\n    parameters:\n      metric: queue_depth\n      active_weight: 10\n",
    )
    .unwrap();
    let zero = |_: WorkerId| 0;
    let mixed = |id: WorkerId, _: &str| (id == 2).then_some(50);
    assert_eq!(
        picker
            .select_with_worker_metrics(
                &[1, 2],
                Some(&zero),
                None,
                Some(&mixed),
                &HostedSelectionRequest::new(0),
            )
            .unwrap(),
        2
    );

    let active = |id: WorkerId| if id == 1 { 3 } else { 1 };
    let none = |_: WorkerId, _: &str| None;
    assert_eq!(
        picker
            .select_with_worker_metrics(
                &[1, 2],
                Some(&active),
                None,
                Some(&none),
                &HostedSelectionRequest::new(0),
            )
            .unwrap(),
        2
    );
}

#[test]
fn rejects_missing_empty_or_unknown_parameters() {
    for yaml in [
        "worker_selection:\n  aggregated:\n    type: dynamo-metric-load\n",
        "worker_selection:\n  aggregated:\n    type: dynamo-metric-load\n    parameters:\n      metric: \"   \"\n",
        "worker_selection:\n  aggregated:\n    type: dynamo-metric-load\n    parameters:\n      metric: m\n      unknown_key: 1\n",
    ] {
        assert!(resolve_yaml(yaml).is_err(), "{yaml}");
    }
}

#[test]
fn active_metric_scales_load_proportionally_across_heterogeneous_workers() {
    let picker = resolve_yaml(
        "worker_selection:\n  aggregated:\n    type: dynamo-metric-load\n    parameters:\n      metric: base_e2e_ms\n      active_metric: service_ms\n",
    )
    .unwrap();
    let metrics = |id: WorkerId, key: &str| match (id, key) {
        (1, "base_e2e_ms") => Some(63),
        (1, "service_ms") => Some(61),
        (2, "base_e2e_ms") => Some(95),
        (2, "service_ms") => Some(21),
        _ => None,
    };
    let active_idle = |_: WorkerId| 0u64;
    assert_eq!(
        picker
            .select_with_worker_metrics(
                &[1, 2],
                Some(&active_idle),
                None,
                Some(&metrics),
                &HostedSelectionRequest::new(0),
            )
            .unwrap(),
        1
    );
    let active_1_1 = |_: WorkerId| 1u64;
    assert_eq!(
        picker
            .select_with_worker_metrics(
                &[1, 2],
                Some(&active_1_1),
                None,
                Some(&metrics),
                &HostedSelectionRequest::new(0),
            )
            .unwrap(),
        2
    );
    let active_1_2 = |id: WorkerId| if id == 1 { 1 } else { 2 };
    assert_eq!(
        picker
            .select_with_worker_metrics(
                &[1, 2],
                Some(&active_1_2),
                None,
                Some(&metrics),
                &HostedSelectionRequest::new(0),
            )
            .unwrap(),
        1
    );
}
