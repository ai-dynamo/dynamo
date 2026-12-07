// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_lora::LoadEstimator;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use std::{sync::Arc, time::Duration};

#[tokio::test(start_paused = true)]
async fn only_legacy_demand_allocates_and_publishes_adapter_metrics() {
    use dynamo_lora::{
        LoraAllocationConfig, LoraController, LoraInfo, LoraRoutingTable, LoraStateTracker,
    };
    use prometheus::core::Collector;

    let legacy = "dyn-lora-legacy-alias";
    let estimator = Arc::new(LoadEstimator::new());
    let runtime = dynamo_lora::policy::RequestPolicy::new(Some(2));
    let registered = dynamo_lora::policy::RequestPolicy::new(None);
    for (policy, name) in [
        (runtime, "runtime"),
        (registered, legacy),
        (runtime, "runtime"),
    ] {
        if policy.tracks_legacy_load() {
            estimator.increment_load(name);
        }
    }
    assert_eq!(
        estimator.get_inflight_counts(),
        std::collections::HashMap::from([(legacy.to_string(), 1)])
    );
    assert_eq!(
        estimator.get_raw_arrival_counts(),
        std::collections::HashMap::from([(legacy.to_string(), 1)])
    );

    let tracker = LoraStateTracker::new();
    tracker.handle_mdc_addition(
        WorkerWithDpRank::new(1, 0),
        &LoraInfo {
            name: legacy.into(),
            max_gpu_lora_count: Some(1),
        },
    );
    let routes = LoraRoutingTable::new();
    let metrics = dynamo_lora::metrics::ControllerMetrics::default();
    let cancel = tokio_util::sync::CancellationToken::new();
    let controller = LoraController::start_for_endpoint_with_metrics(
        dynamo_router_protocol::endpoint::EndpointId::from("test.accounting.generate"),
        LoraAllocationConfig::default(),
        routes.clone(),
        tracker,
        estimator.clone(),
        cancel.clone(),
        metrics.clone(),
    );
    tokio::time::timeout(Duration::from_secs(1), async {
        while routes.is_empty() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("controller must allocate the legacy adapter");
    cancel.cancel();
    controller.await.unwrap();
    assert_eq!(routes.list_loras(), vec![legacy.to_string()]);
    assert_eq!(routes.get_config(legacy).unwrap().replica_factor, 1);
    for gauge in [
        &metrics.replica_factor,
        &metrics.is_active,
        &metrics.raw_arrival_count,
        &metrics.estimated_load,
        &metrics.active_requests,
    ] {
        let names = gauge
            .collect()
            .iter()
            .flat_map(|family| family.get_metric())
            .flat_map(|metric| metric.get_label())
            .filter(|label| label.name() == "lora")
            .map(|label| label.value().to_string())
            .collect::<Vec<_>>();
        assert_eq!(names, vec![legacy.to_string()]);
    }
    estimator.decrement_load(legacy);
    assert!(estimator.get_inflight_counts().is_empty());
}
