// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{sync::Arc, time::Duration};

use dynamo_lora::{
    LoadEstimator, LoraAllocationConfig, LoraController, LoraInfo, LoraRoutingTable,
    LoraStateTracker,
};
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_runtime::protocols::EndpointId;

use super::{
    LORA_ACTIVE_REQUESTS_GAUGE, LORA_REPLICA_FACTOR_GAUGE, controller_metrics,
    register_lora_allocation_metrics,
};

#[test]
fn allocation_metrics_keep_names_labels_and_shared_registry_handles() {
    let endpoint = format!("lora-registry-{}", uuid::Uuid::new_v4());
    let metrics = controller_metrics();
    let adapter_gauges = [
        &metrics.replica_factor,
        &metrics.is_active,
        &metrics.raw_arrival_count,
        &metrics.estimated_load,
        &metrics.active_requests,
    ];
    let endpoint_gauges = [
        &metrics.churn_loads,
        &metrics.churn_unloads,
        &metrics.overflow_count,
    ];
    for gauge in adapter_gauges {
        gauge.with_label_values(&[&endpoint, "adapter"]).set(1);
    }
    for gauge in endpoint_gauges {
        gauge.with_label_values(&[&endpoint]).set(1);
    }
    let expected = [
        "dynamo_frontend_lora_active_requests",
        "dynamo_frontend_lora_churn_loads_total",
        "dynamo_frontend_lora_churn_unloads_total",
        "dynamo_frontend_lora_estimated_load",
        "dynamo_frontend_lora_is_active",
        "dynamo_frontend_lora_overflow_count",
        "dynamo_frontend_lora_raw_arrival_count",
        "dynamo_frontend_lora_replica_factor",
    ];
    for registry in [
        dynamo_metrics::request::Registry::new(),
        dynamo_metrics::request::Registry::new(),
    ] {
        register_lora_allocation_metrics(&registry).unwrap();
        assert!(register_lora_allocation_metrics(&registry).is_err());
        let families = registry.gather();
        let mut names = Vec::new();
        for family in &families {
            let sample = family
                .get_metric()
                .iter()
                .find(|sample| {
                    sample
                        .get_label()
                        .iter()
                        .any(|label| label.name() == "endpoint" && label.value() == endpoint)
                })
                .unwrap();
            assert_eq!(
                family.get_field_type(),
                prometheus::proto::MetricType::GAUGE
            );
            assert_eq!(sample.get_gauge().value(), 1.0);
            let labels = sample
                .get_label()
                .iter()
                .map(|label| label.name())
                .collect::<Vec<_>>();
            if family.name().contains("churn") || family.name().ends_with("overflow_count") {
                assert_eq!(labels, ["endpoint"]);
            } else {
                assert_eq!(labels, ["endpoint", "lora"]);
            }
            names.push(family.name());
        }
        names.sort_unstable();
        assert_eq!(names, expected);
    }
    for gauge in adapter_gauges {
        gauge.remove_label_values(&[&endpoint, "adapter"]).unwrap();
    }
    for gauge in endpoint_gauges {
        gauge.remove_label_values(&[&endpoint]).unwrap();
    }
}

#[tokio::test(start_paused = true)]
async fn controller_publishes_into_the_frontend_registry_for_its_endpoint() {
    let endpoint = EndpointId {
        namespace: "lora-metrics-test".into(),
        component: "worker".into(),
        name: uuid::Uuid::new_v4().to_string(),
    };
    let tracker = LoraStateTracker::new();
    tracker.handle_mdc_addition(
        WorkerWithDpRank::new(1, 0),
        &LoraInfo {
            name: "adapter".into(),
            max_gpu_lora_count: Some(4),
        },
    );
    let estimator = Arc::new(LoadEstimator::new());
    estimator.increment_load("adapter");
    let registry = dynamo_metrics::request::Registry::new();
    register_lora_allocation_metrics(&registry).unwrap();
    let metrics = controller_metrics();
    let cancel = tokio_util::sync::CancellationToken::new();
    let handle = LoraController::start_for_endpoint_with_metrics(
        endpoint.clone(),
        LoraAllocationConfig::default(),
        LoraRoutingTable::new(),
        tracker,
        estimator,
        cancel.clone(),
        metrics.clone(),
    );
    let endpoint = endpoint.to_string();
    let labels = [endpoint.as_str(), "adapter"];
    tokio::time::timeout(Duration::from_secs(1), async {
        while LORA_REPLICA_FACTOR_GAUGE.with_label_values(&labels).get() == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("controller must publish into the frontend's registered gauge");
    assert_eq!(
        LORA_ACTIVE_REQUESTS_GAUGE.with_label_values(&labels).get(),
        1
    );
    assert_eq!(metrics.replica_factor.with_label_values(&labels).get(), 1);
    assert!(registry.gather().iter().any(|family| {
        family.name() == "dynamo_frontend_lora_replica_factor"
            && family.get_metric().iter().any(|metric| {
                metric
                    .get_label()
                    .iter()
                    .any(|label| label.name() == "endpoint" && label.value() == endpoint)
                    && metric.get_gauge().value() == 1.0
            })
    }));
    cancel.cancel();
    handle.await.unwrap();
    for gauge in [
        &metrics.replica_factor,
        &metrics.is_active,
        &metrics.raw_arrival_count,
        &metrics.estimated_load,
        &metrics.active_requests,
    ] {
        gauge.remove_label_values(&labels).unwrap();
    }
    for gauge in [
        &metrics.churn_loads,
        &metrics.churn_unloads,
        &metrics.overflow_count,
    ] {
        let _ = gauge.remove_label_values(&[endpoint.as_str()]);
    }
}
