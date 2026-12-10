// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration tests for HTTP service namespace discovery functionality.
//! These tests verify that the HTTP service correctly filters models based on namespace configuration.

use dynamo_runtime::namespace::{GLOBAL_NAMESPACE, NamespaceFilter, is_global_namespace};
use dynamo_runtime::protocols::EndpointId;

// Helper function to create a test ModelDeploymentCard
fn create_test_endpoint(namespace: &str, component: &str, endpoint_name: &str) -> EndpointId {
    EndpointId {
        namespace: namespace.to_string(),
        component: component.to_string(),
        name: endpoint_name.to_string(),
    }
}

#[test]
fn test_endpoint_id_namespace_extraction() {
    // Test endpoint ID parsing for different namespace formats (dot and slash separators)
    let test_cases = vec![
        ("vllm-agg.frontend.http", "vllm-agg", "frontend", "http"),
        (
            "sglang-prod.backend.generate",
            "sglang-prod",
            "backend",
            "generate",
        ),
        (
            "sglang-prod/backend/generate",
            "sglang-prod",
            "backend",
            "generate",
        ),
        ("global.frontend.http", "global", "frontend", "http"),
        ("dynamo.frontend.http", "dynamo", "frontend", "http"),
        (
            "tensorrt-llm.backend.inference",
            "tensorrt-llm",
            "backend",
            "inference",
        ),
        (
            "test-namespace.component.endpoint",
            "test-namespace",
            "component",
            "endpoint",
        ),
    ];

    for (endpoint_str, expected_namespace, expected_component, expected_name) in test_cases {
        let endpoint: EndpointId = endpoint_str.parse().expect("Failed to parse endpoint");
        assert_eq!(endpoint, EndpointId::from(endpoint_str));

        assert_eq!(endpoint.namespace, expected_namespace);
        assert_eq!(endpoint.component, expected_component);
        assert_eq!(endpoint.name, expected_name);

        // Test namespace classification
        let is_global = is_global_namespace(&endpoint.namespace);
        if expected_namespace == GLOBAL_NAMESPACE {
            assert!(
                is_global,
                "Namespace '{}' should be classified as global",
                expected_namespace
            );
        } else {
            assert!(
                !is_global,
                "Namespace '{}' should not be classified as global",
                expected_namespace
            );
        }
    }
}

#[test]
fn test_model_discovery_scoping_scenarios() {
    let available_models = [
        create_test_endpoint("vllm-agg", "backend", "generate"),
        create_test_endpoint("vllm-agg", "backend", "generate"),
        create_test_endpoint("sglang-prod", "backend", "generate"),
        create_test_endpoint("dynamo", "backend", "generate"),
    ];

    // Scenario 1: Frontend configured for specific namespace should only see models from that namespace
    let filter = NamespaceFilter::from_namespace_and_prefix(Some("vllm-agg"), None);
    let visible_models: Vec<&EndpointId> = available_models
        .iter()
        .filter(|endpoint| filter.matches(&endpoint.namespace))
        .collect();

    assert_eq!(visible_models.len(), 2);
    assert!(visible_models.iter().all(|m| m.namespace == "vllm-agg"));

    // Scenario 2: Frontend configured for global namespace should see all models
    let filter_global = NamespaceFilter::from_namespace_and_prefix(Some(GLOBAL_NAMESPACE), None);
    assert!(filter_global.is_global());
    let visible_models_global: Vec<&EndpointId> = available_models
        .iter()
        .filter(|endpoint| filter_global.matches(&endpoint.namespace))
        .collect();

    assert_eq!(visible_models_global.len(), 4);

    // Scenario 3: Frontend configured for non-existent namespace should see no models
    let filter_none =
        NamespaceFilter::from_namespace_and_prefix(Some("non-existent-namespace"), None);
    let visible_models_none: Vec<&EndpointId> = available_models
        .iter()
        .filter(|endpoint| filter_none.matches(&endpoint.namespace))
        .collect();

    assert_eq!(visible_models_none.len(), 0);
}

#[test]
fn test_namespace_boundary_conditions() {
    let test_models = [
        create_test_endpoint("", "backend", "generate"), // Empty namespace
        create_test_endpoint("dynamo", "backend", "generate"), // Global namespace
        create_test_endpoint("ns-with-special-chars_123", "backend", "generate"),
    ];

    // Empty target namespace is treated as global by NamespaceFilter
    let filter_empty = NamespaceFilter::from_namespace_and_prefix(Some(""), None);
    assert!(filter_empty.is_global());
    let filtered_empty: Vec<&EndpointId> = test_models
        .iter()
        .filter(|model| filter_empty.matches(&model.namespace))
        .collect();
    assert_eq!(filtered_empty.len(), 3);

    // Exact "dynamo" namespace is treated as global by NamespaceFilter
    let filter_global = NamespaceFilter::from_namespace_and_prefix(Some("dynamo"), None);
    assert!(filter_global.is_global());
    let filtered_global: Vec<&EndpointId> = test_models
        .iter()
        .filter(|model| filter_global.matches(&model.namespace))
        .collect();
    assert_eq!(filtered_global.len(), 3);

    // Case sensitivity - "DYNAMO" is not treated as global
    let filter_uppercase = NamespaceFilter::from_namespace_and_prefix(Some("DYNAMO"), None);
    assert!(!filter_uppercase.is_global());
    let filtered_uppercase: Vec<&EndpointId> = test_models
        .iter()
        .filter(|model| filter_uppercase.matches(&model.namespace))
        .collect();
    assert_eq!(filtered_uppercase.len(), 0);
}
