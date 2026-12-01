// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::test_fixtures::AGG;

/// The engine options decide where each worker registers. A disaggregated leg
/// that lands on the operator-configured component instead of its role
/// component is invisible to the frontend's prefill router, and no amount of
/// request-level testing would show it.
#[test]
fn engine_options_map_onto_the_worker_registration() {
    let options = |mode: DisaggregationMode| {
        let mut options = TrtllmEngineOptions::new(
            GrpcEndpoint::parse("127.0.0.1:50051", "--grpc-endpoint").unwrap(),
            "model-source".to_string(),
        );
        options.worker.component = "operator-chosen".to_string();
        options.worker.disaggregation_mode = mode;
        options
    };

    let mut aggregated = options(AGG);
    aggregated.worker.default_thinking_mode = Some("disabled".to_string());
    let (_, aggregated) = TrtllmEngine::from_options(aggregated).expect("aggregated is valid");
    assert_eq!(aggregated.component, "operator-chosen");
    assert_eq!(aggregated.disaggregation_mode, AGG);
    assert_eq!(aggregated.model_name, "model-source");
    assert_eq!(
        aggregated.default_thinking_mode.as_deref(),
        Some("disabled")
    );
    assert!(
        aggregated.enable_kv_routing,
        "KV routing wiring is enabled; discovered sources control event publication"
    );

    for (mode, expected) in [
        (DisaggregationMode::Prefill, "prefill"),
        (DisaggregationMode::Decode, "backend"),
    ] {
        let (_, config) =
            TrtllmEngine::from_options(options(mode)).expect("a disaggregated leg is valid");
        assert_eq!(
            config.component,
            mode.discovery_component(),
            "{mode} must register under its own component, not the configured one"
        );
        assert_eq!(config.component, expected);
        assert_eq!(config.disaggregation_mode, mode);
    }

    let encode = options(DisaggregationMode::Encode);
    let mut route_to_encoder = options(AGG);
    route_to_encoder.worker.route_to_encoder = true;
    for (rejected, options) in [
        ("encode mode", encode),
        ("route-to-encoder", route_to_encoder),
    ] {
        assert!(
            TrtllmEngine::from_options(options).is_err(),
            "{rejected} is not supported by this sidecar"
        );
    }
    let mut empty_model_path = options(AGG);
    empty_model_path.model_path = "   ".to_string();
    assert!(
        TrtllmEngine::from_options(empty_model_path).is_err(),
        "an empty model path has nothing to tokenize with"
    );
}

#[test]
fn remote_url_policy_defaults_and_boolean_vocabulary() {
    for value in [
        None,
        Some(""),
        Some("  "),
        Some("1"),
        Some("TRUE"),
        Some(" on "),
        Some("yes"),
    ] {
        assert!(allow_remote_media_urls(value).unwrap(), "{value:?}");
    }
    for value in ["0", "FALSE", " off ", "no"] {
        assert!(!allow_remote_media_urls(Some(value)).unwrap(), "{value}");
    }
    assert!(
        allow_remote_media_urls(Some("invalid"))
            .unwrap_err()
            .to_string()
            .contains("DYN_MM_ALLOW_REMOTE_URLS")
    );
}

/// The flags keep every transport duration at one second or more; typed
/// options get the same guard from `validate()`.
#[test]
fn a_zero_transport_duration_is_rejected() {
    let mut options = TrtllmEngineOptions::new(
        GrpcEndpoint::parse("127.0.0.1:50051", "--grpc-endpoint").unwrap(),
        "model-source".to_string(),
    );
    options.validate().expect("the default transport is valid");
    options.transport.retry_interval = std::time::Duration::ZERO;
    let error = options.validate().unwrap_err();
    assert!(error.to_string().contains("retry_interval"), "{error}");
}
