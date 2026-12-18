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

    let (_, encode) = TrtllmEngine::from_options(options(DisaggregationMode::Encode)).unwrap();
    assert_eq!(encode.component, "encode");
    assert!(!encode.enable_kv_routing);
    for mode in [AGG, DisaggregationMode::Prefill] {
        let mut configured = options(mode);
        configured.worker.route_to_encoder = true;
        let (_, config) = TrtllmEngine::from_options(configured).unwrap();
        assert!(config.route_to_encoder);
    }
    for mode in [DisaggregationMode::Encode, DisaggregationMode::Decode] {
        let mut configured = options(mode);
        configured.worker.route_to_encoder = true;
        assert!(TrtllmEngine::from_options(configured).is_err());
    }
    let mut epd_decode = options(DisaggregationMode::Decode);
    epd_decode.epd_decode = true;
    let (_, config) = TrtllmEngine::from_options(epd_decode).unwrap();
    // It must not advertise an Encode peer or encoder results.
    assert!(!config.route_to_encoder);
    for mode in [AGG, DisaggregationMode::Prefill, DisaggregationMode::Encode] {
        let mut configured = options(mode);
        configured.epd_decode = true;
        assert!(TrtllmEngine::from_options(configured).is_err(), "{mode}");
    }
    let mut empty_model_path = options(AGG);
    empty_model_path.model_path = "   ".to_string();
    assert!(
        TrtllmEngine::from_options(empty_model_path).is_err(),
        "an empty model path has nothing to tokenize with"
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
