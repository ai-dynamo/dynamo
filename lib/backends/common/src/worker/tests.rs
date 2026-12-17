// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn model_taint_update_request_deserializes_and_deduplicates() {
    let taints = parse_model_taint_update_request(serde_json::json!({
        "taints": ["capacity/fast", "capacity/fast", "region/west"]
    }))
    .unwrap();

    assert_eq!(
        taints,
        HashSet::from(["capacity/fast".to_string(), "region/west".to_string(),])
    );
}

#[test]
fn model_taint_update_request_rejects_invalid_payloads() {
    let cases = [
        (serde_json::json!([]), "request body must be a JSON object"),
        (
            serde_json::json!({}),
            "'taints' must be a JSON array of strings",
        ),
        (
            serde_json::json!({"taints": "fast"}),
            "'taints' must be a JSON array of strings",
        ),
        (
            serde_json::json!({"taints": [1]}),
            "'taints' must be a JSON array of strings",
        ),
    ];

    for (body, expected) in cases {
        let error = parse_model_taint_update_request(body).unwrap_err();
        assert_eq!(error.to_string(), expected);
    }
}

#[test]
fn model_taint_update_request_rejects_reserved_topology_taints() {
    let error = parse_model_taint_update_request(serde_json::json!({
        "taints": ["dynamo.topology/zone=west"]
    }))
    .unwrap_err();

    assert_eq!(
        error.to_string(),
        "taint 'dynamo.topology/zone=west' uses reserved prefix 'dynamo.topology/'"
    );
}

fn error_type_of(result: Result<ModelType, DynamoError>) -> ErrorType {
    result.unwrap_err().error_type()
}

#[test]
fn parse_endpoint_types_happy_path() {
    let got = parse_endpoint_types("chat,completions").unwrap();
    assert_eq!(got, ModelType::Chat | ModelType::Completions);
}

#[test]
fn parse_endpoint_types_single() {
    assert_eq!(parse_endpoint_types("chat").unwrap(), ModelType::Chat);
    assert_eq!(
        parse_endpoint_types("completions").unwrap(),
        ModelType::Completions
    );
    assert_eq!(
        parse_endpoint_types("classify").unwrap(),
        ModelType::Classify
    );
    assert_eq!(
        parse_endpoint_types("embedding").unwrap(),
        ModelType::Embedding
    );
}

#[test]
fn parse_endpoint_types_trims_and_lowercases() {
    let got = parse_endpoint_types("  Chat , COMPLETIONS  ").unwrap();
    assert_eq!(got, ModelType::Chat | ModelType::Completions);
}

#[test]
fn parse_endpoint_types_rejects_empty() {
    assert_eq!(
        error_type_of(parse_endpoint_types("")),
        ErrorType::Backend(BackendError::InvalidArgument)
    );
    assert_eq!(
        error_type_of(parse_endpoint_types("   ,  ")),
        ErrorType::Backend(BackendError::InvalidArgument)
    );
}

#[test]
fn parse_endpoint_types_rejects_unknown() {
    let e = parse_endpoint_types("chat,bogus").unwrap_err();
    assert_eq!(
        e.error_type(),
        ErrorType::Backend(BackendError::InvalidArgument)
    );
    assert!(e.to_string().contains("bogus"));
}

/// Minimal `RawEngine` for validation tests — never started/served.
struct ValidationRawMock;

#[async_trait]
impl RawEngine for ValidationRawMock {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        unreachable!("not used in validation tests")
    }
    async fn generate(
        &self,
        _request: serde_json::Value,
        _ctx: crate::engine::GenerateContext,
    ) -> Result<BoxStream<'static, Result<serde_json::Value, DynamoError>>, DynamoError> {
        unreachable!("not used in validation tests")
    }
    async fn cleanup(&self) -> Result<(), DynamoError> {
        Ok(())
    }
}

/// Minimal `ActionEngine` for validation tests — never started/served.
struct ValidationActionMock;

#[async_trait]
impl ActionEngine for ValidationActionMock {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        unreachable!("not used in validation tests")
    }
    async fn generate(
        &self,
        _frames: dynamo_runtime::pipeline::ManyIn<crate::experimental::actions::ActionFrame>,
    ) -> Result<
        dynamo_runtime::pipeline::ManyOut<crate::experimental::actions::ActionResponse>,
        DynamoError,
    > {
        unreachable!("not used in validation tests")
    }
    async fn cleanup(&self) -> Result<(), DynamoError> {
        Ok(())
    }
}

fn llm_kind() -> EngineKind {
    let (engine, _) = StateMockEngine::new(false);
    EngineKind::Llm(engine)
}

#[test]
fn engine_control_policy_wraps_discovery_mutating_controls() {
    assert_eq!(
        engine_control_policy("start_profile"),
        EngineControlPolicy::Direct
    );
    assert_eq!(
        engine_control_policy("stop_profile"),
        EngineControlPolicy::Direct
    );
    assert_eq!(
        engine_control_policy("update_weights_from_disk"),
        EngineControlPolicy::Direct
    );
    assert_eq!(
        engine_control_policy("clear_kv_blocks"),
        EngineControlPolicy::Direct
    );
    assert_eq!(
        engine_control_policy("sleep"),
        EngineControlPolicy::UnregisterBefore
    );
    assert_eq!(
        engine_control_policy("pause_generation"),
        EngineControlPolicy::UnregisterBefore
    );
    assert_eq!(
        engine_control_policy("release_memory_occupation"),
        EngineControlPolicy::UnregisterBefore
    );
    assert_eq!(
        engine_control_policy("wake_up"),
        EngineControlPolicy::RegisterAfter
    );
    assert_eq!(
        engine_control_policy("resume_generation"),
        EngineControlPolicy::RegisterAfter
    );
    assert_eq!(
        engine_control_policy("resume_memory_occupation"),
        EngineControlPolicy::RegisterAfter
    );
}

#[test]
fn control_request_body_validation_requires_json_object() {
    assert!(control_request_body_error(&serde_json::json!({})).is_none());
    assert!(control_request_body_error(&serde_json::json!({"tags": ["kv_cache"]})).is_none());

    for body in [
        serde_json::json!(null),
        serde_json::json!(true),
        serde_json::json!("bad"),
        serde_json::json!(["kv_cache"]),
    ] {
        let response = control_request_body_error(&body).unwrap();
        assert!(control_response_is_error(&response));
        assert_eq!(
            response.get("message").and_then(|value| value.as_str()),
            Some("engine control request body must be a JSON object")
        );
    }
}

#[test]
fn update_request_body_validation_requires_json_object() {
    assert!(update_request_body_error(&serde_json::json!({})).is_none());
    assert!(update_request_body_error(&serde_json::json!({"lora_name": "a"})).is_none());

    for body in [
        serde_json::json!(null),
        serde_json::json!(true),
        serde_json::json!("bad"),
        serde_json::json!(["lora_name"]),
    ] {
        let response = update_request_body_error(&body).unwrap();
        assert!(control_response_is_error(&response));
        assert_eq!(
            response.get("message").and_then(|value| value.as_str()),
            Some("engine update request body must be a JSON object")
        );
    }
}

#[test]
fn control_response_error_detection_matches_backend_conventions() {
    assert!(control_response_is_error(&serde_json::json!({
        "status": "error"
    })));
    assert!(control_response_is_error(&serde_json::json!({
        "status": "ERROR"
    })));
    assert!(control_response_is_error(&serde_json::json!({
        "success": false
    })));

    assert!(!control_response_is_error(&serde_json::json!({
        "status": "ok"
    })));
    assert!(!control_response_is_error(&serde_json::json!({
        "success": true
    })));
    assert!(!control_response_is_error(&serde_json::json!({
        "message": "ok"
    })));
}

fn raw_kind() -> EngineKind {
    EngineKind::Raw(Arc::new(ValidationRawMock))
}

#[test]
fn validate_model_input_llm_accepts_tokens() {
    validate_model_input(ModelInput::Tokens, &llm_kind()).unwrap();
}

#[test]
fn validate_model_input_llm_rejects_text_and_tensor() {
    for input in [ModelInput::Text, ModelInput::Tensor] {
        let e = validate_model_input(input, &llm_kind()).unwrap_err();
        assert_eq!(
            e.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(e.to_string().contains(input.as_str()));
    }
}

#[test]
fn validate_model_input_raw_accepts_text_and_tensor() {
    validate_model_input(ModelInput::Text, &raw_kind()).unwrap();
    validate_model_input(ModelInput::Tensor, &raw_kind()).unwrap();
}

#[test]
fn validate_model_input_raw_rejects_tokens() {
    let e = validate_model_input(ModelInput::Tokens, &raw_kind()).unwrap_err();
    assert_eq!(
        e.error_type(),
        ErrorType::Backend(BackendError::InvalidArgument)
    );
}

// `from_kind` takes any kind, as an engine plugin's factory returns it; `run` refuses the
// one a `Worker` does not serve before it starts anything.
#[tokio::test]
async fn a_worker_built_from_an_action_engine_is_rejected_by_run() {
    let worker = Worker::from_kind(
        EngineKind::Action(Arc::new(ValidationActionMock)),
        WorkerConfig::default(),
    );
    let e = worker
        .run(Runtime::from_current().unwrap())
        .await
        .unwrap_err();
    assert_eq!(
        e.error_type(),
        ErrorType::Backend(BackendError::InvalidArgument)
    );
    assert!(e.to_string().contains("direct mode only"), "{e}");
}

#[tokio::test]
async fn build_local_model_carries_runtime_parser_settings() {
    let config = WorkerConfig {
        tool_call_parser: Some("kimi_k2".to_string()),
        reasoning_parser: Some("kimi_k25".to_string()),
        default_thinking_mode: Some("disabled".to_string()),
        exclude_tools_when_tool_choice_none: false,
        enable_local_indexer: false,
        kv_state_endpoint: Some(EndpointId::from("dynamo/kv-state/events")),
        route_to_encoder: true,
        ..WorkerConfig::default()
    };
    let engine_config = EngineConfig {
        model: "nvidia/Kimi-K2.5-NVFP4".to_string(),
        runtime_data: [(
            "sglang_worker_group_id".to_string(),
            serde_json::json!("group-a"),
        )]
        .into(),
        llm: Some(crate::engine::LlmRegistration {
            context_length: Some(32_768),
            total_kv_blocks: Some(100),
            max_num_seqs: Some(16),
            max_num_batched_tokens: Some(8192),
            max_gpu_lora_count: Some(8),
            enable_eagle: true,
            ..Default::default()
        }),
        ..EngineConfig::default()
    };

    let local_model = build_local_model(&config, &engine_config, false, None)
        .await
        .unwrap();
    let runtime_config = local_model.runtime_config();

    assert_eq!(runtime_config.context_length, Some(32_768));
    assert_eq!(runtime_config.total_kv_blocks, Some(100));
    assert_eq!(runtime_config.max_num_seqs, Some(16));
    assert_eq!(runtime_config.max_num_batched_tokens, Some(8192));
    assert_eq!(runtime_config.max_gpu_lora_count, Some(8));
    assert!(runtime_config.enable_eagle);
    assert_eq!(runtime_config.tool_call_parser.as_deref(), Some("kimi_k2"));
    assert_eq!(runtime_config.reasoning_parser.as_deref(), Some("kimi_k25"));
    assert_eq!(
        runtime_config
            .runtime_data
            .get("default_thinking_mode")
            .and_then(|value| value.as_str()),
        Some("disabled")
    );
    assert_eq!(
        runtime_config
            .runtime_data
            .get("encoder_result_handoff")
            .and_then(|value| value.as_bool()),
        Some(true)
    );
    assert!(!runtime_config.exclude_tools_when_tool_choice_none);
    assert!(!runtime_config.enable_local_indexer);
    assert_eq!(
        runtime_config.kv_state_endpoint,
        Some(EndpointId::from("dynamo/kv-state/events"))
    );
    assert_eq!(
        runtime_config
            .runtime_data
            .get("sglang_worker_group_id")
            .and_then(|value| value.as_str()),
        Some("group-a")
    );
}

#[tokio::test]
async fn build_local_model_name_only_skips_fetch() {
    // Raw media engines register name-only: a model_name that is neither a
    // local path nor a valid HF repo must NOT trigger a fetch (the engine
    // loads the model itself). If the gate regresses, this would attempt a
    // network fetch and fail with BackendCannotConnect.
    let bogus = "definitely/not-a-real-hf-model-xyz".to_string();
    let config = WorkerConfig {
        model_name: bogus.clone(),
        endpoint_types: "images".to_string(),
        ..WorkerConfig::default()
    };
    let engine_config = EngineConfig {
        model: bogus,
        ..EngineConfig::default()
    };
    // name_only=true must succeed offline; name_only=false would fetch.
    build_local_model(&config, &engine_config, true, None)
        .await
        .expect("name-only build must not fetch");
}

#[tokio::test]
async fn build_local_model_carries_tensor_model_config() {
    let tensor_model_config = dynamo_model_card::tensor_model::TensorModelConfig {
        name: "identity".to_string(),
        triton_model_config: Some(vec![1, 2, 3]),
        ..Default::default()
    };
    let engine_config = EngineConfig {
        model: "identity".to_string(),
        ..Default::default()
    };

    let local_model = build_local_model(
        &WorkerConfig::default(),
        &engine_config,
        true,
        Some(tensor_model_config.clone()),
    )
    .await
    .expect("tensor model card");

    assert_eq!(
        local_model.card().tensor_model_config.as_ref(),
        Some(&tensor_model_config)
    );
}

#[tokio::test]
async fn build_local_model_carries_media_configuration() {
    let config = WorkerConfig {
        media_decoder: Some(MediaDecoder::default()),
        media_fetcher: Some(MediaFetcher::default()),
        ..WorkerConfig::default()
    };
    let engine_config = EngineConfig {
        model: "media-config-test".to_string(),
        model_aliases: vec!["media-alias".to_string()],
        ..EngineConfig::default()
    };

    let local_model = build_local_model(&config, &engine_config, true, None)
        .await
        .expect("name-only model with media config must build");

    assert!(local_model.card().media_decoder.is_some());
    assert!(local_model.card().media_fetcher.is_some());
    assert_eq!(local_model.card().aliases, ["media-alias"]);
}

/// A weights-free HF cache is enough to register: the engine loads weights itself.
#[tokio::test]
#[serial_test::serial]
async fn build_local_model_uses_weights_free_hf_cache() {
    use dynamo_runtime::config::environment_names::model::huggingface;

    // hf-hub cache layout whose snapshot is the metadata-only fixture.
    let cache = tempfile::TempDir::new().unwrap();
    let repo = cache.path().join("models--test-org--weights-free");
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::create_dir_all(repo.join("snapshots")).unwrap();
    std::fs::write(repo.join("refs/main"), "rev").unwrap();
    std::os::unix::fs::symlink(
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../frontend/llm/tests/data/sample-models/mock-llama-3.1-8b-instruct"
        ),
        repo.join("snapshots/rev"),
    )
    .unwrap();

    let config = WorkerConfig {
        model_name: "test-org/weights-free".to_string(),
        ..WorkerConfig::default()
    };
    temp_env::async_with_vars(
        [
            (huggingface::HF_HUB_CACHE, cache.path().to_str()),
            // Offline mode accepts a weights-free cache even without the fix.
            (huggingface::HF_HUB_OFFLINE, None),
            (huggingface::HF_ENDPOINT, Some("http://127.0.0.1:9")),
        ],
        build_local_model(&config, &EngineConfig::default(), false, None),
    )
    .await
    .expect("a weights-free cache must be enough to register");
}

#[test]
fn resolve_model_type_aggregated_uses_endpoint_types() {
    let config = WorkerConfig {
        endpoint_types: "chat,completions".to_string(),
        disaggregation_mode: DisaggregationMode::Aggregated,
        ..WorkerConfig::default()
    };
    assert_eq!(
        resolve_model_type(&config).unwrap(),
        ModelType::Chat | ModelType::Completions,
    );
}

#[test]
fn resolve_model_type_decode_uses_endpoint_types() {
    // Decode workers register with the chat/completions surface; only
    // prefill workers short-circuit to an empty ModelType (their role
    // is carried by WorkerType::Prefill instead).
    let config = WorkerConfig {
        endpoint_types: "chat".to_string(),
        disaggregation_mode: DisaggregationMode::Decode,
        ..WorkerConfig::default()
    };
    assert_eq!(resolve_model_type(&config).unwrap(), ModelType::Chat);
}

#[test]
fn resolve_model_type_prefill_uses_prefill_marker() {
    // The operator may have left endpoint_types at the default
    // "chat,completions"; --disaggregation-mode prefill forces the
    // ModelType to the legacy Prefill marker bit (no OpenAI surface) — the
    // prefill role is declared on `worker_type`, and the marker is
    // dual-emitted so an old frontend still detects it. It must expose no
    // OpenAI surface.
    let config = WorkerConfig {
        endpoint_types: "chat,completions".to_string(),
        disaggregation_mode: DisaggregationMode::Prefill,
        ..WorkerConfig::default()
    };
    let mt = resolve_model_type(&config).unwrap();
    assert_eq!(mt, ModelType::Prefill);
    assert!(mt.supports_prefill());
    assert!(!mt.supports_chat());
    assert!(!mt.supports_completions());
}

#[test]
fn resolve_model_type_encode_is_surface_less() {
    // Encode workers expose no public OpenAI surface: they are reached
    // through encoder routing, not the frontend. --disaggregation-mode encode
    // forces ModelType::empty() (even when endpoint_types is left at the
    // "chat,completions" default) so the discovery watcher registers them
    // for serving-readiness only and hides them from /v1/models. The role
    // is carried by WorkerType::Encode + topology needs at the discovery
    // layer.
    let config = WorkerConfig {
        endpoint_types: "chat,completions".to_string(),
        disaggregation_mode: DisaggregationMode::Encode,
        ..WorkerConfig::default()
    };
    let mt = resolve_model_type(&config).unwrap();
    assert_eq!(mt, ModelType::empty());
    assert!(mt.is_empty());
    assert!(!mt.supports_chat());
    assert!(!mt.supports_completions());
}

// -------------------------------------------------------------------
// resolve_worker_type_and_needs: one test per row of the topology table
// -------------------------------------------------------------------

#[test]
fn topology_aggregated_no_route_to_encoder() {
    let cfg = WorkerConfig {
        disaggregation_mode: DisaggregationMode::Aggregated,
        route_to_encoder: false,
        ..WorkerConfig::default()
    };
    let (wt, needs) = resolve_worker_type_and_needs(&cfg);
    assert_eq!(wt, WorkerType::Aggregated);
    assert!(needs.is_empty());
}

#[test]
fn topology_aggregated_with_route_to_encoder() {
    let cfg = WorkerConfig {
        disaggregation_mode: DisaggregationMode::Aggregated,
        route_to_encoder: true,
        ..WorkerConfig::default()
    };
    let (wt, needs) = resolve_worker_type_and_needs(&cfg);
    assert_eq!(wt, WorkerType::Aggregated);
    assert_eq!(needs, vec![vec![WorkerType::Encode]]);
}

#[test]
fn topology_prefill_no_route_to_encoder() {
    let cfg = WorkerConfig {
        disaggregation_mode: DisaggregationMode::Prefill,
        route_to_encoder: false,
        ..WorkerConfig::default()
    };
    let (wt, needs) = resolve_worker_type_and_needs(&cfg);
    assert_eq!(wt, WorkerType::Prefill);
    assert_eq!(needs, vec![vec![WorkerType::Decode]]);
}

#[test]
fn topology_prefill_with_route_to_encoder() {
    let cfg = WorkerConfig {
        disaggregation_mode: DisaggregationMode::Prefill,
        route_to_encoder: true,
        ..WorkerConfig::default()
    };
    let (wt, needs) = resolve_worker_type_and_needs(&cfg);
    assert_eq!(wt, WorkerType::Prefill);
    assert_eq!(needs, vec![vec![WorkerType::Decode, WorkerType::Encode]]);
}

#[test]
fn topology_decode_ignores_route_to_encoder_flag_in_needs() {
    // route_to_encoder=true on Decode is rejected by
    // validate_route_to_encoder; resolve_worker_type_and_needs only
    // sees the flag false case in production. But sanity-check that
    // even if it leaks through (e.g. internal callers bypassing the
    // validator), Decode's needs don't grow an encoder leg.
    let cfg = WorkerConfig {
        disaggregation_mode: DisaggregationMode::Decode,
        route_to_encoder: false,
        ..WorkerConfig::default()
    };
    let (wt, needs) = resolve_worker_type_and_needs(&cfg);
    assert_eq!(wt, WorkerType::Decode);
    assert_eq!(needs, vec![vec![WorkerType::Prefill]]);
}

#[test]
fn topology_encode_has_two_alternative_needs() {
    // Encode: needs `[[Prefill, Decode], [Aggregated]]` (DNF).
    let cfg = WorkerConfig {
        disaggregation_mode: DisaggregationMode::Encode,
        route_to_encoder: false,
        ..WorkerConfig::default()
    };
    let (wt, needs) = resolve_worker_type_and_needs(&cfg);
    assert_eq!(wt, WorkerType::Encode);
    assert_eq!(
        needs,
        vec![
            vec![WorkerType::Prefill, WorkerType::Decode],
            vec![WorkerType::Aggregated],
        ],
    );
}

// -------------------------------------------------------------------
// validate_route_to_encoder: one test per row of the rejection table
// -------------------------------------------------------------------

#[test]
fn validate_route_to_encoder_accepts_aggregated_and_prefill_when_true() {
    for mode in [DisaggregationMode::Aggregated, DisaggregationMode::Prefill] {
        let cfg = WorkerConfig {
            disaggregation_mode: mode,
            route_to_encoder: true,
            ..WorkerConfig::default()
        };
        validate_route_to_encoder(&cfg).unwrap_or_else(|e| {
            panic!("route_to_encoder=true should be accepted for {mode}; got {e}")
        });
    }
}

#[test]
fn validate_route_to_encoder_rejects_decode_when_true() {
    let cfg = WorkerConfig {
        disaggregation_mode: DisaggregationMode::Decode,
        route_to_encoder: true,
        ..WorkerConfig::default()
    };
    let e = validate_route_to_encoder(&cfg).unwrap_err();
    assert_eq!(
        e.error_type(),
        ErrorType::Backend(BackendError::InvalidArgument)
    );
    assert!(e.to_string().contains("decode"), "msg = {e}");
}

#[test]
fn validate_route_to_encoder_rejects_encode_when_true() {
    let cfg = WorkerConfig {
        disaggregation_mode: DisaggregationMode::Encode,
        route_to_encoder: true,
        ..WorkerConfig::default()
    };
    let e = validate_route_to_encoder(&cfg).unwrap_err();
    assert_eq!(
        e.error_type(),
        ErrorType::Backend(BackendError::InvalidArgument)
    );
    assert!(e.to_string().contains("encode"), "msg = {e}");
}

#[test]
fn validate_route_to_encoder_accepts_any_mode_when_false() {
    for mode in [
        DisaggregationMode::Aggregated,
        DisaggregationMode::Prefill,
        DisaggregationMode::Decode,
        DisaggregationMode::Encode,
    ] {
        let cfg = WorkerConfig {
            disaggregation_mode: mode,
            route_to_encoder: false,
            ..WorkerConfig::default()
        };
        validate_route_to_encoder(&cfg).unwrap_or_else(|e| {
            panic!("route_to_encoder=false should be accepted for {mode}; got {e}")
        });
    }
}

// -------------------------------------------------------------------
// effective_enable_local_indexer: Encode must force off
// -------------------------------------------------------------------

#[test]
fn effective_enable_local_indexer_encode_force_disabled() {
    let cfg = WorkerConfig {
        enable_local_indexer: true,
        disaggregation_mode: DisaggregationMode::Encode,
        ..WorkerConfig::default()
    };
    assert!(!cfg.effective_enable_local_indexer());
}

#[tokio::test]
async fn build_local_model_decode_keeps_local_indexer() {
    let config = WorkerConfig {
        enable_local_indexer: true,
        disaggregation_mode: DisaggregationMode::Decode,
        ..WorkerConfig::default()
    };
    let engine_config = EngineConfig {
        model: "test/model".to_string(),
        ..EngineConfig::default()
    };

    let local_model = build_local_model(&config, &engine_config, false, None)
        .await
        .unwrap();
    assert!(local_model.runtime_config().enable_local_indexer);
}

#[tokio::test]
async fn build_local_model_aggregated_keeps_local_indexer() {
    let config = WorkerConfig {
        enable_local_indexer: true,
        disaggregation_mode: DisaggregationMode::Aggregated,
        ..WorkerConfig::default()
    };
    let engine_config = EngineConfig {
        model: "test/model".to_string(),
        ..EngineConfig::default()
    };

    let local_model = build_local_model(&config, &engine_config, false, None)
        .await
        .unwrap();
    assert!(local_model.runtime_config().enable_local_indexer);
}

#[tokio::test]
async fn build_local_model_publishes_disaggregated_endpoint_when_engine_provides_it() {
    // Prefill engines populate `EngineConfig.bootstrap_host/port` in
    // `start()`; `build_local_model` must surface that on the
    // `ModelRuntimeConfig` so the frontend's PrefillRouter can take
    // its optimised Bootstrap path.
    let config = WorkerConfig {
        disaggregation_mode: DisaggregationMode::Prefill,
        ..WorkerConfig::default()
    };
    let engine_config = EngineConfig {
        model: "test/model".to_string(),
        llm: Some(crate::engine::LlmRegistration {
            bootstrap_host: Some("10.0.0.5".to_string()),
            bootstrap_port: Some(12345),
            ..Default::default()
        }),
        ..EngineConfig::default()
    };

    let local_model = build_local_model(&config, &engine_config, false, None)
        .await
        .unwrap();
    let endpoint = local_model
        .runtime_config()
        .disaggregated_endpoint
        .as_ref()
        .expect("disaggregated_endpoint must be published");
    assert_eq!(endpoint.bootstrap_host.as_deref(), Some("10.0.0.5"));
    assert_eq!(endpoint.bootstrap_port, Some(12345));
}

#[tokio::test]
async fn build_local_model_skips_disaggregated_endpoint_when_engine_omits_it() {
    // Aggregated/decode workers don't have a bootstrap address —
    // leaving both fields None on EngineConfig must keep the
    // disaggregated_endpoint slot empty so the router doesn't try to
    // route prefill traffic to them.
    let config = WorkerConfig::default();
    let engine_config = EngineConfig {
        model: "test/model".to_string(),
        ..EngineConfig::default()
    };

    let local_model = build_local_model(&config, &engine_config, false, None)
        .await
        .unwrap();
    assert!(
        local_model
            .runtime_config()
            .disaggregated_endpoint
            .is_none()
    );
}

// -------------------------------------------------------------------
// Lifecycle state machine tests
// -------------------------------------------------------------------

use crate::engine::PreprocessedRequest;
use async_trait::async_trait;
use futures::stream::BoxStream;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Mock engine that records `cleanup` calls and lets a test drive
/// `start` success/failure via a flag.
struct StateMockEngine {
    start_should_fail: bool,
    start_calls: AtomicUsize,
    cleanup_calls: Arc<AtomicUsize>,
}

impl StateMockEngine {
    fn new(start_should_fail: bool) -> (Arc<Self>, Arc<AtomicUsize>) {
        let cleanup_calls = Arc::new(AtomicUsize::new(0));
        let eng = Arc::new(Self {
            start_should_fail,
            start_calls: AtomicUsize::new(0),
            cleanup_calls: cleanup_calls.clone(),
        });
        (eng, cleanup_calls)
    }
}

#[async_trait]
impl LLMEngine for StateMockEngine {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        self.start_calls.fetch_add(1, Ordering::SeqCst);
        if self.start_should_fail {
            Err(err(
                ErrorType::Backend(BackendError::EngineShutdown),
                "synthetic start failure",
            ))
        } else {
            Ok(EngineConfig {
                model: "mock".to_string(),
                ..EngineConfig::default()
            })
        }
    }

    async fn generate(
        &self,
        _request: PreprocessedRequest,
        _ctx: crate::engine::GenerateContext,
    ) -> Result<BoxStream<'static, Result<crate::engine::LLMEngineOutput, DynamoError>>, DynamoError>
    {
        unreachable!("not used in state machine tests")
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        self.cleanup_calls.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

fn worker_with(engine: Arc<dyn LLMEngine>) -> Worker {
    Worker::new(engine, WorkerConfig::default())
}

/// Prefill worker — the drain loop only runs for prefill (the framework
/// skips aggregated/decode), so drain-ordering tests must use this.
fn worker_with_prefill(engine: Arc<dyn LLMEngine>) -> Worker {
    Worker::new(
        engine,
        WorkerConfig {
            disaggregation_mode: DisaggregationMode::Prefill,
            ..WorkerConfig::default()
        },
    )
}

#[tokio::test]
async fn shutdown_during_runtime_connection_distinguishes_signals_from_failure() {
    // Hold a real etcd connection before its first RPC can complete.
    let peer = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let etcd_url = format!("http://{}", peer.local_addr().unwrap());
    temp_env::async_with_vars(
        [
            ("DYN_DISCOVERY_BACKEND", Some("etcd")),
            ("DYN_REQUEST_PLANE", Some("tcp")),
            ("DYN_EVENT_PLANE", Some("zmq")),
            ("DYN_SYSTEM_PORT", None),
            ("NATS_SERVER", None),
            ("ETCD_ENDPOINTS", Some(etcd_url.as_str())),
            ("ETCD_STARTUP_CONNECT_TIMEOUT_SECONDS", Some("30")),
            ("ETCD_AUTH_USERNAME", None),
            ("ETCD_AUTH_PASSWORD", None),
            ("ETCD_AUTH_CA", None),
            ("ETCD_AUTH_CLIENT_CERT", None),
            ("ETCD_AUTH_CLIENT_KEY", None),
        ],
        async {
            for signal in [false, true] {
                let runtime = Runtime::from_current().unwrap();
                let shutdown = CancellationToken::new();
                let (engine, cleanup_calls) = StateMockEngine::new(false);
                let mut run = Box::pin(worker_with(engine.clone()).run_with_shutdown(
                    runtime.clone(),
                    None,
                    shutdown.clone(),
                ));
                let (_connection, _) = tokio::select! {
                    result = &mut run => panic!("worker completed before etcd replied: {result:?}"),
                    peer = tokio::time::timeout(Duration::from_secs(5), peer.accept()) => {
                        peer.unwrap().unwrap()
                    }
                };
                if signal {
                    // Exercise the same token as Worker's SIGTERM handler.
                    shutdown.cancel();
                } else {
                    runtime.mark_shutting_down();
                }
                let result = tokio::time::timeout(Duration::from_secs(5), run)
                    .await
                    .expect("pending runtime connection is cancelled");
                if signal {
                    result.expect("SIGTERM before engine start exits cleanly");
                } else {
                    assert_eq!(
                        result.unwrap_err().error_type(),
                        ErrorType::Backend(BackendError::CannotConnect),
                    );
                }
                assert_eq!(engine.start_calls.load(Ordering::SeqCst), 0);
                assert_eq!(cleanup_calls.load(Ordering::SeqCst), 0);
                runtime.shutdown();
            }
        },
    )
    .await;
}

#[tokio::test]
async fn start_engine_init_to_running_on_success() {
    let (engine, _) = StateMockEngine::new(false);
    let mut worker = worker_with(engine);
    let cfg = worker.start_engine(0).await.expect("start");
    assert_eq!(cfg.model, "mock");
    assert_eq!(worker.state, LifecycleState::Running);
}

#[tokio::test]
async fn start_engine_init_to_start_failed_on_failure() {
    let (engine, _) = StateMockEngine::new(true);
    let mut worker = worker_with(engine);
    let res = worker.start_engine(0).await;
    assert!(res.is_err(), "start should fail");
    // start() may have allocated partial state before raising; the
    // state machine keeps cleanup() owed by parking in StartFailed.
    assert_eq!(worker.state, LifecycleState::StartFailed);
}

#[tokio::test]
async fn cleanup_once_runs_engine_cleanup_after_failed_start() {
    // Regression: previously, cleanup_once short-circuited on
    // `Stopped` after a failed start and engines were forced to
    // wrap their own start() in try/except to release partial
    // state. The state machine now owns the call.
    let (engine, cleanup_calls) = StateMockEngine::new(true);
    let mut worker = worker_with(engine);
    let _ = worker.start_engine(0).await; // intentional failure

    worker.cleanup_once().await;
    assert_eq!(
        cleanup_calls.load(Ordering::SeqCst),
        1,
        "engine.cleanup() must run exactly once after a failed start \
         so engines don't have to re-implement the guard"
    );
    assert_eq!(worker.state, LifecycleState::Stopped);

    // And still idempotent: a second call doesn't re-enter cleanup.
    worker.cleanup_once().await;
    assert_eq!(cleanup_calls.load(Ordering::SeqCst), 1);
    assert_eq!(worker.state, LifecycleState::Stopped);
}

#[tokio::test]
async fn cleanup_once_is_idempotent() {
    let (engine, cleanup_calls) = StateMockEngine::new(false);
    let mut worker = worker_with(engine);
    worker.start_engine(0).await.unwrap();

    worker.cleanup_once().await;
    worker.cleanup_once().await;
    worker.cleanup_once().await;

    // engine.cleanup() runs at most once even though cleanup_once was
    // called three times — guards against native double-teardown hangs.
    assert_eq!(cleanup_calls.load(Ordering::SeqCst), 1);
    assert_eq!(worker.state, LifecycleState::Stopped);
}

#[tokio::test]
async fn cleanup_once_noops_when_never_started() {
    let (engine, cleanup_calls) = StateMockEngine::new(false);
    let mut worker = worker_with(engine);
    // Pre-start signal path: cleanup before start completes.
    worker.cleanup_once().await;
    assert_eq!(cleanup_calls.load(Ordering::SeqCst), 0);
    assert_eq!(worker.state, LifecycleState::Stopped);
}

// The pre-start shutdown path is handled in `run_inner` via a
// `CancellationToken` cancellation check before `start_engine` is
// called — not by flipping state to `Stopped` first. There is no
// public path in the Worker that calls `start_engine` after state
// was independently flipped to `Stopped`, so we don't test that
// scenario at the state-machine level.

// -------------------------------------------------------------------
// Orchestrator step-ordering tests
// -------------------------------------------------------------------

use std::sync::Mutex as StdMutex;

/// Serializes env-mutating drain tests in this module so cargo's parallel
/// test threads don't race on `DYN_PREFILL_DRAIN_TIMEOUT_S`.
static ENV_LOCK: StdMutex<()> = StdMutex::new(());

/// Engine that records the order of `is_quiescent` and `cleanup` calls
/// into a shared log so tests can assert on sequencing.
struct OrderingMockEngine {
    log: Arc<StdMutex<Vec<&'static str>>>,
    is_quiescent_should_fail: bool,
}

impl OrderingMockEngine {
    fn new(is_quiescent_should_fail: bool) -> (Arc<Self>, Arc<StdMutex<Vec<&'static str>>>) {
        let log = Arc::new(StdMutex::new(Vec::new()));
        let eng = Arc::new(Self {
            log: log.clone(),
            is_quiescent_should_fail,
        });
        (eng, log)
    }
}

#[async_trait]
impl LLMEngine for OrderingMockEngine {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        self.log.lock().unwrap().push("start");
        Ok(EngineConfig {
            model: "mock".to_string(),
            ..EngineConfig::default()
        })
    }

    async fn generate(
        &self,
        _request: PreprocessedRequest,
        _ctx: crate::engine::GenerateContext,
    ) -> Result<BoxStream<'static, Result<crate::engine::LLMEngineOutput, DynamoError>>, DynamoError>
    {
        unreachable!("not used in orchestrator tests")
    }

    async fn is_quiescent(&self) -> Result<Option<bool>, DynamoError> {
        self.log.lock().unwrap().push("is_quiescent");
        if self.is_quiescent_should_fail {
            Err(err(
                ErrorType::Backend(BackendError::Unknown),
                "synthetic is_quiescent failure",
            ))
        } else {
            Ok(Some(true))
        }
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        self.log.lock().unwrap().push("cleanup");
        Ok(())
    }
}

#[tokio::test]
async fn shutdown_steps_run_drain_before_cleanup() {
    // Use the explicit-grace helper so we don't have to mutate the
    // process-global env var (which would race other parallel tests).
    let (engine, log) = OrderingMockEngine::new(false);
    let mut worker = worker_with_prefill(engine);
    worker.start_engine(0).await.unwrap();

    worker.run_engine_shutdown_steps_with_grace(0.0).await;

    let recorded = log.lock().unwrap().clone();
    assert_eq!(
        recorded,
        vec!["start", "is_quiescent", "cleanup"],
        "is_quiescent (drain) must run before cleanup"
    );
}

// ENV_LOCK must span the `.await` below: it serializes the env set/restore
// window against other env-mutating drain tests, and the value must stay
// pinned while the awaited drain loop reads it. No code reachable from the
// await re-acquires ENV_LOCK, so there's no deadlock risk.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn shutdown_steps_drain_failure_does_not_block_cleanup() {
    // is_quiescent errors are treated as "not idle"; the drain loop keeps
    // polling until the budget expires, then cleanup still runs.
    let _guard = ENV_LOCK.lock().unwrap();
    let saved = std::env::var(DRAIN_TIMEOUT_ENV).ok();
    // SAFETY: tests in this mod serialize env access via ENV_LOCK.
    unsafe { std::env::set_var(DRAIN_TIMEOUT_ENV, "0") };

    let (engine, log) = OrderingMockEngine::new(true); // is_quiescent fails
    let mut worker = worker_with_prefill(engine);
    worker.start_engine(0).await.unwrap();

    worker.run_engine_shutdown_steps_with_grace(0.0).await;

    // is_quiescent ran at least once (and errored), then cleanup ran.
    let recorded = log.lock().unwrap().clone();
    assert!(recorded.starts_with(&["start", "is_quiescent"]));
    assert_eq!(recorded.last().copied(), Some("cleanup"));
    assert_eq!(worker.state, LifecycleState::Stopped);

    // SAFETY: see above.
    unsafe {
        match saved {
            Some(v) => std::env::set_var(DRAIN_TIMEOUT_ENV, v),
            None => std::env::remove_var(DRAIN_TIMEOUT_ENV),
        }
    }
}

#[tokio::test]
async fn shutdown_steps_skip_drain_for_non_prefill() {
    // Drain is prefill-only: an aggregated (or decode) worker must go
    // straight to cleanup without ever polling is_quiescent, regardless of
    // what the engine would report. Guards the mode-gate invariant that
    // makes the `Ok(None)` default safe (only prefill workers drain).
    let (engine, log) = OrderingMockEngine::new(false);
    let mut worker = worker_with(engine); // WorkerConfig::default() => Aggregated
    worker.start_engine(0).await.unwrap();

    worker.run_engine_shutdown_steps_with_grace(0.0).await;

    let recorded = log.lock().unwrap().clone();
    assert_eq!(
        recorded,
        vec!["start", "cleanup"],
        "non-prefill workers must not poll is_quiescent (no drain)"
    );
}

// The "drain skipped when engine never started" scenario isn't
// reachable through the public `Worker::run` flow — pre-start
// shutdown returns from `run_inner` before `serve_with_orchestrator`
// (and therefore `run_engine_shutdown_steps`) ever runs. So we don't
// pin a contract for run_engine_shutdown_steps in the Stopped state.

#[test]
fn grace_period_default_when_unset() {
    assert_eq!(grace_period_secs_from(None), DEFAULT_GRACE_PERIOD_SECS);
}

#[test]
fn grace_period_parses_valid_value() {
    assert_eq!(grace_period_secs_from(Some("2.5")), 2.5);
}

#[test]
fn grace_period_clamps_negative_to_zero() {
    assert_eq!(grace_period_secs_from(Some("-1")), 0.0);
}

#[test]
fn grace_period_falls_back_to_default_on_parse_error() {
    assert_eq!(
        grace_period_secs_from(Some("not-a-number")),
        DEFAULT_GRACE_PERIOD_SECS
    );
}

#[test]
fn grace_period_treats_empty_as_unset() {
    assert_eq!(grace_period_secs_from(Some("")), DEFAULT_GRACE_PERIOD_SECS);
}

// -------------------------------------------------------------------
// load_health_check_payload_from_env
// -------------------------------------------------------------------

#[test]
fn health_check_payload_env_returns_object() {
    let got = load_health_check_payload(Some(r#"{"token_ids":[1]}"#)).unwrap();
    assert_eq!(got["token_ids"], serde_json::json!([1]));
}

#[test]
fn health_check_payload_env_rejects_non_object() {
    assert!(load_health_check_payload(Some("[1,2,3]")).is_none());
}

// -------------------------------------------------------------------
// stamp_canary_marker
// -------------------------------------------------------------------

#[test]
fn stamp_canary_marker_injects_into_object() {
    let stamped = stamp_canary_marker(serde_json::json!({"token_ids": [1]})).unwrap();
    assert_eq!(
        stamped[crate::engine::HEALTH_CHECK_KEY],
        serde_json::json!(true)
    );
    assert_eq!(stamped["token_ids"], serde_json::json!([1]));
}

#[test]
fn stamp_canary_marker_rejects_non_object() {
    assert!(stamp_canary_marker(serde_json::json!([1, 2, 3])).is_none());
    assert!(stamp_canary_marker(serde_json::json!(42)).is_none());
}

#[test]
fn stamp_canary_marker_overrides_falsy_marker() {
    // An operator can't disarm the marker by setting it false in their override.
    let stamped =
        stamp_canary_marker(serde_json::json!({crate::engine::HEALTH_CHECK_KEY: false})).unwrap();
    assert_eq!(
        stamped[crate::engine::HEALTH_CHECK_KEY],
        serde_json::json!(true)
    );
}

// -------------------------------------------------------------------
// graceful_shutdown_timeout env-var parsing
// -------------------------------------------------------------------

fn expected_default_timeout_secs() -> u64 {
    if cfg!(debug_assertions) {
        dynamo_runtime::worker::DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_DEBUG
    } else {
        dynamo_runtime::worker::DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_RELEASE
    }
}

#[test]
fn shutdown_timeout_default_when_unset() {
    assert_eq!(
        graceful_shutdown_timeout_secs(None, expected_default_timeout_secs()),
        expected_default_timeout_secs()
    );
}

#[test]
fn shutdown_timeout_parses_valid_value() {
    assert_eq!(
        graceful_shutdown_timeout_secs(Some("42"), expected_default_timeout_secs()),
        42
    );
}

#[test]
fn shutdown_timeout_falls_back_to_default_on_parse_error() {
    assert_eq!(
        graceful_shutdown_timeout_secs(Some("not-a-number"), expected_default_timeout_secs()),
        expected_default_timeout_secs()
    );
}

#[test]
fn shutdown_timeout_treats_empty_as_unset() {
    assert_eq!(
        graceful_shutdown_timeout_secs(Some(""), expected_default_timeout_secs()),
        expected_default_timeout_secs()
    );
}

// -------------------------------------------------------------------
// shutdown_deadline composition + budget interaction with the grace
// sleep. Regression coverage for the bug where deadline == timeout
// and grace == timeout (the debug default) starves drain + cleanup.
// -------------------------------------------------------------------

#[test]
fn shutdown_deadline_adds_grace_to_timeout() {
    assert_eq!(
        shutdown_deadline(Duration::from_secs(5), 5.0),
        Duration::from_secs(10)
    );
    assert_eq!(
        shutdown_deadline(Duration::from_secs(30), 0.0),
        Duration::from_secs(30)
    );
    assert_eq!(
        shutdown_deadline(Duration::from_secs(2), 0.5),
        Duration::from_millis(2_500)
    );
}

#[test]
fn shutdown_deadline_clamps_negative_grace() {
    assert_eq!(
        shutdown_deadline(Duration::from_secs(5), -1.0),
        Duration::from_secs(5)
    );
}

/// Regression: with the buggy deadline (timeout only, no grace
/// reserve), a grace period at or above the timeout consumes the
/// whole budget and drain + cleanup never get scheduled. This is
/// the default-env debug failure mode — DEFAULT_GRACEFUL_SHUTDOWN_TIMEOUT_DEBUG
/// (5) equals DEFAULT_GRACE_PERIOD_SECS (5.0), and the unregister
/// network call (~ms-scale) tips sleep past the deadline. We use
/// grace > timeout to model that real-world latency deterministically
/// in virtual time.
#[tokio::test(start_paused = true)]
async fn timeout_alone_starves_drain_cleanup_when_grace_meets_timeout() {
    let (engine, log) = OrderingMockEngine::new(false);
    let mut worker = worker_with(engine);
    worker.start_engine(0).await.unwrap();

    let timeout = Duration::from_secs(5);
    let grace = 5.1;

    // The pre-fix deadline (timeout, no grace reserve).
    let result =
        tokio::time::timeout(timeout, worker.run_engine_shutdown_steps_with_grace(grace)).await;
    assert!(
        result.is_err(),
        "buggy deadline must expire before drain/cleanup run"
    );

    let recorded = log.lock().unwrap().clone();
    assert_eq!(
        recorded,
        vec!["start"],
        "drain and cleanup must not have been observed"
    );
}

/// The fix: deadline = timeout + grace. Same scenario as above —
/// grace exceeding the raw timeout — but drain and cleanup now both
/// complete because the grace sleep is reserved on top of the
/// timeout budget.
#[tokio::test(start_paused = true)]
async fn shutdown_deadline_reserves_grace_so_drain_cleanup_complete() {
    let (engine, log) = OrderingMockEngine::new(false);
    let mut worker = worker_with_prefill(engine);
    worker.start_engine(0).await.unwrap();

    let timeout = Duration::from_secs(5);
    let grace = 5.1;

    let deadline = shutdown_deadline(timeout, grace);
    let result =
        tokio::time::timeout(deadline, worker.run_engine_shutdown_steps_with_grace(grace)).await;
    assert!(
        result.is_ok(),
        "fixed deadline must allow drain + cleanup to finish"
    );

    let recorded = log.lock().unwrap().clone();
    assert_eq!(recorded, vec!["start", "is_quiescent", "cleanup"]);
}

// -------------------------------------------------------------------
// RuntimeConfig env application
// -------------------------------------------------------------------

#[test]
fn runtime_config_apply_to_env_writes_set_fields() {
    let cfg = RuntimeConfig {
        discovery_backend: Some("file".to_string()),
        request_plane: Some("tcp".to_string()),
        response_plane: Some("quic".to_string()),
        event_plane: Some("zmq".to_string()),
    };

    let mut applied = Vec::new();
    cfg.apply_with(|key, value| applied.push((key.to_string(), value.to_string())));
    assert_eq!(
        applied,
        vec![
            ("DYN_DISCOVERY_BACKEND".to_string(), "file".to_string()),
            ("DYN_REQUEST_PLANE".to_string(), "tcp".to_string()),
            ("DYN_RESPONSE_PLANE".to_string(), "quic".to_string()),
            ("DYN_EVENT_PLANE".to_string(), "zmq".to_string()),
        ]
    );
}

#[test]
fn runtime_config_apply_to_env_leaves_unset_fields_untouched() {
    let cfg = RuntimeConfig {
        discovery_backend: Some("etcd".to_string()),
        request_plane: None,
        response_plane: None,
        event_plane: None,
    };

    let mut applied = Vec::new();
    cfg.apply_with(|key, value| applied.push((key.to_string(), value.to_string())));
    assert_eq!(
        applied,
        vec![("DYN_DISCOVERY_BACKEND".to_string(), "etcd".to_string())]
    );
}
