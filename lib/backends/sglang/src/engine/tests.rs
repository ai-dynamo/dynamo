// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::time::Duration;
use tokio::time::Instant;

use std::num::NonZeroUsize;

use dynamo_backend_common::structural_tag::StructuralTagFlag;
use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig};
use dynamo_backend_common::{BackendError, DynamoError, ErrorType, ModelInput, WorkerConfig};
use dynamo_model_card::local_model::runtime_config::{StructuralTagConfig, StructuralTagScope};
use serde_json::json;

use super::{
    BootstrapHostFallback, DisaggregationMode, DiscoveredKvEventSource, EngineConfig, EngineInfo,
    SglangEncoderOptions, SglangEngine, SglangEngineOptions, WORKER_GROUP_KEY,
    combined_token_limit, discovery_bootstrap_port, lacks_draft_reserve,
    omitted_max_tokens_default, resolve_bootstrap_host, resolve_bootstrap_host_with_local,
    sglang_eagle_enabled,
};
use crate::discovery;
use crate::node::node_of;
use crate::proto as pb;

/// The registration of one listener's node.
fn build_engine_config(
    info: &EngineInfo,
    mode: DisaggregationMode,
    bootstrap_host: Option<String>,
    bootstrap_port: Option<u16>,
) -> Result<EngineConfig, DynamoError> {
    super::build_engine_config(
        &node_of(std::slice::from_ref(info), DisaggregationMode::Aggregated)?,
        mode,
        bootstrap_host,
        bootstrap_port,
    )
}

async fn discover_kv_event_sources(
    info: &EngineInfo,
    config: &mut EngineConfig,
    deadline: Instant,
) -> Result<Vec<DiscoveredKvEventSource>, DynamoError> {
    super::discover_kv_event_sources(
        &node_of(std::slice::from_ref(info), DisaggregationMode::Aggregated)?,
        config,
        deadline,
    )
    .await
}

/// The discovery RPC responses of one engine.
struct Reported {
    model: pb::GetModelInfoResponse,
    server: pb::GetServerInfoResponse,
    deployment: pb::DeploymentInfo,
}

fn try_discovery(update: impl FnOnce(&mut Reported)) -> Result<EngineInfo, DynamoError> {
    let mut reported = Reported {
        model: pb::GetModelInfoResponse {
            model_path: "model".into(),
            tokenizer_path: "tokenizer".into(),
            ..Default::default()
        },
        server: pb::GetServerInfoResponse {
            incremental_streaming_output: true,
            ..Default::default()
        },
        deployment: pb::DeploymentInfo {
            nnodes: 1,
            dp_size: 1,
            dcp_size: 1,
            ..Default::default()
        },
    };
    update(&mut reported);
    let Reported {
        model,
        mut server,
        deployment,
    } = reported;
    server.deployment_info = Some(deployment);
    discovery::engine_info(discovery::parse_discovery(model, server, Vec::new())?)
}

/// The engine's view of discovery responses that `update` rewrites.
fn discovery(update: impl FnOnce(&mut Reported)) -> EngineInfo {
    try_discovery(update).unwrap()
}

#[test]
fn generate_engine_info_advertises_the_launch_settings() {
    let info = discovery(|reported| {
        reported.model.preferred_sampling_params = Some(r#"{"max_new_tokens": 9}"#.into());
        reported.server.skip_tokenizer_init = true;
        reported.server.max_context_length = 4096;
        reported.server.num_reserved_tokens = 4;
    });
    assert_eq!(
        super::generate_engine_info(&info),
        json!({
            "preferred_sampling_params": {"max_new_tokens": 9},
            "skip_tokenizer_init": true,
            "combined_token_limit": 4092,
        })
    );
    for (raw, advertised) in [("", json!(null)), ("not json", json!("not json"))] {
        let info = discovery(|reported| {
            reported.model.preferred_sampling_params = Some(raw.into());
        });
        assert_eq!(
            super::generate_engine_info(&info)["preferred_sampling_params"],
            advertised
        );
    }
}

fn options() -> SglangEngineOptions {
    let endpoint = GrpcEndpoint::parse("worker.example:30001", "--grpc-endpoint").unwrap();
    SglangEngineOptions {
        transport: GrpcTransportConfig {
            connections: NonZeroUsize::new(3).unwrap(),
            connect_attempt_timeout: Duration::from_secs(7),
            retry_interval: Duration::from_secs(2),
            startup_deadline: Duration::from_secs(11),
            ..GrpcTransportConfig::default()
        },
        worker: WorkerConfig {
            namespace: "test-namespace".into(),
            component: "custom-component".into(),
            endpoint: "tokens".into(),
            endpoint_types: "completions".into(),
            custom_jinja_template: Some("template.jinja".into()),
            exclude_tools_when_tool_choice_none: false,
            enable_rl: true,
            ..WorkerConfig::default()
        },
        ..SglangEngineOptions::new(endpoint)
    }
}

#[test]
fn worker_preserves_options_and_uses_discovered_identity_and_role() {
    for (mode, component) in [("aggregated", "custom-component"), ("decode", "backend")] {
        let mut options = options();
        // SGLang's reported role wins over the caller's.
        options.worker.disaggregation_mode = DisaggregationMode::Prefill;
        let mut discovery = discovery(|reported| {
            reported.server.disaggregation_mode = mode.into();
        });
        discovery.served_model_name = Some("public-model".into());
        let (engine, config) = SglangEngine::from_discovered(options, discovery).unwrap();

        assert_eq!(config.namespace, "test-namespace");
        assert_eq!(config.component, component);
        assert_eq!(config.endpoint, "tokens");
        assert_eq!(config.endpoint_types, "completions");
        assert_eq!(
            config.custom_jinja_template.as_deref(),
            Some(std::path::Path::new("template.jinja"))
        );
        assert_eq!(config.model_name, "tokenizer");
        assert_eq!(config.served_model_name.as_deref(), Some("public-model"));
        assert!(matches!(config.model_input, ModelInput::Tokens));
        assert!(!config.exclude_tools_when_tool_choice_none);
        assert!(!config.route_to_encoder);
        assert!(config.enable_rl);
        assert_eq!(
            config.disaggregation_mode.as_str(),
            if mode == "aggregated" {
                "agg"
            } else {
                "decode"
            }
        );
        assert_eq!(engine.disaggregation_mode, config.disaggregation_mode);
        assert_eq!(engine.endpoint.as_str(), "http://worker.example:30001");
        assert_eq!(engine.transport.connections.get(), 3);
        assert_eq!(engine.transport.connect_attempt_timeout.as_secs(), 7);
        assert_eq!(engine.transport.retry_interval.as_secs(), 2);
        assert_eq!(engine.transport.startup_deadline.as_secs(), 11);
        assert!(engine.bootstrap_host.is_none());
        assert!(
            matches!(&engine.service, super::NativeService::Language(table) if table.len() == 1)
        );
        assert!(!engine.state.initialized());
    }
}

#[test]
fn worker_parsers_prefer_cli_then_discovery() {
    for (cli_reasoning, cli_tools, expected_reasoning, expected_tools) in [
        (
            Some("cli-reasoning"),
            Some("cli-tools"),
            "cli-reasoning",
            "cli-tools",
        ),
        (Some("cli-reasoning"), None, "cli-reasoning", "native-tools"),
        (None, None, "native-reasoning", "native-tools"),
    ] {
        let mut options = options();
        options.worker.reasoning_parser = cli_reasoning.map(str::to_string);
        options.worker.tool_call_parser = cli_tools.map(str::to_string);
        let (_, config) = SglangEngine::from_discovered(
            options,
            discovery(|reported| {
                reported.model.reasoning_parser = Some("native-reasoning".into());
                reported.model.tool_call_parser = Some("native-tools".into());
            }),
        )
        .unwrap();
        assert_eq!(config.reasoning_parser.as_deref(), Some(expected_reasoning));
        assert_eq!(config.tool_call_parser.as_deref(), Some(expected_tools));
    }
    for native in [Some(String::new()), None] {
        let (_, config) = SglangEngine::from_discovered(
            options(),
            discovery(|reported| {
                reported.model.reasoning_parser = native.clone();
                reported.model.tool_call_parser = native;
            }),
        )
        .unwrap();
        assert!(config.reasoning_parser.is_none());
        assert!(config.tool_call_parser.is_none());
    }
}

#[test]
fn structural_tags_are_on_unless_the_caller_says_otherwise() {
    let resolved = |flag: Option<StructuralTagFlag>| {
        let mut options = options();
        options.structural_tag = flag;
        let (_, config) = SglangEngine::from_discovered(options, discovery(|_| {})).unwrap();
        config.structural_tag
    };
    // No setting: on, as the sidecar is without `--dyn-structural-tag`.
    assert_eq!(resolved(None).unwrap().scope, StructuralTagScope::Always);
    // An explicit `false` is not the same as no setting.
    assert_eq!(resolved(Some(StructuralTagFlag(None))), None);
    let explicit = StructuralTagConfig {
        tool_arguments_any_order: true,
        ..Default::default()
    };
    assert_eq!(
        resolved(Some(StructuralTagFlag(Some(explicit.clone())))),
        Some(explicit)
    );
}

/// Options for an encode worker, whose endpoint nothing answers at.
fn encoder_options(encoder: SglangEncoderOptions) -> SglangEngineOptions {
    let mut options = options();
    options.endpoint = GrpcEndpoint::parse("encoder.example:30002", "--grpc-endpoint").unwrap();
    options.worker.disaggregation_mode = DisaggregationMode::Encode;
    options.encoder = encoder;
    options
}

async fn connect_error(options: SglangEngineOptions) -> DynamoError {
    let Err(error) = SglangEngine::connect(options).await else {
        panic!("the options must be rejected");
    };
    assert_eq!(
        error.error_type(),
        ErrorType::Backend(BackendError::InvalidArgument)
    );
    error
}

/// The native encoder has no discovery RPCs, so `connect` builds an encode
/// worker from its options without contacting the encoder.
#[tokio::test]
async fn encode_mode_registers_an_independent_encode_worker_from_its_options() {
    let (engine, config) = SglangEngine::connect(encoder_options(SglangEncoderOptions {
        model_path: Some("native-model".into()),
        tokenizer_path: Some("native-tokenizer".into()),
        served_model_name: Some("chat-model".into()),
        advertise_endpoint: None,
    }))
    .await
    .unwrap();
    assert!(matches!(engine.service, super::NativeService::Encoder(_)));
    assert_eq!(engine.disaggregation_mode, DisaggregationMode::Encode);
    assert_eq!(config.disaggregation_mode, DisaggregationMode::Encode);
    assert_eq!(config.namespace, "test-namespace");
    assert_eq!(config.component, "encode");
    assert_eq!(config.model_name, "native-tokenizer");
    assert_eq!(config.served_model_name.as_deref(), Some("chat-model"));
    assert!(matches!(config.model_input, ModelInput::Tokens));
    assert!(!config.route_to_encoder);

    let (_, config) = SglangEngine::connect(encoder_options(SglangEncoderOptions {
        model_path: Some("native-model".into()),
        ..Default::default()
    }))
    .await
    .unwrap();
    assert_eq!(config.model_name, "native-model");
    assert!(config.served_model_name.is_none());
}

#[tokio::test]
async fn encode_mode_rejects_options_it_cannot_serve() {
    // The native encoder reports no model, so the caller must name it.
    for model_path in [None, Some("  ".to_string())] {
        let error = connect_error(encoder_options(SglangEncoderOptions {
            model_path,
            ..Default::default()
        }))
        .await;
        assert!(
            error.to_string().contains("--encoder-model-path"),
            "{error}"
        );
    }

    let mut routed = encoder_options(SglangEncoderOptions {
        model_path: Some("model".into()),
        ..Default::default()
    });
    routed.worker.route_to_encoder = true;
    let error = connect_error(routed).await;
    assert!(error.to_string().contains("--route-to-encoder"), "{error}");

    let wildcard = encoder_options(SglangEncoderOptions {
        model_path: Some("model".into()),
        advertise_endpoint: Some("0.0.0.0:30002".into()),
        ..Default::default()
    });
    let error = connect_error(wildcard).await;
    assert!(error.to_string().contains("wildcard"), "{error}");
}

/// Reaching discovery would spend the startup deadline at the fixture's
/// unanswered endpoint and fail as a connection error.
#[tokio::test]
async fn encoder_options_are_refused_on_a_language_worker() {
    let mut options = options();
    options.encoder.model_path = Some("model".into());
    let error = connect_error(options).await;
    assert!(
        error.to_string().contains("--disaggregation-mode encode"),
        "{error}"
    );
}

#[test]
fn route_to_encoder_requires_an_aggregated_worker() {
    for mode in ["aggregated", "prefill", "decode"] {
        let mut options = options();
        options.bootstrap_host = Some("prefill".into());
        options.worker.route_to_encoder = true;
        let info = discovery(|reported| {
            reported.server.disaggregation_mode = mode.into();
            reported.deployment.disaggregation_bootstrap_port = Some(4100);
        });
        match SglangEngine::from_discovered(options, info) {
            Ok((engine, config)) => {
                assert_eq!(mode, "aggregated");
                assert!(engine.route_to_encoder);
                assert!(config.route_to_encoder);
            }
            Err(error) => {
                assert_ne!(mode, "aggregated");
                assert_eq!(
                    error.error_type(),
                    ErrorType::Backend(BackendError::InvalidArgument)
                );
                assert!(error.to_string().contains("split prefill/decode"));
            }
        }
    }
}

#[tokio::test]
async fn unrepresentable_startup_deadline_is_rejected_not_a_panic() {
    let mut options = options();
    options.transport.startup_deadline = Duration::MAX;
    let Err(error) = SglangEngine::connect(options).await else {
        panic!("a startup deadline past the clock's range must be rejected");
    };
    assert_eq!(
        error.error_type(),
        ErrorType::Backend(BackendError::InvalidArgument)
    );
    assert!(error.to_string().contains("gRPC startup deadline"));
}

#[tokio::test]
async fn zero_retry_interval_is_rejected_before_discovery() {
    let mut options = options();
    options.transport.retry_interval = Duration::ZERO;
    // Reaching discovery would retry the fixture's unanswered endpoint
    // without a pause until the startup deadline.
    let Err(error) = SglangEngine::connect(options).await else {
        panic!("a zero retry interval must be rejected");
    };
    assert_eq!(
        error.error_type(),
        ErrorType::Backend(BackendError::InvalidArgument)
    );
    assert!(error.to_string().contains("retry_interval"), "{error}");
}

#[test]
fn discovery_defers_start_time_validation() {
    // start() reports these where it resolves them, so bootstrap
    // construction still succeeds.
    let info = discovery(|reported| {
        reported.server.port = 65_536;
        reported.deployment.nnodes = 2;
    });
    SglangEngine::from_discovered(options(), info.clone()).unwrap();
    let port_error = info.http_port.as_ref().unwrap().as_ref().unwrap_err();
    assert!(port_error.to_string().contains("GetServerInfo.port"));
    let kv_error = info.kv_events.as_ref().unwrap_err();
    assert!(
        kv_error
            .to_string()
            .contains("multinode deployments require dist_init_addr")
    );
    // start() reports the KV error when it joins the node's listeners.
    assert!(node_of(&[info], DisaggregationMode::Aggregated).is_err());
}

/// One worker covers every listener of the node: their contiguous DP
/// ranks and the least KV capacity; a prefill with several DP ranks
/// registers no bootstrap port.
#[test]
fn node_registration_covers_every_listener() {
    let listener = |rank: u32| {
        discovery(|reported| {
            let offset = rank - 2;
            reported.server.port = 30_000 + offset;
            reported.server.max_total_num_tokens = Some(1024 - u64::from(offset) * 64);
            reported.server.disaggregation_mode = "prefill".into();
            reported.deployment.dp_size = 4;
            reported.deployment.dp_rank = Some(rank);
            reported.deployment.page_size = Some(64);
            reported.deployment.enable_dp_attention = true;
            reported.deployment.max_running_requests = Some(256);
            reported.deployment.disaggregation_bootstrap_port = Some(30_000 + offset);
            reported.deployment.node_listeners = (0..2)
                .map(|offset| pb::NodeRustListener {
                    port_offset: offset,
                    dp_rank: 2 + offset,
                    http_port: 30_000 + offset,
                    grpc_port: Some(30_010 + offset),
                })
                .collect();
        })
    };
    let node = node_of(&[listener(2), listener(3)], DisaggregationMode::Prefill).unwrap();
    assert_eq!(node.global_dp_size, 4);
    let config = super::build_engine_config(
        &node,
        DisaggregationMode::Prefill,
        Some("prefill.example".into()),
        node.bootstrap_ports[0],
    )
    .unwrap();
    let llm = config.llm.unwrap();
    assert_eq!(
        (llm.data_parallel_start_rank, llm.data_parallel_size),
        (Some(2), Some(2))
    );
    // ceil(960 / 64): the smaller listener's capacity.
    assert_eq!(llm.total_kv_blocks, Some(15));
    // 256 launch-wide over four attention-DP ranks.
    assert_eq!(llm.max_num_seqs, Some(64));
    // Several DP ranks: no registered port, so the frontend takes each
    // prefill's own.
    assert_eq!(llm.bootstrap_port, None);
}

#[test]
fn bootstrap_port_requires_a_nonzero_u16() {
    for (value, expected) in [(1, 1), (65535, u16::MAX)] {
        assert_eq!(
            discovery_bootstrap_port(&discovery(|reported| {
                reported.deployment.disaggregation_bootstrap_port = Some(value);
            }))
            .unwrap(),
            Some(expected)
        );
    }
    for value in [None, Some(0), Some(65536)] {
        let error = discovery_bootstrap_port(&discovery(|reported| {
            reported.deployment.disaggregation_bootstrap_port = value;
        }))
        .unwrap_err();
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::Unknown)
        );
        assert!(error.to_string().contains("disaggregation_bootstrap_port"));
    }
}

/// The bootstrap host candidates discovery reports.
fn hosts(host: &str, dist_init_addr: Option<&str>) -> EngineInfo {
    discovery(|reported| {
        reported.server.host = host.into();
        reported.deployment.dist_init_addr = dist_init_addr.map(str::to_string);
    })
}

#[test]
fn bootstrap_host_falls_back_to_remote_endpoint_and_preserves_ipv6() {
    for (info, endpoint, expected) in [
        (
            hosts("localhost", Some("worker.localhost:20000")),
            "http://remote.example:30001",
            "remote.example",
        ),
        (
            hosts("", Some("tcp://[2001:db8::1]:20000")),
            "http://127.0.0.1:30001",
            "[2001:db8::1]",
        ),
    ] {
        let host = resolve_bootstrap_host_with_local(Some(" "), endpoint, &info, "::1").unwrap();
        assert_eq!(host.as_deref(), Some(expected));
    }
}

#[test]
fn registration_preserves_identity_and_optional_limits() {
    let mut info = discovery(|reported| {
        reported.server.max_context_length = 4096;
        reported.server.max_total_num_tokens = Some(512);
        reported.deployment.max_prefill_tokens = 128;
        reported.deployment.max_running_requests = Some(32);
    });
    info.served_model_name = Some("public-model".into());
    let config = build_engine_config(&info, DisaggregationMode::Aggregated, None, None).unwrap();
    assert_eq!(config.model, "model");
    assert_eq!(config.served_model_name.as_deref(), Some("public-model"));
    assert_eq!(
        config.runtime_data.get("grpc_service"),
        Some(&json!("sglang.api.v1.SglangService"))
    );
    let llm = config.llm.unwrap();
    assert_eq!(llm.context_length, Some(4096));
    assert_eq!(llm.max_num_batched_tokens, Some(128));
    assert_eq!(llm.max_num_seqs, Some(32));
    assert_eq!(llm.kv_cache_block_size, None);
    assert_eq!(llm.total_kv_blocks, None);

    // Zero is proto3's unset prefill limit.
    let info = discovery(|reported| {
        reported.server.max_total_num_tokens = Some(512);
    });
    assert_eq!(
        build_engine_config(&info, DisaggregationMode::Aggregated, None, None)
            .unwrap()
            .llm
            .unwrap()
            .max_num_batched_tokens,
        Some(512)
    );
    let llm = build_engine_config(
        &discovery(|_| {}),
        DisaggregationMode::Aggregated,
        None,
        None,
    )
    .unwrap()
    .llm
    .unwrap();
    assert_eq!(
        (
            llm.context_length,
            llm.max_num_seqs,
            llm.max_num_batched_tokens
        ),
        (None, None, None)
    );
    assert_eq!(
        (llm.data_parallel_start_rank, llm.data_parallel_size),
        (Some(0), Some(1))
    );
}

#[test]
fn registration_requires_bootstrap_address_only_for_prefill() {
    for (host, port) in [
        (None, None),
        (Some("prefill.example"), None),
        (None, Some(8998)),
    ] {
        let error = build_engine_config(
            &discovery(|_| {}),
            DisaggregationMode::Prefill,
            host.map(str::to_string),
            port,
        )
        .unwrap_err();
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::Unknown)
        );
        assert!(error.to_string().contains("usable bootstrap address"));
    }
    for mode in [
        DisaggregationMode::Aggregated,
        DisaggregationMode::Decode,
        DisaggregationMode::Prefill,
    ] {
        let llm = build_engine_config(
            &discovery(|_| {}),
            mode,
            Some("prefill.example".into()),
            Some(8998),
        )
        .unwrap()
        .llm
        .unwrap();
        assert_eq!(
            llm.bootstrap_host.as_deref(),
            mode.is_prefill().then_some("prefill.example")
        );
        assert_eq!(llm.bootstrap_port, mode.is_prefill().then_some(8998));
    }
}

#[tokio::test]
async fn kv_event_sources_match_registration_and_publish_the_worker_group() {
    // Node 0 of a two-node tensor-parallel deployment with one DP rank.
    let info = |block_size: u32, sources: bool| {
        discovery(|reported| {
            reported.deployment.nnodes = 2;
            reported.deployment.page_size = Some(64);
            reported.deployment.dcp_size = 2;
            reported.deployment.dist_init_addr = Some("127.0.0.1:2345".into());
            if sources {
                reported.deployment.kv_event_sources = vec![pb::KvEventSource {
                    dp_rank: 0,
                    endpoint: "tcp://127.0.0.1:5557".into(),
                    topic: "kv".into(),
                    block_size,
                }];
            }
        })
    };
    async fn resolve(
        info: EngineInfo,
    ) -> Result<(Vec<DiscoveredKvEventSource>, EngineConfig), DynamoError> {
        let mut config =
            build_engine_config(&info, DisaggregationMode::Aggregated, None, None).unwrap();
        discover_kv_event_sources(&info, &mut config, Instant::now() + Duration::from_secs(1))
            .await
            .map(|sources| (sources, config))
    }

    let (sources, config) = resolve(info(128, true)).await.unwrap();
    assert_eq!(
        sources,
        [DiscoveredKvEventSource {
            endpoint: "tcp://127.0.0.1:5557".to_string(),
            topic: "kv".to_string(),
            dp_rank: 0,
        }]
    );
    assert_eq!(
        config.runtime_data[WORKER_GROUP_KEY],
        "dist_init:tcp://127.0.0.1:2345"
    );

    // An empty list is authoritative and still publishes the group.
    let (sources, config) = resolve(info(128, false)).await.unwrap();
    assert!(sources.is_empty());
    assert!(config.runtime_data.contains_key(WORKER_GROUP_KEY));

    let error = resolve(info(64, true)).await.unwrap_err();
    assert_eq!(
        error.error_type(),
        ErrorType::Backend(BackendError::InvalidArgument)
    );
    assert!(
        error
            .to_string()
            .contains("block_size does not match the registration"),
        "{error}"
    );

    // A single-node engine has no worker group.
    let (_, config) = resolve(discovery(|_| {})).await.unwrap();
    assert!(!config.runtime_data.contains_key(WORKER_GROUP_KEY));
}

#[test]
fn eagle_enabled_tracks_sglang_is_eagle_predicate() {
    let algorithm = |value: Option<&str>| {
        discovery(|reported| {
            reported.deployment.speculative_algorithm = value.map(str::to_string);
        })
        .speculative_algorithm
    };
    for name in [
        "EAGLE",
        "eagle",
        "EAGLE3",
        "FROZEN_KV_MTP",
        "NEXTN",
        " Eagle ",
    ] {
        assert!(
            sglang_eagle_enabled(algorithm(Some(name)).as_deref()),
            "{name:?} keys the radix cache by bigrams and must advertise enable_eagle"
        );
    }
    for name in [None, Some("NONE"), Some("NGRAM"), Some("STANDALONE")] {
        assert!(
            !sglang_eagle_enabled(algorithm(name).as_deref()),
            "{name:?} must not advertise enable_eagle"
        );
    }
}

#[test]
fn combined_token_limit_subtracts_the_reported_draft_reserve() {
    let limit = |context: u32, reserved: u64| {
        combined_token_limit(&discovery(|reported| {
            reported.server.max_context_length = context;
            reported.server.num_reserved_tokens = reserved;
        }))
    };
    assert_eq!(limit(4096, 0), Some(4096));
    assert_eq!(limit(4096, 4), Some(4092));
    assert_eq!(limit(4, 5), None);
    // Zero is proto3's unset context length.
    assert_eq!(limit(0, 0), None);
}

/// EAGLE reserves at least one draft-token slot, so an EAGLE server that
/// reports none predates the field. Its reserve is unknown: no budget is
/// published and omitted max_tokens keep SGLang's default, rather than a
/// budget the draft tokens would overrun.
#[test]
fn eagle_without_a_reported_draft_reserve_publishes_no_budget() {
    let info = |algorithm: Option<&str>, reserved: u64| {
        discovery(|reported| {
            reported.server.max_context_length = 4096;
            reported.server.num_reserved_tokens = reserved;
            reported.deployment.speculative_algorithm = algorithm.map(str::to_string);
        })
    };
    let budget = |info: &EngineInfo| {
        build_engine_config(info, DisaggregationMode::Aggregated, None, None)
            .unwrap()
            .runtime_data
            .remove("token_budget")
    };
    let old_eagle = info(Some("EAGLE"), 0);
    assert!(lacks_draft_reserve(&old_eagle));
    assert_eq!(combined_token_limit(&old_eagle), None);
    assert_eq!(budget(&old_eagle), None);

    assert!(!lacks_draft_reserve(&info(Some("EAGLE"), 4)));
    // Other algorithms reserve nothing, so zero is their real reserve.
    for algorithm in [None, Some("NGRAM")] {
        let info = info(algorithm, 0);
        assert!(!lacks_draft_reserve(&info), "{algorithm:?}");
        assert_eq!(combined_token_limit(&info), Some(4096), "{algorithm:?}");
        assert!(budget(&info).is_some(), "{algorithm:?}");
    }
}

#[test]
fn reasoning_gate_follows_the_engine_reasoning_parser() {
    let gate = |parser: Option<&str>, skip_tokenizer_init: bool| {
        build_engine_config(
            &discovery(|reported| {
                reported.model.reasoning_parser = parser.map(str::to_string);
                reported.server.skip_tokenizer_init = skip_tokenizer_init;
            }),
            DisaggregationMode::Aggregated,
            None,
            None,
        )
        .unwrap()
        .runtime_data
        .remove("tool_call_structural_tag_reasoning_gate")
    };
    assert_eq!(gate(Some("kimi_k2"), false), Some(json!(true)));
    for (parser, skip_tokenizer_init) in [(None, false), (Some(""), false), (Some("kimi_k2"), true)]
    {
        assert_eq!(
            gate(parser, skip_tokenizer_init),
            None,
            "{parser:?} {skip_tokenizer_init}"
        );
    }
}

#[test]
fn token_budget_follows_sglang_auto_truncation() {
    let budget = |context: u32, reserved: u64, truncates: bool| {
        build_engine_config(
            &discovery(|reported| {
                reported.server.max_context_length = context;
                reported.server.num_reserved_tokens = reserved;
                reported.server.allow_auto_truncate = truncates;
            }),
            DisaggregationMode::Aggregated,
            None,
            None,
        )
        .unwrap()
        .runtime_data
        .remove("token_budget")
    };
    assert_eq!(
        budget(4096, 0, false),
        Some(json!({
            "combined_limit": 4096,
            "reject_prompt_overflow": true,
            "reject_total_overflow": true,
        }))
    );
    assert_eq!(
        budget(4096, 4, true),
        Some(json!({
            "combined_limit": 4092,
            "reject_prompt_overflow": false,
            "reject_total_overflow": false,
        }))
    );
    assert_eq!(budget(0, 0, false), None);
    assert_eq!(budget(4, 5, false), None);
}

#[test]
fn omitted_max_tokens_default_fills_the_remaining_budget() {
    assert_eq!(omitted_max_tokens_default(Some(4096), 3, None), Some(4093));
    assert_eq!(omitted_max_tokens_default(Some(8), 3, Some(5)), Some(5));
    assert_eq!(omitted_max_tokens_default(Some(8), 3, Some(6)), None);
    assert_eq!(omitted_max_tokens_default(Some(3), 3, None), None);
    assert_eq!(omitted_max_tokens_default(None, 3, None), None);
}

#[test]
fn registration_advertises_enable_eagle_for_eagle_servers() {
    let enable_eagle = |algorithm: Option<&str>| {
        build_engine_config(
            &discovery(|reported| {
                reported.deployment.speculative_algorithm = algorithm.map(str::to_string);
                reported.deployment.page_size = Some(256);
            }),
            DisaggregationMode::Aggregated,
            None,
            None,
        )
        .unwrap()
        .llm
        .unwrap()
        .enable_eagle
    };
    assert!(enable_eagle(Some("EAGLE")));
    assert!(!enable_eagle(None));
}

#[test]
fn explicit_bootstrap_host_takes_precedence() {
    let host = resolve_bootstrap_host_with_local(
        Some("prefill.example"),
        "http://127.0.0.1:30001",
        &hosts("", Some("10.0.0.1:20000")),
        "10.0.0.2",
    )
    .unwrap();
    assert_eq!(host.as_deref(), Some("prefill.example"));
}

#[test]
fn server_host_precedes_dist_init_addr() {
    let host = resolve_bootstrap_host_with_local(
        None,
        "http://127.0.0.1:30001",
        &hosts("10.0.0.1", Some("10.0.0.2:20000")),
        "10.0.0.3",
    )
    .unwrap();
    assert_eq!(host.as_deref(), Some("10.0.0.1"));
}

#[test]
fn wildcard_server_host_uses_dist_init_addr() {
    let host = resolve_bootstrap_host_with_local(
        None,
        "http://127.0.0.1:30001",
        &hosts("0.0.0.0", Some("10.0.0.1:20000")),
        "10.0.0.2",
    )
    .unwrap();
    assert_eq!(host.as_deref(), Some("10.0.0.1"));
}

#[test]
fn loopback_endpoint_uses_routable_local_address() {
    let host = resolve_bootstrap_host_with_local(
        None,
        "http://127.0.0.1:30001",
        &hosts("", None),
        "10.0.0.2",
    )
    .unwrap();
    assert_eq!(host.as_deref(), Some("10.0.0.2"));
}

#[test]
fn endpoint_host_fallback_advertises_the_dialed_host() {
    let dialed = GrpcEndpoint::parse("[fd00::7]:30001", "--grpc-endpoint").unwrap();
    let host = |explicit: Option<&str>, info: EngineInfo| {
        resolve_bootstrap_host(
            explicit,
            BootstrapHostFallback::EndpointHost,
            &dialed,
            &info,
        )
        .unwrap()
        .unwrap()
    };
    // The caller's host, then a routable one SGLang reports, as for the
    // local-address fallback.
    assert_eq!(
        host(Some("prefill.example"), hosts("10.0.0.1", None)),
        "prefill.example"
    );
    assert_eq!(host(None, hosts("10.0.0.1", None)), "10.0.0.1");
    assert_eq!(host(None, hosts("", Some("10.0.0.2:20000"))), "10.0.0.2");
    // Otherwise the dialed host, in the bracketed form an address needs.
    assert_eq!(host(None, hosts("0.0.0.0", None)), "[fd00::7]");

    // The dialed host is used as it is given, never this process's
    // address: a loopback or Unix-socket endpoint advertises loopback, for
    // decode engines on SGLang's own host.
    for endpoint in ["127.0.0.1:30001", "unix:///run/sglang.sock"] {
        let dialed = GrpcEndpoint::parse(endpoint, "--grpc-endpoint").unwrap();
        let host = resolve_bootstrap_host(
            None,
            BootstrapHostFallback::EndpointHost,
            &dialed,
            &hosts("0.0.0.0", None),
        )
        .unwrap();
        assert_eq!(host.as_deref(), Some("127.0.0.1"), "{endpoint}");
    }
}

#[test]
fn loopback_only_discovery_requires_override() {
    let error = resolve_bootstrap_host_with_local(
        None,
        "http://localhost:30001",
        &hosts("", Some("0.0.0.0:20000")),
        "127.0.0.1",
    )
    .unwrap_err();
    let message = error.to_string();
    // The option field for a typed caller, and the flag for the sidecar's operator.
    assert!(message.contains("set `bootstrap_host`"), "{message}");
    assert!(message.contains("`--bootstrap-host`"), "{message}");
}

#[test]
fn dcp_registers_logical_kv_block_size() {
    let config = build_engine_config(
        &discovery(|reported| {
            reported.deployment.page_size = Some(64);
            reported.deployment.dcp_size = 8;
            reported.server.max_total_num_tokens = Some(1024);
        }),
        DisaggregationMode::Decode,
        None,
        None,
    )
    .unwrap();
    let registration = config.llm.unwrap();

    assert_eq!(registration.kv_cache_block_size, Some(512));
    assert_eq!(registration.total_kv_blocks, Some(16));
}

#[test]
fn publishes_hicache_capacity() {
    let config = build_engine_config(
        &discovery(|reported| {
            reported.deployment.enable_hierarchical_cache = true;
            reported.deployment.hicache_size = 0;
            reported.deployment.hicache_ratio = Some(3.0);
            reported.deployment.hicache_write_policy = Some("write_through".into());
            reported.deployment.page_size = Some(16);
            reported.server.max_total_num_tokens = Some(100);
        }),
        DisaggregationMode::Decode,
        None,
        None,
    )
    .unwrap();

    assert_eq!(
        config.runtime_data.get("native_offloading_capacity"),
        Some(&json!({"total_tokens": 204}))
    );
}

#[test]
fn supports_deepseek_v4_hicache_capacity() {
    let capacity = |architecture: &str, host_total_tokens: Option<u64>| {
        build_engine_config(
            &discovery(|reported| {
                reported.model.architectures = vec![architecture.to_string()];
                reported.deployment.enable_hierarchical_cache = true;
                reported.deployment.hicache_size = 0;
                reported.deployment.hicache_ratio = Some(2.0);
                reported.deployment.hicache_write_policy = Some("write_back".into());
                reported.deployment.hicache_host_total_tokens = host_total_tokens;
                reported.deployment.page_size = Some(256);
                reported.server.max_total_num_tokens = Some(8192);
            }),
            DisaggregationMode::Decode,
            None,
            None,
        )
        .unwrap()
        .runtime_data
        .remove("native_offloading_capacity")
    };
    for architecture in [
        "DeepseekV4ForCausalLM",
        "DeepseekV4ForCausalLMNextN",
        "DeepseekV4ForCausalLMDSpark",
    ] {
        assert_eq!(
            capacity(architecture, None),
            Some(json!({"total_tokens": 16384})),
            "{architecture}"
        );
    }
    assert_eq!(
        capacity("DeepseekV4ForCausalLM", Some(16640)),
        Some(json!({"total_tokens": 16640}))
    );
}
