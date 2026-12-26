// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ignored by default: these drive a live TensorRT-LLM OpenEngine server.

use std::collections::HashMap;

use dynamo_backend_common::{MultimodalData, MultimodalItemRef};

use super::*;

/// Run with TRTLLM_E2E_ENDPOINT and TRTLLM_E2E_MODEL (a local metadata directory).
#[tokio::test]
#[ignore = "requires a live OpenEngine server advertising model metadata sources"]
async fn e2e_real_model_source_discovery() {
    use crate::TrtllmEngineOptions;
    use dynamo_model_card::model_card::ModelDeploymentCard;

    let endpoint = GrpcEndpoint::parse(
        &std::env::var("TRTLLM_E2E_ENDPOINT").expect("set TRTLLM_E2E_ENDPOINT"),
        "--grpc-endpoint",
    )
    .unwrap();
    let explicit_path = std::env::var("TRTLLM_E2E_MODEL").expect("set TRTLLM_E2E_MODEL");
    let (discovered, discovered_worker) =
        TrtllmEngine::connect(TrtllmEngineOptions::new(endpoint.clone(), String::new()))
            .await
            .unwrap();
    let (explicit, explicit_worker) =
        TrtllmEngine::connect(TrtllmEngineOptions::new(endpoint, explicit_path))
            .await
            .unwrap();
    let mut discovered_card =
        ModelDeploymentCard::load_from_disk(&discovered_worker.model_name, None).unwrap();
    let mut explicit_card =
        ModelDeploymentCard::load_from_disk(&explicit_worker.model_name, None).unwrap();
    let discovered_config = discovered.start(0).await.unwrap();
    let explicit_config = explicit.start(1).await.unwrap();
    assert_eq!(
        discovered_config.served_model_name,
        explicit_config.served_model_name
    );
    discovered_card.set_name(discovered_config.served_model_name.as_deref().unwrap());
    explicit_card.set_name(explicit_config.served_model_name.as_deref().unwrap());
    assert_eq!(discovered_card.mdcsum(), explicit_card.mdcsum());
    let prompt = "Hello, my name is";
    let discovered_encoding = discovered_card.tokenizer().unwrap().encode(prompt).unwrap();
    let explicit_encoding = explicit_card.tokenizer().unwrap().encode(prompt).unwrap();
    assert_eq!(
        discovered_encoding.token_ids(),
        explicit_encoding.token_ids()
    );

    let request = PreprocessedRequest::builder()
        .model(discovered_config.served_model_name.unwrap())
        .token_ids(discovered_encoding.token_ids().to_vec())
        .stop_conditions(StopConditions {
            max_tokens: Some(8),
            ..Default::default()
        })
        .sampling_options(SamplingOptions {
            temperature: Some(0.0),
            ..Default::default()
        })
        .output_options(OutputOptions::default())
        .build()
        .unwrap();
    let automatic = collect(&discovered, request.clone()).await;
    let configured = collect(&explicit, request).await;
    for outputs in [&automatic, &configured] {
        assert!(outputs.iter().any(|output| output.finish_reason.is_some()));
        assert!(outputs.iter().any(|output| !output.token_ids.is_empty()));
    }
    assert_eq!(
        automatic
            .iter()
            .flat_map(|output| output.token_ids.iter())
            .collect::<Vec<_>>(),
        configured
            .iter()
            .flat_map(|output| output.token_ids.iter())
            .collect::<Vec<_>>(),
    );
    discovered.cleanup().await.unwrap();
    explicit.cleanup().await.unwrap();
}

/// Drives a real disaggregated prefill -> decode handoff against two live
/// OpenEngine servers, each backed by a TensorRT-LLM engine with a KV cache
/// transceiver. Ignored by default; run explicitly with both endpoints:
///
/// ```text
/// TRTLLM_E2E_PREFILL_ENDPOINT=http://127.0.0.1:30001 \
/// TRTLLM_E2E_DECODE_ENDPOINT=http://127.0.0.1:30011 \
///   cargo test -p dynamo-trtllm --lib e2e_real_disagg -- --ignored --nocapture
/// ```
#[tokio::test]
#[ignore = "requires two live TensorRT-LLM OpenEngine servers with a KV transceiver"]
async fn e2e_real_disagg_handoff() {
    let prefill_endpoint = std::env::var("TRTLLM_E2E_PREFILL_ENDPOINT")
        .expect("set TRTLLM_E2E_PREFILL_ENDPOINT, e.g. http://127.0.0.1:30001");
    let decode_endpoint = std::env::var("TRTLLM_E2E_DECODE_ENDPOINT")
        .expect("set TRTLLM_E2E_DECODE_ENDPOINT, e.g. http://127.0.0.1:30011");
    let model = std::env::var("TRTLLM_E2E_MODEL")
        .unwrap_or_else(|_| "TinyLlama/TinyLlama-1.1B-Chat-v1.0".to_string());

    // `start` resolves the context length from `Control.GetModelInfo`.
    let configured = |source: String| ConfiguredModel {
        source,
        context_length: None,
        ..Default::default()
    };
    let prefill = TrtllmEngine::new(
        GrpcEndpoint::parse(&prefill_endpoint, "--grpc-endpoint").expect("valid endpoint"),
        transport(1),
        configured(model.clone()),
        DisaggregationMode::Prefill,
    );
    let decode = TrtllmEngine::new(
        GrpcEndpoint::parse(&decode_endpoint, "--grpc-endpoint").expect("valid endpoint"),
        transport(1),
        configured(model.clone()),
        DisaggregationMode::Decode,
    );
    prefill.start(0).await.expect("start prefill worker");
    decode.start(0).await.expect("start decode worker");

    // "<s> Hello, my name is" in the Llama tokenizer.
    let base = || {
        PreprocessedRequest::builder()
            .model(model.clone())
            .token_ids(vec![1, 15043, 29892, 590, 1024, 338])
            .stop_conditions(StopConditions {
                max_tokens: Some(16),
                ..Default::default()
            })
            .sampling_options(SamplingOptions {
                temperature: Some(0.0),
                ..Default::default()
            })
            .output_options(OutputOptions::default())
            .build()
            .expect("request")
    };

    // Phase 1: prefill.
    let prefill_outputs = collect(&prefill, base()).await;
    eprintln!(
        "[e2e-disagg] prefill produced {} chunk(s)",
        prefill_outputs.len()
    );
    assert!(
        prefill_outputs
            .iter()
            .all(|output| output.token_ids.is_empty()),
        "the prefill worker must not stream tokens"
    );
    let handoff = prefill_outputs
        .iter()
        .find_map(|output| output.disaggregated_params.as_deref().cloned())
        .expect("prefill terminal carries the KV handoff");
    eprintln!("[e2e-disagg] handoff = {handoff}");

    // Phase 2: decode replays the handoff.
    let mut decode_request = base();
    decode_request.prefill_result = Some(dynamo_backend_common::PrefillResult {
        disaggregated_params: handoff,
        prompt_tokens_details: None,
    });
    let decode_outputs = collect(&decode, decode_request).await;

    let mut generated = Vec::new();
    let mut terminal = None;
    for output in &decode_outputs {
        generated.extend(output.token_ids.iter().copied());
        if output.finish_reason.is_some() {
            terminal = Some(output);
        }
    }
    eprintln!("[e2e-disagg] decode generated token IDs: {generated:?}");
    let terminal = terminal.expect("a terminal output carrying a finish_reason");
    eprintln!("[e2e-disagg] finish_reason = {:?}", terminal.finish_reason);
    let usage = terminal.completion_usage.as_ref().expect("terminal usage");
    eprintln!(
        "[e2e-disagg] usage: prompt={}, completion={}",
        usage.prompt_tokens, usage.completion_tokens
    );

    assert!(
        !generated.is_empty(),
        "the decode worker must generate tokens from the prefill handoff"
    );
}

/// Both servers may share one sufficiently large GPU for local validation.
///
/// ```text
/// TRTLLM_E2E_PREFILL_ENDPOINT=http://127.0.0.1:50051 \
/// TRTLLM_E2E_DECODE_ENDPOINT=http://127.0.0.1:50052 \
/// TRTLLM_E2E_MODEL=Qwen/Qwen3-VL-2B-Instruct \
///   cargo test -p dynamo-trtllm --lib e2e_real_openengine_image_disagg -- --ignored --nocapture
/// ```
#[tokio::test]
#[ignore = "requires two live image-capable OpenEngine servers with a KV transceiver"]
async fn e2e_real_openengine_image_disagg() {
    let prefill_endpoint = std::env::var("TRTLLM_E2E_PREFILL_ENDPOINT")
        .expect("set TRTLLM_E2E_PREFILL_ENDPOINT, e.g. http://127.0.0.1:50051");
    let decode_endpoint = std::env::var("TRTLLM_E2E_DECODE_ENDPOINT")
        .expect("set TRTLLM_E2E_DECODE_ENDPOINT, e.g. http://127.0.0.1:50052");
    let model = std::env::var("TRTLLM_E2E_MODEL")
        .unwrap_or_else(|_| "Qwen/Qwen3-VL-2B-Instruct".to_string());
    let configured = |source: String| ConfiguredModel {
        source,
        context_length: None,
        ..Default::default()
    };
    let prefill = TrtllmEngine::new(
        GrpcEndpoint::parse(&prefill_endpoint, "--grpc-endpoint").expect("valid endpoint"),
        transport(1),
        configured(model.clone()),
        DisaggregationMode::Prefill,
    );
    let decode = TrtllmEngine::new(
        GrpcEndpoint::parse(&decode_endpoint, "--grpc-endpoint").expect("valid endpoint"),
        transport(1),
        configured(model.clone()),
        DisaggregationMode::Decode,
    );
    prefill.start(0).await.expect("start image prefill worker");
    decode.start(0).await.expect("start image decode worker");

    let token_ids = vec![
        151644, 872, 198, 151652, 151655, 151653, 675, 279, 7987, 504, 2115, 311, 1290, 13, 151645,
        198, 151644, 77091, 198,
    ];
    let image_request = || {
        let mut request = PreprocessedRequest::builder()
            .model(model.clone())
            .token_ids(token_ids.clone())
            .stop_conditions(StopConditions::default())
            .sampling_options(SamplingOptions {
                temperature: Some(0.0),
                ..Default::default()
            })
            .output_options(OutputOptions::default())
            .build()
            .expect("request");
        add_images(
            &mut request,
            [concat!(
                "data:image/png;base64,",
                "iVBORw0KGgoAAAANSUhEUgAAABwAAAAcCAIAAAD9b0jDAAAAK0lEQVR4nGP8z0AsYGQgVi0T0WaSAEYNHTV01NBRQ0cNHTV01NBRQwefoQBvcAI3xbX7+QAAAABJRU5ErkJggg=="
            )],
        );
        request
    };

    let prefill_outputs = collect(&prefill, image_request()).await;
    assert!(
        prefill_outputs
            .iter()
            .all(|output| output.token_ids.is_empty()),
        "the image prefill worker must not stream tokens"
    );
    let handoff = prefill_outputs
        .iter()
        .find_map(|output| output.disaggregated_params.as_deref().cloned())
        .expect("image prefill terminal carries the KV handoff");

    let mut decode_request = image_request();
    decode_request.prefill_result = Some(dynamo_backend_common::PrefillResult {
        disaggregated_params: handoff,
        prompt_tokens_details: None,
    });
    let decode_outputs = collect(&decode, decode_request).await;
    let generated = decode_outputs
        .iter()
        .flat_map(|output| output.token_ids.iter().copied())
        .collect::<Vec<_>>();
    let terminal = decode_outputs
        .iter()
        .find(|output| output.finish_reason.is_some())
        .expect("image decode terminal");
    let usage = terminal.completion_usage.as_ref().expect("terminal usage");

    assert!(
        !generated.is_empty(),
        "the image decode worker must generate"
    );
    assert!(
        usage.prompt_tokens > token_ids.len() as u32,
        "the disaggregated image prompt must report its expanded token count"
    );
}

/// Drives the real `TrtllmEngine` against a live OpenEngine gRPC server
/// (a real TensorRT-LLM engine on a GPU). Ignored by default; run explicitly with
/// a reachable endpoint:
///
/// ```text
/// TRTLLM_E2E_ENDPOINT=http://127.0.0.1:30001 \
///   cargo test -p dynamo-trtllm --lib e2e_real_openengine -- --ignored --nocapture
/// ```
#[tokio::test]
#[ignore = "requires a live TensorRT-LLM OpenEngine server; set TRTLLM_E2E_ENDPOINT"]
async fn e2e_real_openengine_server() {
    let endpoint = std::env::var("TRTLLM_E2E_ENDPOINT")
        .expect("set TRTLLM_E2E_ENDPOINT, e.g. http://127.0.0.1:30001");
    let model = std::env::var("TRTLLM_E2E_MODEL")
        .unwrap_or_else(|_| "TinyLlama/TinyLlama-1.1B-Chat-v1.0".to_string());

    let engine = TrtllmEngine::new(
        GrpcEndpoint::parse(&endpoint, "--grpc-endpoint").expect("valid endpoint"),
        transport(2),
        // `start` resolves the context length from `Control.GetModelInfo`.
        ConfiguredModel {
            source: model.clone(),
            context_length: None,
            ..Default::default()
        },
        AGG,
    );
    let config = engine
        .start(0)
        .await
        .expect("start against the live server");
    eprintln!("[e2e] connected; registered model = {}", config.model);

    // "<s> Hello, my name is" in the Llama tokenizer; any valid token IDs work.
    let mut request = PreprocessedRequest::builder()
        .model(model)
        .token_ids(vec![1, 15043, 29892, 590, 1024, 338])
        .stop_conditions(StopConditions {
            max_tokens: Some(16),
            ..Default::default()
        })
        .sampling_options(SamplingOptions {
            temperature: Some(0.0),
            ..Default::default()
        })
        .output_options(OutputOptions {
            logprobs: Some(1),
            ..Default::default()
        })
        .build()
        .expect("request");

    // The router supplies logical rank zero, including for anonymous calls.
    // Run this with native conversation affinity enabled to verify its stricter
    // request contract, and with a legacy server to verify rank-zero fallback.
    request.routing = Some(dynamo_backend_common::engine::RoutingHints {
        dp_rank: Some(0),
        ..Default::default()
    });
    let outputs = collect(&engine, request.clone()).await;
    eprintln!("[e2e] received {} stream item(s)", outputs.len());
    request.agent_context =
        Some(serde_json::from_value(json!({"session_id": "openengine-e2e-session"})).unwrap());
    for _ in 0..2 {
        let session_outputs = collect(&engine, request.clone()).await;
        assert!(
            session_outputs
                .iter()
                .any(|output| output.finish_reason.is_some())
        );
        assert!(
            session_outputs
                .iter()
                .any(|output| !output.token_ids.is_empty())
        );
    }

    let mut generated = Vec::new();
    let mut terminal = None;
    let mut saw_logprobs = false;
    for output in &outputs {
        generated.extend(output.token_ids.iter().copied());
        saw_logprobs |= output.log_probs.is_some();
        if output.finish_reason.is_some() {
            terminal = Some(output);
        }
    }
    eprintln!("[e2e] generated token IDs: {generated:?}");

    let terminal = terminal.expect("a terminal output carrying a finish_reason");
    eprintln!("[e2e] finish_reason = {:?}", terminal.finish_reason);
    let usage = terminal.completion_usage.as_ref().expect("terminal usage");
    eprintln!(
        "[e2e] usage: prompt={}, completion={}",
        usage.prompt_tokens, usage.completion_tokens
    );

    assert!(
        !generated.is_empty(),
        "expected at least one generated token"
    );
    assert_eq!(
        usage.prompt_tokens, 6,
        "prompt token count should echo the input"
    );
    assert!(
        usage.completion_tokens > 0,
        "expected nonzero completion usage"
    );
    assert!(
        saw_logprobs,
        "logprobs were requested but none were surfaced"
    );
}

const IMAGE_URI: &str = concat!(
    "data:image/png;base64,",
    "iVBORw0KGgoAAAANSUhEUgAAABwAAAAcCAIAAAD9b0jDAAAAK0lEQVR4nGP8z0AsYGQgVi0T0WaSAEYNHTV01NBRQ0cNHTV01NBRQwefoQBvcAI3xbX7+QAAAABJRU5ErkJggg=="
);

#[derive(serde::Serialize, serde::Deserialize, Debug, PartialEq, Eq)]
struct RoutingReference {
    routing_token_ids: Vec<u32>,
    expanded_prompt_len: usize,
    mm_hash: String,
}

fn routing_reference(request: &PreprocessedRequest) -> RoutingReference {
    let routing = request
        .mm_routing_info
        .as_ref()
        .expect("real MM routing metadata");
    assert!(
        routing.block_mm_infos.is_empty(),
        "Qwen3-VL uses canonical pads"
    );
    RoutingReference {
        routing_token_ids: routing.routing_token_ids.clone(),
        expanded_prompt_len: routing.expanded_prompt_len,
        mm_hash: request.extra_args.as_ref().unwrap()["mm_hashes"][0]
            .as_str()
            .expect("frontend image hash")
            .to_owned(),
    }
}

async fn image_routing_requests(model: &str, block_size: u32) -> Vec<PreprocessedRequest> {
    use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest;
    use dynamo_model_card::model_card::ModelDeploymentCard;
    use dynamo_preprocessor::OpenAIPreprocessor;

    let path = std::env::var("TRTLLM_E2E_MODEL_PATH").expect("set TRTLLM_E2E_MODEL_PATH");
    let mut card = ModelDeploymentCard::load_from_disk(&path, None).expect("pinned model snapshot");
    card.display_name = model.to_owned();
    card.model_type = dynamo_model_card::model_type::ModelType::Chat;
    card.model_input = dynamo_model_card::model_type::ModelInput::Tokens;
    card.kv_cache_block_size = block_size;
    card.runtime_config.context_length = Some(2048);
    let preprocessor = OpenAIPreprocessor::new(card).expect("real frontend preprocessor");
    // Cover complete blocks after the image, so an off-by-one expansion changes their hashes.
    let prompt = format!(
        "{}Name the colors from left to right.",
        "Inspect the image carefully and answer only with the two colors in order. ".repeat(8)
    );
    let alias = std::env::var("TRTLLM_E2E_ALIAS_IMAGE").expect("set TRTLLM_E2E_ALIAS_IMAGE");
    let mut requests = Vec::new();
    for uri in [IMAGE_URI, IMAGE_URI, alias.as_str()] {
        let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": model, "max_tokens": 64, "temperature": 0.0,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": uri}},
                {"type": "text", "text": prompt}
            ]}]
        }))
        .unwrap();
        let (request, _, _) = preprocessor
            .preprocess_request(&request, None)
            .await
            .expect("preprocess the image through the production frontend");
        let reference = routing_reference(&request);
        let pad = dynamo_kv_hashing::multimodal::pad_value_for_mm_hash(
            u64::from_str_radix(&reference.mm_hash, 16).unwrap(),
        );
        let last_image = reference
            .routing_token_ids
            .iter()
            .rposition(|&id| id == pad)
            .expect("image routing pads");
        assert!(
            last_image / block_size as usize + 2
                <= reference.expanded_prompt_len / block_size as usize,
            "fixture needs a complete text block after the image"
        );
        requests.push(request);
    }
    assert_eq!(
        routing_reference(&requests[0]),
        routing_reference(&requests[1])
    );
    assert_ne!(
        routing_reference(&requests[0]).mm_hash,
        routing_reference(&requests[2]).mm_hash
    );
    // Simulate content changing after URL identity was resolved, preserving the first hint.
    let mut changed = requests[0].clone();
    changed.multi_modal_data = Some(Arc::new(HashMap::from([(
        "image_url".into(),
        vec![MultimodalData::RawUrl(
            std::env::var("TRTLLM_E2E_CHANGED_IMAGE").expect("set TRTLLM_E2E_CHANGED_IMAGE"),
        )],
    )])));
    requests.push(changed);
    requests
}

/// The fixed token IDs are Qwen3-VL's chat-template rendering of one image
/// marker and a short question. The tiny PNG is split red/blue so a manual run
/// produces an obvious answer.
///
/// ```text
/// TRTLLM_E2E_ENDPOINT=http://127.0.0.1:50051 \
/// TRTLLM_E2E_MODEL=Qwen/Qwen3-VL-2B-Instruct \
///   cargo test -p dynamo-trtllm --lib e2e_real_openengine_image -- --ignored --nocapture
/// ```
#[tokio::test]
#[ignore = "requires a live image-capable TensorRT-LLM OpenEngine server"]
async fn e2e_real_openengine_image() {
    let endpoint = std::env::var("TRTLLM_E2E_ENDPOINT")
        .expect("set TRTLLM_E2E_ENDPOINT, e.g. http://127.0.0.1:50051");
    let model = std::env::var("TRTLLM_E2E_MODEL")
        .unwrap_or_else(|_| "Qwen/Qwen3-VL-2B-Instruct".to_string());

    let engine = TrtllmEngine::new(
        GrpcEndpoint::parse(&endpoint, "--grpc-endpoint").expect("valid endpoint"),
        transport(1),
        ConfiguredModel {
            source: model.clone(),
            context_length: None,
            ..Default::default()
        },
        AGG,
    );
    let registration = engine
        .start(0)
        .await
        .expect("start against the live image-capable server");

    let token_ids = vec![
        151644, 872, 198, 151652, 151655, 151653, 675, 279, 7987, 504, 2115, 311, 1290, 13, 151645,
        198, 151644, 77091, 198,
    ];
    let mut request = PreprocessedRequest::builder()
        .model(model.clone())
        .token_ids(token_ids.clone())
        // Leave max_tokens omitted: only TensorRT-LLM can derive the output
        // budget after expanding the image placeholder.
        .stop_conditions(StopConditions::default())
        .sampling_options(SamplingOptions {
            temperature: Some(0.0),
            ..Default::default()
        })
        .output_options(OutputOptions::default())
        .build()
        .expect("request");
    add_images(
        &mut request,
        [concat!(
            "data:image/png;base64,",
            "iVBORw0KGgoAAAANSUhEUgAAABwAAAAcCAIAAAD9b0jDAAAAK0lEQVR4nGP8z0AsYGQgVi0T0WaSAEYNHTV01NBRQ0cNHTV01NBRQwefoQBvcAI3xbX7+QAAAABJRU5ErkJggg=="
        )],
    );

    let routing = std::env::var_os("TRTLLM_E2E_IMAGE_ROUTING").is_some();
    if routing {
        let mut control = crate::proto::control_client::ControlClient::connect(endpoint.clone())
            .await
            .expect("connect routing capability client");
        let info = control
            .get_model_info(pb::GetModelInfoRequest {
                model: request.model.clone(),
            })
            .await
            .expect("read live routing capability")
            .into_inner();
        assert!(
            crate::client::has_image_routing_v1(&info),
            "the official runtime must include TRT-LLM #21125 image routing support"
        );
    }
    let block_size = registration.llm.unwrap().kv_cache_block_size.unwrap_or(0);
    let requests = if routing {
        assert!(block_size > 0, "routing requires the engine's block size");
        image_routing_requests(&model, block_size).await
    } else {
        vec![request]
    };
    let mut results = Vec::new();
    for request in requests {
        let reference = routing.then(|| routing_reference(&request));
        let outputs = collect(&engine, request).await;
        let generated = outputs
            .iter()
            .flat_map(|output| output.token_ids.iter().copied())
            .collect::<Vec<_>>();
        let terminal = outputs
            .iter()
            .find(|output| output.finish_reason.is_some())
            .expect("terminal output");
        let usage = terminal.completion_usage.as_ref().expect("terminal usage");
        assert!(!generated.is_empty(), "expected image-conditioned output");
        assert!(
            usage.prompt_tokens > token_ids.len() as u32,
            "the engine must report the expanded image prompt"
        );
        assert!(
            usage.completion_tokens > 0,
            "expected completion token usage"
        );
        if let Some(reference) = &reference {
            assert_eq!(
                usage.prompt_tokens as usize, reference.expanded_prompt_len,
                "native and frontend image expansion must agree"
            );
        }
        results.push(json!({
            "routing": reference,
            "token_ids": generated,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "cached_tokens": usage.prompt_tokens_details.as_ref().and_then(|details| details.cached_tokens),
        }));
    }
    if routing {
        let cached: Vec<u64> = results
            .iter()
            .map(|result| {
                result["cached_tokens"]
                    .as_u64()
                    .expect("authoritative cache usage")
            })
            .collect();
        assert!(
            cached[1] > cached[0],
            "repeated image must reuse its KV prefix"
        );
        assert!(
            cached[2] < cached[1],
            "a distinct UUID must isolate native cache identity"
        );
        assert!(
            cached[3] < cached[1],
            "changed content must not reuse the first image's KV prefix"
        );
    }
    if let Ok(path) = std::env::var("TRTLLM_E2E_RESULT") {
        let output = if routing {
            json!({"block_size": block_size, "cases": results})
        } else {
            results.remove(0)
        };
        std::fs::write(
            path,
            serde_json::to_vec(&output).expect("serialize image result"),
        )
        .expect("write image result");
    }
}

#[tokio::test]
#[ignore = "requires the pinned model snapshot and captured native image-routing KV events"]
async fn e2e_real_image_routing_event_conversion() {
    use dynamo_kv_events::event::KvCacheEventData;
    use dynamo_kv_events::zmq_wire::{ZmqEventNormalizer, decode_event_batch};
    use dynamo_kv_hashing::routing::{BlockHashOptions, compute_block_hash_for_seq};
    use dynamo_kv_hashing::{ExternalSequenceBlockHash, LocalBlockHash};
    use dynamo_router_protocol::worker::WorkerWithDpRank;

    let path = std::env::var("TRTLLM_E2E_ROUTING_EVENTS").expect("set TRTLLM_E2E_ROUTING_EVENTS");
    let payloads: Vec<Vec<u8>> = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let result_path = std::path::PathBuf::from(std::env::var("TRTLLM_E2E_RESULT").unwrap());
    let response: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&result_path).unwrap()).unwrap();
    let block_size = u32::try_from(response["block_size"].as_u64().unwrap()).unwrap();
    assert!(block_size > 0);
    let model = std::env::var("TRTLLM_E2E_MODEL").unwrap();
    let requests = image_routing_requests(&model, block_size).await;
    let references: Vec<_> = requests.iter().map(routing_reference).collect();
    std::fs::write(
        result_path.with_file_name("routing-reference.json"),
        serde_json::to_vec_pretty(&references).unwrap(),
    )
    .unwrap();
    let recorded: Vec<RoutingReference> = response["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| serde_json::from_value(case["routing"].clone()).unwrap())
        .collect();
    assert_eq!(
        recorded, references,
        "validate the exact routing tokens sent to the engine"
    );

    let mut normalizer = ZmqEventNormalizer::new(block_size);
    let mut blocks: HashMap<
        ExternalSequenceBlockHash,
        (Option<ExternalSequenceBlockHash>, LocalBlockHash),
    > = HashMap::new();
    let mut event_id = 0;
    for payload in payloads {
        let batch = decode_event_batch(&payload).expect("decode native event batch");
        assert_eq!(
            batch.data_parallel_rank.unwrap_or(0),
            0,
            "single-rank fixture"
        );
        for event in batch.events {
            event_id += 1;
            let Some(placement) =
                normalizer.normalize(event, event_id, WorkerWithDpRank::new(0, 0))
            else {
                continue;
            };
            if let KvCacheEventData::Stored(stored) = placement.event.data {
                let mut parent = stored.parent_hash;
                for block in stored.blocks {
                    let value = (parent, block.tokens_hash);
                    if let Some(previous) = blocks.insert(block.block_hash, value) {
                        assert_eq!(previous, value, "native block identity must be consistent");
                    }
                    parent = Some(block.block_hash);
                }
            }
        }
    }
    for reference in references {
        let expected = compute_block_hash_for_seq(
            &reference.routing_token_ids[..reference.expanded_prompt_len],
            block_size,
            BlockHashOptions::default(),
        );
        assert!(!expected.is_empty());
        let matched = blocks.keys().any(|end| {
            let mut chain = Vec::new();
            let mut cursor = Some(*end);
            while let Some(hash) = cursor {
                let Some(&(parent, tokens_hash)) = blocks.get(&hash) else {
                    return false;
                };
                chain.push(tokens_hash);
                cursor = parent;
                if chain.len() > expected.len() {
                    return false;
                }
            }
            chain.reverse();
            chain == expected
        });
        assert!(
            matched,
            "native stored tokens_hash chain must match real frontend routing for {}",
            reference.mm_hash
        );
    }
}

#[tokio::test]
#[ignore = "requires a live video-capable TensorRT-LLM OpenEngine server"]
async fn e2e_real_openengine_video() {
    let endpoint = std::env::var("TRTLLM_E2E_ENDPOINT")
        .expect("set TRTLLM_E2E_ENDPOINT, e.g. http://127.0.0.1:50051");
    let model = std::env::var("TRTLLM_E2E_MODEL")
        .unwrap_or_else(|_| "Qwen/Qwen3-VL-2B-Instruct".to_string());
    let video = std::env::var("TRTLLM_E2E_VIDEO_DATA_URI")
        .expect("set TRTLLM_E2E_VIDEO_DATA_URI to a video data URI");
    let engine = TrtllmEngine::new(
        GrpcEndpoint::parse(&endpoint, "--grpc-endpoint").expect("valid endpoint"),
        transport(1),
        ConfiguredModel {
            source: model.clone(),
            context_length: None,
            ..Default::default()
        },
        AGG,
    );
    engine
        .start(0)
        .await
        .expect("start against the live video-capable server");

    let token_ids = vec![
        151644, 872, 198, 151652, 151656, 151653, 74785, 279, 6083, 323, 1181, 11379, 304, 419,
        2766, 13, 151645, 198, 151644, 77091, 198,
    ];
    let mut request = PreprocessedRequest::builder()
        .model(model)
        .token_ids(token_ids.clone())
        .stop_conditions(StopConditions {
            max_tokens: Some(64),
            ..Default::default()
        })
        .sampling_options(SamplingOptions {
            temperature: Some(0.0),
            ..Default::default()
        })
        .output_options(OutputOptions::default())
        .build()
        .expect("request");
    request.multi_modal_data = Some(Arc::new(HashMap::from([(
        "video_url".to_string(),
        vec![MultimodalData::RawUrl(video)],
    )])));
    request.multi_modal_order = Some(vec![MultimodalItemRef {
        modality: "video_url".to_string(),
        index: 0,
    }]);

    let outputs = collect(&engine, request).await;
    let generated = outputs
        .iter()
        .flat_map(|output| output.token_ids.iter().copied())
        .collect::<Vec<_>>();
    let terminal = outputs
        .iter()
        .find(|output| output.finish_reason.is_some())
        .expect("terminal output");
    let usage = terminal.completion_usage.as_ref().expect("terminal usage");
    eprintln!(
        "[e2e-video] generated={generated:?}; usage: prompt={}, completion={}",
        usage.prompt_tokens, usage.completion_tokens
    );

    if let Ok(path) = std::env::var("TRTLLM_E2E_RESULT") {
        std::fs::write(
            path,
            serde_json::to_vec(&json!({
                "token_ids": generated,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
            }))
            .expect("serialize video result"),
        )
        .expect("write video result");
    }
    assert!(
        usage.completion_tokens > 0,
        "expected completion token usage"
    );
    assert!(!generated.is_empty(), "expected video-conditioned output");
    assert!(
        usage.prompt_tokens > token_ids.len() as u32,
        "the engine must report the expanded video prompt"
    );
}

/// Set `TRTLLM_E2E_AUDIO_DATA_URI` or `TRTLLM_E2E_AUDIO_DATA_URI_FILE` to a data URI.
#[tokio::test]
#[ignore = "requires a live audio-capable TensorRT-LLM OpenEngine server"]
async fn e2e_real_openengine_audio() {
    let endpoint = std::env::var("TRTLLM_E2E_ENDPOINT")
        .expect("set TRTLLM_E2E_ENDPOINT, e.g. http://127.0.0.1:50051");
    let model =
        std::env::var("TRTLLM_E2E_MODEL").unwrap_or_else(|_| "openai/whisper-tiny".to_string());
    let audio = match std::env::var("TRTLLM_E2E_AUDIO_DATA_URI_FILE") {
        Ok(path) => std::fs::read_to_string(path).expect("read audio data URI"),
        Err(_) => std::env::var("TRTLLM_E2E_AUDIO_DATA_URI")
            .expect("set TRTLLM_E2E_AUDIO_DATA_URI or TRTLLM_E2E_AUDIO_DATA_URI_FILE"),
    };
    let prompt = std::env::var("TRTLLM_E2E_AUDIO_PROMPT")
        .unwrap_or_else(|_| "<|startoftranscript|><|en|><|transcribe|><|notimestamps|>".into());
    let engine = TrtllmEngine::new(
        GrpcEndpoint::parse(&endpoint, "--grpc-endpoint").expect("valid endpoint"),
        transport(1),
        ConfiguredModel {
            source: model.clone(),
            context_length: None,
            ..Default::default()
        },
        AGG,
    );
    engine
        .start(0)
        .await
        .expect("start against the live audio-capable server");

    let mut request = PreprocessedRequest::builder()
        .model(model)
        .token_ids(vec![])
        .stop_conditions(StopConditions {
            max_tokens: Some(96),
            ..Default::default()
        })
        .sampling_options(SamplingOptions {
            temperature: Some(0.0),
            ..Default::default()
        })
        .output_options(OutputOptions::default())
        .build()
        .expect("request");
    request.extra_args = Some(json!({"formatted_prompt": prompt}));
    request.multi_modal_data = Some(Arc::new(HashMap::from([(
        "audio_url".to_string(),
        vec![MultimodalData::RawUrl(audio)],
    )])));

    let outputs = collect(&engine, request).await;
    let generated = outputs
        .iter()
        .flat_map(|output| output.token_ids.iter().copied())
        .collect::<Vec<_>>();
    let terminal = outputs
        .iter()
        .find(|output| output.finish_reason.is_some())
        .expect("terminal output");
    let usage = terminal.completion_usage.as_ref().expect("terminal usage");
    eprintln!(
        "[e2e-audio] generated={generated:?}; usage: prompt={}, completion={}",
        usage.prompt_tokens, usage.completion_tokens
    );

    if let Ok(path) = std::env::var("TRTLLM_E2E_RESULT") {
        std::fs::write(
            path,
            serde_json::to_vec(&json!({
                "token_ids": generated,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
            }))
            .expect("serialize audio result"),
        )
        .expect("write audio result");
    }
    assert!(
        usage.completion_tokens > 0,
        "expected completion token usage"
    );
    assert!(!generated.is_empty(), "expected audio-conditioned output");
}
