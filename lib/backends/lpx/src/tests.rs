// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fixtures shared by the test modules in `tests/`, which are grouped by the
//! surface they cover.

use std::num::NonZeroUsize;
use std::time::Duration;

use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig};
use dynamo_backend_common::{
    BackendError, DisaggregationMode, DynamoError, ErrorType, GenerateContext, LLMEngine,
    LLMEngineOutput, OutputOptions, PrefillResult, PreprocessedRequest, PromptTokensDetails,
    SamplingOptions, StopConditions, WorkerConfig,
};
use futures::StreamExt;
use serde_json::{Value, json};

use crate::engine::{LpxEngine, LpxEngineOptions};
use crate::model::DiscoveredEngine;
use crate::pb;

mod convert;
mod engine;
mod fake;
mod handoff;
mod load;
mod model;

use fake::{FakeEngine, FakeServer};

const AGG: DisaggregationMode = DisaggregationMode::Aggregated;
const DECODE: DisaggregationMode = DisaggregationMode::Decode;

/// The served name the fake engine reports.
const SERVED: &str = "llama32-1b";
const MODEL_PATH: &str = "/models/Llama-3.2-1B-Instruct";

/// An aggregated request with every field the sidecar accepts set, stop
/// strings included.
fn request() -> PreprocessedRequest {
    PreprocessedRequest::builder()
        .model(SERVED.to_string())
        .token_ids(vec![128000, 9906, 1917])
        .stop_conditions(StopConditions {
            max_tokens: Some(16),
            min_tokens: Some(1),
            stop: Some(vec!["done".to_string()]),
            stop_token_ids: Some(vec![128009, 7]),
            stop_token_ids_hidden: Some(vec![128009, 128001]),
            ignore_eos: Some(false),
            ..Default::default()
        })
        .sampling_options(SamplingOptions {
            temperature: Some(0.5),
            top_p: Some(0.75),
            top_k: Some(4),
            min_p: Some(0.25),
            seed: Some(123),
            presence_penalty: Some(0.125),
            frequency_penalty: Some(0.375),
            repetition_penalty: Some(1.5),
            ..Default::default()
        })
        .output_options(OutputOptions::default())
        .build()
        .expect("request")
}

/// The vLLM 0.30 `kv_transfer_params` a prefill worker hands to decode
/// (golden vector G1).
fn vllm_params() -> Value {
    json!({
        "do_remote_prefill": true,
        "do_remote_decode": false,
        "remote_block_ids": [[3, 4]],
        "remote_engine_id": "engine",
        "remote_request_id": "request",
        "remote_host": "10.0.0.2",
        "remote_port": 5600,
        "tp_size": 1,
        "pp_size": 1,
        "dcp_size": 1,
        "remote_num_tokens": 40,
        "remote_blocks_expiry_time": null,
        "transfer_mode": "pull"
    })
}

/// The wrapped shape the Python `dynamo.vllm` prefill worker emits.
fn wrapped(params: Value) -> Value {
    json!({ "kv_transfer_params": params })
}

fn prefill_result(disaggregated_params: Value, cached_tokens: Option<u32>) -> PrefillResult {
    PrefillResult {
        disaggregated_params,
        prompt_tokens_details: cached_tokens.map(|cached| PromptTokensDetails {
            cached_tokens: Some(cached),
            ..Default::default()
        }),
    }
}

/// A decode leg carrying the G1 handoff in the wrapped shape.
fn decode_request() -> PreprocessedRequest {
    let mut request = request();
    request.prefill_result = Some(prefill_result(wrapped(vllm_params()), Some(1)));
    request
}

fn namespaced_decode_request(namespace: Option<&str>) -> (PreprocessedRequest, pb::KvOptions) {
    let mut request = decode_request();
    request.routing_mut().cache_namespace = namespace.map(str::to_owned);
    let prefill = request.prefill_result.as_ref().unwrap();
    let kv = pb::KvOptions {
        session: Some(crate::handoff::decode_session(prefill).expect("valid handoff")),
        cache_salt: namespace.filter(|ns| !ns.is_empty()).map(str::to_owned),
        ..Default::default()
    };
    (request, kv)
}

/// One connection, retried at an interval the CLI cannot express.
fn transport() -> GrpcTransportConfig {
    GrpcTransportConfig {
        connections: NonZeroUsize::MIN,
        retry_interval: Duration::from_millis(10),
        startup_deadline: Duration::from_secs(5),
        ..Default::default()
    }
}

/// The fake engine in `mode`, as the sidecar identifies it.
fn discovered(mode: DisaggregationMode) -> DiscoveredEngine {
    DiscoveredEngine::check(fake::server_info(mode), fake::model_info(), mode)
        .expect("the fake is accepted")
}

fn model_with_cache_salt(supported: bool) -> pb::ModelInfo {
    let mut model = fake::model_info();
    let generation = model.generation.get_or_insert_default();
    generation.supports_cache_salt = Some(supported);
    model
}

fn discovered_with_cache_salt(mode: DisaggregationMode, supported: bool) -> DiscoveredEngine {
    let model = model_with_cache_salt(supported);
    DiscoveredEngine::check(fake::server_info(mode), model, mode).expect("the fake is accepted")
}

/// An engine in `mode` for `server` that skipped the bootstrap, as if it
/// had passed, and started.
async fn started(server: &FakeServer, mode: DisaggregationMode) -> LpxEngine {
    let discovered = discovered(mode);
    let engine_config = discovered.engine_config();
    let engine = LpxEngine::new(
        GrpcEndpoint::parse(&server.endpoint, "--grpc-endpoint").expect("valid test endpoint"),
        transport(),
        discovered,
        engine_config,
    );
    engine.start(0).await.expect("start");
    engine
}

async fn discover_and_start(server: &FakeServer, mode: DisaggregationMode) -> LpxEngine {
    let mut options = options(&server.endpoint);
    options.worker.disaggregation_mode = mode;
    options.transport = transport();
    let (engine, _) = discover(options).await.expect("discover");
    engine.start(0).await.expect("start");
    engine
}

/// Runs one request to the end of its stream.
async fn collect(
    engine: &LpxEngine,
    request: PreprocessedRequest,
) -> Vec<Result<LLMEngineOutput, DynamoError>> {
    let context = dynamo_backend_common::testing::mock_context();
    engine
        .generate(request, GenerateContext::new(context, None))
        .await
        .expect("generate opens a stream")
        .collect()
        .await
}

/// Options for an engine at `endpoint`, as the sidecar's defaults would give
/// them, retried every second.
fn options(endpoint: &str) -> LpxEngineOptions {
    let endpoint = GrpcEndpoint::parse(endpoint, "--grpc-endpoint").expect("valid test endpoint");
    let mut options = LpxEngineOptions::new(endpoint, MODEL_PATH);
    options.transport.retry_interval = Duration::from_secs(1);
    options
}

/// Runs the bootstrap the sidecar defers.
async fn discover(options: LpxEngineOptions) -> Result<(LpxEngine, WorkerConfig), DynamoError> {
    LpxEngine::connect(options).await
}

fn assert_backend(error: &DynamoError, expected: BackendError) {
    assert_eq!(
        error.error_type(),
        ErrorType::Backend(expected),
        "unexpected error: {error}"
    );
}

#[tokio::test]
async fn openengine_conformance() {
    let fake = FakeEngine::new(AGG);
    fake.set_load(fake::Load::Used(10));
    let server = FakeServer::start(fake).await;
    let (engine, _) = discover(options(&server.endpoint)).await.expect("discover");
    let mut first = Some(engine);
    dynamo_backend_common::testing::run_conformance(|| {
        first.take().unwrap_or_else(|| {
            let metadata = discovered(AGG);
            let config = metadata.engine_config();
            LpxEngine::new(
                GrpcEndpoint::parse(&server.endpoint, "--grpc-endpoint").expect("valid endpoint"),
                transport(),
                metadata,
                config,
            )
        })
    })
    .await
    .expect("LPX conformance");
}
