// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use tonic_health_v14 as tonic_health;
use tonic_v14 as tonic;

use std::net::SocketAddr;
use std::path::Path;

use anyhow::{Context, bail};
use clap::Parser;
use dynamo_mocker::common::protocols::EngineType;
use dynamo_mocker::common::protocols::MockerConfig;
use dynamo_trtllm::proto::control_server::ControlServer;
use dynamo_trtllm::proto::inference_server::InferenceServer;
use dynamo_trtllm_mocker::{MockerServerConfig, ServerMode, TrtllmMockerService};
use serde_json::{Map, Value};

#[derive(Parser, Debug)]
#[command(
    name = "dynamo-trtllm-mocker-server",
    about = "Run a CPU-only, Mocker-backed implementation of TensorRT-LLM's OpenEngine gRPC API"
)]
struct Args {
    /// Address on which to expose the OpenEngine gRPC services.
    #[arg(long, default_value = "127.0.0.1:30001")]
    listen: SocketAddr,

    /// Model identity reported by Control.GetModelInfo, which is the name the
    /// sidecar registers and the frontend serves. A request naming a different
    /// model is still served: the real engine serves one, so rejecting a
    /// mismatch would fail requests that work in production. Only an empty
    /// model is refused.
    #[arg(long, default_value = "mocker-model")]
    model: String,

    /// Wire-level serving role to emulate.
    #[arg(long, value_enum, default_value_t = ServerMode::Aggregated)]
    disaggregation_mode: ServerMode,

    /// Seed for deterministic synthetic token IDs and logprobs.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Maximum context length exposed by Control.GetModelInfo. The sidecar
    /// refuses to start without a positive value, and turns an omitted
    /// max_tokens into `context_length - prompt_len`; combined with the
    /// TensorRT-LLM reserve-at-admission policy, a large value here makes
    /// capacity rejection likely on a small KV pool.
    #[arg(long, default_value_t = 32_768)]
    context_length: u32,

    /// TensorRT-LLM's context_parallel_size, reported by Control.GetServerInfo.
    /// With chunked prefill disabled in --extra-engine-args, a prompt other
    /// than a generation-only one is rejected when its length divided by this
    /// exceeds the engine's max_num_batched_tokens.
    #[arg(long, default_value_t = 1)]
    context_parallel_size: u32,

    /// Maximum number of admitted RPCs, including requests queued by Mocker.
    #[arg(long, default_value_t = 256)]
    max_concurrent_requests: usize,

    /// Host published in the disaggregated handoff's KV endpoint.
    #[arg(long, default_value = "127.0.0.1")]
    kv_host: String,

    /// Port published in the disaggregated handoff's KV endpoint.
    #[arg(long, default_value_t = 5_600)]
    kv_port: u16,

    /// Partial Mocker engine configuration as inline JSON or a JSON file path.
    #[arg(long)]
    extra_engine_args: Option<String>,
}

/// Rewrites the caller's object rather than deserializing it directly: the
/// serde default for `engine_type` is vllm, so a missing key would silently
/// select the wrong scheduler.
fn load_engine_args(value: Option<&str>) -> anyhow::Result<MockerConfig> {
    let mut object = match value {
        None => Map::new(),
        Some(value) if value.trim_start().starts_with('{') => serde_json::from_str::<Value>(value)
            .context("failed to parse inline --extra-engine-args JSON")?
            .as_object()
            .cloned()
            .context("--extra-engine-args must be a JSON object")?,
        Some(path) => serde_json::from_str::<Value>(
            &std::fs::read_to_string(Path::new(path))
                .with_context(|| format!("failed to read --extra-engine-args from {path}"))?,
        )
        .with_context(|| format!("failed to parse --extra-engine-args from {path}"))?
        .as_object()
        .cloned()
        .context("--extra-engine-args must be a JSON object")?,
    };

    let rank = object
        .entry("engine")
        .or_insert_with(|| serde_json::json!({}))
        .as_object_mut()
        .context("engine must be a JSON object")?;
    rank.entry("backend")
        .or_insert_with(|| Value::String("trtllm".to_owned()));
    let args = MockerConfig::from_value(Value::Object(object))
        .context("invalid Mocker engine arguments")?;
    if args.backend != EngineType::Trtllm {
        bail!("--extra-engine-args backend must be trtllm");
    }
    Ok(args)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let engine_args = load_engine_args(args.extra_engine_args.as_deref())?;
    let service = TrtllmMockerService::new(
        MockerServerConfig {
            model: args.model,
            mode: args.disaggregation_mode,
            seed: args.seed,
            context_length: args.context_length,
            context_parallel_size: args.context_parallel_size,
            max_concurrent_requests: args.max_concurrent_requests,
            kv_host: args.kv_host,
            kv_port: args.kv_port,
            is_request_recording_enabled: false,
        },
        engine_args,
    )?;

    let (health_reporter, health_service) = tonic_health::server::health_reporter();
    health_reporter
        .set_serving::<InferenceServer<TrtllmMockerService>>()
        .await;
    health_reporter
        .set_serving::<ControlServer<TrtllmMockerService>>()
        .await;

    tracing::info!(
        listen = %args.listen,
        model = %service.config().model,
        mode = %service.config().mode,
        "starting Mocker-backed TensorRT-LLM OpenEngine gRPC server"
    );
    tonic::transport::Server::builder()
        .add_service(health_service)
        .add_service(InferenceServer::new(service.clone()))
        .add_service(ControlServer::new(service.clone()))
        .serve_with_shutdown(args.listen, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    // Stop the scheduler at a defined point and surface anything it collected,
    // rather than leaving it to whenever the last service clone is dropped.
    service.shutdown().await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_loader_defaults_to_trtllm() {
        let args = load_engine_args(Some(r#"{"engine":{"block_size":4}}"#)).unwrap();
        assert_eq!(args.backend, EngineType::Trtllm);
        assert_eq!(args.block_size, 4);
    }

    #[test]
    fn engine_loader_materializes_the_trtllm_block_size() {
        let args = load_engine_args(None).unwrap();
        assert_eq!(args.backend, EngineType::Trtllm);
        assert_eq!(args.block_size, 32);
    }

    #[test]
    fn engine_loader_rejects_another_engine_type() {
        let error = load_engine_args(Some(r#"{"engine":{"backend":"vllm"}}"#)).unwrap_err();
        assert!(error.to_string().contains("must be trtllm"), "{error}");
    }
}
