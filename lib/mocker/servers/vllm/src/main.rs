// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use tonic_health_v14 as tonic_health;
use tonic_v14 as tonic;

use std::net::SocketAddr;

use anyhow::Context;
use clap::Parser;
use dynamo_backend_common::transport::DEFAULT_MAX_GRPC_MESSAGE_SIZE;
use dynamo_mocker::common::protocols::MockerConfig;
use dynamo_vllm::proto::control_server::ControlServer;
use dynamo_vllm::proto::inference_server::InferenceServer;
use dynamo_vllm_mocker::{MockerServerConfig, ServerMode, VllmMockerService};

/// vLLM's health service for whether it takes new requests (vLLM 0.34.0+).
const READINESS_SERVICE: &str = "readiness";

#[derive(Parser, Debug)]
#[command(
    name = "dynamo-vllm-mocker-server",
    about = "Run a CPU-only, Mocker-backed implementation of vLLM's native gRPC API"
)]
struct Args {
    /// Address on which to expose the vLLM-compatible gRPC service.
    #[arg(long, default_value = "127.0.0.1:30001")]
    listen: SocketAddr,

    /// Model name exposed by the mock server.
    #[arg(long, default_value = "mocker-model")]
    model: String,

    /// Accept opaque image payloads and advertise multimodal support.
    #[arg(long)]
    supports_multimodal: bool,

    /// Wire-level serving role to emulate.
    #[arg(long, value_enum, default_value_t = ServerMode::Aggregated)]
    disaggregation_mode: ServerMode,

    /// Seed for deterministic synthetic token IDs and logprobs.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Maximum number of admitted RPCs, including requests queued by Mocker.
    #[arg(long, default_value_t = 256)]
    max_concurrent_requests: usize,

    /// Partial Mocker engine configuration as inline JSON or a JSON file path.
    #[arg(long)]
    extra_engine_args: Option<String>,
}

fn load_engine_args(value: Option<&str>) -> anyhow::Result<MockerConfig> {
    let args = match value {
        None => MockerConfig::default(),
        Some(value) if value.trim_start().starts_with('{') => {
            MockerConfig::from_json_str(value).map_err(anyhow::Error::msg)?
        }
        Some(path) => MockerConfig::from_json_file(std::path::Path::new(path))
            .map_err(anyhow::Error::msg)
            .with_context(|| format!("failed to load --extra-engine-args from {path}"))?,
    };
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
    let service = VllmMockerService::new(
        MockerServerConfig {
            model: args.model,
            mode: args.disaggregation_mode,
            supports_multimodal: args.supports_multimodal,
            seed: args.seed,
            max_concurrent_requests: args.max_concurrent_requests,
        },
        engine_args,
    )?;

    tracing::info!(
        listen = %args.listen,
        model = %service.config().model,
        mode = %service.config().mode,
        "starting Mocker-backed vLLM gRPC server"
    );
    let (health, health_service) = tonic_health::server::health_reporter();
    health
        .set_serving::<ControlServer<VllmMockerService>>()
        .await;
    health
        .set_serving::<InferenceServer<VllmMockerService>>()
        .await;
    // The mocker has no pause or sleep, so it always takes new requests.
    health
        .set_service_status(READINESS_SERVICE, tonic_health::ServingStatus::Serving)
        .await;
    tonic::transport::Server::builder()
        .add_service(
            InferenceServer::new(service.clone())
                .max_decoding_message_size(DEFAULT_MAX_GRPC_MESSAGE_SIZE)
                .max_encoding_message_size(DEFAULT_MAX_GRPC_MESSAGE_SIZE),
        )
        .add_service(ControlServer::new(service))
        .add_service(health_service)
        .serve_with_shutdown(args.listen, async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
