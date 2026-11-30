// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo sidecar for vLLM's released native gRPC API.
//!
//! Hosts [`dynamo_vllm::VllmEngine`] in a Dynamo worker beside an
//! out-of-process vLLM engine: it parses the sidecar's command line into
//! [`dynamo_vllm::VllmEngineOptions`] and connects the engine once the shared
//! sidecar runner has started probes and connected the runtime.

use std::future::Future;

use dynamo_backend_common::{DynamoError, RuntimeConfig, WorkerConfig};
use dynamo_sidecar_common::{EngineBootstrapResult, SidecarStartupError};
use dynamo_vllm::VllmEngine;

use args::Args;

pub mod args;

/// Parse the process's command line without connecting; discovery runs after
/// probe startup.
pub fn from_cli() -> Result<
    (
        RuntimeConfig,
        impl Future<Output = EngineBootstrapResult<VllmEngine>>,
    ),
    DynamoError,
> {
    bootstrap(<Args as clap::Parser>::parse())
}

/// Parse embedded launcher arguments now, then discover metadata after the
/// shared sidecar runner has started probes and connected the runtime.
///
/// Retains Clap's structured exit error so embedded callers can distinguish
/// help and version output from Dynamo startup failures.
pub fn try_from_args_async(
    argv: Vec<String>,
) -> Result<
    (
        RuntimeConfig,
        impl Future<Output = EngineBootstrapResult<VllmEngine>>,
    ),
    SidecarStartupError,
> {
    let args = <Args as clap::Parser>::try_parse_from(argv)?;
    Ok(bootstrap(args)?)
}

fn bootstrap(
    args: Args,
) -> Result<
    (
        RuntimeConfig,
        impl Future<Output = EngineBootstrapResult<VllmEngine>>,
    ),
    DynamoError,
> {
    let options = args.engine_options();
    options.validate()?;
    Ok((options.worker.runtime.clone(), VllmEngine::connect(options)))
}

/// Build the engine the sidecar would serve for `argv`, blocking until vLLM
/// answers. For tests that drive the sidecar's command line.
pub fn engine_from_args(argv: Vec<String>) -> Result<(VllmEngine, WorkerConfig), DynamoError> {
    let options = <Args as clap::Parser>::try_parse_from(argv)
        .map_err(|error| SidecarStartupError::from(error).into_dynamo())?
        .engine_options();
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| {
            DynamoError::builder()
                .error_type(dynamo_backend_common::ErrorType::Backend(
                    dynamo_backend_common::BackendError::EngineShutdown,
                ))
                .message(format!("bootstrap runtime: {error}"))
                .build()
        })?
        .block_on(VllmEngine::connect(options))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_rl_world_size_is_rejected() {
        let error = match engine_from_args(
            [
                "dynamo-vllm-sidecar",
                "--grpc-endpoint",
                "http://127.0.0.1:1",
                "--vllm-http-endpoint",
                "http://worker:8120",
                "--enable-rl",
                "--vllm-rl-world-size",
                "0",
            ]
            .map(str::to_string)
            .to_vec(),
        ) {
            Ok(_) => panic!("configured world size must be positive"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("--vllm-rl-world-size"));
    }
}
