// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo SGLang sidecar.
//!
//! Hosts [`dynamo_sglang::SglangEngine`] in a Dynamo worker beside an
//! out-of-process SGLang engine: it parses the sidecar's command line into
//! [`dynamo_sglang::SglangEngineOptions`], connects the engine, and serves it
//! on Dynamo's request, discovery and event planes.

use std::sync::Arc;

use clap::{CommandFactory, FromArgMatches};
use dynamo_backend_common::{DynamoError, WorkerConfig};
use dynamo_sglang::SglangEngine;
use dynamo_sidecar_common::SidecarStartupError;

use args::Args;

pub mod args;

/// Endpoint that SGLang's `--sidecar` launcher injects into the sidecar process.
const SGLANG_GRPC_ENDPOINT_ENV: &str = "SGLANG_GRPC_ENDPOINT";

/// Use the injected endpoint only when neither `--grpc-endpoint` nor its env var is set.
fn parse_args(argv: Vec<String>, injected_endpoint: Option<String>) -> clap::error::Result<Args> {
    let mut command = Args::command();
    if let Some(endpoint) = injected_endpoint {
        // Leaked once per process so clap can take it as `&'static str` without its
        // `string` feature, which would change the workspace's clap build.
        let endpoint: &'static str = endpoint.leak();
        command = command.mut_arg("grpc_endpoint", |arg| {
            arg.default_value(endpoint).required(false)
        });
    }
    Args::from_arg_matches(&command.try_get_matches_from(argv)?)
}

/// Parse and run the sidecar for both the Python launcher and Rust executable.
/// Startup errors retain their type so callers can preserve CLI exit codes and
/// distinguish invalid configuration from runtime failures.
pub fn run(argv: Vec<String>) -> anyhow::Result<()> {
    let args = parse_args(argv, std::env::var(SGLANG_GRPC_ENDPOINT_ENV).ok())
        .map_err(SidecarStartupError::from)?;
    let options = args.engine_options();
    options.validate().map_err(SidecarStartupError::from)?;
    let distributed_config = options.worker.runtime.to_distributed_config()?;
    dynamo_sidecar_common::run_task(|runtime, shutdown| async move {
        use dynamo_runtime::DistributedRuntime;
        use dynamo_runtime::system_status_server::SystemProbePolicy;
        let startup = async {
            let drt = DistributedRuntime::new_with_probe_policy(
                runtime.clone(),
                distributed_config,
                SystemProbePolicy::RuntimeOnly,
            )
            .await?;
            tracing::info!("Sidecar runtime connected; discovering engine metadata");
            let engine = SglangEngine::connect(options)
                .await
                .map_err(SidecarStartupError::from)?;
            Ok::<_, anyhow::Error>((drt, engine))
        };
        let runtime_shutdown = runtime.shutdown_started_token();
        let result = tokio::select! {
            biased;
            _ = shutdown.cancelled() => return Ok(()),
            _ = runtime_shutdown.cancelled() => anyhow::bail!("runtime shut down during sidecar initialization"),
            result = startup => result,
        };
        if runtime.is_shutting_down() {
            if shutdown.is_cancelled() {
                return Ok(());
            }
            anyhow::bail!("runtime shut down during sidecar initialization");
        }
        let (drt, (engine, config)) = result?;
        dynamo_backend_common::Worker::new(Arc::new(engine), config)
            .run_with_drt(drt, shutdown)
            .await
            .map_err(Into::into)
    })
}

/// Build the engine the sidecar would serve for `argv`, blocking until SGLang
/// answers. For tests that drive the sidecar's command line.
pub fn engine_from_args(argv: Vec<String>) -> Result<(SglangEngine, WorkerConfig), DynamoError> {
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
        .block_on(SglangEngine::connect(options))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn help_retains_structured_cli_exit() {
        let error = run(vec!["sidecar".into(), "--help".into()]).unwrap_err();
        let error = error.downcast::<SidecarStartupError>().unwrap();
        assert!(matches!(error, SidecarStartupError::Cli(error)
            if error.kind() == clap::error::ErrorKind::DisplayHelp));
    }

    #[test]
    fn injected_grpc_endpoint_is_used_only_without_explicit_endpoint() {
        let endpoint = |argv: &[&str]| {
            let argv = argv.iter().map(|arg| arg.to_string()).collect();
            parse_args(argv, Some("127.0.0.1:31001".into()))
                .unwrap()
                .sidecar
                .grpc_endpoint
        };

        assert_eq!(endpoint(&["sidecar"]).as_str(), "http://127.0.0.1:31001");
        assert_eq!(
            endpoint(&["sidecar", "--grpc-endpoint", "127.0.0.1:31003"]).as_str(),
            "http://127.0.0.1:31003"
        );
    }
}
