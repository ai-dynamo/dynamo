// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo sidecar for NVIDIA Triton Inference Server's KServe v2 gRPC and HTTP APIs.
//!
//! Parses the sidecar's command line into [`dynamo_triton::TritonEngineOptions`], builds the engines with [`dynamo_triton::connect`] once the shared sidecar runner has started probes and connected the runtime, and hosts each model's engine in its own Dynamo worker.

use std::sync::Arc;

use anyhow::Context;
use clap::{CommandFactory, FromArgMatches};
use dynamo_backend_common::{RawEngine, Worker, WorkerConfig};
use dynamo_runtime::DistributedRuntime;
use dynamo_triton::TritonEngineOptions;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

use args::Args;

mod args;

/// Run the sidecar from the command line until a model worker stops or the process receives SIGTERM or SIGINT.
///
/// Parses and validates the command line, then writes the resolved endpoints to their environment variables for subprocesses.
/// Call this before starting any other thread: it modifies the process environment.
pub fn run() -> anyhow::Result<()> {
    let matches = Args::command().get_matches();
    let mut args = Args::from_arg_matches(&matches).unwrap_or_else(|error| error.exit());
    args.validate().map_err(anyhow::Error::msg)?;
    let options = args.engine_options();
    options.validate()?;
    // Logging starts with the runtime, after parsing, so `run` logs these.
    let parsed_values = args.parsed_values(&matches);
    for (name, value) in args.endpoint_env() {
        // SAFETY: `main` calls `run` first, and this runs before `run_with_drt` starts the Tokio runtime, while the process has one thread.
        unsafe { std::env::set_var(name, value) };
    }
    // The shared runner races `bootstrap` against SIGTERM and SIGINT, so a signal stops the sidecar while it is still connecting to Triton.
    dynamo_sidecar_common::run_with_drt(
        options.worker.runtime.clone(),
        bootstrap(options, parsed_values),
        serve,
    )
}

/// Connect to Triton and build the engine of every model to register.
async fn bootstrap(
    options: TritonEngineOptions,
    parsed_values: Vec<(&'static str, String)>,
) -> anyhow::Result<Vec<(Arc<dyn RawEngine>, WorkerConfig)>> {
    for (option, value) in parsed_values {
        tracing::debug!(option, value, "Parsed");
    }
    Ok(dynamo_triton::connect(options).await?)
}

/// Serve every model in `engines` until one model worker stops or `shutdown` is cancelled.
async fn serve(
    drt: DistributedRuntime,
    engines: Vec<(Arc<dyn RawEngine>, WorkerConfig)>,
    shutdown: CancellationToken,
) -> anyhow::Result<()> {
    let mut workers = JoinSet::new();
    for (engine, worker_config) in engines {
        let drt = drt.clone();
        let shutdown = shutdown.clone();
        workers.spawn(async move {
            Worker::new_raw(engine, worker_config)
                .run_with_drt(drt, shutdown)
                .await
                .map_err(anyhow::Error::from)
        });
    }

    let first = workers
        .join_next()
        .await
        .context("Triton sidecar started without model workers")?;
    shutdown.cancel();
    let mut result = first.context("Triton model worker task panicked")?;
    while let Some(joined) = workers.join_next().await {
        match joined {
            Ok(Ok(())) => {}
            Ok(Err(error)) if result.is_ok() => result = Err(error),
            Err(error) if result.is_ok() => {
                result = Err(anyhow::Error::new(error).context("Triton model worker task panicked"))
            }
            _ => {}
        }
    }
    result
}
