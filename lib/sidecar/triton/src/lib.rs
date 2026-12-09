// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo sidecar for NVIDIA Triton Inference Server's KServe v2 gRPC and HTTP APIs.
//!
//! Parses the sidecar's command line into [`dynamo_triton::TritonEngineOptions`], builds the engines with the `triton` plugin's factory, with those settings as its parameters, once the shared sidecar runner has started probes and connected the runtime, and hosts each model's engine in its own Dynamo worker.

use clap::{CommandFactory, FromArgMatches};
use dynamo_backend_common::plugins::{EngineHost, EngineTarget};
use dynamo_triton::plugin::{self, TritonParameters};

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
        // SAFETY: `main` calls `run` first, and this runs before `run_engine` starts the Tokio runtime, while the process has one thread.
        unsafe { std::env::set_var(name, value) };
    }
    let Some((url, parameters)) = TritonParameters::from_options(&options) else {
        anyhow::bail!("give Triton's gRPC or HTTP endpoint");
    };
    // Build with the `triton` plugin's factory, on the sidecar's runtime; `run_engine` serves
    // every model's worker until one stops or a signal arrives.
    let factory = plugin::engine_factory(parameters);
    let runtime = options.worker.runtime.clone();
    let target = EngineTarget::new(url, EngineHost::Sidecar, options.worker);
    dynamo_sidecar_common::run_engine((runtime, async move {
        for (option, value) in parsed_values {
            tracing::debug!(option, value, "Parsed");
        }
        factory(target).await
    }))
}
