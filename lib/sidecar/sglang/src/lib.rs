// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo SGLang sidecar.
//!
//! Hosts [`dynamo_sglang::SglangEngine`] in a Dynamo worker beside an
//! out-of-process SGLang engine: it parses the sidecar's command line into
//! [`dynamo_sglang::SglangEngineOptions`], and builds the engine with the
//! `sglang` plugin's factory, with those settings as its parameters, once the
//! shared sidecar runner has started probes and connected the runtime.

use clap::{CommandFactory, FromArgMatches};
use dynamo_backend_common::plugins::{EngineHost, EngineTarget};
use dynamo_sglang::plugin::{self, SglangParameters};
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
    // Build the engine with the `sglang` plugin's factory, as a direct frontend does, with this
    // command line as its parameters.
    let factory = plugin::engine_factory(SglangParameters::from_options(&options));
    let runtime = options.worker.runtime.clone();
    let target = EngineTarget::new(
        options.endpoint.as_str(),
        EngineHost::Sidecar,
        options.worker,
    );
    // The factory runs inside the future, on the sidecar's runtime.
    dynamo_sidecar_common::run_engine((runtime, async move { factory(target).await }))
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
