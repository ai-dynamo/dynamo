// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! This module contains tools to gather a prompt from a user, forward it to an engine and return
//! the response.
//! See the Input enum for the inputs available. Input::Http (OpenAI compatible HTTP server)
//! and Input::Text (interactive chat) are good places to start.
//! The main entry point is `run_input`.

use std::{
    fmt,
    io::{IsTerminal as _, Read as _},
    str::FromStr,
};

pub mod endpoint;
pub mod grpc;
pub mod http;
pub mod text;
pub mod zmq;

use dynamo_kv_router::plugins::host::RouterPlugins;
use dynamo_runtime::protocols::ENDPOINT_SCHEME;

use crate::http::service::FrontendRouteExtension;

/// The various ways of connecting prompts to an engine
#[derive(PartialEq)]
pub enum Input {
    /// Run an OpenAI compatible HTTP server
    Http,

    /// Single prompt on stdin
    Stdin,

    /// Interactive chat
    Text,

    /// Pull requests from a namespace/component/endpoint path.
    Endpoint(String),

    // Run an KServe compatible gRPC server
    Grpc,

    /// Experimental: relay robot action-policy sessions from a ZeroMQ ROUTER socket
    /// bound at this endpoint. Parsed from `zmq` or `zmq:<endpoint>`.
    Zmq(String),
}

impl FromStr for Input {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Input::try_from(s)
    }
}

impl TryFrom<&str> for Input {
    type Error = anyhow::Error;

    fn try_from(s: &str) -> anyhow::Result<Self> {
        match s {
            "http" => Ok(Input::Http),
            "grpc" => Ok(Input::Grpc),
            "text" => Ok(Input::Text),
            "stdin" => Ok(Input::Stdin),
            "zmq" => Ok(Input::Zmq(zmq::DEFAULT_ENDPOINT.to_string())),
            zmq_input if zmq_input.starts_with("zmq:") => {
                Ok(Input::Zmq(zmq_input["zmq:".len()..].to_string()))
            }
            endpoint_path if endpoint_path.starts_with(ENDPOINT_SCHEME) => {
                Ok(Input::Endpoint(endpoint_path.to_string()))
            }
            e => Err(anyhow::anyhow!("Invalid in= option '{e}'")),
        }
    }
}

impl fmt::Display for Input {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let s = match self {
            Input::Http => "http",
            Input::Grpc => "grpc",
            Input::Text => "text",
            Input::Stdin => "stdin",
            Input::Endpoint(path) => path,
            Input::Zmq(endpoint) => return write!(f, "zmq:{endpoint}"),
        };
        write!(f, "{s}")
    }
}

impl Default for Input {
    fn default() -> Self {
        if std::io::stdin().is_terminal() {
            Input::Text
        } else {
            Input::Stdin
        }
    }
}

/// Run the given engine (EngineConfig) connected to an input.
/// Does not return until the input exits.
/// For Input::Endpoint pass a DistributedRuntime. For everything else pass either a Runtime or a
/// DistributedRuntime.
pub async fn run_input(
    drt: dynamo_runtime::DistributedRuntime,
    in_opt: Input,
    engine_config: super::EngineConfig,
) -> anyhow::Result<()> {
    run_input_with_frontend_route_extensions(drt, in_opt, engine_config, Vec::new()).await
}

/// Run the given engine (EngineConfig) connected to an input, with optional
/// frontend route extensions.
pub async fn run_input_with_frontend_route_extensions(
    drt: dynamo_runtime::DistributedRuntime,
    in_opt: Input,
    engine_config: super::EngineConfig,
    frontend_route_extensions: Vec<FrontendRouteExtension>,
) -> anyhow::Result<()> {
    run_input_with_plugins_and_extensions(
        drt,
        in_opt,
        engine_config,
        RouterPlugins::default(),
        frontend_route_extensions,
    )
    .await
}

/// Run the given engine (EngineConfig) connected to an input, installing
/// statically linked router plugins and optional system route extensions.
pub async fn run_input_with_plugins_and_extensions(
    drt: dynamo_runtime::DistributedRuntime,
    in_opt: Input,
    engine_config: super::EngineConfig,
    plugins: RouterPlugins,
    frontend_route_extensions: Vec<FrontendRouteExtension>,
) -> anyhow::Result<()> {
    // A bad or conflicting parser setting stops startup here, not a request later.
    dynamo_frontend_protocols::parser_version::validate_parser_environment()?;
    if !matches!(&in_opt, Input::Http | Input::Grpc | Input::Zmq(_))
        && !frontend_route_extensions.is_empty()
    {
        anyhow::bail!(
            "frontend route extensions are only supported by inputs with an HTTP system listener"
        );
    }
    if matches!(&in_opt, Input::Endpoint(_)) && plugins.has_custom_plugins() {
        anyhow::bail!("linked router plugins require a frontend input");
    }

    // Registered before initialization, not after: `spawn_workers` reads the
    // registration count to decide whether the process-wide sinks follow the
    // caller's token, and this input owns their teardown.
    let active_input = dynamo_telemetry::request_trace::ActiveInput::register();

    // HTTP, gRPC, ZMQ, and text run through the frontend host, which initializes the
    // trace sinks itself.
    if matches!(&in_opt, Input::Endpoint(_)) {
        crate::frontend_input::initialize_trace_sinks(&drt, &engine_config).await;
    }

    let result = match in_opt {
        Input::Http => {
            http::HttpFrontend::default()
                .frontend_route_extensions(frontend_route_extensions)
                .plugins(plugins)
                .run(drt, engine_config)
                .await
        }
        Input::Grpc => {
            grpc::run_with_options(drt, engine_config, plugins, frontend_route_extensions).await
        }
        Input::Text => text::run_with_plugins(drt, None, engine_config, plugins).await,
        Input::Stdin => {
            let mut prompt = String::new();
            std::io::stdin().read_to_string(&mut prompt).unwrap();
            text::run_with_plugins(drt, Some(prompt), engine_config, plugins).await
        }
        Input::Endpoint(path) => endpoint::run(drt, path, engine_config).await,
        Input::Zmq(endpoint) => {
            zmq::run(
                drt,
                endpoint,
                engine_config,
                plugins,
                frontend_route_extensions,
            )
            .await
        }
    };

    // Nothing above this frame waits for the sinks; the caller's next step is
    // process exit. The result is carried across so a failing input still
    // drains, and the drain itself only happens once the last input has
    // finished, because several can share one process.
    active_input.release_and_drain().await;

    result
}
