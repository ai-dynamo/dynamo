// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Command-line arguments for the SGLang sidecar.

use std::num::NonZeroUsize;

use dynamo_backend_common::WorkerConfig;
use dynamo_sglang::{DEFAULT_NATIVE_HTTP_MAX_EVENT_BYTES, SglangEngineOptions};
use dynamo_sidecar_common::SidecarArgs;

/// Parsed sidecar arguments.
#[derive(clap::Parser, Debug, Clone)]
#[command(
    name = "dynamo-sglang-sidecar",
    about = "Dynamo sidecar for an out-of-process SGLang native gRPC server."
)]
pub struct Args {
    #[command(flatten)]
    pub sidecar: SidecarArgs,

    /// Reachable host that decode workers use to connect to this prefill node's
    /// SGLang disaggregation bootstrap port. By default this is derived from
    /// SGLang's concrete `host`, then `dist_init_addr`, then a routable local
    /// address. This is required when discovery exposes only loopback or
    /// wildcard addresses.
    #[arg(long, env = "SGLANG_DISAGGREGATION_BOOTSTRAP_HOST")]
    pub bootstrap_host: Option<String>,

    /// Maximum size, in bytes, of one event line in SGLang's native `/generate`
    /// stream. Each in-flight request may buffer up to this much.
    #[arg(
        long,
        env = "DYN_SGLANG_NATIVE_HTTP_MAX_EVENT_BYTES",
        default_value_t = DEFAULT_NATIVE_HTTP_MAX_EVENT_BYTES
    )]
    pub native_http_max_event_bytes: NonZeroUsize,
}

impl Args {
    /// The engine options these arguments describe.
    pub fn engine_options(self) -> SglangEngineOptions {
        let common = self.sidecar.common;
        let structural_tag = common.structural_tag(true);
        SglangEngineOptions {
            endpoint: self.sidecar.grpc_endpoint,
            transport: self.sidecar.grpc.config(),
            bootstrap_host: self.bootstrap_host,
            native_http_max_event_bytes: self.native_http_max_event_bytes,
            worker: WorkerConfig {
                runtime: common.runtime,
                namespace: common.namespace,
                component: common.component,
                endpoint: common.endpoint,
                endpoint_types: common.endpoint_types,
                custom_jinja_template: common.custom_jinja_template,
                reasoning_parser: common.dyn_reasoning_parser,
                tool_call_parser: common.dyn_tool_call_parser,
                structural_tag,
                exclude_tools_when_tool_choice_none: common.exclude_tools_when_tool_choice_none,
                route_to_encoder: common.route_to_encoder,
                enable_rl: common.enable_rl,
                ..WorkerConfig::default()
            },
        }
    }
}
