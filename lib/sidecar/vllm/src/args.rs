// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_backend_common::WorkerConfig;
use dynamo_sidecar_common::{HttpEndpoint, SidecarArgs};
use dynamo_vllm::VllmEngineOptions;

use std::num::NonZeroU32;

fn parse_http_endpoint(raw: &str) -> Result<HttpEndpoint, String> {
    HttpEndpoint::parse(raw, "--vllm-http-endpoint").map_err(|error| error.to_string())
}

#[derive(clap::Parser, Clone, Debug)]
#[command(
    name = "dynamo-vllm-sidecar",
    about = "Run a Dynamo worker against vLLM's native gRPC service"
)]
pub struct Args {
    #[command(flatten)]
    pub sidecar: SidecarArgs,

    /// Optional controller-routable vLLM HTTP base URL for RL compatibility operations.
    #[arg(
        long,
        env = "VLLM_HTTP_ENDPOINT",
        value_parser = parse_http_endpoint
    )]
    pub vllm_http_endpoint: Option<HttpEndpoint>,

    /// Optional total RL process world size for vLLM versions that omit it from gRPC metadata.
    ///
    /// The value includes tensor, pipeline, prefill-context, and data parallelism.
    #[arg(long, env = "DYN_VLLM_RL_WORLD_SIZE")]
    pub vllm_rl_world_size: Option<NonZeroU32>,
}

impl Args {
    /// The engine options these arguments describe.
    pub fn engine_options(self) -> VllmEngineOptions {
        let common = self.sidecar.common;
        VllmEngineOptions {
            endpoint: self.sidecar.grpc_endpoint,
            transport: self.sidecar.grpc.config(),
            vllm_http_endpoint: self.vllm_http_endpoint,
            vllm_rl_world_size: self.vllm_rl_world_size,
            structural_tag: common.dyn_structural_tag,
            worker: WorkerConfig {
                runtime: common.runtime,
                namespace: common.namespace,
                component: common.component,
                endpoint: common.endpoint,
                endpoint_types: common.endpoint_types,
                custom_jinja_template: common.custom_jinja_template,
                reasoning_parser: common.dyn_reasoning_parser,
                tool_call_parser: common.dyn_tool_call_parser,
                exclude_tools_when_tool_choice_none: common.exclude_tools_when_tool_choice_none,
                disaggregation_mode: common.disaggregation_mode,
                route_to_encoder: common.route_to_encoder,
                enable_rl: common.enable_rl,
                ..WorkerConfig::default()
            },
        }
    }
}
