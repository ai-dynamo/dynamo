// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_backend_common::WorkerConfig;
use dynamo_sidecar_common::SidecarArgs;
use dynamo_trtllm::TrtllmEngineOptions;

#[derive(clap::Parser, Clone, Debug)]
#[command(
    name = "dynamo-trtllm-sidecar",
    about = "Run a Dynamo worker against TensorRT-LLM's OpenEngine gRPC server"
)]
pub struct Args {
    #[command(flatten)]
    pub sidecar: SidecarArgs,

    /// Hugging Face model ID or local path used for tokenization and templates.
    #[arg(long)]
    pub model_path: String,

    /// Deployment-level default thinking mode advertised to the Dynamo
    /// frontend's chat formatter.
    #[arg(
        long = "dyn-default-thinking-mode",
        env = "DYN_DEFAULT_THINKING_MODE",
        value_parser = ["enabled", "disabled"]
    )]
    pub default_thinking_mode: Option<String>,

    /// Shared secret for signed parent-session routing hints sent to OpenEngine.
    #[arg(
        long,
        env = "TRTLLM_SUBAGENT_AFFINITY_AUTH_KEY",
        hide_env_values = true
    )]
    pub subagent_affinity_auth_key: Option<String>,

    /// Model maximum sequence length (input + output). Used to register the
    /// context length and to derive a default `max_tokens` when a request omits
    /// one. A value supplied here takes precedence over the context length
    /// `Control.GetModelInfo` reports; that report is used only when this
    /// argument is omitted, and a disagreement is logged at WARN. Supply this
    /// whenever the engine was started without `--max_seq_len`, because
    /// TensorRT-LLM then leaves `max_context_length` unset and the sidecar has
    /// no window to register. With neither source, requests that omit
    /// `max_tokens` are rejected.
    #[arg(long, env = "TRTLLM_CONTEXT_LENGTH", value_parser = clap::value_parser!(u32).range(1..))]
    pub context_length: Option<u32>,
}

impl Args {
    /// The engine options these arguments carry.
    pub fn engine_options(self) -> TrtllmEngineOptions {
        let mut common = self.sidecar.common;
        TrtllmEngineOptions {
            endpoint: self.sidecar.grpc_endpoint,
            transport: self.sidecar.grpc.config(),
            model_path: self.model_path,
            context_length: self.context_length,
            subagent_affinity_auth_key: self.subagent_affinity_auth_key,
            structural_tag: common.dyn_structural_tag.take(),
            worker: WorkerConfig {
                default_thinking_mode: self.default_thinking_mode,
                ..common.worker_config()
            },
        }
    }
}
