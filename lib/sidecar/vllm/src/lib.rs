// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo sidecar for vLLM native gRPC and realtime ASR APIs.
//!
//! The standalone binary and Python launcher share the same command line and startup path.

use clap::Parser;
use dynamo_sidecar_common::SidecarStartupError;
use dynamo_vllm::VllmEngine;

use args::Args;

pub mod args;
mod asr;

/// Start a worker from executable or embedded Python launcher arguments.
pub fn run(
    argv: impl IntoIterator<Item = impl Into<std::ffi::OsString> + Clone>,
) -> anyhow::Result<()> {
    let args = Args::try_parse_from(argv).map_err(SidecarStartupError::from)?;
    if args.is_realtime() {
        let (options, config) = args.realtime_options()?;
        asr::run(options, config)
    } else {
        let options = args.native_engine_options()?;
        options.validate().map_err(SidecarStartupError::from)?;
        dynamo_sidecar_common::run((options.worker.runtime.clone(), VllmEngine::connect(options)))
    }
}
