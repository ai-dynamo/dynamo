// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo sidecar for TensorRT-LLM's OpenEngine (`openengine.v1`) gRPC API.
//!
//! Hosts [`dynamo_trtllm::TrtllmEngine`] in a Dynamo worker beside an
//! out-of-process TensorRT-LLM engine: it parses the sidecar's command line
//! into [`dynamo_trtllm::TrtllmEngineOptions`], and builds with the `trtllm`
//! plugin's factory, with those settings as its parameters. Once the shared
//! sidecar runner has started probes and connected the runtime, the factory
//! asks the engine which node this is: a leader serves inference, and a
//! follower relays node-local telemetry.

use clap::Parser;
use dynamo_backend_common::plugins::{EngineHost, EngineTarget};
use dynamo_sidecar_common::SidecarStartupError;
use dynamo_trtllm::plugin::{self, TrtllmParameters};

use args::Args;

pub mod args;

/// Parse the command line, then build and host what the `trtllm` plugin builds for this node.
pub fn run(argv: Vec<String>) -> anyhow::Result<()> {
    let args = Args::try_parse_from(argv).map_err(SidecarStartupError::from)?;
    let options = args.engine_options().map_err(SidecarStartupError::from)?;
    options.validate().map_err(SidecarStartupError::from)?;
    // Build with the `trtllm` plugin's factory, on the sidecar's runtime.
    let factory = plugin::engine_factory(TrtllmParameters::from_options(&options));
    let runtime = options.worker.runtime.clone();
    let target = EngineTarget::new(
        options.endpoint.as_str(),
        EngineHost::Sidecar,
        options.worker,
    );
    dynamo_sidecar_common::run_engine((runtime, async move { factory(target).await }))
}
