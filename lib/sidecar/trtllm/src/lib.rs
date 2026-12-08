// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo sidecar for TensorRT-LLM's OpenEngine (`openengine.v1`) gRPC API.
//!
//! Hosts [`dynamo_trtllm::TrtllmEngine`] in a Dynamo worker beside an
//! out-of-process TensorRT-LLM engine: it parses the sidecar's command line
//! into [`dynamo_trtllm::TrtllmEngineOptions`]. Once the shared sidecar runner
//! has started probes and connected the runtime, it asks the engine which node
//! this is, then serves inference on a leader or relays node-local telemetry
//! on a follower.

use std::sync::Arc;

use clap::Parser;
use dynamo_backend_common::Worker;
use dynamo_sidecar_common::SidecarStartupError;
use dynamo_trtllm::TrtllmNode;

use args::Args;

pub mod args;

/// Discover the local engine role before constructing an inference worker.
pub fn run(argv: Vec<String>) -> anyhow::Result<()> {
    let args = Args::try_parse_from(argv).map_err(SidecarStartupError::from)?;
    let options = args.engine_options().map_err(SidecarStartupError::from)?;
    options.validate().map_err(SidecarStartupError::from)?;
    let runtime_config = options.worker.runtime.clone();
    let bootstrap = async move {
        TrtllmNode::connect(options)
            .await
            .map_err(|error| SidecarStartupError::from(error).into())
    };
    dynamo_sidecar_common::run_with_drt(
        runtime_config,
        bootstrap,
        move |drt, node, shutdown| async move {
            match node {
                TrtllmNode::Follower(follower) => follower.relay(drt, shutdown).await,
                TrtllmNode::Leader(engine, config) => Worker::new(Arc::new(engine), config)
                    .run_with_drt(drt, shutdown)
                    .await
                    .map_err(Into::into),
            }
        },
    )
}
