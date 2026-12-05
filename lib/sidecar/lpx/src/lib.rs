// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo sidecar for the LPX engines' OpenEngine (`openengine.v1`) gRPC
//! servers.
//!
//! Hosts [`dynamo_lpx::LpxEngine`] in a Dynamo worker beside an LPX engine: it
//! parses the sidecar's command line into [`dynamo_lpx::LpxEngineOptions`] and
//! connects the engine once the shared sidecar runner has started probes and
//! connected the runtime. When one engine spans several Pods, only the sidecar
//! on rank 0 serves; the others stand by.

use std::num::NonZeroU32;

use dynamo_lpx::LpxEngine;
use dynamo_sidecar_common::SidecarStartupError;

use args::Args;

pub mod args;
mod rank_file;
mod standby;

use standby::{run_standby, run_with_rank_file};

/// Parses `argv` and runs the sidecar until SIGTERM or SIGINT. A nonzero
/// `--node-rank` stands by; only rank 0 serves the engine. With
/// `--node-rank-file` the sidecar first waits for the rank in that file. When the engine's
/// load stays unavailable, the engine reports itself lost: the worker
/// withdraws from discovery and drains, and the sidecar exits with an error.
/// A command-line error is a [`SidecarStartupError::Cli`], so the executable
/// can exit as clap does.
pub fn run(argv: Vec<String>) -> anyhow::Result<()> {
    let args = <Args as clap::Parser>::try_parse_from(argv).map_err(SidecarStartupError::from)?;
    if let Some(path) = args.node_rank_file.clone() {
        return run_with_rank_file(path, args);
    }
    // Decided before any other argument is checked, so a standby never
    // depends on the serving configuration.
    if let Some(rank) = NonZeroU32::new(args.node_rank) {
        return run_standby(rank);
    }
    let options = args.engine_options();
    options.validate()?;
    dynamo_sidecar_common::run((options.worker.runtime.clone(), LpxEngine::connect(options)))
}
