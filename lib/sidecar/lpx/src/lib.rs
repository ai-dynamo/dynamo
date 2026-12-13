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
//!
//! When the first argument is `draft-session`, the sidecar hosts
//! [`dynamo_lpx::DraftSessionEngine`] instead: the session adapter of a draft
//! decoder in disaggregated speculative decoding. When it is `draft-prefill`,
//! the sidecar hosts [`dynamo_lpx::DraftPrefillEngine`], which registers a
//! draft prefill server of that deployment. The two modes use no OpenEngine
//! server.

use std::num::NonZeroU32;

use dynamo_lpx::{DraftPrefillEngine, DraftSessionEngine, LpxEngine};
use dynamo_sidecar_common::SidecarStartupError;

use args::{Args, DraftPrefillArgs, DraftSessionArgs};

pub mod args;
mod standby;

use standby::run_standby;

/// The first argument that selects the session adapter of a draft decoder.
const DRAFT_SESSION_MODE: &str = "draft-session";
/// The first argument that selects the registration of a draft prefill
/// server.
const DRAFT_PREFILL_MODE: &str = "draft-prefill";

/// Parses `argv` and runs the sidecar until SIGTERM or SIGINT. A nonzero
/// `--node-rank` stands by; only rank 0 serves the engine. When the engine's
/// load stays unavailable, the engine reports itself lost: the worker
/// withdraws from discovery and drains, and the sidecar exits with an error.
/// A command-line error is a [`SidecarStartupError::Cli`], so the executable
/// can exit as clap does.
///
/// A mode name as the first argument selects a mode that has its own
/// arguments and connects to no OpenEngine server.
pub fn run(mut argv: Vec<String>) -> anyhow::Result<()> {
    if argv.get(1).is_some_and(|mode| mode == DRAFT_SESSION_MODE) {
        argv.remove(1);
        return run_draft_session(argv);
    }
    if argv.get(1).is_some_and(|mode| mode == DRAFT_PREFILL_MODE) {
        argv.remove(1);
        return run_draft_prefill(argv);
    }
    let args = <Args as clap::Parser>::try_parse_from(argv).map_err(SidecarStartupError::from)?;
    // Decided before any other argument is checked, so a standby never
    // depends on the serving configuration.
    if let Some(rank) = NonZeroU32::new(args.node_rank) {
        return run_standby(rank);
    }
    let options = args.engine_options();
    options.validate()?;
    dynamo_sidecar_common::run((options.worker.runtime.clone(), LpxEngine::connect(options)))
}

/// Runs the session adapter of a draft decoder. A nonzero `--node-rank`
/// stands by. On rank 0, the adapter waits until the draft decoder in its Pod
/// accepts sessions, then registers.
fn run_draft_session(argv: Vec<String>) -> anyhow::Result<()> {
    let args = <DraftSessionArgs as clap::Parser>::try_parse_from(argv)
        .map_err(SidecarStartupError::from)?;
    if let Some(rank) = NonZeroU32::new(args.node_rank) {
        return run_standby(rank);
    }
    let options = args.options();
    dynamo_sidecar_common::run((
        options.worker.runtime.clone(),
        DraftSessionEngine::connect(options),
    ))
}

/// Registers one draft prefill server as a prefill worker of the draft model
/// and publishes its KV events. The worker serves no request.
fn run_draft_prefill(argv: Vec<String>) -> anyhow::Result<()> {
    let args = <DraftPrefillArgs as clap::Parser>::try_parse_from(argv)
        .map_err(SidecarStartupError::from)?;
    let options = args.options();
    dynamo_sidecar_common::run((options.worker.runtime.clone(), async move {
        DraftPrefillEngine::new(options)
    }))
}
