// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo sidecar for the LPX engines' OpenEngine (`openengine.v1`) gRPC
//! servers.
//!
//! Hosts [`dynamo_lpx::LpxEngine`] in a Dynamo worker beside an LPX engine: it
//! parses the sidecar's command line into [`dynamo_lpx::LpxEngineOptions`], and
//! builds the engine with the `lpx` plugin's factory, with those settings as
//! its parameters, once the shared sidecar runner has started probes and
//! connected the runtime. When one engine spans several Pods, only the sidecar
//! on rank 0 serves; the others stand by.
//!
//! The command line has one subcommand for each mode. `serve` is the mode
//! above. `draft-session` hosts [`dynamo_lpx::DraftSessionEngine`] instead:
//! the session adapter of a draft decoder in disaggregated speculative
//! decoding. `draft-prefill` hosts [`dynamo_lpx::DraftPrefillEngine`], which
//! registers a draft prefill server of that deployment. The two draft modes
//! use no OpenEngine server.
//!
//! A command line with no subcommand runs `serve`. That form is deprecated
//! and stays for one release.

use dynamo_lpx::plugin::{self, LpxParameters};
use dynamo_lpx::{DraftPrefillEngine, DraftSessionEngine};
use dynamo_sidecar_common::SidecarStartupError;

use args::{Cli, Command, NO_SUBCOMMAND_DEPRECATION, Selection};

pub mod args;
mod standby;

use standby::run_standby;

/// Parses `argv` and runs the sidecar until SIGTERM or SIGINT. A
/// command-line error is a [`SidecarStartupError::Cli`], so the executable
/// can exit as clap does.
///
/// A nonzero `--node-rank` stands by; only rank 0 runs its mode.
///
/// - `serve` connects to the engine. When the engine's load stays
///   unavailable, the engine reports itself lost: the worker withdraws from
///   discovery and drains, and the sidecar exits with an error.
/// - `draft-session` runs the session adapter of a draft decoder. The
///   adapter registers at its start. The readiness of its Pod decides when
///   the frontend sees it.
/// - `draft-prefill` registers one draft prefill server as a prefill worker
///   of the draft model and publishes its KV events. The worker serves no
///   request.
pub fn run(argv: Vec<String>) -> anyhow::Result<()> {
    let Cli { command, selection } =
        Cli::try_parse_from(argv).map_err(SidecarStartupError::from)?;
    if selection == Selection::NoSubcommand {
        // The sidecar runner starts logging later, and a second start has no
        // effect. Start it here: this line is then in the log.
        dynamo_runtime::logging::init();
        tracing::warn!("{NO_SUBCOMMAND_DEPRECATION}");
    }
    // Decided before any other argument is checked, so a standby never
    // depends on the serving configuration.
    if let Some(rank) = command.standby_rank() {
        return run_standby(rank);
    }
    match command {
        Command::Serve(args) => {
            let options = args.engine_options();
            options.validate()?;
            let factory = plugin::engine_factory(LpxParameters::from_options(&options));
            dynamo_sidecar_common::run_engine(dynamo_sidecar_common::engine_bootstrap(
                factory,
                options.endpoint.as_str(),
                options.worker,
            ))
        }
        Command::DraftSession(args) => {
            let options = args.options();
            dynamo_sidecar_common::run((
                options.worker.runtime.clone(),
                DraftSessionEngine::connect(options),
            ))
        }
        Command::DraftPrefill(args) => {
            let options = args.options();
            dynamo_sidecar_common::run((options.worker.runtime.clone(), async move {
                DraftPrefillEngine::new(options)
            }))
        }
    }
}
