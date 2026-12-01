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

use std::future::Future;
use std::num::NonZeroU32;
use std::sync::Arc;

use dynamo_backend_common::{RuntimeConfig, Worker};
use dynamo_lpx::LpxEngine;
use dynamo_sidecar_common::{EngineBootstrapResult, SidecarStartupError};

use args::Args;

pub mod args;
mod standby;

pub use standby::run_standby;

/// Parses `argv` and runs the sidecar. A nonzero `--node-rank` stands by;
/// only rank 0 serves the engine. A command-line error is a
/// [`SidecarStartupError::Cli`], so the executable can exit as clap does.
pub fn run(argv: Vec<String>) -> anyhow::Result<()> {
    let args = <Args as clap::Parser>::try_parse_from(argv).map_err(SidecarStartupError::from)?;
    // Decided before any other argument is checked, so a standby never
    // depends on the serving configuration.
    if let Some(rank) = NonZeroU32::new(args.node_rank) {
        return run_standby(rank);
    }
    let options = args.engine_options();
    options.validate()?;
    serve((options.worker.runtime.clone(), LpxEngine::connect(options)))
}

/// Serves the engine until SIGTERM or SIGINT. When the engine's load stays
/// unavailable, the worker withdraws from discovery and drains, and the
/// sidecar exits with an error.
fn serve(
    (runtime_config, bootstrap): (
        RuntimeConfig,
        impl Future<Output = EngineBootstrapResult<LpxEngine>>,
    ),
) -> anyhow::Result<()> {
    dynamo_sidecar_common::run_with_drt(
        runtime_config,
        async { Ok(bootstrap.await.map_err(SidecarStartupError::from)?) },
        |drt, (engine, config), shutdown| async move {
            let engine = Arc::new(engine);
            let worker = Worker::new(engine.clone(), config).run_with_drt(drt, shutdown.clone());
            tokio::pin!(worker);
            // A signal shutdown that has begun ends with the Worker's own
            // result, even when the load goes stale while it drains.
            tokio::select! {
                biased;
                result = &mut worker => result.map_err(Into::into),
                _ = shutdown.cancelled() => worker.await.map_err(Into::into),
                error = engine.load_lost() => {
                    shutdown.cancel();
                    if let Err(stopped) = worker.await {
                        tracing::warn!(error = %stopped, "Worker shutdown failed");
                    }
                    Err(error.into())
                }
            }
        },
    )
}
