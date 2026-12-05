// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Standby for the Pods of a multi-Pod engine that do not serve, so that each
//! becomes Ready with the engine without registering a second worker, and the
//! wait of a Pod that gets its rank after the sidecar starts.

use std::future::IntoFuture as _;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use anyhow::Context as _;
use axum::{
    Json, Router,
    http::{StatusCode, header::CONTENT_TYPE},
    response::IntoResponse,
    routing::get,
};
use dynamo_lpx::LpxEngine;
use dynamo_runtime::config::RuntimeConfig;
use dynamo_sidecar_common::{run_task, run_until_shutdown};
use serde_json::json;
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

use crate::args::Args;
use crate::rank_file::{POLL_INTERVAL, wait_for_rank};

/// Time the probe server gets to close its connections before rank 0 serves.
const PROBE_SERVER_STOP_TIMEOUT: Duration = Duration::from_secs(5);

/// Stands by as `rank` of a multi-Pod engine, in which only rank 0 serves.
///
/// A standby answers the system health and live paths with 200, `/metrics`
/// with an empty Prometheus exposition, and every other path with 404, on the
/// system server's address (`DYN_SYSTEM_*`). It builds no `DistributedRuntime`,
/// so it joins no discovery, request plane or event plane, and it never
/// connects to the engine. It returns `Ok` on SIGTERM or SIGINT.
pub fn run_standby(rank: NonZeroU32) -> anyhow::Result<()> {
    run_task(|_runtime, shutdown| async move {
        let config = RuntimeConfig::from_settings()?;
        let listener = bind(&config).await?;
        stand_by(rank.get(), listener, &config, shutdown).await
    })
}

/// Binds the system server's address, or returns `None` when the system
/// server is disabled.
async fn bind(config: &RuntimeConfig) -> anyhow::Result<Option<TcpListener>> {
    if !config.system_server_enabled() {
        return Ok(None);
    }
    let host = config.system_host.as_str();
    let port = u16::try_from(config.system_port)?;
    let listener = TcpListener::bind((host, port))
        .await
        .with_context(|| format!("bind the standby system server to {host}:{port}"))?;
    Ok(Some(listener))
}

async fn stand_by(
    rank: u32,
    listener: Option<TcpListener>,
    config: &RuntimeConfig,
    shutdown: CancellationToken,
) -> anyhow::Result<()> {
    let Some(listener) = listener else {
        tracing::info!(
            rank,
            "Sidecar standing by without a system server; only rank 0 serves"
        );
        shutdown.cancelled().await;
        return Ok(());
    };
    tracing::info!(
        rank,
        address = %listener.local_addr()?,
        "Sidecar standing by; only rank 0 serves"
    );
    axum::serve(listener, probes(Arc::new(OnceLock::from(rank)), config))
        .with_graceful_shutdown(shutdown.cancelled_owned())
        .await?;
    tracing::info!(rank, "Sidecar standby stopped");
    Ok(())
}

/// Reads the rank from the file at `path`, waiting until the file holds one,
/// then serves `args` on rank 0 and stands by on any other rank, as
/// `--node-rank` does. It returns `Ok` on SIGTERM or SIGINT.
///
/// While it waits, the sidecar answers the system live path with 200, so that
/// Kubernetes does not restart it, and the system health path with 503, so
/// that the Pod is not Ready. It connects to neither the engine nor Dynamo.
pub fn run_with_rank_file(path: PathBuf, args: Args) -> anyhow::Result<()> {
    run_task(|runtime, shutdown| async move {
        let config = RuntimeConfig::from_settings()?;
        let listener = bind(&config).await?;
        let address = listener
            .as_ref()
            .map(TcpListener::local_addr)
            .transpose()?
            .map(|address| address.to_string());
        let address = address.as_deref();
        let rank_seen = Arc::new(OnceLock::new());
        // Stops the probe server when this task returns for any reason.
        let stop = shutdown.child_token();
        let _stop_on_return = stop.clone().drop_guard();
        let mut server = listener.map(|listener| {
            let server = axum::serve(listener, probes(rank_seen.clone(), &config))
                .with_graceful_shutdown(stop.clone().cancelled_owned());
            tokio::spawn(server.into_future())
        });

        tracing::info!(
            path = %path.display(),
            address,
            "Sidecar waiting for its rank in the rank file"
        );
        let Some(rank) = wait_for_rank(&path, POLL_INTERVAL, &shutdown).await? else {
            return Ok(());
        };
        tracing::info!(
            rank,
            path = %path.display(),
            "Sidecar read its rank from the rank file"
        );

        // As for `--node-rank`: decided before any other argument is checked.
        if rank != 0 {
            let _ = rank_seen.set(rank);
            let Some(server) = server else {
                tracing::info!(
                    rank,
                    "Sidecar standing by without a system server; only rank 0 serves"
                );
                shutdown.cancelled().await;
                return Ok(());
            };
            tracing::info!(rank, address, "Sidecar standing by; only rank 0 serves");
            server.await??;
            tracing::info!(rank, "Sidecar standby stopped");
            return Ok(());
        }

        // The runtime's system server takes over the address.
        stop.cancel();
        if let Some(server) = &mut server
            && tokio::time::timeout(PROBE_SERVER_STOP_TIMEOUT, &mut *server)
                .await
                .is_err()
        {
            // A client holds a connection open.
            server.abort();
            let _ = server.await;
        }
        let options = args.engine_options();
        options.validate()?;
        run_until_shutdown(
            options.worker.runtime.clone(),
            LpxEngine::connect(options),
            &runtime,
            shutdown,
        )
        .await
    })
}

/// Answers the health, live and metrics paths; axum answers 404 elsewhere.
///
/// With a rank the sidecar stands by, and each path answers 200. Without one
/// the sidecar waits for its rank: it is live, and it is not ready.
fn probes(rank: Arc<OnceLock<u32>>, config: &RuntimeConfig) -> Router {
    let standby = |rank: u32| Json(json!({"status": "ready", "role": "standby", "rank": rank}));
    let health = get({
        let rank = rank.clone();
        move || async move {
            match rank.get() {
                Some(&rank) => (StatusCode::OK, standby(rank)),
                None => (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({"status": "notready", "role": "waiting"})),
                ),
            }
        }
    });
    let live = get(move || async move {
        match rank.get() {
            Some(&rank) => standby(rank),
            None => Json(json!({"status": "live", "role": "waiting"})),
        }
    });
    Router::new()
        .route(&config.system_health_path, health)
        .route(&config.system_live_path, live)
        // The runtime's system server serves its metrics on this fixed path.
        .route("/metrics", get(metrics))
}

/// A standby has no series of its own, so it answers a scrape with an empty
/// exposition rather than showing up as a down target. The content type is
/// the one the serving rank's system server sends.
async fn metrics() -> impl IntoResponse {
    ([(CONTENT_TYPE, "text/plain; charset=utf-8")], String::new())
}

// The executable's tests cover a standby with a system server.
#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn without_a_system_server_stands_by_until_shutdown() {
        let config = RuntimeConfig {
            system_port: -1,
            ..RuntimeConfig::default()
        };
        let listener = bind(&config).await.expect("bind");
        assert!(listener.is_none(), "the system server is disabled");
        let shutdown = CancellationToken::new();
        let mut standby = tokio::spawn({
            let shutdown = shutdown.clone();
            async move { stand_by(1, listener, &config, shutdown).await }
        });
        assert!(
            tokio::time::timeout(Duration::from_millis(100), &mut standby)
                .await
                .is_err(),
            "a standby runs until shutdown"
        );
        shutdown.cancel();
        tokio::time::timeout(Duration::from_secs(5), standby)
            .await
            .expect("the standby stops on shutdown")
            .expect("the standby task")
            .expect("a standby stops cleanly");
    }
}
