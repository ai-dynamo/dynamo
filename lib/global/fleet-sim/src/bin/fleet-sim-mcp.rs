// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `fleet-sim-mcp`: newline-delimited JSON-RPC 2.0 stdio MCP server exposing
//! closed-loop online multi-point stepping over `FleetReplayer` with Dynamo's
//! Global Router, KV-aware Local Router, and Unified ASL `SelectorPolicy`.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, BufReader, BufWriter};
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use dynamo_global_fleet_sim::{
    FleetSimConfig, FleetSimMcpServer, OnlineFleetSession, OnlineSessionOptions,
};

fn main() -> Result<()> {
    let mut config_path: Option<PathBuf> = None;
    let mut output_dir: Option<PathBuf> = None;
    let mut local_router_override: Option<String> = None;
    let mut timing_mode_override: Option<String> = None;
    let mut gpu_budget: Option<BTreeMap<String, usize>> = None;
    let mut actor = "online-agent".to_owned();
    let mut ignore_config_events = false;
    let mut progress_stderr = false;
    let mut default_startup_delay_ms = 0.0_f64;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--config" | "-c" => {
                config_path = Some(PathBuf::from(
                    args.next()
                        .context("missing path argument after --config")?,
                ));
            }
            "--output-dir" | "-d" => {
                output_dir = Some(PathBuf::from(
                    args.next()
                        .context("missing path argument after --output-dir")?,
                ));
            }
            "--local-router" => {
                local_router_override = Some(
                    args.next()
                        .context("missing argument after --local-router (kv_router|round_robin)")?,
                );
            }
            "--timing-mode" => {
                timing_mode_override = Some(args.next().context(
                    "missing argument after --timing-mode (hybrid|silicon|empirical|sol|polynomial)",
                )?);
            }
            "--gpu-budget" => {
                let raw = args
                    .next()
                    .context("missing JSON object after --gpu-budget (e.g. '{\"GB300\":16,\"B200\":16,\"H200\":32}')")?;
                let parsed: BTreeMap<String, usize> =
                    serde_json::from_str(&raw).context("parse --gpu-budget JSON object")?;
                gpu_budget = Some(parsed);
            }
            "--actor" => {
                actor = args.next().context("missing string after --actor")?;
            }
            "--ignore-config-events" => {
                ignore_config_events = true;
            }
            "--default-startup-delay-ms" => {
                let raw = args
                    .next()
                    .context("missing numeric argument after --default-startup-delay-ms")?;
                default_startup_delay_ms = raw
                    .parse::<f64>()
                    .context("parse --default-startup-delay-ms as float")?;
            }
            "--progress" => {
                progress_stderr = true;
            }
            "--help" | "-h" => {
                eprintln!(
                    "Usage: fleet-sim-mcp --config <config.json> [--output-dir <dir>] \
                     [--local-router kv_router|round_robin] \
                     [--timing-mode hybrid|silicon|empirical|sol|polynomial] \
                     [--gpu-budget '{{\"GB300\":16,\"B200\":16,\"H200\":32}}'] \
                     [--default-startup-delay-ms <ms>] \
                     [--ignore-config-events] [--actor <name>] [--progress]\n\
                     Runs a JSON-RPC 2.0 stdio MCP server for closed-loop online multi-point fleet adaptation."
                );
                return Ok(());
            }
            other => bail!("unknown argument: {other}"),
        }
    }

    let config_path = config_path.context("missing required --config <config.json>")?;
    let raw = fs::read_to_string(&config_path)
        .with_context(|| format!("read config {}", config_path.display()))?;
    let mut config: FleetSimConfig = serde_json::from_str(&raw).context("parse FleetSimConfig")?;

    if let Some(mode) = local_router_override {
        config.routing.local_router = mode;
    }
    let default_perf_model = timing_mode_override.clone();
    if let Some(mode) = timing_mode_override {
        for pool in &mut config.pools {
            pool.engine.perf_model = Some(mode.clone());
        }
        for ev in &mut config.events {
            if let Some(pool) = &mut ev.pool {
                pool.engine.perf_model = Some(mode.clone());
            }
            if let Some(pools) = &mut ev.pools {
                for pool in pools {
                    pool.engine.perf_model = Some(mode.clone());
                }
            }
        }
    }

    let session = OnlineFleetSession::new(
        config,
        OnlineSessionOptions {
            output_dir,
            gpu_budget,
            actor,
            progress_stderr,
            ignore_config_events,
            default_startup_delay_ms,
            default_perf_model,
        },
    )?;

    let mut server = FleetSimMcpServer::new(session);
    let stdin = io::stdin();
    let stdout = io::stdout();
    server.serve_io(BufReader::new(stdin.lock()), BufWriter::new(stdout.lock()))
}
