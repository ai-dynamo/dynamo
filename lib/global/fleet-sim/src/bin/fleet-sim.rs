// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reads a `FleetSimConfig` as JSON (stdin or `--config <path>`) and writes
//! either `FleetSimOutput` JSON (stdout or `--output <path>`) or streaming ZSTD
//! Parquet files + `summary.json` into `--output-dir <dir>`.

use std::env;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read};

use anyhow::{Context, Result, bail};
use dynamo_global_fleet_sim::{FleetSimConfig, run_simulation, run_simulation_to_parquet_dir};

fn main() -> Result<()> {
    let mut config_path: Option<String> = None;
    let mut output_path: Option<String> = None;
    let mut output_dir: Option<String> = None;
    let mut local_router_override: Option<String> = None;
    let mut timing_mode_override: Option<String> = None;
    let mut progress_override: Option<bool> = None;
    let mut quiet = false;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--config" | "-c" => {
                config_path = Some(
                    args.next()
                        .context("missing path argument after --config")?,
                );
            }
            "--output" | "-o" => {
                output_path = Some(
                    args.next()
                        .context("missing path argument after --output")?,
                );
            }
            "--output-dir" | "-d" => {
                output_dir = Some(
                    args.next()
                        .context("missing path argument after --output-dir")?,
                );
            }
            "--local-router" => {
                local_router_override = Some(args.next().context(
                    "missing mode argument after --local-router (kv_router|round_robin)",
                )?);
            }
            "--timing-mode" => {
                timing_mode_override = Some(args.next().context(
                    "missing mode argument after --timing-mode (hybrid|silicon|empirical|sol|polynomial)",
                )?);
            }
            "--progress" => {
                progress_override = Some(true);
            }
            "--quiet" | "-q" => {
                quiet = true;
                progress_override = Some(false);
            }
            "--help" | "-h" => {
                eprintln!(
                    "Usage: fleet-sim [--config <config.json>] [--output <output.json> | --output-dir <dir>] [--local-router kv_router|round_robin] [--timing-mode hybrid|silicon|empirical|sol|polynomial] [--progress] [--quiet]\n\
                     Reads FleetSimConfig JSON from stdin (or --config) and writes either FleetSimOutput JSON\n\
                     (--output / stdout) or streaming ZSTD Parquet files + summary.json (--output-dir)."
                );
                return Ok(());
            }
            other => bail!("unknown argument: {other}"),
        }
    }

    if output_path.is_some() && output_dir.is_some() {
        bail!("--output and --output-dir are mutually exclusive");
    }

    let input = match config_path {
        Some(path) => fs::read_to_string(&path).with_context(|| format!("read config {path}"))?,
        None => {
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .context("read config from stdin")?;
            buf
        }
    };
    let mut config: FleetSimConfig = serde_json::from_str(&input).context("parse config")?;
    if let Some(mode) = local_router_override {
        config.routing.local_router = mode;
    }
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

    if let Some(dir) = output_dir {
        let show_progress = progress_override.unwrap_or(!quiet);
        let summary = run_simulation_to_parquet_dir(config, &dir, show_progress)?;
        if !quiet {
            eprintln!(
                "[fleet-sim] wrote {} records, {} telemetry samples into {dir} in {:.1}s",
                summary.counts.records,
                summary.counts.telemetry_samples,
                summary.simulated_wall_ms / 1000.0
            );
        }
        return Ok(());
    }

    let output = run_simulation(config)?;
    match output_path {
        Some(path) => {
            let file = File::create(&path).with_context(|| format!("create output {path}"))?;
            serde_json::to_writer(BufWriter::new(file), &output).context("write output")?;
        }
        None => {
            serde_json::to_writer(io::stdout().lock(), &output).context("write output")?;
        }
    }
    Ok(())
}
