// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `gp-mcp` binary: JSON-RPC 2.0 stdio MCP server exposing `gp-tools`.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use clap::Parser;
use gp_mcp::McpServer;
use gp_schema::{FleetInventory, GpuSku, SkuCapacity, SlaSpec, TierSlaTarget};
use gp_sim::{SimulationConfig, TimingBackendConfig};
use gp_tools::{PlannerSessionContext, TrajectoryLogger, default_planner_registry};
use gp_traffic::{
    JsonlTrafficSource, LiveTrafficSource, LiveWindowConfig, ParquetTrafficSource, SqlQueryGuard,
    SyntheticTraceGenerator, SyntheticWorkloadConfig, TimeWindow, TrafficSource,
};
use uuid::Uuid;

#[derive(Debug, Parser)]
#[command(
    name = "gp-mcp",
    about = "Stdio MCP server exposing deterministic Agentic Global Planner tools"
)]
struct Cli {
    /// Path to a JSON FleetInventory file (defaults to a 16xGB300 + 16xH200 fleet).
    #[arg(long)]
    inventory: Option<PathBuf>,

    /// Path to a JSON SlaSpec file (defaults to 3-tier realtime/interactive/batch SLA).
    #[arg(long)]
    sla: Option<PathBuf>,

    /// Path to a Parquet (.parquet) or JSONL (.jsonl) traffic trace file.
    #[arg(long)]
    traffic: Option<PathBuf>,

    /// Simulation timing model; non-polynomial modes require the aisim-python feature.
    #[arg(long, default_value = "polynomial", value_parser = TimingBackendConfig::CLI_MODES)]
    timing_mode: String,

    /// Deterministic seed used to synthesize multi-regime traffic when --traffic is omitted.
    #[arg(long, default_value_t = 42)]
    synthetic_seed: u64,

    /// Number of synthetic requests generated when --traffic is omitted.
    #[arg(long, default_value_t = 300)]
    synthetic_requests: usize,

    /// Synthetic trace duration in seconds when --traffic is omitted.
    #[arg(long, default_value_t = 60)]
    synthetic_duration_secs: u64,

    /// Optional path to write structured trajectory.jsonl tool events.
    #[arg(long)]
    trajectory: Option<PathBuf>,

    /// Optional inclusive train-window start timestamp (ms).
    #[arg(long)]
    window_start_ms: Option<u64>,

    /// Optional inclusive train-window end timestamp (ms).
    #[arg(long)]
    window_end_ms: Option<u64>,
}

fn default_inventory() -> FleetInventory {
    FleetInventory {
        skus: vec![
            SkuCapacity {
                sku: GpuSku::new("GB300").expect("valid SKU"),
                count: 16,
                region: None,
                gpus_per_node: Some(4),
            },
            SkuCapacity {
                sku: GpuSku::new("H200").expect("valid SKU"),
                count: 16,
                region: None,
                gpus_per_node: Some(8),
            },
        ],
    }
}

fn default_sla() -> SlaSpec {
    SlaSpec {
        tiers: vec![
            TierSlaTarget {
                tier: "realtime".to_owned(),
                max_ttft_ms: 350.0,
                max_tpot_ms: 25.0,
                target_goodrate: 0.95,
                priority_weight: 3.0,
            },
            TierSlaTarget {
                tier: "interactive".to_owned(),
                max_ttft_ms: 900.0,
                max_tpot_ms: 45.0,
                target_goodrate: 0.90,
                priority_weight: 2.0,
            },
            TierSlaTarget {
                tier: "batch".to_owned(),
                max_ttft_ms: 6_000.0,
                max_tpot_ms: 120.0,
                target_goodrate: 0.85,
                priority_weight: 1.0,
            },
        ],
        default_tier: "interactive".to_owned(),
    }
}

fn load_traffic_source(cli: &Cli) -> Result<Arc<dyn TrafficSource>, Box<dyn std::error::Error>> {
    if let Some(path) = &cli.traffic {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        return match ext.as_deref() {
            Some("parquet" | "pq") => Ok(Arc::new(ParquetTrafficSource::new(path))),
            _ => Ok(Arc::new(JsonlTrafficSource::new(path))),
        };
    }

    let records = SyntheticTraceGenerator::generate(&SyntheticWorkloadConfig {
        seed: cli.synthetic_seed,
        num_requests: cli.synthetic_requests,
        duration_secs: cli.synthetic_duration_secs,
        ..Default::default()
    })?;
    let live = LiveTrafficSource::new(
        format!("synthetic-seed-{}", cli.synthetic_seed),
        LiveWindowConfig {
            max_records: records.len().max(1),
            window_duration_ms: None,
        },
    )?;
    live.ingest_batch(records);
    Ok(Arc::new(live))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Log strictly to stderr so stdout remains clean JSON-RPC 2.0.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();

    let cli = Cli::parse();
    let timing_backend = TimingBackendConfig::from_cli_mode(&cli.timing_mode)?;

    let inventory: FleetInventory = match &cli.inventory {
        Some(path) => serde_json::from_str(&fs::read_to_string(path)?)?,
        None => default_inventory(),
    };
    let sla: SlaSpec = match &cli.sla {
        Some(path) => serde_json::from_str(&fs::read_to_string(path)?)?,
        None => default_sla(),
    };

    let source = load_traffic_source(&cli)?;
    let window = if cli.window_start_ms.is_some() || cli.window_end_ms.is_some() {
        Some(TimeWindow::new(cli.window_start_ms, cli.window_end_ms))
    } else {
        None
    };

    let ctx = Arc::new(
        PlannerSessionContext::new(
            inventory,
            sla,
            source,
            window,
            SqlQueryGuard::default(),
            SimulationConfig {
                timing_backend,
                ..Default::default()
            },
        )
        .await?,
    );

    let run_id = format!("mcp-{}", Uuid::new_v4());
    let logger = match &cli.trajectory {
        Some(path) => Some(Arc::new(TrajectoryLogger::with_file(
            run_id, "gp_mcp", path,
        )?)),
        None => None,
    };

    let registry = default_planner_registry(ctx, logger);
    let server = McpServer::new(registry);
    server.serve_stdio().await?;
    Ok(())
}
