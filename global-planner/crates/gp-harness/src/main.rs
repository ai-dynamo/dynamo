// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `gp-run` — CLI binary for running the Agentic Global Planner (`run`),
//! frozen-plan scoring (`simulate`), rolling-window evaluation (`eval`), synthetic trace generation
//! (`generate-synthetic`), and JSON Schema export (`dump-schemas`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::{Parser, Subcommand, ValueEnum};
use gp_harness::{
    ClaudeCodeConfig, ClaudeCodeHarness, ClaudeCodeMode, HeuristicPlannerClient,
    OpenAiCompatibleClient, RollingEvalConfig, RollingEvalReport, RollingWindowEvaluator,
    RustAgentConfig, RustAgentHarness, default_heterogeneous_inventory, default_multi_tier_sla,
};
use gp_schema::{FleetInventory, FleetPlan, RoutingPolicyDocument, SlaSpec};
use gp_sim::{
    FleetSimulator, RoutingEvaluator, SimulationConfig, SimulationResult, SweepRankingObjective,
    TimingBackendConfig,
};
use gp_tools::{PlannerSessionContext, TrajectoryLogger, default_planner_registry};
use gp_traffic::{
    JsonlTrafficSource, LiveTrafficSource, LiveWindowConfig, ParquetTrafficSource, SqlQueryGuard,
    SyntheticTraceGenerator, SyntheticWorkloadConfig, TimeWindow, TrafficSource,
};
use schemars::schema_for;
use serde_json::json;

#[derive(Debug, Parser)]
#[command(
    name = "gp-run",
    about = "Agentic Global Planner harness runner, simulator, evaluator, and schema exporter"
)]
struct Cli {
    /// Simulation timing model; non-polynomial modes require the aisim-python feature.
    #[arg(long, global = true, default_value = "polynomial", value_parser = TimingBackendConfig::CLI_MODES)]
    timing_mode: String,
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum HarnessKind {
    Heuristic,
    Openai,
    ClaudeStrictMcp,
    ClaudeOpen,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ObjectiveArg {
    Balanced,
    MaxGoodrate,
    MinTailLatency,
    MaxThroughput,
}

impl From<ObjectiveArg> for SweepRankingObjective {
    fn from(value: ObjectiveArg) -> Self {
        match value {
            ObjectiveArg::Balanced => Self::BalancedSla,
            ObjectiveArg::MaxGoodrate => Self::MaxGoodrate,
            ObjectiveArg::MinTailLatency => Self::MinTailLatency,
            ObjectiveArg::MaxThroughput => Self::MaxThroughput,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run a single planning session and emit the submitted FleetPlan + scorecard.
    Run {
        #[arg(long, value_enum, default_value = "heuristic")]
        harness: HarnessKind,
        #[arg(long)]
        inventory: Option<PathBuf>,
        #[arg(long)]
        sla: Option<PathBuf>,
        #[arg(long)]
        traffic: Option<PathBuf>,
        #[arg(long, default_value_t = 42)]
        synthetic_seed: u64,
        #[arg(long, default_value_t = 360)]
        synthetic_requests: usize,
        #[arg(long, default_value_t = 240)]
        synthetic_duration_secs: u64,
        #[arg(long)]
        window_start_ms: Option<u64>,
        #[arg(long)]
        window_end_ms: Option<u64>,
        #[arg(long)]
        trajectory: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "balanced")]
        objective: ObjectiveArg,
        /// OpenAI-compatible base URL (for `--harness openai`; also reads GP_OPENAI_BASE_URL).
        #[arg(long)]
        openai_base_url: Option<String>,
        /// OpenAI-compatible model name (for `--harness openai` or Claude Code; also reads GP_MODEL).
        #[arg(long)]
        model: Option<String>,
        /// OpenAI-compatible API key (for `--harness openai`; also reads GP_OPENAI_API_KEY).
        #[arg(long)]
        api_key: Option<String>,
        /// Path to `gp-mcp` binary (for Claude Code harnesses).
        #[arg(long, default_value = "gp-mcp")]
        gp_mcp_bin: String,
        /// Path to `claude` CLI binary (for Claude Code harnesses).
        #[arg(long, default_value = "claude")]
        claude_bin: String,
        /// Working directory for Claude Code MCP config generation.
        #[arg(long, default_value = ".gp-work")]
        work_dir: PathBuf,
    },
    /// Score a frozen FleetPlan on a Parquet or JSONL traffic trace.
    Simulate {
        #[arg(long)]
        plan: PathBuf,
        #[arg(long)]
        inventory: PathBuf,
        #[arg(long)]
        sla: PathBuf,
        #[arg(long)]
        traffic: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Run multi-fold rolling-window train/test out-of-sample evaluation.
    Eval {
        #[arg(long)]
        inventory: Option<PathBuf>,
        #[arg(long)]
        sla: Option<PathBuf>,
        #[arg(long)]
        traffic: Option<PathBuf>,
        #[arg(long, default_value_t = 42)]
        synthetic_seed: u64,
        #[arg(long, default_value_t = 480)]
        synthetic_requests: usize,
        #[arg(long, default_value_t = 300)]
        synthetic_duration_secs: u64,
        #[arg(long, default_value_t = 2)]
        num_folds: usize,
        #[arg(long)]
        trajectory_dir: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "balanced")]
        objective: ObjectiveArg,
        /// Optional OpenAI-compatible endpoint (also reads GP_OPENAI_BASE_URL); omits to run HeuristicPlannerClient.
        #[arg(long)]
        openai_base_url: Option<String>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
    },
    /// Generate a deterministic multi-regime drifting synthetic trace (JSONL or Parquet).
    GenerateSynthetic {
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 500)]
        num_requests: usize,
        #[arg(long, default_value_t = 300)]
        duration_secs: u64,
        #[arg(long, default_value_t = 0.75)]
        regime_drift_strength: f64,
    },
    /// Export JSON Schemas for FleetInventory, SlaSpec, FleetPlan, RoutingPolicyDocument,
    /// SimulationResult, RollingEvalReport, and all 9 planner tools.
    DumpSchemas {
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },
}

fn load_inventory(path: Option<&Path>) -> Result<FleetInventory, Box<dyn std::error::Error>> {
    match path {
        Some(p) => Ok(serde_json::from_str(&fs::read_to_string(p)?)?),
        None => Ok(default_heterogeneous_inventory()),
    }
}

fn load_sla(path: Option<&Path>) -> Result<SlaSpec, Box<dyn std::error::Error>> {
    match path {
        Some(p) => Ok(serde_json::from_str(&fs::read_to_string(p)?)?),
        None => Ok(default_multi_tier_sla()),
    }
}

fn file_traffic_source(path: &Path) -> Arc<dyn TrafficSource> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    match ext.as_str() {
        "parquet" | "pq" => Arc::new(ParquetTrafficSource::new(path)),
        _ => Arc::new(JsonlTrafficSource::new(path)),
    }
}

fn load_traffic(
    path: Option<&Path>,
    seed: u64,
    num_requests: usize,
    duration_secs: u64,
) -> Result<Arc<dyn TrafficSource>, Box<dyn std::error::Error>> {
    match path {
        Some(p) => Ok(file_traffic_source(p)),
        None => {
            let records = SyntheticTraceGenerator::generate(&SyntheticWorkloadConfig {
                seed,
                num_requests,
                duration_secs,
                ..Default::default()
            })?;
            let live = LiveTrafficSource::new(
                format!("synthetic-seed-{seed}"),
                LiveWindowConfig {
                    max_records: records.len().max(1),
                    window_duration_ms: None,
                },
            )?;
            live.ingest_batch(records);
            Ok(Arc::new(live))
        }
    }
}

fn emit_json(
    val: &impl serde::Serialize,
    out: Option<&Path>,
) -> Result<(), Box<dyn std::error::Error>> {
    let pretty = serde_json::to_string_pretty(val)?;
    if let Some(p) = out {
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(p, format!("{pretty}\n"))?;
    } else {
        println!("{pretty}");
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()),
        )
        .init();

    let cli = Cli::parse();
    let sim_config = SimulationConfig {
        timing_backend: TimingBackendConfig::from_cli_mode(&cli.timing_mode)?,
        ..Default::default()
    };
    match cli.command {
        Commands::Run {
            harness,
            inventory,
            sla,
            traffic,
            synthetic_seed,
            synthetic_requests,
            synthetic_duration_secs,
            window_start_ms,
            window_end_ms,
            trajectory,
            out,
            objective,
            openai_base_url,
            model,
            api_key,
            gp_mcp_bin,
            claude_bin,
            work_dir,
        } => {
            let openai_base_url =
                openai_base_url.or_else(|| std::env::var("GP_OPENAI_BASE_URL").ok());
            let model = model.or_else(|| std::env::var("GP_MODEL").ok());
            let api_key = api_key.or_else(|| std::env::var("GP_OPENAI_API_KEY").ok());
            let window = if window_start_ms.is_some() || window_end_ms.is_some() {
                Some(TimeWindow::new(window_start_ms, window_end_ms))
            } else {
                None
            };

            match harness {
                HarnessKind::ClaudeStrictMcp | HarnessKind::ClaudeOpen => {
                    let mode = match harness {
                        HarnessKind::ClaudeStrictMcp => ClaudeCodeMode::StrictMcp,
                        HarnessKind::ClaudeOpen => ClaudeCodeMode::Open,
                        _ => unreachable!(),
                    };
                    let cfg = ClaudeCodeConfig {
                        claude_bin,
                        gp_mcp_bin,
                        mode,
                        model,
                        max_turns: 24,
                        inventory_path: inventory,
                        sla_path: sla,
                        traffic_path: traffic,
                        timing_mode: Some(cli.timing_mode),
                        synthetic_seed: Some(synthetic_seed),
                        trajectory_path: trajectory,
                        window,
                        work_dir,
                        extra_args: vec![],
                    };
                    let res = ClaudeCodeHarness::default()
                        .run(&cfg, &RustAgentConfig::default().user_prompt)
                        .await?;
                    emit_json(&serde_json::to_value(res)?, out.as_deref())?;
                }
                HarnessKind::Heuristic | HarnessKind::Openai => {
                    let inv = load_inventory(inventory.as_deref())?;
                    let sla_spec = load_sla(sla.as_deref())?;
                    let src = load_traffic(
                        traffic.as_deref(),
                        synthetic_seed,
                        synthetic_requests,
                        synthetic_duration_secs,
                    )?;
                    let ctx = Arc::new(
                        PlannerSessionContext::new(
                            inv,
                            sla_spec,
                            src,
                            window,
                            SqlQueryGuard::default(),
                            sim_config,
                        )
                        .await?,
                    );
                    let run_id = format!("gp-run-{}", uuid::Uuid::new_v4());
                    let mode_label = format!("{harness:?}");
                    let logger = Some(Arc::new(match trajectory {
                        Some(path) => TrajectoryLogger::with_file(run_id, mode_label, path)?,
                        None => TrajectoryLogger::in_memory(run_id, mode_label),
                    }));
                    let registry = default_planner_registry(Arc::clone(&ctx), logger);
                    let agent_cfg = RustAgentConfig::default();

                    let res = match harness {
                        HarnessKind::Heuristic => {
                            RustAgentHarness::new(HeuristicPlannerClient::new(objective.into()))
                                .run(&ctx, &registry, &agent_cfg)
                                .await?
                        }
                        HarnessKind::Openai => {
                            let base_url = openai_base_url.ok_or(
                                "--openai-base-url (or GP_OPENAI_BASE_URL) is required for --harness openai",
                            )?;
                            let model_name = model
                                .ok_or("--model (or GP_MODEL) is required for --harness openai")?;
                            let client = OpenAiCompatibleClient::new(base_url, model_name, api_key);
                            RustAgentHarness::new(client)
                                .run(&ctx, &registry, &agent_cfg)
                                .await?
                        }
                        _ => unreachable!(),
                    };
                    // Preserve the full submission record for existing consumers and expose
                    // the FleetPlan itself for callers that pass it to `gp-run simulate`.
                    let mut output = serde_json::to_value(&res)?;
                    output["plan"] = serde_json::to_value(&res.submitted_plan.plan)?;
                    emit_json(&output, out.as_deref())?;
                }
            }
        }
        Commands::Simulate {
            plan,
            inventory,
            sla,
            traffic,
            out,
        } => {
            let plan = serde_json::from_str(&fs::read_to_string(plan)?)?;
            let inventory = load_inventory(Some(&inventory))?;
            let sla = load_sla(Some(&sla))?;
            let records = file_traffic_source(&traffic).load_records(None).await?;
            let simulator = FleetSimulator::new(sim_config);
            let mut result = simulator.simulate(&plan, &inventory, &sla, &records)?;
            if let Some(audit) = &mut result.scorecard.routing_audit {
                audit.leakage_violations = RoutingEvaluator::audit_arrival_time_purity(
                    &plan,
                    &records,
                    simulator.config().enable_spillover,
                )?;
            }
            emit_json(&result, out.as_deref())?;
        }
        Commands::Eval {
            inventory,
            sla,
            traffic,
            synthetic_seed,
            synthetic_requests,
            synthetic_duration_secs,
            num_folds,
            trajectory_dir,
            out,
            objective,
            openai_base_url,
            model,
            api_key,
        } => {
            let openai_base_url =
                openai_base_url.or_else(|| std::env::var("GP_OPENAI_BASE_URL").ok());
            let model = model.or_else(|| std::env::var("GP_MODEL").ok());
            let api_key = api_key.or_else(|| std::env::var("GP_OPENAI_API_KEY").ok());
            let inv = load_inventory(inventory.as_deref())?;
            let sla_spec = load_sla(sla.as_deref())?;
            let src = load_traffic(
                traffic.as_deref(),
                synthetic_seed,
                synthetic_requests,
                synthetic_duration_secs,
            )?;
            let eval_cfg = RollingEvalConfig {
                num_folds,
                trajectory_dir,
                sim_config,
                ..Default::default()
            };
            let evaluator = RollingWindowEvaluator;
            let report = if let Some(base_url) = openai_base_url {
                let model_name = model
                    .ok_or("--model (or GP_MODEL) is required when --openai-base-url is set")?;
                let client = OpenAiCompatibleClient::new(base_url, model_name, api_key);
                evaluator
                    .evaluate("rust_agent:openai", client, &inv, &sla_spec, src, &eval_cfg)
                    .await?
            } else {
                let client = HeuristicPlannerClient::new(objective.into());
                evaluator
                    .evaluate(
                        "rust_agent:heuristic",
                        client,
                        &inv,
                        &sla_spec,
                        src,
                        &eval_cfg,
                    )
                    .await?
            };
            emit_json(&serde_json::to_value(report)?, out.as_deref())?;
        }
        Commands::GenerateSynthetic {
            out,
            seed,
            num_requests,
            duration_secs,
            regime_drift_strength,
        } => {
            let records = SyntheticTraceGenerator::generate(&SyntheticWorkloadConfig {
                seed,
                num_requests,
                duration_secs,
                regime_drift_strength,
                ..Default::default()
            })?;
            if let Some(parent) = out.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            let ext = out
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            if ext == "parquet" || ext == "pq" {
                gp_traffic::write_parquet(&out, &records)?;
            } else {
                gp_traffic::write_jsonl(&out, &records)?;
            }
            eprintln!(
                "wrote {} synthetic traffic records to {}",
                records.len(),
                out.display()
            );
        }
        Commands::DumpSchemas { out_dir } => {
            // Build an ephemeral registry to export the exact 9-tool schema catalog.
            let inv = default_heterogeneous_inventory();
            let sla_spec = default_multi_tier_sla();
            let dummy_records = SyntheticTraceGenerator::generate(&SyntheticWorkloadConfig {
                seed: 1,
                num_requests: 8,
                duration_secs: 10,
                ..Default::default()
            })?;
            let live = LiveTrafficSource::new(
                "schema-dummy",
                LiveWindowConfig {
                    max_records: dummy_records.len().max(1),
                    window_duration_ms: None,
                },
            )?;
            live.ingest_batch(dummy_records);
            let src: Arc<dyn TrafficSource> = Arc::new(live);
            let ctx = Arc::new(
                PlannerSessionContext::new(
                    inv,
                    sla_spec,
                    src,
                    None,
                    SqlQueryGuard::default(),
                    SimulationConfig::default(),
                )
                .await?,
            );
            let registry = default_planner_registry(ctx, None);

            let schemas = json!({
                "FleetInventory": schema_for!(FleetInventory),
                "SlaSpec": schema_for!(SlaSpec),
                "FleetPlan": schema_for!(FleetPlan),
                "RoutingPolicyDocument": schema_for!(RoutingPolicyDocument),
                "SimulationResult": schema_for!(SimulationResult),
                "RollingEvalReport": schema_for!(RollingEvalReport),
                "tools": registry.descriptors(),
            });

            if let Some(dir) = out_dir {
                fs::create_dir_all(&dir)?;
                for (name, val) in schemas.as_object().expect("object") {
                    let path = dir.join(format!("{name}.schema.json"));
                    fs::write(path, format!("{}\n", serde_json::to_string_pretty(val)?))?;
                }
            } else {
                println!("{}", serde_json::to_string_pretty(&schemas)?);
            }
        }
    }

    Ok(())
}
