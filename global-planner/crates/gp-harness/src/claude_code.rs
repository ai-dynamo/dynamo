// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Claude Code subprocess harness supporting both [`ClaudeCodeMode::StrictMcp`]
//! (only `mcp__gp__*` tools enabled, built-in shell/file tools disabled) and
//! [`ClaudeCodeMode::Open`].

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;

use async_trait::async_trait;
use gp_tools::ALL_PLANNER_TOOL_NAMES;
use gp_traffic::TimeWindow;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::error::HarnessError;
use crate::presets::planner_system_prompt;

/// Tool-access mode for [`ClaudeCodeHarness`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ClaudeCodeMode {
    /// Strict MCP-only mode: passes `--strict-mcp-config`, allows only
    /// `mcp__gp__*` tools, and explicitly disables built-in shell/file tools.
    #[default]
    StrictMcp,
    /// Open mode: mounts `gp-mcp` alongside standard Claude Code tools.
    Open,
}

/// Built-in Claude Code tools disabled when running in [`ClaudeCodeMode::StrictMcp`].
pub const STRICT_DISALLOWED_BUILTIN_TOOLS: &[&str] = &[
    "Bash",
    "Edit",
    "Write",
    "Read",
    "Glob",
    "Grep",
    "WebFetch",
    "WebSearch",
    "NotebookEdit",
];

/// Configuration for invoking Claude Code via [`ClaudeCodeHarness`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ClaudeCodeConfig {
    /// Path or executable name for `claude` CLI.
    #[serde(default = "default_claude_bin")]
    pub claude_bin: String,
    /// Path or executable name for the `gp-mcp` stdio MCP server binary.
    #[serde(default = "default_gp_mcp_bin")]
    pub gp_mcp_bin: String,
    #[serde(default)]
    pub mode: ClaudeCodeMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default = "default_max_turns")]
    pub max_turns: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inventory_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sla_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub traffic_path: Option<PathBuf>,
    /// Optional simulation timing mode forwarded to `gp-mcp`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timing_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synthetic_seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trajectory_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<TimeWindow>,
    /// Directory where the generated `mcp-config.json` is written.
    pub work_dir: PathBuf,
    #[serde(default)]
    pub extra_args: Vec<String>,
}

fn default_claude_bin() -> String {
    "claude".to_owned()
}

fn default_gp_mcp_bin() -> String {
    "gp-mcp".to_owned()
}

fn default_max_turns() -> usize {
    24
}

/// Abstracted subprocess invocation specification (enables deterministic unit tests
/// without live `claude` credentials).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CommandSpec {
    pub program: String,
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<PathBuf>,
}

/// Captured stdout/stderr and exit status from a [`CommandRunner`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct CommandOutput {
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
}

/// Subprocess execution abstraction for [`ClaudeCodeHarness`].
#[async_trait]
pub trait CommandRunner: Send + Sync {
    async fn run(&self, spec: &CommandSpec) -> Result<CommandOutput, HarnessError>;
}

/// Real `tokio::process::Command` implementation of [`CommandRunner`].
#[derive(Clone, Default)]
pub struct TokioCommandRunner;

#[async_trait]
impl CommandRunner for TokioCommandRunner {
    async fn run(&self, spec: &CommandSpec) -> Result<CommandOutput, HarnessError> {
        let mut cmd = tokio::process::Command::new(&spec.program);
        cmd.args(&spec.args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(cwd) = &spec.cwd {
            cmd.current_dir(cwd);
        }
        for (k, v) in &spec.env {
            cmd.env(k, v);
        }
        let out = cmd.output().await.map_err(|e| {
            HarnessError::Command(format!("failed to spawn `{}`: {e}", spec.program))
        })?;
        Ok(CommandOutput {
            exit_code: out.status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        })
    }
}

/// Result returned by [`ClaudeCodeHarness::run`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ClaudeCodeRunResult {
    pub mode: ClaudeCodeMode,
    pub command_spec: CommandSpec,
    pub mcp_config_path: PathBuf,
    pub mcp_config_json: serde_json::Value,
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parsed_output: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trajectory_path: Option<PathBuf>,
}

/// Claude Code dual-mode harness (`StrictMcp` and `Open`).
pub struct ClaudeCodeHarness<R: CommandRunner = TokioCommandRunner> {
    runner: R,
}

impl Default for ClaudeCodeHarness<TokioCommandRunner> {
    fn default() -> Self {
        Self::new(TokioCommandRunner)
    }
}

impl<R: CommandRunner> ClaudeCodeHarness<R> {
    pub fn new(runner: R) -> Self {
        Self { runner }
    }

    /// Builds the `mcp-config.json` document pointing Claude Code at `gp-mcp`.
    pub fn build_mcp_config(config: &ClaudeCodeConfig) -> serde_json::Value {
        let mut mcp_args = Vec::new();
        if let Some(p) = &config.inventory_path {
            mcp_args.push("--inventory".to_owned());
            mcp_args.push(p.display().to_string());
        }
        if let Some(p) = &config.sla_path {
            mcp_args.push("--sla".to_owned());
            mcp_args.push(p.display().to_string());
        }
        if let Some(p) = &config.traffic_path {
            mcp_args.push("--traffic".to_owned());
            mcp_args.push(p.display().to_string());
        } else if let Some(seed) = config.synthetic_seed {
            mcp_args.push("--synthetic-seed".to_owned());
            mcp_args.push(seed.to_string());
        }
        if let Some(mode) = &config.timing_mode {
            mcp_args.push("--timing-mode".to_owned());
            mcp_args.push(mode.clone());
        }
        if let Some(p) = &config.trajectory_path {
            mcp_args.push("--trajectory".to_owned());
            mcp_args.push(p.display().to_string());
        }
        if let Some(win) = config.window {
            if let Some(start) = win.start_ms {
                mcp_args.push("--window-start-ms".to_owned());
                mcp_args.push(start.to_string());
            }
            if let Some(end) = win.end_ms {
                mcp_args.push("--window-end-ms".to_owned());
                mcp_args.push(end.to_string());
            }
        }

        json!({
            "mcpServers": {
                "gp": {
                    "command": config.gp_mcp_bin,
                    "args": mcp_args
                }
            }
        })
    }

    /// Constructs the [`CommandSpec`] for launching Claude Code with `mcp_config_path`.
    pub fn build_command_spec(
        config: &ClaudeCodeConfig,
        mcp_config_path: &Path,
        user_prompt: &str,
    ) -> CommandSpec {
        let mut args = vec![
            "-p".to_owned(),
            user_prompt.to_owned(),
            "--output-format".to_owned(),
            "json".to_owned(),
            "--max-turns".to_owned(),
            config.max_turns.max(1).to_string(),
            "--append-system-prompt".to_owned(),
            planner_system_prompt(),
            "--mcp-config".to_owned(),
            mcp_config_path.display().to_string(),
        ];

        if let Some(model) = &config.model {
            args.push("--model".to_owned());
            args.push(model.clone());
        }

        match config.mode {
            ClaudeCodeMode::StrictMcp => {
                let allowed: Vec<String> = ALL_PLANNER_TOOL_NAMES
                    .iter()
                    .map(|name| format!("mcp__gp__{name}"))
                    .collect();
                args.push("--strict-mcp-config".to_owned());
                args.push("--allowedTools".to_owned());
                args.push(allowed.join(","));
                args.push("--disallowedTools".to_owned());
                args.push(STRICT_DISALLOWED_BUILTIN_TOOLS.join(","));
            }
            ClaudeCodeMode::Open => {
                // Allow MCP tools alongside standard built-in Claude Code tools.
                let allowed: Vec<String> = ALL_PLANNER_TOOL_NAMES
                    .iter()
                    .map(|name| format!("mcp__gp__{name}"))
                    .collect();
                args.push("--allowedTools".to_owned());
                args.push(allowed.join(","));
            }
        }

        args.extend(config.extra_args.iter().cloned());

        CommandSpec {
            program: config.claude_bin.clone(),
            args,
            env: BTreeMap::new(),
            cwd: Some(config.work_dir.clone()),
        }
    }

    /// Writes `mcp-config.json` into `config.work_dir`, runs Claude Code via
    /// `self.runner`, and returns the structured [`ClaudeCodeRunResult`].
    pub async fn run(
        &self,
        config: &ClaudeCodeConfig,
        user_prompt: &str,
    ) -> Result<ClaudeCodeRunResult, HarnessError> {
        fs::create_dir_all(&config.work_dir)?;
        let mcp_config_json = Self::build_mcp_config(config);
        let mcp_config_path = config.work_dir.join("gp-mcp-config.json");
        fs::write(
            &mcp_config_path,
            serde_json::to_string_pretty(&mcp_config_json)?,
        )?;

        let command_spec = Self::build_command_spec(config, &mcp_config_path, user_prompt);
        let output = self.runner.run(&command_spec).await?;
        let parsed_output = serde_json::from_str::<serde_json::Value>(output.stdout.trim()).ok();

        Ok(ClaudeCodeRunResult {
            mode: config.mode,
            command_spec,
            mcp_config_path,
            mcp_config_json,
            exit_code: output.exit_code,
            stdout: output.stdout,
            stderr: output.stderr,
            parsed_output,
            trajectory_path: config.trajectory_path.clone(),
        })
    }
}
