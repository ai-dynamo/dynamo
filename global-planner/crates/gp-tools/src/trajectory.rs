// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Structured `trajectory.jsonl` logging and summarization for agent runs.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use chrono::Utc;
use gp_schema::Scorecard;
use parking_lot::Mutex;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::ToolError;

/// One structured tool-call step recorded in `trajectory.jsonl`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrajectoryEvent {
    pub run_id: String,
    pub harness_mode: String,
    pub step_index: usize,
    pub timestamp_ms: u64,
    pub tool_name: String,
    pub arguments: serde_json::Value,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub duration_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scorecard: Option<Scorecard>,
}

/// Aggregated summary over a sequence of [`TrajectoryEvent`]s.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrajectorySummary {
    pub run_id: String,
    pub harness_mode: String,
    pub total_steps: usize,
    pub succeeded_steps: usize,
    pub failed_steps: usize,
    pub total_duration_ms: u64,
    pub tool_call_counts: BTreeMap<String, u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_scorecard: Option<Scorecard>,
}

struct LoggerInner {
    next_step: usize,
    events: Vec<TrajectoryEvent>,
    file: Option<File>,
}

/// Thread-safe trajectory recorder supporting both in-memory inspection and
/// streaming `trajectory.jsonl` persistence.
pub struct TrajectoryLogger {
    run_id: String,
    harness_mode: String,
    path: Option<PathBuf>,
    inner: Mutex<LoggerInner>,
}

impl TrajectoryLogger {
    pub fn in_memory(run_id: impl Into<String>, harness_mode: impl Into<String>) -> Self {
        Self {
            run_id: run_id.into(),
            harness_mode: harness_mode.into(),
            path: None,
            inner: Mutex::new(LoggerInner {
                next_step: 0,
                events: Vec::new(),
                file: None,
            }),
        }
    }

    pub fn with_file(
        run_id: impl Into<String>,
        harness_mode: impl Into<String>,
        path: impl Into<PathBuf>,
    ) -> Result<Self, ToolError> {
        let path = path.into();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        Ok(Self {
            run_id: run_id.into(),
            harness_mode: harness_mode.into(),
            path: Some(path),
            inner: Mutex::new(LoggerInner {
                next_step: 0,
                events: Vec::new(),
                file: Some(file),
            }),
        })
    }

    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    pub fn harness_mode(&self) -> &str {
        &self.harness_mode
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Appends one tool invocation event, flushing immediately to disk if file-backed.
    pub fn record(
        &self,
        tool_name: &str,
        arguments: serde_json::Value,
        result: &Result<serde_json::Value, ToolError>,
        duration_ms: u64,
        scorecard: Option<Scorecard>,
    ) -> Result<TrajectoryEvent, ToolError> {
        let mut guard = self.inner.lock();
        let step_index = guard.next_step;
        guard.next_step += 1;

        let (ok, output, error) = match result {
            Ok(val) => (true, Some(val.clone()), None),
            Err(err) => (false, None, Some(err.to_string())),
        };

        let event = TrajectoryEvent {
            run_id: self.run_id.clone(),
            harness_mode: self.harness_mode.clone(),
            step_index,
            timestamp_ms: Utc::now().timestamp_millis().max(0) as u64,
            tool_name: tool_name.to_owned(),
            arguments,
            ok,
            output,
            error,
            duration_ms,
            scorecard,
        };

        if let Some(ref mut file) = guard.file {
            serde_json::to_writer(&mut *file, &event)?;
            file.write_all(b"\n")?;
            file.flush()?;
        }
        guard.events.push(event.clone());
        Ok(event)
    }

    pub fn events(&self) -> Vec<TrajectoryEvent> {
        self.inner.lock().events.clone()
    }

    pub fn summary(&self) -> TrajectorySummary {
        let events = self.events();
        summarize_trajectory(&self.run_id, &self.harness_mode, &events)
    }

    /// Reads back a `trajectory.jsonl` file written by [`TrajectoryLogger`].
    pub fn read_jsonl(path: impl AsRef<Path>) -> Result<Vec<TrajectoryEvent>, ToolError> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let mut events = Vec::new();
        for line in reader.lines() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let event: TrajectoryEvent = serde_json::from_str(trimmed)?;
            events.push(event);
        }
        Ok(events)
    }
}

/// Computes a [`TrajectorySummary`] from recorded events.
pub fn summarize_trajectory(
    run_id: &str,
    harness_mode: &str,
    events: &[TrajectoryEvent],
) -> TrajectorySummary {
    let mut tool_call_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut succeeded_steps = 0usize;
    let mut failed_steps = 0usize;
    let mut total_duration_ms = 0u64;
    let mut best_scorecard: Option<Scorecard> = None;

    for ev in events {
        *tool_call_counts.entry(ev.tool_name.clone()).or_insert(0) += 1;
        if ev.ok {
            succeeded_steps += 1;
        } else {
            failed_steps += 1;
        }
        total_duration_ms = total_duration_ms.saturating_add(ev.duration_ms);
        if let Some(sc) = &ev.scorecard {
            let replace = match &best_scorecard {
                None => true,
                Some(prev) => {
                    sc.goodrate > prev.goodrate
                        || ((sc.goodrate - prev.goodrate).abs() < 1e-9
                            && sc.ttft.p95_ms < prev.ttft.p95_ms)
                }
            };
            if replace {
                best_scorecard = Some(sc.clone());
            }
        }
    }

    TrajectorySummary {
        run_id: run_id.to_owned(),
        harness_mode: harness_mode.to_owned(),
        total_steps: events.len(),
        succeeded_steps,
        failed_steps,
        total_duration_ms,
        tool_call_counts,
        best_scorecard,
    }
}
