// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unified [`TrafficSource`] trait and implementations for Parquet files,
//! JSONL traces, and live sliding-window telemetry streams.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::datasource::MemTable;
use datafusion::prelude::{ParquetReadOptions, SessionConfig, SessionContext};
use parking_lot::RwLock;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::TrafficError;
use crate::record::{
    TrafficRecord, parse_jsonl_line, record_batches_to_records, records_to_record_batch,
    traffic_arrow_schema,
};

/// Inclusive arrival-time filter (`[start_ms, end_ms]`) for slicing historical
/// or live traffic into rolling train/test windows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TimeWindow {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end_ms: Option<u64>,
}

impl TimeWindow {
    pub const fn new(start_ms: Option<u64>, end_ms: Option<u64>) -> Self {
        Self { start_ms, end_ms }
    }

    pub fn contains(&self, timestamp_ms: u64) -> bool {
        if let Some(start) = self.start_ms
            && timestamp_ms < start
        {
            return false;
        }
        if let Some(end) = self.end_ms
            && timestamp_ms > end
        {
            return false;
        }
        true
    }
}

/// Unified traffic query & loading interface shared by historical Parquet/JSONL
/// traces and live telemetry streams.
#[async_trait]
pub trait TrafficSource: Send + Sync {
    /// Human-readable provenance label for logging and trajectories.
    fn name(&self) -> &str;

    /// Registers this traffic dataset in a DataFusion [`SessionContext`] under
    /// `table_name` using the canonical [`traffic_arrow_schema`].
    async fn register_in_datafusion(
        &self,
        ctx: &SessionContext,
        table_name: &str,
    ) -> Result<(), TrafficError>;

    /// Loads normalized [`TrafficRecord`]s, optionally filtered to `window`.
    async fn load_records(
        &self,
        window: Option<TimeWindow>,
    ) -> Result<Vec<TrafficRecord>, TrafficError>;
}

/// Historical Parquet-backed [`TrafficSource`] powered by DataFusion.
#[derive(Clone, Debug)]
pub struct ParquetTrafficSource {
    path: PathBuf,
    label: String,
}

impl ParquetTrafficSource {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let label = format!("parquet:{}", path.display());
        Self { path, label }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

#[async_trait]
impl TrafficSource for ParquetTrafficSource {
    fn name(&self) -> &str {
        &self.label
    }

    async fn register_in_datafusion(
        &self,
        ctx: &SessionContext,
        table_name: &str,
    ) -> Result<(), TrafficError> {
        let path_str = self.path.to_str().ok_or_else(|| {
            TrafficError::InvalidConfig(format!(
                "parquet path is not valid UTF-8: {}",
                self.path.display()
            ))
        })?;
        ctx.register_parquet(table_name, path_str, ParquetReadOptions::default())
            .await?;
        Ok(())
    }

    async fn load_records(
        &self,
        window: Option<TimeWindow>,
    ) -> Result<Vec<TrafficRecord>, TrafficError> {
        let ctx = SessionContext::new_with_config(SessionConfig::new());
        self.register_in_datafusion(&ctx, "traffic").await?;

        let mut clauses = Vec::new();
        if let Some(w) = window {
            if let Some(start) = w.start_ms {
                let start_i64 = i64::try_from(start).unwrap_or(i64::MAX);
                clauses.push(format!("timestamp_ms >= {start_i64}"));
            }
            if let Some(end) = w.end_ms {
                let end_i64 = i64::try_from(end).unwrap_or(i64::MAX);
                clauses.push(format!("timestamp_ms <= {end_i64}"));
            }
        }
        let sql = if clauses.is_empty() {
            "SELECT * FROM traffic ORDER BY timestamp_ms ASC, request_id ASC".to_owned()
        } else {
            format!(
                "SELECT * FROM traffic WHERE {} ORDER BY timestamp_ms ASC, request_id ASC",
                clauses.join(" AND ")
            )
        };
        let batches = ctx.sql(&sql).await?.collect().await?;
        record_batches_to_records(&batches)
    }
}

/// Historical JSONL-backed [`TrafficSource`] supporting canonical
/// [`TrafficRecord`], flat tabular JSONL, and public Mooncake-style traces.
#[derive(Clone, Debug)]
pub struct JsonlTrafficSource {
    path: PathBuf,
    label: String,
}

impl JsonlTrafficSource {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        let label = format!("jsonl:{}", path.display());
        Self { path, label }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn read_all_sync(
        &self,
        window: Option<TimeWindow>,
    ) -> Result<Vec<TrafficRecord>, TrafficError> {
        let file = File::open(&self.path)?;
        let reader = BufReader::new(file);
        let mut records = Vec::new();

        for (idx, line) in reader.lines().enumerate() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let record = parse_jsonl_line(trimmed, idx + 1)?;
            if window.is_none_or(|w| w.contains(record.timestamp_ms)) {
                records.push(record);
            }
        }
        records.sort_by(|a, b| {
            a.timestamp_ms
                .cmp(&b.timestamp_ms)
                .then_with(|| a.request_id.cmp(&b.request_id))
        });
        Ok(records)
    }
}

#[async_trait]
impl TrafficSource for JsonlTrafficSource {
    fn name(&self) -> &str {
        &self.label
    }

    async fn register_in_datafusion(
        &self,
        ctx: &SessionContext,
        table_name: &str,
    ) -> Result<(), TrafficError> {
        let records = self.load_records(None).await?;
        let batch = records_to_record_batch(&records)?;
        let mem = MemTable::try_new(traffic_arrow_schema(), vec![vec![batch]])?;
        ctx.register_table(table_name, Arc::new(mem))?;
        Ok(())
    }

    async fn load_records(
        &self,
        window: Option<TimeWindow>,
    ) -> Result<Vec<TrafficRecord>, TrafficError> {
        let source = self.clone();
        tokio::task::spawn_blocking(move || source.read_all_sync(window))
            .await
            .map_err(|e| TrafficError::InvalidConfig(format!("blocking JSONL task failed: {e}")))?
    }
}

/// Retention bounds for [`LiveTrafficSource`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct LiveWindowConfig {
    /// Maximum number of recent records retained in memory.
    pub max_records: usize,
    /// Optional sliding time horizon in milliseconds relative to the latest
    /// ingested timestamp (or explicit `evict_expired(now_ms)` calls).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_duration_ms: Option<u64>,
}

impl Default for LiveWindowConfig {
    fn default() -> Self {
        Self {
            max_records: 100_000,
            window_duration_ms: Some(15 * 60 * 1000),
        }
    }
}

/// In-memory sliding-window [`TrafficSource`] seam for live frontend/router
/// telemetry ingestion.
#[derive(Clone, Debug)]
pub struct LiveTrafficSource {
    label: String,
    config: LiveWindowConfig,
    records: Arc<RwLock<VecDeque<TrafficRecord>>>,
}

impl LiveTrafficSource {
    pub fn new(name: impl Into<String>, config: LiveWindowConfig) -> Result<Self, TrafficError> {
        if config.max_records == 0 {
            return Err(TrafficError::InvalidConfig(
                "LiveWindowConfig::max_records must be >= 1".to_owned(),
            ));
        }
        Ok(Self {
            label: format!("live:{}", name.into()),
            config,
            records: Arc::new(RwLock::new(VecDeque::new())),
        })
    }

    /// Ingests one live telemetry record and enforces count + time-horizon eviction.
    pub fn ingest(&self, record: TrafficRecord) {
        let latest_ts = record.timestamp_ms;
        let mut guard = self.records.write();
        guard.push_back(record);
        self.enforce_bounds_locked(&mut guard, latest_ts);
    }

    /// Ingests a batch of live telemetry records.
    pub fn ingest_batch(&self, batch: impl IntoIterator<Item = TrafficRecord>) {
        let mut guard = self.records.write();
        let mut latest_ts = guard.back().map_or(0, |r| r.timestamp_ms);
        for rec in batch {
            latest_ts = latest_ts.max(rec.timestamp_ms);
            guard.push_back(rec);
        }
        self.enforce_bounds_locked(&mut guard, latest_ts);
    }

    /// Evicts records older than `now_ms - window_duration_ms` when a duration
    /// horizon is configured.
    pub fn evict_expired(&self, now_ms: u64) -> usize {
        let Some(horizon) = self.config.window_duration_ms else {
            return 0;
        };
        let cutoff = now_ms.saturating_sub(horizon);
        let mut guard = self.records.write();
        let before = guard.len();
        guard.retain(|r| r.timestamp_ms >= cutoff);
        before - guard.len()
    }

    /// Current number of buffered records.
    pub fn len(&self) -> usize {
        self.records.read().len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.read().is_empty()
    }

    /// Snapshots buffered records matching `window`, sorted by `(timestamp_ms, request_id)`.
    pub fn snapshot(&self, window: Option<TimeWindow>) -> Vec<TrafficRecord> {
        let guard = self.records.read();
        let mut out: Vec<TrafficRecord> = guard
            .iter()
            .filter(|r| window.is_none_or(|w| w.contains(r.timestamp_ms)))
            .cloned()
            .collect();
        out.sort_by(|a, b| {
            a.timestamp_ms
                .cmp(&b.timestamp_ms)
                .then_with(|| a.request_id.cmp(&b.request_id))
        });
        out
    }

    fn enforce_bounds_locked(&self, guard: &mut VecDeque<TrafficRecord>, latest_ts: u64) {
        if let Some(horizon) = self.config.window_duration_ms {
            let cutoff = latest_ts.saturating_sub(horizon);
            while guard.front().is_some_and(|r| r.timestamp_ms < cutoff) {
                guard.pop_front();
            }
        }
        while guard.len() > self.config.max_records {
            guard.pop_front();
        }
    }
}

#[async_trait]
impl TrafficSource for LiveTrafficSource {
    fn name(&self) -> &str {
        &self.label
    }

    async fn register_in_datafusion(
        &self,
        ctx: &SessionContext,
        table_name: &str,
    ) -> Result<(), TrafficError> {
        let snapshot = self.snapshot(None);
        let batch = records_to_record_batch(&snapshot)?;
        let mem = MemTable::try_new(traffic_arrow_schema(), vec![vec![batch]])?;
        ctx.register_table(table_name, Arc::new(mem))?;
        Ok(())
    }

    async fn load_records(
        &self,
        window: Option<TimeWindow>,
    ) -> Result<Vec<TrafficRecord>, TrafficError> {
        Ok(self.snapshot(window))
    }
}
