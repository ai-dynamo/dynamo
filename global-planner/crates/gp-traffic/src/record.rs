// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Normalized inference traffic records, arrival-time conversion, and
//! Arrow/Parquet/JSONL codecs.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, BooleanArray, BooleanBuilder, Float64Array, Float64Builder, Int64Array, Int64Builder,
    LargeStringArray, RecordBatch, StringArray, StringBuilder, StringViewArray,
};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::parquet::arrow::ArrowWriter;
use datafusion::parquet::file::properties::WriterProperties;
use gp_schema::{ArrivalContext, ParamValue};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::TrafficError;

/// Ground-truth post-generation execution attributes recorded in historical or
/// synthetic traces for simulation and offline evaluation.
///
/// Strictly separated from [`ArrivalContext`]: arrival-time routing rules can
/// never inspect these fields.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GroundTruthExecution {
    /// Total generated output tokens (including any reasoning tokens).
    pub output_tokens: u64,
    /// Subset of `output_tokens` spent on reasoning / chain-of-thought.
    #[serde(default)]
    pub reasoning_tokens: u64,
    /// Prompt tokens served from KV prefix cache.
    #[serde(default)]
    pub cached_tokens: u64,
    /// Optional synthetic regime label for evaluation diagnostics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub regime_label: Option<String>,
}

/// One normalized inference request record from a historical trace (Parquet or
/// JSONL) or live telemetry window.
///
/// Arrival-time observables convert cleanly to [`ArrivalContext`] via
/// [`TrafficRecord::to_arrival_context`]. Post-generation ground-truth fields
/// live exclusively under [`TrafficRecord::ground_truth`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrafficRecord {
    /// Request arrival timestamp in Unix epoch milliseconds.
    pub timestamp_ms: u64,
    /// Unique request identifier.
    pub request_id: String,
    /// Target model identifier.
    pub model: String,
    /// Tenant / organization identifier observable at request arrival.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<String>,
    /// Application / client identifier observable at request arrival.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_id: Option<String>,
    /// Ingress region where the request arrived.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    /// Requested SLA tier (e.g., `"realtime"`, `"interactive"`, `"batch"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sla_tier: Option<String>,
    /// Prompt / input token count known at arrival.
    pub input_tokens: u64,
    /// Requested `max_tokens` / `max_completion_tokens` ceiling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    /// Whether the client requested streaming (`stream: true`).
    #[serde(default = "default_stream")]
    pub stream: bool,
    /// Whether the request carries a sticky session header.
    #[serde(default)]
    pub has_session: bool,
    /// Optional opaque session identifier for multi-turn tracking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Arrival-time prefix reuse ratio estimate (`0.0..=1.0`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_reuse: Option<f64>,
    /// Optional content-addressed prefix hash (compatible with Mooncake-style
    /// prefix block hashes) for KV locality modeling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_hash: Option<String>,
    /// Arrival-time request parameters (e.g., `temperature`, `reasoning_effort`,
    /// `tool_choice`, `response_format`, `service_tier`).
    #[serde(
        default,
        deserialize_with = "deserialize_request_params",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub request_params: BTreeMap<String, ParamValue>,
    /// Ground-truth execution metrics kept strictly separate from arrival context.
    #[serde(default)]
    pub ground_truth: GroundTruthExecution,
}

fn default_stream() -> bool {
    true
}

fn deserialize_request_params<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<String, ParamValue>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    // Producers may emit null-valued optional fields. A null is an absent
    // observation, not an extra scalar type exposed to routing predicates.
    Ok(
        Option::<BTreeMap<String, Option<ParamValue>>>::deserialize(deserializer)?
            .unwrap_or_default()
            .into_iter()
            .filter_map(|(key, value)| value.map(|value| (key, value)))
            .collect(),
    )
}

fn parse_request_params_json(raw: &str) -> serde_json::Result<BTreeMap<String, ParamValue>> {
    let mut deserializer = serde_json::Deserializer::from_str(raw);
    let params = deserialize_request_params(&mut deserializer)?;
    deserializer.end()?;
    Ok(params)
}

impl TrafficRecord {
    /// Projects ONLY arrival-time observables into [`ArrivalContext`].
    ///
    /// Guarantees that `ground_truth` (`output_tokens`, `reasoning_tokens`,
    /// `cached_tokens`, `regime_label`) can never leak into routing evaluation.
    pub fn to_arrival_context(&self) -> ArrivalContext {
        ArrivalContext {
            model: Some(self.model.clone()),
            org_id: self.org_id.clone(),
            app_id: self.app_id.clone(),
            region: self.region.clone(),
            sla_tier: self.sla_tier.clone(),
            input_tokens: Some(self.input_tokens),
            max_tokens: self.max_tokens,
            stream: Some(self.stream),
            has_session: self.has_session || self.session_id.is_some(),
            prefix_reuse: self.prefix_reuse,
            request_params: self.request_params.clone(),
        }
    }
}

/// Canonical Arrow schema shared by [`crate::ParquetTrafficSource`],
/// [`crate::JsonlTrafficSource`], and [`crate::LiveTrafficSource`] in DataFusion.
pub fn traffic_arrow_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("timestamp_ms", DataType::Int64, false),
        Field::new("request_id", DataType::Utf8, false),
        Field::new("model", DataType::Utf8, false),
        Field::new("org_id", DataType::Utf8, true),
        Field::new("app_id", DataType::Utf8, true),
        Field::new("region", DataType::Utf8, true),
        Field::new("sla_tier", DataType::Utf8, true),
        Field::new("input_tokens", DataType::Int64, false),
        Field::new("max_tokens", DataType::Int64, true),
        Field::new("stream", DataType::Boolean, false),
        Field::new("has_session", DataType::Boolean, false),
        Field::new("session_id", DataType::Utf8, true),
        Field::new("prefix_reuse", DataType::Float64, true),
        Field::new("prefix_hash", DataType::Utf8, true),
        Field::new("request_params_json", DataType::Utf8, true),
        Field::new("output_tokens", DataType::Int64, false),
        Field::new("reasoning_tokens", DataType::Int64, false),
        Field::new("cached_tokens", DataType::Int64, false),
        Field::new("regime_label", DataType::Utf8, true),
    ]))
}

/// Converts a slice of [`TrafficRecord`]s into an Arrow [`RecordBatch`]
/// conforming to [`traffic_arrow_schema`].
pub fn records_to_record_batch(records: &[TrafficRecord]) -> Result<RecordBatch, TrafficError> {
    let schema = traffic_arrow_schema();
    let len = records.len();

    let mut timestamp_ms = Int64Builder::with_capacity(len);
    let mut request_id = StringBuilder::with_capacity(len, len * 16);
    let mut model = StringBuilder::with_capacity(len, len * 24);
    let mut org_id = StringBuilder::with_capacity(len, len * 16);
    let mut app_id = StringBuilder::with_capacity(len, len * 16);
    let mut region = StringBuilder::with_capacity(len, len * 12);
    let mut sla_tier = StringBuilder::with_capacity(len, len * 12);
    let mut input_tokens = Int64Builder::with_capacity(len);
    let mut max_tokens = Int64Builder::with_capacity(len);
    let mut stream = BooleanBuilder::with_capacity(len);
    let mut has_session = BooleanBuilder::with_capacity(len);
    let mut session_id = StringBuilder::with_capacity(len, len * 16);
    let mut prefix_reuse = Float64Builder::with_capacity(len);
    let mut prefix_hash = StringBuilder::with_capacity(len, len * 16);
    let mut request_params_json = StringBuilder::with_capacity(len, len * 32);
    let mut output_tokens = Int64Builder::with_capacity(len);
    let mut reasoning_tokens = Int64Builder::with_capacity(len);
    let mut cached_tokens = Int64Builder::with_capacity(len);
    let mut regime_label = StringBuilder::with_capacity(len, len * 16);

    for rec in records {
        timestamp_ms.append_value(i64::try_from(rec.timestamp_ms).unwrap_or(i64::MAX));
        request_id.append_value(&rec.request_id);
        model.append_value(&rec.model);
        org_id.append_option(rec.org_id.as_deref());
        app_id.append_option(rec.app_id.as_deref());
        region.append_option(rec.region.as_deref());
        sla_tier.append_option(rec.sla_tier.as_deref());
        input_tokens.append_value(i64::try_from(rec.input_tokens).unwrap_or(i64::MAX));
        max_tokens.append_option(rec.max_tokens.map(|v| i64::try_from(v).unwrap_or(i64::MAX)));
        stream.append_value(rec.stream);
        has_session.append_value(rec.has_session);
        session_id.append_option(rec.session_id.as_deref());
        prefix_reuse.append_option(rec.prefix_reuse);
        prefix_hash.append_option(rec.prefix_hash.as_deref());
        if rec.request_params.is_empty() {
            request_params_json.append_null();
        } else {
            let encoded = serde_json::to_string(&rec.request_params)?;
            request_params_json.append_value(&encoded);
        }
        output_tokens
            .append_value(i64::try_from(rec.ground_truth.output_tokens).unwrap_or(i64::MAX));
        reasoning_tokens
            .append_value(i64::try_from(rec.ground_truth.reasoning_tokens).unwrap_or(i64::MAX));
        cached_tokens
            .append_value(i64::try_from(rec.ground_truth.cached_tokens).unwrap_or(i64::MAX));
        regime_label.append_option(rec.ground_truth.regime_label.as_deref());
    }

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(timestamp_ms.finish()),
            Arc::new(request_id.finish()),
            Arc::new(model.finish()),
            Arc::new(org_id.finish()),
            Arc::new(app_id.finish()),
            Arc::new(region.finish()),
            Arc::new(sla_tier.finish()),
            Arc::new(input_tokens.finish()),
            Arc::new(max_tokens.finish()),
            Arc::new(stream.finish()),
            Arc::new(has_session.finish()),
            Arc::new(session_id.finish()),
            Arc::new(prefix_reuse.finish()),
            Arc::new(prefix_hash.finish()),
            Arc::new(request_params_json.finish()),
            Arc::new(output_tokens.finish()),
            Arc::new(reasoning_tokens.finish()),
            Arc::new(cached_tokens.finish()),
            Arc::new(regime_label.finish()),
        ],
    )?;
    Ok(batch)
}

/// Decodes Arrow [`RecordBatch`]es conforming to [`traffic_arrow_schema`] back
/// into [`TrafficRecord`]s.
pub fn record_batches_to_records(
    batches: &[RecordBatch],
) -> Result<Vec<TrafficRecord>, TrafficError> {
    let total: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let mut records = Vec::with_capacity(total);

    for batch in batches {
        let ts = col_i64(batch, "timestamp_ms")?;
        let req_id = col_str(batch, "request_id")?;
        let model = col_str(batch, "model")?;
        let org_id = col_str(batch, "org_id")?;
        let app_id = col_str(batch, "app_id")?;
        let region = col_str(batch, "region")?;
        let sla_tier = col_str(batch, "sla_tier")?;
        let input_tokens = col_i64(batch, "input_tokens")?;
        let max_tokens = col_i64(batch, "max_tokens")?;
        let stream = col_bool(batch, "stream")?;
        let has_session = col_bool(batch, "has_session")?;
        let session_id = col_str(batch, "session_id")?;
        let prefix_reuse = col_f64(batch, "prefix_reuse")?;
        let prefix_hash = col_str(batch, "prefix_hash")?;
        let request_params_json = col_str(batch, "request_params_json")?;
        let output_tokens = col_i64(batch, "output_tokens")?;
        let reasoning_tokens = col_i64(batch, "reasoning_tokens")?;
        let cached_tokens = col_i64(batch, "cached_tokens")?;
        let regime_label = col_str(batch, "regime_label")?;

        for row in 0..batch.num_rows() {
            let params = if let Some(raw) = request_params_json.get(row) {
                parse_request_params_json(raw)?
            } else {
                BTreeMap::new()
            };

            records.push(TrafficRecord {
                timestamp_ms: ts.value(row).max(0) as u64,
                request_id: req_id.get(row).unwrap_or_default().to_owned(),
                model: model.get(row).unwrap_or_default().to_owned(),
                org_id: org_id.get(row).map(str::to_owned),
                app_id: app_id.get(row).map(str::to_owned),
                region: region.get(row).map(str::to_owned),
                sla_tier: sla_tier.get(row).map(str::to_owned),
                input_tokens: input_tokens.value(row).max(0) as u64,
                max_tokens: if max_tokens.is_null(row) {
                    None
                } else {
                    Some(max_tokens.value(row).max(0) as u64)
                },
                stream: stream.value(row),
                has_session: has_session.value(row),
                session_id: session_id.get(row).map(str::to_owned),
                prefix_reuse: if prefix_reuse.is_null(row) {
                    None
                } else {
                    Some(prefix_reuse.value(row))
                },
                prefix_hash: prefix_hash.get(row).map(str::to_owned),
                request_params: params,
                ground_truth: GroundTruthExecution {
                    output_tokens: output_tokens.value(row).max(0) as u64,
                    reasoning_tokens: reasoning_tokens.value(row).max(0) as u64,
                    cached_tokens: cached_tokens.value(row).max(0) as u64,
                    regime_label: regime_label.get(row).map(str::to_owned),
                },
            });
        }
    }

    Ok(records)
}

/// Writes `records` to a Parquet file using [`traffic_arrow_schema`].
pub fn write_parquet(
    path: impl AsRef<Path>,
    records: &[TrafficRecord],
) -> Result<(), TrafficError> {
    let file = File::create(path)?;
    let props = WriterProperties::builder().build();
    let batch = records_to_record_batch(records)?;
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props))?;
    writer.write(&batch)?;
    writer.close()?;
    Ok(())
}

/// Writes `records` as newline-delimited JSON (JSONL), one [`TrafficRecord`] per line.
pub fn write_jsonl(path: impl AsRef<Path>, records: &[TrafficRecord]) -> Result<(), TrafficError> {
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);
    for rec in records {
        serde_json::to_writer(&mut writer, rec)?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}

/// Parses one JSONL line in either canonical [`TrafficRecord`] format, flat
/// tabular JSON format, or public Mooncake trace format (`timestamp`,
/// `input_length`, `output_length`, `hash_ids`).
pub fn parse_jsonl_line(line: &str, line_number: usize) -> Result<TrafficRecord, TrafficError> {
    let value: serde_json::Value =
        serde_json::from_str(line).map_err(|e| TrafficError::InvalidRecord {
            line: line_number,
            reason: e.to_string(),
        })?;
    let obj = value
        .as_object()
        .ok_or_else(|| TrafficError::InvalidRecord {
            line: line_number,
            reason: "expected a JSON object".to_owned(),
        })?;

    if obj.contains_key("ground_truth") {
        return serde_json::from_value::<TrafficRecord>(value).map_err(|e| {
            TrafficError::InvalidRecord {
                line: line_number,
                reason: e.to_string(),
            }
        });
    }

    let timestamp_ms = obj
        .get("timestamp_ms")
        .or_else(|| obj.get("timestamp"))
        .and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f.max(0.0) as u64)))
        .ok_or_else(|| TrafficError::InvalidRecord {
            line: line_number,
            reason: "missing `timestamp_ms` or `timestamp`".to_owned(),
        })?;

    let input_tokens = obj
        .get("input_tokens")
        .or_else(|| obj.get("input_length"))
        .and_then(|v| v.as_u64())
        .ok_or_else(|| TrafficError::InvalidRecord {
            line: line_number,
            reason: "missing `input_tokens` or `input_length`".to_owned(),
        })?;

    let output_tokens = obj
        .get("output_tokens")
        .or_else(|| obj.get("output_length"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    let request_id = obj
        .get("request_id")
        .and_then(|v| v.as_str())
        .map(str::to_owned)
        .unwrap_or_else(|| format!("req-{line_number}"));

    let model = obj
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("default-model")
        .to_owned();

    let prefix_hash = obj
        .get("prefix_hash")
        .and_then(|v| v.as_str())
        .map(str::to_owned)
        .or_else(|| {
            obj.get("hash_ids")
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.first())
                .map(|first| format!("h-{first}"))
        });

    let request_params = if let Some(raw) = obj.get("request_params") {
        deserialize_request_params(raw).unwrap_or_default()
    } else if let Some(raw) = obj.get("request_params_json").and_then(|v| v.as_str()) {
        parse_request_params_json(raw).unwrap_or_default()
    } else {
        BTreeMap::new()
    };

    let session_id = obj
        .get("session_id")
        .and_then(|v| v.as_str())
        .map(str::to_owned);
    let has_session = obj
        .get("has_session")
        .and_then(|v| v.as_bool())
        .unwrap_or_else(|| session_id.is_some());

    Ok(TrafficRecord {
        timestamp_ms,
        request_id,
        model,
        org_id: obj
            .get("org_id")
            .and_then(|v| v.as_str())
            .map(str::to_owned),
        app_id: obj
            .get("app_id")
            .and_then(|v| v.as_str())
            .map(str::to_owned),
        region: obj
            .get("region")
            .and_then(|v| v.as_str())
            .map(str::to_owned),
        sla_tier: obj
            .get("sla_tier")
            .and_then(|v| v.as_str())
            .map(str::to_owned),
        input_tokens,
        max_tokens: obj.get("max_tokens").and_then(|v| v.as_u64()),
        stream: obj.get("stream").and_then(|v| v.as_bool()).unwrap_or(true),
        has_session,
        session_id,
        prefix_reuse: obj.get("prefix_reuse").and_then(|v| v.as_f64()),
        prefix_hash,
        request_params,
        ground_truth: GroundTruthExecution {
            output_tokens,
            reasoning_tokens: obj
                .get("reasoning_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            cached_tokens: obj
                .get("cached_tokens")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            regime_label: obj
                .get("regime_label")
                .and_then(|v| v.as_str())
                .map(str::to_owned),
        },
    })
}

fn col_i64<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a Int64Array, TrafficError> {
    let col = batch
        .column_by_name(name)
        .ok_or_else(|| TrafficError::InvalidConfig(format!("missing column `{name}`")))?;
    col.as_any()
        .downcast_ref::<Int64Array>()
        .ok_or_else(|| TrafficError::InvalidConfig(format!("column `{name}` is not Int64")))
}

fn col_f64<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a Float64Array, TrafficError> {
    let col = batch
        .column_by_name(name)
        .ok_or_else(|| TrafficError::InvalidConfig(format!("missing column `{name}`")))?;
    col.as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| TrafficError::InvalidConfig(format!("column `{name}` is not Float64")))
}

fn col_bool<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a BooleanArray, TrafficError> {
    let col = batch
        .column_by_name(name)
        .ok_or_else(|| TrafficError::InvalidConfig(format!("missing column `{name}`")))?;
    col.as_any()
        .downcast_ref::<BooleanArray>()
        .ok_or_else(|| TrafficError::InvalidConfig(format!("column `{name}` is not Boolean")))
}

enum StringColumn<'a> {
    Utf8(&'a StringArray),
    LargeUtf8(&'a LargeStringArray),
    Utf8View(&'a StringViewArray),
}

impl<'a> StringColumn<'a> {
    fn get(&self, row: usize) -> Option<&'a str> {
        match self {
            Self::Utf8(arr) => (!arr.is_null(row)).then(|| arr.value(row)),
            Self::LargeUtf8(arr) => (!arr.is_null(row)).then(|| arr.value(row)),
            Self::Utf8View(arr) => (!arr.is_null(row)).then(|| arr.value(row)),
        }
    }
}

fn col_str<'a>(batch: &'a RecordBatch, name: &str) -> Result<StringColumn<'a>, TrafficError> {
    let col = batch
        .column_by_name(name)
        .ok_or_else(|| TrafficError::InvalidConfig(format!("missing column `{name}`")))?;
    if let Some(arr) = col.as_any().downcast_ref::<StringArray>() {
        Ok(StringColumn::Utf8(arr))
    } else if let Some(arr) = col.as_any().downcast_ref::<LargeStringArray>() {
        Ok(StringColumn::LargeUtf8(arr))
    } else if let Some(arr) = col.as_any().downcast_ref::<StringViewArray>() {
        Ok(StringColumn::Utf8View(arr))
    } else {
        Err(TrafficError::InvalidConfig(format!(
            "column `{name}` is not Utf8/LargeUtf8/Utf8View"
        )))
    }
}
