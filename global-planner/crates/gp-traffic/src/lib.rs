// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unified traffic querying, guarded read-only DataFusion SQL, traffic
//! profiling, and deterministic multi-regime synthetic trace generation for
//! the Agentic Global Planner.

mod error;
mod profiler;
mod record;
mod source;
mod sql;
mod synthetic;

pub use error::TrafficError;
pub use profiler::{
    DriftProfile, EntitySkewProfile, EntityStats, PrefixSessionProfile, RegionTrafficSummary,
    RequestRateProfile, TierTrafficSummary, TokenQuantiles, TrafficProfile, TrafficProfiler,
    TrafficProfilerConfig, WindowBehaviorSummary, jensen_shannon_divergence,
};
pub use record::{
    GroundTruthExecution, TrafficRecord, parse_jsonl_line, record_batches_to_records,
    records_to_record_batch, traffic_arrow_schema, write_jsonl, write_parquet,
};
pub use source::{
    JsonlTrafficSource, LiveTrafficSource, LiveWindowConfig, ParquetTrafficSource, TimeWindow,
    TrafficSource,
};
pub use sql::{
    DEFAULT_MAX_SQL_BYTES, SqlColumnMeta, SqlQueryGuard, SqlQueryResult, TrafficSqlEngine,
};
pub use synthetic::{RegimeMix, SyntheticTraceGenerator, SyntheticWorkloadConfig};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use gp_schema::{ParamValue, json_schema_for};
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn synthetic_generator_is_seed_deterministic() {
        let cfg = SyntheticWorkloadConfig {
            seed: 12345,
            num_requests: 400,
            duration_secs: 120,
            ..Default::default()
        };
        let a = SyntheticTraceGenerator::generate(&cfg).unwrap();
        let b = SyntheticTraceGenerator::generate(&cfg).unwrap();
        assert_eq!(a.len(), 400);
        assert_eq!(a, b);
        assert!(a.windows(2).all(|w| w[0].timestamp_ms <= w[1].timestamp_ms));

        let different =
            SyntheticTraceGenerator::generate(&SyntheticWorkloadConfig { seed: 99999, ..cfg })
                .unwrap();
        assert_ne!(a, different);
    }

    #[test]
    fn arrival_context_conversion_is_strictly_pure_from_ground_truth() {
        let mut rec = TrafficRecord {
            timestamp_ms: 1_765_000_000_000,
            request_id: "req-1".to_owned(),
            model: "meta-llama/Llama-3.3-70B-Instruct".to_owned(),
            org_id: Some("org-reasoning-1".to_owned()),
            app_id: Some("reasoning-workbench".to_owned()),
            region: Some("us-east".to_owned()),
            sla_tier: Some("interactive".to_owned()),
            input_tokens: 1500,
            max_tokens: Some(4096),
            stream: true,
            has_session: false,
            session_id: Some("sess-1".to_owned()),
            prefix_reuse: Some(0.45),
            prefix_hash: Some("pfx-1".to_owned()),
            request_params: BTreeMap::from([(
                "reasoning_effort".to_owned(),
                ParamValue::String("high".to_owned()),
            )]),
            ground_truth: GroundTruthExecution {
                output_tokens: 100,
                reasoning_tokens: 0,
                cached_tokens: 0,
                regime_label: Some("interactive_chat".to_owned()),
            },
        };

        let ctx_before = rec.to_arrival_context();
        assert!(ctx_before.has_session);
        assert_eq!(ctx_before.input_tokens, Some(1500));

        // Mutating every post-generation ground-truth field must produce the
        // exact same ArrivalContext.
        rec.ground_truth = GroundTruthExecution {
            output_tokens: 16_000,
            reasoning_tokens: 12_000,
            cached_tokens: 1400,
            regime_label: Some("heavy_reasoning".to_owned()),
        };
        let ctx_after = rec.to_arrival_context();
        assert_eq!(ctx_before, ctx_after);
    }

    #[tokio::test]
    async fn parquet_and_jsonl_round_trips_and_time_window_slicing() {
        let dir = tempdir().unwrap();
        let parquet_path = dir.path().join("trace.parquet");
        let jsonl_path = dir.path().join("trace.jsonl");

        let cfg = SyntheticWorkloadConfig {
            seed: 7,
            num_requests: 200,
            duration_secs: 60,
            ..Default::default()
        };
        let expected = SyntheticTraceGenerator::generate(&cfg).unwrap();
        write_parquet(&parquet_path, &expected).unwrap();
        write_jsonl(&jsonl_path, &expected).unwrap();

        let pq_src = ParquetTrafficSource::new(&parquet_path);
        let jl_src = JsonlTrafficSource::new(&jsonl_path);

        let from_pq = pq_src.load_records(None).await.unwrap();
        let from_jl = jl_src.load_records(None).await.unwrap();
        assert_eq!(from_pq, expected);
        assert_eq!(from_jl, expected);

        // Slice middle 20 seconds and confirm both sources match identically.
        let win = TimeWindow::new(
            Some(cfg.start_timestamp_ms + 20_000),
            Some(cfg.start_timestamp_ms + 40_000),
        );
        let pq_slice = pq_src.load_records(Some(win)).await.unwrap();
        let jl_slice = jl_src.load_records(Some(win)).await.unwrap();
        assert!(!pq_slice.is_empty());
        assert!(pq_slice.len() < expected.len());
        assert_eq!(pq_slice, jl_slice);
        assert!(pq_slice.iter().all(|r| win.contains(r.timestamp_ms)));
    }

    #[test]
    fn jsonl_parser_accepts_public_mooncake_and_flat_formats() {
        let mooncake_line = r#"{"timestamp": 1000, "input_length": 4096, "output_length": 256, "hash_ids": [11, 22]}"#;
        let rec = parse_jsonl_line(mooncake_line, 1).unwrap();
        assert_eq!(rec.timestamp_ms, 1000);
        assert_eq!(rec.input_tokens, 4096);
        assert_eq!(rec.ground_truth.output_tokens, 256);
        assert_eq!(rec.prefix_hash.as_deref(), Some("h-11"));

        let flat_line = r#"{"timestamp_ms": 2000, "request_id": "r-2", "model": "Qwen/Qwen3-32B", "org_id": "org-a", "input_tokens": 512, "output_tokens": 128, "reasoning_tokens": 64}"#;
        let flat = parse_jsonl_line(flat_line, 2).unwrap();
        assert_eq!(flat.request_id, "r-2");
        assert_eq!(flat.org_id.as_deref(), Some("org-a"));
        assert_eq!(flat.ground_truth.reasoning_tokens, 64);
    }

    #[test]
    fn nullable_request_parameters_keep_observed_scalar_values() {
        use std::sync::Arc;

        use datafusion::arrow::array::{RecordBatch, StringArray};

        let params = r#"{"missing":null,"observed":"yes"}"#;
        let expected = BTreeMap::from([("observed".to_owned(), ParamValue::String("yes".into()))]);
        let record = parse_jsonl_line(
            &format!(
                r#"{{"timestamp_ms":1,"request_id":"r","model":"m","input_tokens":4,"request_params":{params}}}"#
            ),
            1,
        )
        .unwrap();
        assert_eq!(record.request_params, expected);

        let batch = records_to_record_batch(&[record]).unwrap();
        let schema = batch.schema();
        let mut columns = batch.columns().to_vec();
        columns[schema.index_of("request_params_json").unwrap()] =
            Arc::new(StringArray::from(vec![params]));
        let batch = RecordBatch::try_new(schema, columns).unwrap();
        let records = record_batches_to_records(&[batch]).unwrap();
        assert_eq!(records[0].request_params, expected);
    }

    #[tokio::test]
    async fn live_traffic_source_sliding_window_and_sql_query() {
        let live = LiveTrafficSource::new(
            "frontend-telemetry",
            LiveWindowConfig {
                max_records: 50,
                window_duration_ms: Some(10_000),
            },
        )
        .unwrap();

        let records = SyntheticTraceGenerator::generate(&SyntheticWorkloadConfig {
            seed: 9,
            num_requests: 80,
            duration_secs: 20,
            ..Default::default()
        })
        .unwrap();
        live.ingest_batch(records);

        assert!(live.len() <= 50);
        assert!(!live.is_empty());

        let loaded = live.load_records(None).await.unwrap();
        assert_eq!(loaded.len(), live.len());
        let span = loaded.last().unwrap().timestamp_ms - loaded.first().unwrap().timestamp_ms;
        assert!(span <= 10_000);

        let engine = TrafficSqlEngine::from_source(&live, "traffic", SqlQueryGuard::default())
            .await
            .unwrap();
        let res = engine
            .query("SELECT COUNT(*) AS n FROM traffic")
            .await
            .unwrap();
        assert_eq!(res.row_count, 1);
        assert_eq!(res.rows[0][0], serde_json::json!(live.len() as i64));
    }

    #[tokio::test]
    async fn guarded_sql_executes_analytics_truncates_rows_and_blocks_unsafe_statements() {
        let dir = tempdir().unwrap();
        let parquet_path = dir.path().join("traffic.parquet");
        SyntheticTraceGenerator::generate_parquet(
            &SyntheticWorkloadConfig {
                seed: 21,
                num_requests: 250,
                duration_secs: 60,
                ..Default::default()
            },
            &parquet_path,
        )
        .unwrap();

        let source = ParquetTrafficSource::new(&parquet_path);
        let guard = SqlQueryGuard {
            max_rows: 3,
            timeout_ms: 5_000,
            ..Default::default()
        };
        let engine = TrafficSqlEngine::from_source(&source, "traffic", guard)
            .await
            .unwrap();

        // Valid analytical query with CTE and aggregation.
        let agg = engine
            .query(
                "WITH org_stats AS (
                    SELECT org_id, COUNT(*) AS reqs, AVG(input_tokens) AS avg_isl
                    FROM traffic
                    GROUP BY org_id
                )
                SELECT org_id, reqs, avg_isl FROM org_stats ORDER BY reqs DESC",
            )
            .await
            .unwrap();
        assert_eq!(agg.columns.len(), 3);
        assert_eq!(agg.row_count, 3);
        assert!(agg.truncated);

        // Non-truncated single-row aggregate (also verifies trailing semicolon is permitted).
        let count = engine
            .query("SELECT COUNT(*) AS total FROM traffic;")
            .await
            .unwrap();
        assert!(!count.truncated);
        assert_eq!(count.rows[0][0], serde_json::json!(250));

        // Disallowed statements must all be rejected.
        let blocked_queries = [
            "",
            "   ",
            "INSERT INTO traffic (request_id) VALUES ('x')",
            "UPDATE traffic SET sla_tier = 'batch'",
            "DELETE FROM traffic",
            "DROP TABLE traffic",
            "CREATE TABLE evil (id INT)",
            "ALTER TABLE traffic ADD COLUMN x INT",
            "COPY traffic TO '/tmp/leak.parquet'",
            "ATTACH '/tmp/other.db' AS other",
            "SET datafusion.execution.batch_size = 10",
            "EXPLAIN SELECT * FROM traffic",
            "SELECT 1; SELECT 2",
            "SELECT * FROM traffic; DROP TABLE traffic",
            "SELECT * FROM read_parquet('/etc/passwd')",
            "SELECT * FROM '/tmp/secret.parquet'",
            "SELECT * FROM information_schema.tables",
            "SELECT * FROM unregistered_table",
            "SELECT * INTO leaked FROM traffic",
            "SELECT read_parquet('/etc/passwd') FROM traffic",
            "WITH x AS (SELECT * FROM secret_tbl) SELECT * FROM x",
            "SELECT * FROM traffic WHERE request_id IN (SELECT request_id FROM secret_tbl)",
            "SELECT a.request_id FROM traffic a JOIN traffic b ON a.request_id = b.request_id AND EXISTS (SELECT 1 FROM secret_tbl)",
        ];

        for sql in blocked_queries {
            let err = engine.query(sql).await.unwrap_err();
            assert!(
                matches!(err, TrafficError::SqlGuardRejected(_)),
                "expected SqlGuardRejected for `{sql}`, got {err:?}"
            );
        }
    }

    #[test]
    fn profiler_computes_quantiles_org_skew_priors_and_jsd_drift() {
        // Stationary workload: low temporal drift, strong cross-org separation.
        let stationary_records = SyntheticTraceGenerator::generate(&SyntheticWorkloadConfig {
            seed: 55,
            num_requests: 1_200,
            duration_secs: 120,
            diurnal_amplitude: 0.0,
            regime_drift_strength: 0.0,
            ..Default::default()
        })
        .unwrap();

        let prof_stationary =
            TrafficProfiler::profile(&stationary_records, &TrafficProfilerConfig::default())
                .unwrap();
        assert_eq!(prof_stationary.total_requests, 1_200);
        assert!(prof_stationary.rate.mean_rps > 0.0);
        assert!(prof_stationary.rate.peak_rps >= prof_stationary.rate.mean_rps);
        assert!(prof_stationary.isl_quantiles.p50 <= prof_stationary.isl_quantiles.p90);
        assert!(prof_stationary.isl_quantiles.p90 <= prof_stationary.isl_quantiles.p95);
        assert!(prof_stationary.isl_quantiles.p95 <= prof_stationary.isl_quantiles.p99);
        assert!(prof_stationary.osl_quantiles.p50 <= prof_stationary.osl_quantiles.p99);
        assert!(prof_stationary.org_skew.hhi > 0.0 && prof_stationary.org_skew.hhi <= 1.0);
        assert!(prof_stationary.prefix_and_sessions.unique_sessions > 0);
        assert!(prof_stationary.prefix_and_sessions.mean_turns_per_session >= 1.0);
        assert!(prof_stationary.regions.contains_key("us-east"));
        assert!(prof_stationary.sla_tiers.contains_key("realtime"));

        // Heavy-reasoning and agentic orgs should surface in recommended org_priors.
        assert!(
            prof_stationary
                .org_priors
                .get("heavy_reasoning")
                .is_some_and(|orgs| orgs.iter().any(|o| o == "org-reasoning-1"))
        );
        assert!(
            prof_stationary
                .org_priors
                .get("agentic_prefix_heavy")
                .is_some_and(|orgs| orgs.iter().any(|o| o == "org-agentic-1"))
        );
        // Cross-org JSD should exceed temporal JSD on a stationary trace.
        assert!(
            prof_stationary.drift.cross_org_jsd_mean > prof_stationary.drift.temporal_jsd_mean,
            "expected cross-org JSD ({}) > stationary temporal JSD ({})",
            prof_stationary.drift.cross_org_jsd_mean,
            prof_stationary.drift.temporal_jsd_mean
        );

        // Drifting workload: temporal_jsd_max should be materially higher than stationary.
        let drifting_records = SyntheticTraceGenerator::generate(&SyntheticWorkloadConfig {
            seed: 55,
            num_requests: 1_200,
            duration_secs: 120,
            diurnal_amplitude: 0.4,
            regime_drift_strength: 1.0,
            ..Default::default()
        })
        .unwrap();
        let prof_drifting =
            TrafficProfiler::profile(&drifting_records, &TrafficProfilerConfig::default()).unwrap();
        assert!(
            prof_drifting.drift.temporal_jsd_max > prof_stationary.drift.temporal_jsd_max,
            "expected drifting temporal JSD max ({}) > stationary ({})",
            prof_drifting.drift.temporal_jsd_max,
            prof_stationary.drift.temporal_jsd_max
        );
    }

    #[test]
    fn jensen_shannon_divergence_satisfies_metric_bounds() {
        let a = BTreeMap::from([("x".to_owned(), 1.0)]);
        let b = BTreeMap::from([("y".to_owned(), 1.0)]);
        assert!((jensen_shannon_divergence(&a, &a) - 0.0).abs() < 1e-12);
        assert!((jensen_shannon_divergence(&a, &b) - 1.0).abs() < 1e-12);
    }

    #[tokio::test]
    async fn empty_live_source_and_empty_profiler_handle_zero_records() {
        let empty_live = LiveTrafficSource::new("empty", LiveWindowConfig::default()).unwrap();
        assert!(empty_live.is_empty());
        assert_eq!(empty_live.load_records(None).await.unwrap().len(), 0);

        let engine =
            TrafficSqlEngine::from_source(&empty_live, "traffic", SqlQueryGuard::default())
                .await
                .unwrap();
        let res = engine
            .query("SELECT COUNT(*) AS n FROM traffic")
            .await
            .unwrap();
        assert_eq!(res.row_count, 1);
        assert_eq!(res.rows[0][0], serde_json::json!(0));

        let profile = TrafficProfiler::profile(&[], &TrafficProfilerConfig::default()).unwrap();
        assert_eq!(profile.total_requests, 0);
        assert_eq!(profile.rate.mean_rps, 0.0);
        assert!(profile.org_priors.is_empty());
    }

    #[test]
    fn tool_facing_types_generate_valid_json_schemas() {
        for schema in [
            json_schema_for::<TrafficRecord>(),
            json_schema_for::<TimeWindow>(),
            json_schema_for::<SqlQueryGuard>(),
            json_schema_for::<SqlQueryResult>(),
            json_schema_for::<TrafficProfilerConfig>(),
            json_schema_for::<TrafficProfile>(),
            json_schema_for::<SyntheticWorkloadConfig>(),
        ] {
            assert!(schema.is_object());
        }
    }
}
