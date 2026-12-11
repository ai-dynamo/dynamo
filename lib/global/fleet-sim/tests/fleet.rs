// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use arrow_array::{ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use dynamo_global_fleet_sim::{
    FLEET_TELEMETRY_SCHEMA_VERSION, FleetSimConfig, FleetSimOutput, RequestRecord, run_simulation,
};
use parquet::arrow::ArrowWriter;
use serde_json::{Value, json};
use tempfile::NamedTempFile;

fn turn(input_tokens: usize, output_tokens: usize, prefix_hashes: &[u64]) -> Value {
    json!({
        "model": "m",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "prefix_hashes": prefix_hashes,
        "tool_wait_ms": 100.0,
    })
}

fn session(id: &str, region: &str, start_ms: f64, turns: Vec<Value>) -> Value {
    json!({
        "session_id": id,
        "stream_id": "stream",
        "tenant_id": "tenant",
        "client_region": region,
        "start_ms": start_ms,
        "turns": turns,
    })
}

fn pool(id: &str, region: &str, engine: Value) -> Value {
    json!({ "id": id, "region": region, "model": "m", "engine": engine })
}

fn config(pools: Vec<Value>, sessions: Vec<Value>, events: Vec<Value>, policy: &str) -> Value {
    json!({
        "duration_ms": 30_000.0,
        "regions": ["east", "west"],
        "links": [{ "from_region": "east", "to_region": "west", "rtt_ms": 40.0 }],
        "pools": pools,
        "routing": { "policy": policy },
        "sessions": sessions,
        "events": events,
    })
}

fn run(config: &Value) -> FleetSimOutput {
    let config: FleetSimConfig = serde_json::from_value(config.clone()).unwrap();
    run_simulation(config).unwrap()
}

fn by_session(output: &FleetSimOutput) -> Vec<&RequestRecord> {
    let mut records: Vec<_> = output.records.iter().collect();
    records.sort_by(|a, b| {
        (a.session_id.as_deref(), a.sent_at_ms)
            .partial_cmp(&(b.session_id.as_deref(), b.sent_at_ms))
            .unwrap()
    });
    records
}

fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let values: Vec<f64> = values.collect();
    values.iter().sum::<f64>() / values.len() as f64
}

/// Open-loop traffic into one pool: arrival times do not depend on
/// completions, so what the pool computes must not depend on the window.
#[test]
fn lockstep_window_does_not_change_pool_results() {
    let sessions = (0..40)
        .map(|i| {
            let prefix = [1, 2, 3, 100 + (i % 4)];
            session(
                &format!("s{i:02}"),
                "east",
                i as f64 * 37.0,
                vec![turn(600 + 50 * (i as usize % 7), 40 + i as usize, &prefix)],
            )
        })
        .collect();
    let mut cfg = config(
        vec![pool(
            "east-a",
            "east",
            json!({ "replicas": 2, "max_sequences": 8 }),
        )],
        sessions,
        vec![],
        "round_robin",
    );
    let outputs: Vec<FleetSimOutput> = [0.5, 7.0, 100.0]
        .into_iter()
        .map(|sync| {
            cfg["sync_interval_ms"] = json!(sync);
            run(&cfg)
        })
        .collect();
    let baseline = by_session(&outputs[0]);
    assert_eq!(baseline.len(), 40);
    assert!(baseline.iter().all(|r| r.ok));
    for output in &outputs[1..] {
        for (a, b) in baseline.iter().zip(by_session(output)) {
            assert_eq!(a.session_id, b.session_id);
            assert_eq!(a.ttft_ms, b.ttft_ms);
            assert_eq!(a.e2e_ms, b.e2e_ms);
        }
    }
}

#[test]
fn identical_configs_give_identical_runs() {
    let sessions = (0..24)
        .map(|i| {
            let region = if i % 3 == 0 { "west" } else { "east" };
            let turns = (0..3)
                .map(|t| turn(800 + 200 * t, 30, &[i, i + 1000, t as u64]))
                .collect();
            session(&format!("s{i}"), region, i as f64 * 50.0, turns)
        })
        .collect();
    let cfg = config(
        vec![
            pool("east-a", "east", json!({ "replicas": 2 })),
            pool(
                "east-b",
                "east",
                json!({ "replicas": 1, "hardware": "a100" }),
            ),
            pool(
                "west-a",
                "west",
                json!({ "mode": "disaggregated", "prefill_replicas": 1, "decode_replicas": 2 }),
            ),
        ],
        sessions,
        vec![],
        "affinity",
    );
    let first = serde_json::to_value(&run(&cfg).records).unwrap();
    let second = serde_json::to_value(&run(&cfg).records).unwrap();
    assert_eq!(first, second);
}

#[test]
fn outage_fails_in_flight_work_and_restore_starts_a_cold_generation() {
    let cfg = config(
        vec![pool("east-a", "east", json!({ "replicas": 1 }))],
        vec![
            session("long", "east", 0.0, vec![turn(1000, 4000, &[])]),
            session("late", "east", 6000.0, vec![turn(1000, 20, &[])]),
        ],
        vec![
            json!({ "at_ms": 1000.0, "duration_ms": 2000.0, "type": "pool_outage", "pool_id": "east-a" }),
        ],
        "round_robin",
    );
    let output = run(&cfg);
    let records = by_session(&output);
    assert_eq!(records[0].session_id.as_deref(), Some("late"));
    assert!(records[0].ok);
    assert_eq!(records[1].session_id.as_deref(), Some("long"));
    assert_eq!(records[1].status_code, Some(503));
    assert_eq!(
        records[1].error.as_deref(),
        Some("pool outage during in-flight generation")
    );

    let generations = &output.pool_generations;
    assert_eq!(generations.len(), 2);
    assert_eq!(generations[0].retired_ms, Some(1000.0));
    assert_eq!(generations[0].requests, 1);
    assert_eq!(generations[1].generation, 2);
    assert_eq!(generations[1].started_ms, 3000.0);
    assert_eq!(generations[1].requests, 1);
}

#[test]
fn a_pool_joins_the_router_after_its_startup_delay() {
    let cfg = config(
        vec![pool(
            "east-a",
            "east",
            json!({ "startup_delay_ms": 1000.0 }),
        )],
        vec![
            session("early", "east", 0.0, vec![turn(100, 10, &[])]),
            session("joined", "east", 1500.0, vec![turn(100, 10, &[])]),
        ],
        vec![],
        "round_robin",
    );
    let output = run(&cfg);
    let records = by_session(&output);
    assert_eq!(records[0].session_id.as_deref(), Some("early"));
    assert_eq!(
        records[0].error.as_deref(),
        Some("no healthy candidate pool")
    );
    assert!(records[1].ok);
    assert_eq!(output.pool_generations[0].joined_ms, 1000.0);
}

#[test]
fn a_shared_prefix_is_served_from_the_pool_cache() {
    let prefix: Vec<u64> = (1..=60).collect();
    let mut longer = prefix.clone();
    longer.push(61);
    let cfg = config(
        vec![pool("east-a", "east", json!({ "replicas": 1 }))],
        vec![session(
            "s",
            "east",
            0.0,
            vec![turn(3840, 10, &prefix), turn(3904, 10, &longer)],
        )],
        vec![],
        "round_robin",
    );
    let output = run(&cfg);
    let records = by_session(&output);
    let (cold, warm) = (records[0].ttft_ms.unwrap(), records[1].ttft_ms.unwrap());
    assert!(warm < cold * 0.5, "warm {warm} ms vs cold {cold} ms");
}

#[test]
fn scaling_a_pool_up_relieves_queueing() {
    let sessions: Vec<Value> = (0..48)
        .map(|i| {
            session(
                &format!("s{i:02}"),
                "east",
                500.0 + i as f64,
                vec![turn(2000, 200, &[])],
            )
        })
        .collect();
    let engine = json!({ "replicas": 1, "max_sequences": 4 });
    let base = config(
        vec![pool("east-a", "east", engine)],
        sessions,
        vec![],
        "round_robin",
    );
    let mut scaled = base.clone();
    scaled["events"] =
        json!([{ "at_ms": 0.0, "type": "pool_scale", "pool_id": "east-a", "replicas": 4 }]);

    let e2e = |output: &FleetSimOutput| mean(output.records.iter().filter_map(|r| r.e2e_ms));
    let (before, after) = (e2e(&run(&base)), e2e(&run(&scaled)));
    assert!(
        after < before * 0.6,
        "scaled {after} ms vs base {before} ms"
    );
}

fn virtual_pool(id: &str, vpool: &str, engine: Value, max_concurrency: Option<u64>) -> Value {
    let mut pool = pool(id, "east", engine);
    pool["virtual_pool_id"] = json!(vpool);
    if let Some(cap) = max_concurrency {
        pool["max_concurrency"] = json!(cap);
    }
    pool
}

fn by_request_id(output: &FleetSimOutput) -> BTreeMap<&str, &RequestRecord> {
    output
        .records
        .iter()
        .map(|r| (r.request_id.as_deref().unwrap(), r))
        .collect()
}

/// One open-loop trace row, written identically as Parquet and as JSONL.
struct TraceRow {
    at_ms: f64,
    id: &'static str,
    tier: &'static str,
    output_tokens: i64,
    reasoning_effort: Option<&'static str>,
}

const TRACE: [TraceRow; 5] = [
    TraceRow {
        at_ms: 0.0,
        id: "rt-0",
        tier: "realtime",
        output_tokens: 400,
        reasoning_effort: None,
    },
    TraceRow {
        at_ms: 1.0,
        id: "rt-1",
        tier: "realtime",
        output_tokens: 400,
        reasoning_effort: None,
    },
    TraceRow {
        at_ms: 2.0,
        id: "rt-2",
        tier: "realtime",
        output_tokens: 400,
        reasoning_effort: None,
    },
    TraceRow {
        at_ms: 3.0,
        id: "think",
        tier: "realtime",
        output_tokens: 40,
        reasoning_effort: Some("high"),
    },
    TraceRow {
        at_ms: 4.0,
        id: "other",
        tier: "batch",
        output_tokens: 40,
        reasoning_effort: None,
    },
];

fn write_parquet_trace(path: &Path) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("timestamp_ms", DataType::Float64, false),
        Field::new("request_id", DataType::Utf8, false),
        Field::new("model", DataType::Utf8, false),
        Field::new("org_id", DataType::Utf8, false),
        Field::new("region", DataType::Utf8, false),
        Field::new("sla_tier", DataType::Utf8, false),
        Field::new("input_tokens", DataType::Int64, false),
        Field::new("output_tokens", DataType::Int64, false),
        Field::new("stream", DataType::Boolean, false),
        Field::new("request_params_json", DataType::Utf8, true),
    ]));
    let n = TRACE.len();
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Float64Array::from_iter_values(
            TRACE.iter().map(|r| r.at_ms),
        )),
        Arc::new(StringArray::from_iter_values(TRACE.iter().map(|r| r.id))),
        Arc::new(StringArray::from(vec!["m"; n])),
        Arc::new(StringArray::from(vec!["org"; n])),
        Arc::new(StringArray::from(vec!["east"; n])),
        Arc::new(StringArray::from_iter_values(TRACE.iter().map(|r| r.tier))),
        Arc::new(Int64Array::from(vec![512; n])),
        Arc::new(Int64Array::from_iter_values(
            TRACE.iter().map(|r| r.output_tokens),
        )),
        Arc::new(BooleanArray::from(vec![true; n])),
        Arc::new(StringArray::from_iter(TRACE.iter().map(|r| {
            r.reasoning_effort
                .map(|effort| json!({ "reasoning_effort": effort }).to_string())
        }))),
    ];
    let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
    let mut writer = ArrowWriter::try_new(File::create(path).unwrap(), schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn write_jsonl_trace(file: &mut File) {
    for r in &TRACE {
        let mut row = json!({
            "timestamp_ms": r.at_ms,
            "request_id": r.id,
            "model": "m",
            "org_id": "org",
            "region": "east",
            "sla_tier": r.tier,
            "input_tokens": 512,
            "output_tokens": r.output_tokens,
            "stream": true,
        });
        if let Some(effort) = r.reasoning_effort {
            row["request_params"] = json!({ "reasoning_effort": effort });
        }
        writeln!(file, "{row}").unwrap();
    }
}

/// Realtime traffic targets a one-slot pool and spills onto the batch pool
/// once it is saturated; a request parameter rule and the fallback both
/// target the batch pool directly.
fn tiered_routing_policy() -> Value {
    json!({
        "rules": [
            {
                "id": "reasoning",
                "predicate": { "op": "param_eq", "key": "reasoning_effort", "value": "high" },
                "target_virtual_pool": "vp-batch",
            },
            {
                "id": "realtime",
                "predicate": { "op": "sla_tier_eq", "value": "realtime" },
                "target_virtual_pool": "vp-rt",
                "spillover_virtual_pools": ["vp-batch"],
            },
        ],
        "fallback_virtual_pool": "vp-batch",
    })
}

#[test]
fn parquet_and_jsonl_traces_route_through_the_policy_with_spillover() {
    let parquet = NamedTempFile::with_suffix(".parquet").unwrap();
    write_parquet_trace(parquet.path());
    let mut jsonl = NamedTempFile::with_suffix(".jsonl").unwrap();
    write_jsonl_trace(jsonl.as_file_mut());

    let run_trace = |path: &Path, format: &str| {
        let mut cfg = config(
            vec![
                virtual_pool("east-rt", "vp-rt", json!({ "replicas": 1 }), Some(1)),
                virtual_pool("east-batch", "vp-batch", json!({ "replicas": 2 }), None),
            ],
            vec![],
            vec![],
            "affinity",
        );
        cfg["duration_ms"] = json!(0.0);
        cfg["routing_policy"] = tiered_routing_policy();
        cfg["trace"] = json!({ "path": path.to_str().unwrap(), "format": format });
        run(&cfg)
    };
    let outputs = [
        run_trace(parquet.path(), "parquet"),
        run_trace(jsonl.path(), "jsonl"),
    ];

    for output in &outputs {
        let summary = output.trace_summary.as_ref().expect("trace summary");
        assert_eq!(summary.loaded_requests, TRACE.len());
        assert_eq!(summary.sla_tiers.get("realtime"), Some(&4));

        let records = by_request_id(output);
        assert_eq!(records.len(), TRACE.len());
        assert!(records.values().all(|r| r.ok), "all requests complete");
        let route = |id: &str| {
            let r = records[id];
            (
                r.pool_id.as_deref(),
                r.virtual_pool_id.as_deref(),
                r.matched_rule_id.as_deref(),
                r.spilled_over,
            )
        };
        assert_eq!(
            route("rt-0"),
            (Some("east-rt"), Some("vp-rt"), Some("realtime"), None)
        );
        for id in ["rt-1", "rt-2"] {
            assert_eq!(
                route(id),
                (
                    Some("east-batch"),
                    Some("vp-batch"),
                    Some("realtime"),
                    Some(true)
                ),
                "{id} spills once east-rt is saturated"
            );
        }
        assert_eq!(
            route("think"),
            (
                Some("east-batch"),
                Some("vp-batch"),
                Some("reasoning"),
                None
            )
        );
        assert_eq!(
            route("other"),
            (Some("east-batch"), Some("vp-batch"), None, None)
        );
        assert_eq!(output.pool_peaks["east-rt"], 1);
    }

    let [parquet_out, jsonl_out] = &outputs;
    for (a, b) in parquet_out.records.iter().zip(&jsonl_out.records) {
        assert_eq!(a.request_id, b.request_id);
        assert_eq!(a.pool_id, b.pool_id);
        assert_eq!(a.ttft_ms, b.ttft_ms);
        assert_eq!(a.e2e_ms, b.e2e_ms);
    }
}

fn trace_request(id: &str, arrival_ms: f64, output_tokens: usize, prefix: &[u64]) -> Value {
    json!({
        "request_id": id,
        "arrival_ms": arrival_ms,
        "model": "m",
        "client_region": "east",
        "input_tokens": 256,
        "output_tokens": output_tokens,
        "prefix_hashes": prefix,
    })
}

#[test]
fn plan_change_drains_the_old_pool_and_records_agent_reasoning() {
    let mut requests: Vec<Value> = (0..4)
        .map(|i| trace_request(&format!("early-{i}"), i as f64 * 10.0, 600, &[]))
        .collect();
    // Dispatched in the same lockstep window as the plan change, before it.
    requests.push(trace_request("edge", 101.0, 20, &[]));
    requests.extend(
        (0..4).map(|i| trace_request(&format!("late-{i}"), 500.0 + i as f64 * 10.0, 20, &[])),
    );

    let mut cfg = config(
        vec![virtual_pool(
            "east-a",
            "vp-main",
            json!({ "replicas": 1 }),
            None,
        )],
        vec![],
        vec![json!({
            "at_ms": 102.0,
            "type": "plan_change",
            "actor": "planner-agent",
            "plan_id": "plan-v2",
            "summary": "Move vp-main onto a larger pool",
            "reason": "Queueing on east-a",
            "reasoning": "Two replicas halve queueing; drain east-a so no request fails.",
            "graceful": true,
            "metadata": { "tool": "simulate", "predicted_goodrate": 0.97 },
            "pools": [virtual_pool("east-b", "vp-main", json!({ "replicas": 2 }), None)],
        })],
        "affinity",
    );
    cfg["duration_ms"] = json!(0.0);
    cfg["requests"] = json!(requests);
    cfg["capture"] = json!({ "enabled": true });
    let output = run(&cfg);

    let records = by_request_id(&output);
    assert_eq!(records.len(), 9);
    assert!(
        records.values().all(|r| r.ok && r.status_code == Some(200)),
        "graceful drain fails nothing"
    );
    for i in 0..4 {
        assert_eq!(
            records[format!("early-{i}").as_str()].pool_id.as_deref(),
            Some("east-a")
        );
        assert_eq!(
            records[format!("late-{i}").as_str()].pool_id.as_deref(),
            Some("east-b")
        );
    }
    assert_eq!(records["edge"].pool_id.as_deref(), Some("east-a"));

    let old = output
        .pool_generations
        .iter()
        .find(|g| g.pool_id == "east-a")
        .unwrap();
    assert_eq!(old.requests, 5);
    assert_eq!(old.draining_ms, Some(102.0));
    let last_done = ["early-0", "early-1", "early-2", "early-3", "edge"]
        .iter()
        .filter_map(|id| records[id].completed_at_ms)
        .fold(0.0, f64::max);
    let retired = old.retired_ms.expect("drained pool retires");
    assert!(
        retired > 102.0 && retired <= last_done + 5.0,
        "retired at {retired}, last {last_done}"
    );
    let new = output
        .pool_generations
        .iter()
        .find(|g| g.pool_id == "east-b")
        .unwrap();
    assert_eq!(
        (new.started_ms, new.retired_ms, new.requests),
        (102.0, None, 4)
    );

    let tel = output.telemetry.as_ref().expect("telemetry enabled");
    let plan = tel
        .timeline_events
        .iter()
        .find(|e| e.event_type == "plan_change")
        .expect("plan_change on the timeline");
    assert_eq!(plan.category, "agent");
    assert_eq!(plan.at_ms, 102.0);
    assert_eq!(plan.actor.as_deref(), Some("planner-agent"));
    assert_eq!(plan.plan_id.as_deref(), Some("plan-v2"));
    assert_eq!(plan.summary, "Move vp-main onto a larger pool");
    assert_eq!(plan.reason.as_deref(), Some("Queueing on east-a"));
    assert_eq!(
        plan.reasoning.as_deref(),
        Some("Two replicas halve queueing; drain east-a so no request fails.")
    );
    assert_eq!(plan.details["tool"], json!("simulate"));
    assert_eq!(plan.details["added_pools"], json!(["east-b"]));
    assert_eq!(plan.details["retired_pools"], json!(["east-a"]));
    let ids = |key: &str| -> Vec<Value> {
        plan.details[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["id"].clone())
            .collect()
    };
    assert_eq!(ids("before_pools"), vec![json!("east-a")]);
    assert_eq!(ids("after_pools"), vec![json!("east-b")]);
    assert!(output.events.iter().any(|e| e.event_type == "plan_change"));
}

#[test]
fn telemetry_capture_matches_the_aisim_replay_schema() {
    let prefix: Vec<u64> = (1..=3).collect();
    let mut cfg = config(
        vec![virtual_pool(
            "east-a",
            "vp-main",
            json!({ "replicas": 1 }),
            None,
        )],
        vec![],
        vec![json!({ "at_ms": 1000.0, "type": "pool_scale", "pool_id": "east-a", "replicas": 2 })],
        "affinity",
    );
    cfg["duration_ms"] = json!(0.0);
    cfg["requests"] = json!([
        trace_request("cold", 0.0, 40, &prefix),
        trace_request("warm", 500.0, 40, &prefix),
        trace_request("after-scale-0", 3000.0, 40, &[]),
        trace_request("after-scale-1", 3001.0, 40, &[]),
    ]);
    cfg["capture"] = json!({
        "enabled": true,
        "sample_interval_ms": 250.0,
        "include_per_request_details": true,
        "include_request_lifecycle": true,
        "include_aisim_pool_captures": true,
    });
    let output = run(&cfg);

    let records = by_request_id(&output);
    assert!(records.values().all(|r| r.ok));
    let (cold, warm) = (records["cold"], records["warm"]);
    assert_eq!(cold.reused_input_tokens, Some(0));
    assert!(
        warm.reused_input_tokens.unwrap() > 0,
        "warm reuses the shared prefix"
    );
    assert_eq!((cold.worker_id, warm.worker_id), (Some(0), Some(0)));
    let mut scaled_workers: Vec<_> = ["after-scale-0", "after-scale-1"]
        .iter()
        .map(|id| records[id].worker_id.unwrap())
        .collect();
    scaled_workers.sort();
    assert_eq!(scaled_workers, vec![0, 1], "scale-up adds a second worker");

    let tel = output.telemetry.as_ref().expect("telemetry enabled");
    assert_eq!(tel.schema, FLEET_TELEMETRY_SCHEMA_VERSION);
    assert_eq!(tel.clock, "absolute_virtual_ms");

    let pool = &tel.pool_telemetry["east-a"];
    assert_eq!(pool.schema, "aisimulate.replay.telemetry.v1");
    assert_eq!(pool.virtual_pool_id, "vp-main");
    assert_eq!(pool.requests.len(), 4);
    for captured in &pool.requests {
        let id = captured.request.request_id.as_deref().unwrap();
        assert_eq!(
            Some(captured.request.reused_input_tokens),
            records[id].reused_input_tokens,
            "{id}: fleet record carries the pool's KV reuse"
        );
        let worker = captured
            .request
            .decode_worker_idx
            .or(captured.request.prefill_worker_idx);
        assert_eq!(worker, records[id].worker_id);
    }

    // Quiet samples report unobserved averages as null, never as zero.
    let pool_json = serde_json::to_value(pool).unwrap();
    let samples = pool_json["samples"].as_array().unwrap();
    let mut quiet = 0;
    for sample in samples {
        assert!(sample.get("completion_feedback").is_none());
        assert_eq!(sample["pool_id"], json!("east-a"));
        let traffic = &sample["traffic"];
        if traffic["completed_requests"] == json!(0) {
            quiet += 1;
            assert!(traffic["avg_isl"].is_null() && traffic["avg_osl"].is_null());
        }
        if traffic["ttft_count"] == json!(0) {
            assert!(traffic["avg_ttft_ms"].is_null());
        }
    }
    assert!(
        quiet > 0 && quiet < samples.len(),
        "{quiet} of {} quiet",
        samples.len()
    );

    for id in records.keys() {
        let events: Vec<&str> = tel
            .lifecycle
            .iter()
            .filter(|e| e.request_id.as_deref() == Some(id))
            .map(|e| e.event)
            .collect();
        assert_eq!(events[0], "dispatch", "{id}: {events:?}");
        assert!(events.contains(&"first_token") && events.contains(&"causal_terminal"));
    }
    assert!(
        tel.lifecycle
            .windows(2)
            .all(|w| w[0].ordinal < w[1].ordinal)
    );

    assert!(
        !tel.worker_transitions.is_empty(),
        "scale-up records worker lifecycle"
    );
    assert!(tel.worker_transitions.iter().all(|w| w.pool_id == "east-a"));
    let timeline: Vec<(&str, &str)> = tel
        .timeline_events
        .iter()
        .map(|e| (e.category.as_str(), e.event_type.as_str()))
        .collect();
    assert!(
        timeline.contains(&("topology", "fleet_init")),
        "{timeline:?}"
    );
    assert!(
        timeline.contains(&("topology", "pool_scale")),
        "{timeline:?}"
    );
    assert!(
        tel.timeline_events
            .windows(2)
            .all(|w| w[0].at_ms <= w[1].at_ms)
    );
}

#[test]
fn kv_aware_local_router_routes_shared_prefixes_to_warm_worker() {
    // 4-replica pool, no session_id on requests — only shared `prefix_hashes`
    // (`input_sequence_hashes`). With Dynamo's KV-aware local router enabled by
    // default, turns 2..5 should land on the worker that cached turn 1's prefix
    // and achieve real KV cache reuse (`reused_input_tokens >= 192`).
    let mut cfg = config(
        vec![virtual_pool(
            "east-kv",
            "vp-kv",
            json!({
                "replicas": 4,
                "kv_cache": { "block_size": 64, "prefix_caching": true }
            }),
            None,
        )],
        vec![],
        vec![],
        "least_in_flight",
    );
    cfg["duration_ms"] = json!(0.0);
    cfg["prefix_block_tokens"] = json!(64);
    cfg["requests"] = json!([
        trace_request("t1", 0.0, 8, &[101, 202, 303, 401]),
        trace_request("t2", 250.0, 8, &[101, 202, 303, 402]),
        trace_request("t3", 500.0, 8, &[101, 202, 303, 403]),
        trace_request("t4", 750.0, 8, &[101, 202, 303, 404]),
    ]);
    cfg["capture"] = json!({
        "enabled": true,
        "sample_interval_ms": 100.0,
        "include_per_request_details": true
    });

    let output = run(&cfg);
    assert_eq!(output.records.len(), 4);
    let t1_worker = output.records[0].worker_id.expect("t1 worker_id");
    for rec in &output.records[1..] {
        assert_eq!(
            rec.worker_id,
            Some(t1_worker),
            "expected KV-aware local router to route {:?} to warm worker {t1_worker}, got {:?}",
            rec.request_id,
            rec.worker_id
        );
        assert!(
            rec.reused_input_tokens.unwrap_or(0) >= 192,
            "expected >= 192 reused tokens on {:?}, got {:?}",
            rec.request_id,
            rec.reused_input_tokens
        );
    }
}

#[test]
fn asl_selector_policy_routes_length_tiered_kv_aware_spillover_and_reject() {
    // End-to-end fleet-sim test exercising an ASL SelectorPolicy JSON:
    // - Short prompts (<= 2048 tokens) prefer `vp-short` (`east-short`, 1 slot),
    //   spilling over to `vp-long` (`east-long`) once `pool.load >= 0.8` via `hinge`.
    // - Long prompts (> 2048 tokens) route directly to `vp-long`.
    // - Requests with `sla_tier == 'shed'` evaluate to `reject` on every pool (503).
    let asl_policy = json!({
        "expr": "let tok = coalesce(req.input_tokens, 512); \
                 let base = pool.load + 0.5 * pool.kv_util + hinge(pool.load, 0.8) * 20.0; \
                 if(req.sla_tier == 'shed', reject, \
                   if(tok <= 2048, \
                     match(pool.vp, 'vp-short' => base, 'vp-long' => base + 2.0, _ => reject), \
                     match(pool.vp, 'vp-long' => base, _ => reject)))",
        "selection": { "mode": "arg_min" }
    });

    let req = |id: &str, at_ms: f64, isl: usize, osl: usize, tier: &str| {
        json!({
            "request_id": id,
            "arrival_ms": at_ms,
            "model": "m",
            "client_region": "east",
            "sla_tier": tier,
            "input_tokens": isl,
            "output_tokens": osl,
            "prefix_hashes": [],
        })
    };

    let mut cfg = config(
        vec![
            virtual_pool("east-short", "vp-short", json!({ "replicas": 1 }), Some(1)),
            virtual_pool("east-long", "vp-long", json!({ "replicas": 2 }), Some(8)),
        ],
        vec![],
        vec![],
        "affinity",
    );
    cfg["duration_ms"] = json!(0.0);
    cfg["routing_policy"] = asl_policy;
    cfg["requests"] = json!([
        req("short-0", 5.0, 512, 400, "realtime"),
        req("short-spill", 6.0, 512, 40, "realtime"),
        req("long-0", 7.0, 4096, 40, "interactive"),
        req("shed-0", 8.0, 512, 40, "shed"),
    ]);

    let output = run(&cfg);
    let records = by_request_id(&output);
    assert_eq!(records.len(), 4);

    assert!(records["short-0"].ok);
    assert_eq!(records["short-0"].pool_id.as_deref(), Some("east-short"));

    // While short-0 holds east-short's single slot (load = 1.0 -> hinge penalty 4.0 > 2.0),
    // short-spill smoothly spills over onto east-long.
    assert!(records["short-spill"].ok);
    assert_eq!(records["short-spill"].pool_id.as_deref(), Some("east-long"));

    assert!(records["long-0"].ok);
    assert_eq!(records["long-0"].pool_id.as_deref(), Some("east-long"));

    // All pools returned `reject` -> 503 with no pool assigned.
    assert!(!records["shed-0"].ok);
    assert_eq!(records["shed-0"].status_code, Some(503));
    assert_eq!(records["shed-0"].pool_id, None);
}

#[test]
fn asl_selector_inside_routing_policy_document_runs_in_fleet_sim() {
    let doc_json = json!({
        "policy": {
            "rules": [],
            "fallback_virtual_pool": "vp-a"
        },
        "virtual_pool_bindings": [],
        "selector_policy": {
            "expr": "if(pool.vp == 'vp-b', pool.load, pool.load + 10.0)",
            "selection": { "mode": "arg_min" }
        }
    });

    let mut cfg = config(
        vec![
            virtual_pool("east-a", "vp-a", json!({ "replicas": 1 }), Some(4)),
            virtual_pool("east-b", "vp-b", json!({ "replicas": 1 }), Some(4)),
        ],
        vec![],
        vec![],
        "affinity",
    );
    cfg["duration_ms"] = json!(0.0);
    cfg["routing_policy"] = doc_json;
    cfg["requests"] = json!([
        trace_request("r0", 0.0, 20, &[]),
        trace_request("r1", 50.0, 20, &[]),
    ]);

    let output = run(&cfg);
    let records = by_request_id(&output);
    assert!(records.values().all(|r| r.ok));
    assert_eq!(records["r0"].pool_id.as_deref(), Some("east-b"));
    assert_eq!(records["r1"].pool_id.as_deref(), Some("east-b"));
}

#[test]
fn online_stepping_mcp_multi_point_asl_plan_change_budget_and_causality() {
    use std::collections::BTreeMap;
    use std::io::Cursor;

    use dynamo_global_fleet_sim::{
        FleetSimConfig, FleetSimMcpServer, OnlineFleetSession, OnlineSessionOptions,
    };

    let mut cfg_val = config(
        vec![
            virtual_pool(
                "east-a",
                "vp-a",
                json!({ "hardware": "H200", "replicas": 2 }),
                Some(8),
            ),
            virtual_pool(
                "east-b",
                "vp-b",
                json!({ "hardware": "B200", "replicas": 1 }),
                Some(8),
            ),
        ],
        vec![],
        vec![],
        "affinity",
    );
    cfg_val["duration_ms"] = json!(0.0);
    cfg_val["sla_tiers"] = json!([
        { "tier": "realtime", "max_ttft_ms": 2000.0, "max_tpot_ms": 100.0, "target_goodrate": 0.95 },
        { "tier": "interactive", "max_ttft_ms": 5000.0, "max_tpot_ms": 100.0, "target_goodrate": 0.90 }
    ]);
    cfg_val["routing_policy"] = json!({
        "expr": "if(pool.vp == 'vp-a', pool.load, pool.load + 10.0)",
        "selection": { "mode": "arg_min" }
    });
    cfg_val["requests"] = json!([
        {
            "request_id": "w1-0",
            "arrival_ms": 10.0,
            "model": "m",
            "client_region": "east",
            "sla_tier": "realtime",
            "input_tokens": 512,
            "output_tokens": 16,
            "prefix_hashes": []
        },
        {
            "request_id": "w2-0",
            "arrival_ms": 1000.0,
            "model": "m",
            "client_region": "east",
            "sla_tier": "realtime",
            "input_tokens": 512,
            "output_tokens": 16,
            "prefix_hashes": []
        },
        {
            "request_id": "w3-0",
            "arrival_ms": 2000.0,
            "model": "m",
            "client_region": "east",
            "sla_tier": "interactive",
            "input_tokens": 512,
            "output_tokens": 16,
            "prefix_hashes": []
        }
    ]);

    let cfg: FleetSimConfig = serde_json::from_value(cfg_val).expect("parse FleetSimConfig");
    let out_dir = tempfile::tempdir().expect("tempdir");
    let budget = BTreeMap::from([("H200".to_owned(), 2usize), ("B200".to_owned(), 2usize)]);
    let session = OnlineFleetSession::new(
        cfg,
        OnlineSessionOptions {
            output_dir: Some(out_dir.path().to_path_buf()),
            gpu_budget: Some(budget),
            actor: "test-agent".to_owned(),
            progress_stderr: false,
            ignore_config_events: false,
            ..OnlineSessionOptions::default()
        },
    )
    .expect("create OnlineFleetSession");

    let mut server = FleetSimMcpServer::new(session);

    let call = |srv: &mut FleetSimMcpServer, id: u64, method: &str, params: serde_json::Value| {
        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let reply = srv
            .handle_message(&req.to_string())
            .expect("expected response");
        serde_json::from_str::<serde_json::Value>(&reply).expect("valid JSON-RPC response")
    };

    // 1. Handshake & tool listing.
    let init = call(&mut server, 1, "initialize", json!({}));
    assert_eq!(init["result"]["serverInfo"]["name"], "fleet-sim-mcp");
    let list = call(&mut server, 2, "tools/list", json!({}));
    let tools = list["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 8);

    // Notification returns None.
    assert!(
        server
            .handle_message(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
            .is_none()
    );

    // 2. Advance to t = 500ms: strict causality — ONLY w1-0 observed (never w2-0 @ 1000ms or w3-0 @ 2000ms).
    let step1 = call(
        &mut server,
        3,
        "tools/call",
        json!({ "name": "advance_to", "arguments": { "until_ms": 500.0 } }),
    );
    assert_eq!(step1["result"]["isError"], false);
    let s1 = &step1["result"]["structuredContent"];
    assert_eq!(s1["step"]["completed_total"], 1);
    assert_eq!(s1["window_metrics"]["by_pool"]["east-a"]["completed"], 1);
    assert!(s1["window_metrics"]["by_pool"].get("east-b").is_none());

    // 3. Dry-run validate_asl: catches unknown virtual pool & reports static inputs cleanly.
    let bad_val = call(
        &mut server,
        4,
        "tools/call",
        json!({
            "name": "validate_asl",
            "arguments": {
                "policy": { "expr": "if(pool.vp == 'vp-missing', 0.0, 1.0)" }
            }
        }),
    );
    assert_eq!(bad_val["result"]["structuredContent"]["valid"], false);
    assert_eq!(
        bad_val["result"]["structuredContent"]["unknown_virtual_pools"],
        json!(["vp-missing"])
    );

    let good_val = call(
        &mut server,
        5,
        "tools/call",
        json!({
            "name": "validate_asl",
            "arguments": {
                "policy": { "expr": "if(pool.vp == 'vp-b', pool.load, pool.load + 10.0)" }
            }
        }),
    );
    assert_eq!(good_val["result"]["structuredContent"]["valid"], true);
    assert_eq!(
        good_val["result"]["structuredContent"]["inputs"]["reads_affinity"],
        false
    );

    // 4. Intervention #1 at t = 500ms: hot-swap ASL routing policy to prefer vp-b.
    let swap = call(
        &mut server,
        6,
        "tools/call",
        json!({
            "name": "apply_routing_update",
            "arguments": {
                "policy": {
                    "expr": "if(pool.vp == 'vp-b', pool.load, pool.load + 10.0)",
                    "selection": { "mode": "arg_min" }
                },
                "reason": "shift traffic from vp-a to vp-b"
            }
        }),
    );
    assert_eq!(swap["result"]["isError"], false);

    // Advance to t = 1500ms: w2-0 (@ 1000ms) routes to east-b under the new ASL!
    let step2 = call(
        &mut server,
        7,
        "tools/call",
        json!({ "name": "advance_to", "arguments": { "until_ms": 1500.0 } }),
    );
    assert_eq!(step2["result"]["isError"], false);
    let s2 = &step2["result"]["structuredContent"];
    assert_eq!(s2["step"]["completed_total"], 2);
    assert_eq!(s2["window_metrics"]["by_pool"]["east-b"]["completed"], 1);

    // 5. GPU budget enforcement: scaling east-b (B200) to 4 GPUs (> budget 2) is rejected!
    let over_budget = call(
        &mut server,
        8,
        "tools/call",
        json!({
            "name": "scale_pool",
            "arguments": { "pool_id": "east-b", "replicas": 4 }
        }),
    );
    assert_eq!(over_budget["result"]["isError"], true);
    assert!(
        over_budget["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("GPU budget exceeded")
    );

    // 6. Intervention #2 at t = 1500ms: within-budget plan_change replacing pools with `fast-b200` + ASL.
    let plan = call(
        &mut server,
        9,
        "tools/call",
        json!({
            "name": "apply_plan_change",
            "arguments": {
                "plan_id": "plan-v2",
                "summary": "consolidate onto 2x B200 fast pool",
                "pools": [
                    {
                        "id": "fast-b200",
                        "virtual_pool_id": "vp-fast",
                        "region": "east",
                        "model": "m",
                        "engine": { "hardware": "B200", "replicas": 2 }
                    }
                ],
                "routing_policy": {
                    "expr": "if(pool.vp == 'vp-fast', pool.load, reject)",
                    "selection": { "mode": "arg_min" }
                }
            }
        }),
    );
    assert_eq!(plan["result"]["isError"], false);
    assert_eq!(plan["result"]["structuredContent"]["gpu_usage_by_sku"]["B200"], 2);

    // 7. Finish via serve_io to verify stdio framing & Parquet + agent_actions.jsonl artifacts.
    let finish_req = json!({
        "jsonrpc": "2.0",
        "id": 10,
        "method": "tools/call",
        "params": { "name": "finish", "arguments": {} }
    });
    let mut out_buf = Vec::new();
    server
        .serve_io(
            Cursor::new(format!("{finish_req}\n").into_bytes()),
            &mut out_buf,
        )
        .expect("serve_io finish");
    let finish_resp: serde_json::Value =
        serde_json::from_slice(&out_buf).expect("parse finish response");
    assert_eq!(finish_resp["result"]["isError"], false);
    let fin = &finish_resp["result"]["structuredContent"];
    assert_eq!(fin["mode"], "parquet");
    assert_eq!(fin["actions_taken"], 2);
    assert_eq!(fin["cumulative_metrics"]["overall"]["completed"], 3);
    assert_eq!(
        fin["cumulative_metrics"]["by_pool"]["fast-b200"]["completed"],
        1
    );
    assert!(out_dir.path().join("records.parquet").exists());
    assert!(out_dir.path().join("summary.json").exists());
    assert!(out_dir.path().join("agent_actions.jsonl").exists());
}

#[test]
fn fleet_sim_mcp_exposes_adaptive_prefix_hasher_telemetry_and_hotswaps_depth() {
    use dynamo_global_fleet_sim::{FleetSimMcpServer, OnlineFleetSession, OnlineSessionOptions};
    use serde_json::json;

    // 80 requests sharing a 2-block system prompt [1001, 1002], diverging at depth 2 into
    // 4 reused branches [5000..5003] across 4 equal pools.
    let trace_requests: Vec<serde_json::Value> = (0..80u64)
        .map(|i| {
            json!({
                "request_id": format!("req-{i}"),
                "arrival_ms": (i * 10) as f64,
                "model": "m",
                "client_region": "east",
                "sla_tier": "interactive",
                "input_tokens": 512,
                "output_tokens": 8,
                "prefix_hashes": [1001u64, 1002, 5000 + (i % 4), 9000 + i],
            })
        })
        .collect();

    let cfg_val = json!({
        "seed": 7,
        "regions": ["east"],
        "pools": [
            { "id": "p0", "virtual_pool_id": "vp0", "region": "east", "model": "m", "engine": { "hardware": "H200", "replicas": 1 } },
            { "id": "p1", "virtual_pool_id": "vp1", "region": "east", "model": "m", "engine": { "hardware": "H200", "replicas": 1 } },
            { "id": "p2", "virtual_pool_id": "vp2", "region": "east", "model": "m", "engine": { "hardware": "H200", "replicas": 1 } },
            { "id": "p3", "virtual_pool_id": "vp3", "region": "east", "model": "m", "engine": { "hardware": "H200", "replicas": 1 } }
        ],
        "routing": {
            "policy": "least_in_flight",
            "ingress_replicas_per_region": 1,
            "relay_interval_ms": 50.0,
            "relay_window_ms": 500.0
        },
        "routing_policy": {
            "expr": "coalesce(pool.hrw_rank, 0) + 0.0001 * coalesce(pool.active_prefill_tokens, 0)",
            "selection": { "mode": "arg_min" },
            "prefix_hashing": {
                "mode": "adaptive",
                "chunk_size": 64,
                "max_depth": 8,
                "min_samples": 8.0,
                "hot_share_factor": 1.5,
                "probe_samples": 12,
                "confirm_probe_samples": 24,
                "min_reuse_rate": 0.4,
                "max_top_child_share": 0.6
            }
        },
        "duration_ms": 0.0,
        "sla_tiers": [{ "tier": "interactive", "max_ttft_ms": 2000.0, "max_tpot_ms": 100.0, "target_goodrate": 0.90 }],
        "requests": trace_requests
    });

    let cfg: FleetSimConfig = serde_json::from_value(cfg_val).expect("parse FleetSimConfig");
    let session = OnlineFleetSession::new(
        cfg,
        OnlineSessionOptions {
            actor: "hrw-test-agent".to_owned(),
            ..OnlineSessionOptions::default()
        },
    )
    .expect("create OnlineFleetSession");
    let mut server = FleetSimMcpServer::new(session);

    let call = |srv: &mut FleetSimMcpServer, id: u64, name: &str, args: serde_json::Value| {
        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": { "name": name, "arguments": args }
        });
        let reply = srv.handle_message(&req.to_string()).expect("response");
        serde_json::from_str::<serde_json::Value>(&reply).expect("valid json")
    };

    // 1. validate_asl surfaces reads_hrw, reads_active_prefill_tokens, and prefix_hashing.
    let val = call(
        &mut server,
        1,
        "validate_asl",
        json!({
            "policy": {
                "expr": "coalesce(pool.hrw_rank, 0) + 0.0001 * coalesce(pool.active_prefill_tokens, 0)",
                "selection": { "mode": "arg_min" },
                "prefix_hashing": { "mode": "fixed_depth", "fixed_depth": 2, "max_depth": 8 }
            }
        }),
    );
    assert_eq!(val["result"]["isError"], false, "validate_asl error: {val}");
    let vs = &val["result"]["structuredContent"];
    assert_eq!(vs["valid"], true);
    assert_eq!(vs["inputs"]["reads_hrw"], true);
    assert_eq!(vs["inputs"]["reads_active_prefill_tokens"], true);
    assert_eq!(vs["prefix_hashing"]["mode"], "fixed_depth");
    assert_eq!(vs["prefix_hashing"]["fixed_depth"], 2);

    // 2. Advance past the first 60 requests -> adaptive splitter commits a split at depth 2!
    let step1 = call(&mut server, 2, "advance_to", json!({ "until_ms": 600.0 }));
    assert_eq!(step1["result"]["isError"], false, "step1 error: {step1}");
    let east_telem = &step1["result"]["structuredContent"]["prefix_hasher_telemetry"]["east"];
    assert!(
        east_telem["splits_committed"].as_u64().unwrap_or(0) >= 1,
        "expected splits_committed >= 1 in advance_to telemetry: {east_telem}"
    );
    assert_eq!(east_telem["max_active_split_depth"], 2);

    // 3. query_telemetry also surfaces the live split table for the outer agent.
    let qt = call(&mut server, 3, "query_telemetry", json!({}));
    assert_eq!(qt["result"]["isError"], false);
    assert_eq!(
        qt["result"]["structuredContent"]["prefix_hasher_telemetry"]["east"]["max_active_split_depth"],
        2
    );

    // 4. Online agent hot-swaps prefix_hashing to FixedDepth { fixed_depth: 1 } at 0ms.
    let swap = call(
        &mut server,
        4,
        "apply_routing_update",
        json!({
            "summary": "switch to explicit fixed_depth=1 HRW with active_prefill_tokens tie-break",
            "policy": {
                "expr": "coalesce(hrw_rank_at(1), 0) + 0.0001 * coalesce(pool.active_prefill_tokens, 0)",
                "selection": { "mode": "arg_min" },
                "prefix_hashing": { "mode": "fixed_depth", "fixed_depth": 1, "max_depth": 8 }
            }
        }),
    );
    assert_eq!(swap["result"]["isError"], false, "swap error: {swap}");

    let step2 = call(&mut server, 5, "advance_to", json!({ "until_ms": 2000.0 }));
    assert_eq!(step2["result"]["isError"], false);
    assert_eq!(step2["result"]["structuredContent"]["step"]["completed_total"], 80);
}
