// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_global_fleet_sim::{FleetSimConfig, FleetSimOutput, RequestRecord, run_simulation};
use serde_json::{Value, json};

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
