// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#[path = "support/score_trace.rs"]
mod score_trace;
mod support;

use dynamo_kv_router::config::KvRouterConfig;
use dynamo_kv_router::plugins::host::SelectionTraceSpec;
use dynamo_kv_router::plugins::worker_selection::{
    SelectionConfig, SharedCacheHits, WorkerWithDpRank,
};
use dynamo_router_policies::default_policy;
use dynamo_scheduler::host::{ScheduleMode, WorkerSelector};
use score_trace::capture;
use support::{fixture, selection_input};

#[test]
fn prefill_reports_decayed_device_credit_and_separate_tier_costs() {
    let (workers, mut request) = fixture(1, 160);
    request.mode = ScheduleMode::QueryOnly {
        request_id: Some("prefill-test".into()),
    };
    request.shared_cache_hits = Some(SharedCacheHits::from_hits(&[true; 10]));
    let busy = WorkerWithDpRank::new(0, 1);
    let load = request.worker_loads.get_mut(&busy).unwrap();
    load.active_prefill_tokens = 160;
    load.active_requests = 2;
    let config = KvRouterConfig {
        overlap_score_credit: 2.0,
        overlap_score_credit_decay: 1.0,
        host_cache_hit_weight: 0.75,
        disk_cache_hit_weight: 0.25,
        shared_cache_multiplier: Some(0.5),
        prefill_load_scale: 2.0,
        decode_active_request_weight: 0.5,
        ..Default::default()
    };
    let policy = default_policy(SelectionConfig::from(&config), "prefill");
    let (selected, events) = capture("trace", || {
        policy
            .select_worker(selection_input(&workers, &request, 16))
            .unwrap()
    });
    assert_eq!(selected.worker.dp_rank, 0);
    assert_eq!(events.len(), 2);
    let row = events.iter().find(|row| row["dp_rank"] == 1).unwrap();
    assert_eq!(row["request_id"], "prefill-test");
    assert_eq!(row["worker_type"], "prefill");
    assert_eq!(row["truncated"], false);
    assert_eq!(row["active_prefill_tokens"], 160);
    // The busy rank holds one device, two host and one disk block. Only the
    // device credit decays. The shared cache can supply the remaining six.
    for (field, expected) in [
        ("cache_decay", 0.5),
        ("device_credit", 1.0),
        ("host_credit", 1.5),
        ("disk_credit", 0.25),
        ("shared_credit", 3.0),
        ("cache_credit", 5.75),
        ("prefill_cost", 28.5),
        ("decode_cost", 3.0),
        ("request_cost", 1.0),
        ("taint_multiplier", 1.0),
        ("cost", 32.5),
    ] {
        assert!(
            (row[field].as_f64().unwrap() - expected).abs() < 1e-9,
            "{field}: {row}"
        );
    }
}

#[test]
fn decode_clamps_credit_before_adding_request_cost() {
    let (workers, mut request) = fixture(1, 160);
    request.track_prefill_tokens = false;
    for load in request.worker_loads.values_mut() {
        load.active_requests = 1;
    }
    let config = KvRouterConfig {
        conditional_disagg_enabled: true,
        overlap_score_credit: 4.0,
        decode_active_request_weight: 0.5,
        ..Default::default()
    };
    let policy = default_policy(SelectionConfig::from(&config), "decode");
    let (selected, events) = capture("trace", || {
        policy
            .select_worker(selection_input(&workers, &request, 16))
            .unwrap()
    });
    assert_eq!(selected.worker.dp_rank, 1);
    let row = events.iter().find(|row| row["dp_rank"] == 1).unwrap();
    assert!(row.get("active_prefill_tokens").is_none());
    assert!(row["cache_credit"].as_f64().unwrap() > 3.0);
    assert_eq!(row["prefill_cost"], 0.0);
    assert_eq!(row["decode_cost"], 0.0);
    assert_eq!(row["cost"], 0.5);
}

#[test]
fn breakdown_caps_events_without_changing_any_score_or_the_pick() {
    let (workers, mut request) = fixture(33, 160);
    for (worker, load) in &mut request.worker_loads {
        load.active_decode_blocks = 32 * (worker.worker_id as usize * 2 + worker.dp_rank as usize);
    }
    let select = || {
        default_policy(SelectionConfig::default(), "prefill")
            .select_worker_traced(
                selection_input(&workers, &request, 16),
                Some(SelectionTraceSpec { top_k: 0 }),
            )
            .unwrap()
    };
    let ((expected, baseline), disabled) = capture("debug", select);
    assert!(disabled.is_empty());
    let ((actual, trace), events) = capture("trace", select);
    assert_eq!(events.len(), 64);
    assert_eq!(trace, baseline);
    assert_eq!(actual.worker, expected.worker);
    let mut rows = trace.unwrap().rows;
    assert_eq!(rows.len(), 66);
    for event in events {
        assert_eq!(event["candidate_count"], 66);
        assert_eq!(event["truncated"], true);
        let index = rows
            .iter()
            .position(|row| {
                event["worker_id"] == row.worker.worker_id && event["dp_rank"] == row.worker.dp_rank
            })
            .unwrap();
        let row = rows.swap_remove(index);
        assert!((event["cost"].as_f64().unwrap() - row.cost).abs() < 1e-9);
    }
}
