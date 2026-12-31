// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What a turn costs in prefill, and how forward passes correct it.

use super::*;

/// The rate meter prices a placed turn with the fit, not the table: prefill passes take
/// three times the table's time.
#[tokio::test(start_paused = true)]
async fn the_rate_meter_prices_a_turn_with_the_fit() {
    use crate::metrics::tests::{labels, series};
    use dynamo_kv_router::plugins::testing::{CaseWorker, SelectionCase};
    let mut c = kv_only_tables();
    let rule = &mut c.admission.checks.compute_budget.rate_rule;
    rule.thresholds = [("standard".to_owned(), 0.75)].into();
    let metrics = prometheus::Registry::new();
    let telemetry = crate::telemetry::Telemetry::new(&metrics, &c).unwrap();
    let mut s = scheduler(c, 1_000_000);
    s.inner().state.lock().telemetry = telemetry;
    let gate = s.dispatch_gate().unwrap();
    let table = s
        .inner()
        .state
        .lock()
        .forecast
        .as_ref()
        .unwrap()
        .table
        .clone();
    for i in 0..600 {
        let n = [1_000u64, 4_000, 16_000][i % 3];
        s.on_forward_pass(&crate::inputs::ForwardPass {
            worker: WorkerWithDpRank::new(1, 0),
            prefill_requests: 1,
            prefill_tokens: n,
            prefill_prefix_tokens: 0,
            decode_batch: 0,
            mean_context_tokens: 0,
            queued_prefill_tokens: 0,
            step_s: 3.0 * table.prefill_s(n, 0),
        });
    }
    let a = ctx("a", "silver", false);
    SelectionCase::new(4_000, 16)
        .request_id("a1")
        .session_context(a.clone())
        .worker(1, CaseWorker::new())
        .classify(&mut s)
        .unwrap();
    gate.dispatched(&head("a1", &a), None);
    s.on_event(ClassifyEvent::Sent {
        request_id: "a1".into(),
        worker: WorkerWithDpRank::new(1, 0),
        disaggregated: false,
        at: Instant::now(),
    })
    .await;
    pass(&s, 10).await;
    let state = s.inner().state.lock();
    let f = state.forecast.as_ref().unwrap();
    let got = state
        .meter_for_test()
        .used_s(state.config.class_rank("standard"));
    let want = f.fitted.prefill_s(4_000, 0);
    assert!((got - want).abs() < 1e-9, "{got} vs fit {want}");
    // Shown as a share of the one worker's two minutes, beside its limit.
    let standard = labels(&[("policy_class", "standard")]);
    let shown = series(&metrics, "prefill_use_ratio")[&standard];
    assert!((shown - want / 120.0).abs() < 1e-9, "{shown}");
    assert_eq!(series(&metrics, "prefill_use_limit_ratio")[&standard], 0.75);
    assert!(want > 2.0 * table.prefill_s(4_000, 0), "{want}");
    assert!(got > 2.0 * f.table.prefill_s(4_000, 0));
}

/// On a decode worker (one the router does not route turns to) a pass whose joins
/// compute one token each teaches the decode fit as a decode step of `b + n`, and nothing
/// prefill; on a routed worker (aggregated) the same pass is a mixed pass, as before.
#[tokio::test(start_paused = true)]
async fn one_token_joins_on_a_decode_worker_teach_the_decode_fit() {
    let c = kv_only_tables();
    let s = scheduler(c, 1_000_000);
    let (prefill, decode) = (WorkerWithDpRank::new(9, 0), WorkerWithDpRank::new(1, 0));
    let join = |worker| crate::inputs::ForwardPass {
        worker,
        prefill_requests: 1,
        prefill_tokens: 1,
        prefill_prefix_tokens: 63_000,
        decode_batch: 95,
        mean_context_tokens: 86_000,
        queued_prefill_tokens: 0,
        step_s: 0.012,
    };
    let samples = |s: &SessionScheduler, w| {
        let state = s.inner().state.lock();
        let fit = &state.forecast.as_ref().unwrap().fitted;
        let pair = fit.workers.get(&w);
        (
            pair.map_or(0.0, |p| p.decode.samples(0.0)),
            pair.map_or(0.0, |p| p.prefill.samples(0.0)),
            fit.pool.decode.samples(0.0),
        )
    };
    // Before any classify row the plugin does not know which workers decode: as before.
    s.on_forward_pass(&join(decode));
    assert_eq!(samples(&s, decode), (0.0, 0.0, 0.0));
    s.inner().state.lock().retain_backlog(&[prefill]);
    s.on_forward_pass(&join(decode));
    assert_eq!(samples(&s, decode), (1.0, 0.0, 1.0), "a decode step of 96");
    // Prompt tokens computed on the decode worker are prefill work: a mixed pass, unread.
    s.on_forward_pass(&crate::inputs::ForwardPass {
        prefill_tokens: 448,
        ..join(decode)
    });
    assert_eq!(samples(&s, decode), (1.0, 0.0, 1.0));
    // Aggregated: the worker is routed to, so the pass stays mixed.
    s.inner().state.lock().retain_backlog(&[prefill, decode]);
    s.on_forward_pass(&join(decode));
    assert_eq!(samples(&s, decode), (1.0, 0.0, 1.0));
}

#[tokio::test(start_paused = true)]
async fn a_dispatch_is_priced_once_at_its_placed_workers_cached_prefix() {
    let mut s = scheduler(kv_only_tables(), 1_000_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "silver", false);
    offer(&mut s, "a1", &a, 20_000);
    let (w1, w2) = (WorkerWithDpRank::new(1, 0), WorkerWithDpRank::new(2, 0));
    s.inner().state.lock().turns.get_mut("a1").unwrap().cached = vec![(w1, 16_000), (w2, 0)];
    gate.dispatched(&head("a1", &a), None);
    for _ in 0..2 {
        s.on_event(ClassifyEvent::Sent {
            request_id: "a1".into(),
            worker: w1,
            disaggregated: false,
            at: Instant::now(),
        })
        .await;
    }
    let state = s.inner().state.lock();
    let f = state.forecast.as_ref().unwrap();
    let want = f.fitted.prefill_s(4_000, 16_000);
    let got = state
        .meter_for_test()
        .used_s(state.config.class_rank("standard"));
    assert!((got - want).abs() < 1e-12, "{got} vs {want}");
}

/// `shared_pool`: classify counts the shared pool's run beyond each worker's
/// prefix as cached, in the lower tier. Off, the rows are as before.
#[tokio::test(start_paused = true)]
async fn classify_credits_the_shared_pool_beyond_each_workers_prefix() {
    use dynamo_kv_router::plugins::testing::{CaseWorker, SelectionCase};
    use dynamo_kv_router::plugins::worker_selection::SharedCacheHits;
    for credit in [false, true] {
        let mut c = kv_only_tables();
        c.admission.checks.kv_aware.shared_pool = credit.then_some(crate::config::SharedPool {
            capacity_tokens: 1_000_000,
            load_tokens_per_s: 50_000.0,
        });
        let mut s = scheduler(c, 1_000_000);
        let gate = s.dispatch_gate().unwrap();
        let a = ctx("a", "silver", false);
        // 16-token blocks: worker 1 holds 500 blocks on device; the pool holds blocks
        // 0-899 and 950-999 (past a gap).
        let case = SelectionCase::new(20_000, 16)
            .request_id("a1")
            .session_context(a.clone())
            .worker(1, CaseWorker::new().device_overlap_blocks(500))
            .worker(2, CaseWorker::new())
            .shared_cache_hits(SharedCacheHits::from_ranges(vec![0..900, 950..1000]));
        case.classify(&mut s).unwrap();
        let (w1, w2) = (WorkerWithDpRank::new(1, 0), WorkerWithDpRank::new(2, 0));
        {
            let state = s.inner().state.lock();
            let t = &state.turns["a1"];
            let (mut cached, mut lower, mut pooled) =
                (t.cached.clone(), t.cached_lower.clone(), t.pooled.clone());
            cached.sort();
            lower.sort();
            pooled.sort();
            if credit {
                assert_eq!(cached, vec![(w1, 14_400), (w2, 14_400)]);
                assert_eq!(lower, vec![(w1, 6_400), (w2, 14_400)]);
                assert_eq!(pooled, vec![(w1, 6_400), (w2, 14_400)]);
            } else {
                assert_eq!(cached, vec![(w1, 8_000), (w2, 0)]);
                assert_eq!(lower, vec![(w1, 0), (w2, 0)]);
                assert!(pooled.is_empty());
            }
        }
        // Placed on worker 1: compute after the pool's part, plus loading that part at the
        // default 50,000 tokens/s (6,400 tokens: .128 s), as a peer copy is priced.
        gate.dispatched(&head("a1", &a), None);
        s.on_event(ClassifyEvent::Sent {
            request_id: "a1".into(),
            worker: w1,
            disaggregated: false,
            at: Instant::now(),
        })
        .await;
        let state = s.inner().state.lock();
        let f = state.forecast.as_ref().unwrap();
        let want = if credit {
            f.fitted.prefill_s(5_600, 14_400) + 6_400.0 / 50_000.0
        } else {
            f.fitted.prefill_s(12_000, 8_000)
        };
        let got = state
            .meter_for_test()
            .used_s(state.config.class_rank("standard"));
        assert!(
            (got - want).abs() < 1e-12,
            "credit {credit}: {got} vs {want}"
        );
        drop(state);
        drop(gate);
    }
}

/// The meter prices the placed worker's prefix over all its tiers, unweighted, not the
/// router's cache-hit estimate, which counts a host hit at 0.75 of a block. Priced at the
/// estimate, the meter would read too much prefill work and hold silver on the rate rule.
#[tokio::test(start_paused = true)]
async fn the_meter_prices_the_placed_workers_prefix_over_all_its_tiers() {
    use dynamo_kv_router::plugins::testing::{CaseWorker, SelectionCase};
    let dir = std::env::temp_dir().join(format!("ss-price-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut s = scheduler(kv_only_tables(), 1_000_000)
        .with_log(crate::decision_log::DecisionLog::in_dir(&dir));
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "silver", false);
    // 16-token blocks: worker 1 holds 500 blocks on device and 500 in host DRAM (16,000
    // tokens; the router's estimate is 14,000), worker 2 nothing.
    let case = SelectionCase::new(20_000, 16)
        .request_id("a1")
        .session_context(a.clone())
        .worker(
            1,
            CaseWorker::new()
                .device_overlap_blocks(500)
                .host_overlap_blocks(500),
        )
        .worker(2, CaseWorker::new());
    case.classify(&mut s).unwrap();
    let (w1, w2) = (WorkerWithDpRank::new(1, 0), WorkerWithDpRank::new(2, 0));
    {
        let state = s.inner().state.lock();
        let mut cached = state.turns["a1"].cached.clone();
        cached.sort();
        assert_eq!(cached, vec![(w1, 16_000), (w2, 0)]);
    }
    gate.dispatched(&head("a1", &a), None);
    s.on_event(ClassifyEvent::Sent {
        request_id: "a1".into(),
        worker: w1,
        disaggregated: false,
        at: Instant::now(),
    })
    .await;
    let state = s.inner().state.lock();
    let f = state.forecast.as_ref().unwrap();
    let want = f.fitted.prefill_s(4_000, 16_000);
    let got = state
        .meter_for_test()
        .used_s(state.config.class_rank("standard"));
    assert!((got - want).abs() < 1e-12, "{got} vs {want}");
    drop(state);
    drop(gate);
    drop(s);
    // The price log names the prefix it priced at, by tier, for checks against the
    // engine's own reuse.
    let text = std::fs::read_to_string(dir.join("scheduler.price.jsonl")).unwrap();
    let lines: Vec<serde_json::Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 1);
    let l = &lines[0];
    assert_eq!(
        (
            l["request"].as_str(),
            l["tier"].as_str(),
            l["class"].as_str()
        ),
        (Some("a1"), Some("silver"), Some("standard"))
    );
    assert_eq!(l["isl"], 20_000);
    assert_eq!(l["cached"], 16_000);
    assert_eq!(l["cached_lower"], 8_000);
    assert_eq!(l["best_cached"], 16_000);
    assert_eq!(l["placed_seen"], true);
    assert!((l["priced_s"].as_f64().unwrap() - want).abs() < 1e-6);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The prefill leg's end reprices the turn at the prefix the engine reported reusing.
#[tokio::test(start_paused = true)]
async fn prefill_done_reprices_the_meter_at_the_engines_reuse() {
    use dynamo_kv_router::plugins::testing::{CaseWorker, SelectionCase};
    let mut s = scheduler(kv_only_tables(), 1_000_000);
    let gate = s.dispatch_gate().unwrap();
    let a = ctx("a", "silver", false);
    // Worker 1 holds 8,000 tokens at classify; the engine then reuses 19,000.
    SelectionCase::new(20_000, 16)
        .request_id("a1")
        .session_context(a.clone())
        .worker(1, CaseWorker::new().device_overlap_blocks(500))
        .classify(&mut s)
        .unwrap();
    let w1 = WorkerWithDpRank::new(1, 0);
    gate.dispatched(&head("a1", &a), None);
    s.on_event(ClassifyEvent::Sent {
        request_id: "a1".into(),
        worker: w1,
        disaggregated: true,
        at: Instant::now(),
    })
    .await;
    s.on_event(ClassifyEvent::PrefillDone {
        request_id: "a1".into(),
        worker: w1,
        engine_cached_tokens: Some(19_000),
        at: Instant::now(),
    })
    .await;
    let state = s.inner().state.lock();
    let f = state.forecast.as_ref().unwrap();
    let want = f.fitted.prefill_s(1_000, 19_000);
    let got = state
        .meter_for_test()
        .used_s(state.config.class_rank("standard"));
    assert!((got - want).abs() < 1e-12, "{got} vs {want}");
}

#[test]
fn all_tier_cached_tokens_counts_every_tier_at_full_weight() {
    assert_eq!(all_tier_cached_tokens(0.0, 0.0, 0.0, 16), 0);
    assert_eq!(all_tier_cached_tokens(10.0, 0.0, 0.0, 16), 160);
    assert_eq!(all_tier_cached_tokens(10.0, 30.0, 2.0, 64), 42 * 64);
    assert_eq!(all_tier_cached_tokens(0.0, 7.0, 0.0, 16), 112);
}
