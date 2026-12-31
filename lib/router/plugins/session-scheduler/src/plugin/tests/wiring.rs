// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! What a live router delivers: workers, forward passes, tags, metrics, registration.

use super::*;
use dynamo_kv_router::plugins::testing::{with_forward_passes, with_metadata, with_pools};

/// What a router delivers to the scheduler: the workers of each pool, and the engines' passes.
pub(super) struct Feed {
    pools: Arc<Mutex<Vec<(WorkerType, PoolWorker)>>>,
    passes: broadcast::Sender<Arc<CoreForwardPass>>,
}

impl Feed {
    pub(super) fn new() -> Self {
        Self {
            pools: Arc::default(),
            passes: broadcast::channel(64).0,
        }
    }

    /// Add a worker, or replace the one with its rank.
    pub(super) fn put(&self, role: WorkerType, worker: PoolWorker) {
        let mut pools = self.pools.lock();
        pools.retain(|(_, w)| w.info().worker() != worker.info().worker());
        pools.push((role, worker));
    }

    /// `context` with the pools and passes as they are whenever the scheduler reads them.
    pub(super) fn serve(&self, context: RequestClassifierContext) -> RequestClassifierContext {
        let pools = Arc::clone(&self.pools);
        let context = with_pools(context, move |role| {
            let pools = pools.lock();
            let of_role = pools.iter().filter(|(r, _)| *r == role);
            of_role.map(|(_, worker)| *worker).collect()
        });
        with_forward_passes(context, self.passes.clone())
    }

    fn pass(&self, pass: &CoreForwardPass) {
        self.passes.send(Arc::new(pass.clone())).unwrap();
    }
}

/// A rank with `hbm` blocks of GPU KV.
fn rank_info(worker: WorkerWithDpRank, hbm: u64) -> WorkerInfo {
    WorkerInfo::new(worker, WorkerCapacity::new(None, Some(hbm)))
}

/// [`rank_info`] with `dram` blocks of host KV.
fn with_dram(worker: WorkerWithDpRank, hbm: Option<u64>, dram: u64) -> PoolWorker {
    let capacity = WorkerCapacity::new(None, hbm).with_cache_owner_capacity_blocks(Some(dram));
    PoolWorker::new(WorkerInfo::new(worker, capacity))
}

/// [`rank_info`] with an engine limit of `slots` running requests.
fn with_slots(worker: WorkerWithDpRank, hbm: u64, slots: u64) -> PoolWorker {
    let capacity = WorkerCapacity::new(None, Some(hbm)).with_max_num_seqs(Some(slots));
    PoolWorker::new(WorkerInfo::new(worker, capacity))
}

/// The plugin knows each decode rank's engine `max_num_seqs` from the router's view
/// and follows each rank's turns in flight against it: a rank over it is counted. Ranks of
/// one DP worker each carry the per-rank limit.
#[test]
fn the_plugin_knows_the_engines_max_num_seqs() {
    let rank = |id, dp| WorkerWithDpRank::new(id, dp);
    let feed = Feed::new();
    for dp in 0..2 {
        feed.put(WorkerType::Decode, with_slots(rank(1, dp), 1_000, 96));
    }
    feed.put(WorkerType::Prefill, with_slots(rank(9, 0), 1_000, 256));
    let prefill_only = move || vec![rank_info(rank(9, 0), 1_000)];
    let ctx = feed.serve(RequestClassifierContext::new(16, prefill_only));
    let inputs = Inputs::live(&ctx);
    let mut pass = CoreForwardPass::new(rank(1, 1), Duration::from_millis(20), Instant::now());
    pass.scheduled_decode_requests = 96;
    pass.queued_decode_requests = 30;
    feed.pass(&pass);
    let ranks = inputs.pool.decode_ranks();
    assert_eq!(ranks.len(), 2, "decode ranks only");
    assert!(ranks.iter().all(|r| r.engine_limit == Some(96)));
    assert_eq!(ranks[1].engine_active, Some(126));

    let s = SessionScheduler::new(kv_only(), inputs);
    let mut state = s.inner.state.lock();
    state.sweep_now(Instant::now());
    let limits = state.decode_limits();
    assert_eq!(limits.limit(rank(1, 0)), Some(96));
    assert_eq!(limits.total_limit(), Some(192));
    assert!(!limits.rank(rank(1, 0)).unwrap().is_over());
    assert!(limits.rank(rank(1, 1)).unwrap().is_over());
    assert_eq!(limits.rank(rank(1, 1)).unwrap().in_flight, 126);
    assert_eq!(state.stats().decode_over_limit, 1);
    // Still over at the next sweep: one crossing, counted once.
    state.sweep_now(Instant::now() + Duration::from_secs(1));
    assert_eq!(state.stats().decode_over_limit, 1);
}

/// `decode_cap.per_worker` through the host's view: each worker's KV, slots and turns by
/// class come from the pool and the scheduler's own ledger, and the picker's copy follows each
/// sweep.
/// What the target turns may hold follows the prediction, not the engines' slots.
#[tokio::test(start_paused = true)]
async fn worker_limits_follow_the_view_and_not_the_engines_slots() {
    let mut rooms = Vec::new();
    for slots in [224, 512] {
        let rank = |id| WorkerWithDpRank::new(id, 0);
        let feed = Feed::new();
        for id in [1, 2] {
            feed.put(WorkerType::Decode, with_slots(rank(id), 100_000, slots));
        }
        let prefill = move || vec![rank_info(rank(9), 100_000)];
        feed.put(
            WorkerType::Prefill,
            PoolWorker::new(rank_info(rank(9), 100_000)),
        );
        let host = feed.serve(RequestClassifierContext::new(16, prefill));

        let mut c = kv_only_tables();
        let cb = &mut c.admission.checks.compute_budget;
        // 9.9 ms a decode: .9 x 40 ms holds 3, 40 ms holds 4, .9 x 200 ms holds 18.
        let table = cb.step_table.as_mut().unwrap();
        table.decode_batch = vec![1.0, 2.0, 4.0, 8.0];
        table.decode_context = vec![1.0, 1_000_000.0];
        table.decode_s = [1.0, 2.0, 4.0, 8.0].map(|b| [0.0099 * b; 2]).concat();
        cb.decode_headroom = 0.9;
        c.admission
            .tenant_tiers
            .get_mut("silver")
            .unwrap()
            .floor_seats = 0;
        c.validate().unwrap();
        let mut inputs = Inputs::live(&host);
        inputs.identity = Arc::new(test_identity());
        let decode = Arc::clone(&inputs.decode);
        let mut s = SessionScheduler::new(c, inputs);
        let shared = crate::worker_limits::SharedLimits::default();
        s.inner.state.lock().share_limits(Arc::clone(&shared));
        let gate = s.dispatch_gate().unwrap();
        let mut place = |request: &str, tier: &str, class: &str, on: Option<u64>| {
            let x = ctx_class(request, tier, class);
            offer(&mut s, request, &x, 100);
            if let Some(worker) = on {
                gate.dispatched(&head(request, &x), None);
                decode.pick(request, rank(worker), Instant::now());
            }
        };
        place("s1", "silver", "standard", Some(1));
        place("s2", "silver", "standard", Some(1));
        // Two bronze run on worker 2, three wait: more than the 4 the shared limits leave.
        for (id, on) in [("b1", Some(2)), ("b2", Some(2)), ("b3", None), ("b4", None)] {
            place(id, "bronze", "best_effort", on);
        }
        let sweep = |s: &SessionScheduler, after: u64| {
            let mut state = s.inner.state.lock();
            state.sweep_now(Instant::now() + Duration::from_secs(after));
            assert_eq!(*shared.read(), *state.worker_limits().unwrap());
            shared.read().clone()
        };
        let limits = sweep(&s, 10);
        assert_eq!(limits.open(), 0, "4 wanted, 4 fit beside silver's 2");
        let b5 = ctx_class("b5", "bronze", "best_effort");
        offer(&mut s, "b5", &b5, 100);
        let limits = sweep(&s, 11);
        assert_eq!((limits.open(), limits.target_workers()), (1, 1));
        let ids: Vec<u64> = limits.iter().map(|(w, _)| w.worker_id).collect();
        assert_eq!(ids, [1, 2], "the ids turns are placed by");
        let one = limits.get(rank(1)).unwrap();
        assert_eq!((one.target, one.filler, one.placed), (4, 3, 2));
        let two = limits.get(rank(2)).unwrap();
        assert_eq!((two.filler, two.placed, two.alone), (18, 2, true));
        rooms.push(limits.target_total());
    }
    assert_eq!(rooms, [6; 2], "3 on each of 2 workers");
}

/// The inputs a host-built context yields read the decode pool from the router (device and
/// DRAM KV, the decode batch from each worker's latest pass), TOTAL from the prefill pool in
/// disagg, and fall back to the classifier's own workers when the host serves no pools.
#[test]
fn live_inputs_read_the_routers_pools() {
    let block_size = 16;
    let worker = |id| WorkerWithDpRank::new(id, 0);
    let prefill_only = move || vec![rank_info(worker(9), 1_000)];

    // No pools served: the classifier's own workers, no DRAM, no batch.
    let bare = RequestClassifierContext::new(block_size, prefill_only);
    let snapshot = Inputs::live(&bare).pool.snapshot();
    assert_eq!(
        snapshot,
        PoolSnapshot {
            hot_hbm_tokens: 1_000 * 16,
            total_hbm_tokens: 1_000 * 16,
            total_dram_tokens: 0,
            decode_workers: 1,
            decode_batch: None,
            decode_active: None,
            used_tokens: None,
        }
    );
    // An aggregated worker that registers a host tier books it as DRAM.
    let with_host_tier = move || {
        vec![WorkerInfo::new(
            worker(9),
            WorkerCapacity::new(None, Some(1_000)).with_cache_owner_capacity_blocks(Some(3_000)),
        )]
    };
    let aggregated = RequestClassifierContext::new(block_size, with_host_tier);
    assert_eq!(
        Inputs::live(&aggregated).pool.snapshot().total_dram_tokens,
        3_000 * 16
    );

    // Two decode workers and one prefill worker: HOT, the worker count and the batch from
    // decode; TOTAL and the engines' use from prefill (the decode DRAM here is not counted: a
    // decode tier never holds the KV the next turn's prefill reads).
    let feed = Feed::new();
    for id in [1, 2] {
        let decode = with_dram(worker(id), Some(500), 2_000).with_used_kv_blocks(Some(10));
        feed.put(WorkerType::Decode, decode);
    }
    let prefill = with_dram(worker(9), Some(1_000), 3_000)
        .with_used_kv_blocks(Some(4))
        .with_cache_owner_blocks(Some(1));
    feed.put(WorkerType::Prefill, prefill);
    let fed = feed.serve(RequestClassifierContext::new(block_size, prefill_only));
    let inputs = Inputs::live(&fed);
    assert_eq!(
        inputs.pool.snapshot(),
        PoolSnapshot {
            hot_hbm_tokens: 2 * 500 * 16,
            total_hbm_tokens: 1_000 * 16,
            total_dram_tokens: 3_000 * 16,
            decode_workers: 2,
            decode_batch: None,
            decode_active: None,
            // The engines' reported use, HBM plus DRAM, of the TOTAL (prefill) pool.
            used_tokens: Some((4 + 1) * 16),
        }
    );

    // A pass on each decode worker sets the batch at once.
    for (id, decodes) in [(1, 3), (2, 4)] {
        let mut pass = CoreForwardPass::new(worker(id), Duration::from_millis(20), Instant::now());
        pass.scheduled_decode_requests = decodes;
        feed.pass(&pass);
    }
    assert_eq!(inputs.pool.snapshot().decode_batch, Some(7));
    assert_eq!(inputs.pool.snapshot().decode_active, Some(7));

    // A decode rank with no KV total yet stays out of the pool: no extra worker, no zero-KV
    // share, no fallback to prefill.
    let bare_rank = PoolWorker::new(WorkerInfo::new(worker(3), WorkerCapacity::default()));
    feed.put(WorkerType::Decode, bare_rank);
    let mut pass = CoreForwardPass::new(worker(3), Duration::from_millis(20), Instant::now());
    pass.scheduled_decode_requests = 5;
    feed.pass(&pass);
    assert_eq!(
        inputs.pool.snapshot(),
        PoolSnapshot {
            hot_hbm_tokens: 2 * 500 * 16,
            total_hbm_tokens: 1_000 * 16,
            total_dram_tokens: 3_000 * 16,
            decode_workers: 2,
            decode_batch: Some(7),
            // Scheduled plus queued on the decode ranks (no queue here).
            decode_active: Some(7),
            used_tokens: Some((4 + 1) * 16),
        }
    );
    // A decode worker whose host reports its engine's block size (64 here,
    // the classifier's is 16) counts its blocks in that unit.
    // The same on the prefill side, for TOTAL.
    let decode = PoolWorker::new(rank_info(worker(2), 500)).with_block_size(Some(64));
    feed.put(WorkerType::Decode, decode);
    feed.put(WorkerType::Prefill, prefill.with_block_size(Some(32)));
    let mixed = inputs.pool.snapshot();
    assert_eq!(mixed.hot_hbm_tokens, 500 * 16 + 500 * 64);
    assert_eq!(mixed.total_hbm_tokens, 1_000 * 32);
    assert_eq!(mixed.total_dram_tokens, 3_000 * 32);
    assert_eq!(mixed.used_tokens, Some((4 + 1) * 32));

    // A decode pool with no totals at all is empty (HOT 0 holds every turn), never the
    // prefill workers; TOTAL is still the prefill side, here the classifier's own workers
    // as the router serves no prefill pool.
    let no_totals = Feed::new();
    no_totals.put(WorkerType::Decode, bare_rank);
    let early = no_totals.serve(RequestClassifierContext::new(block_size, prefill_only));
    assert_eq!(
        Inputs::live(&early).pool.snapshot(),
        PoolSnapshot {
            total_hbm_tokens: 1_000 * 16,
            ..PoolSnapshot::default()
        }
    );
}

/// Live KVCR disagg (4P+4D): between turns a session's KV lives on the prefill side
/// (prefill HBM prefix cache plus the KVCR host tier peer prefill workers fetch from); the
/// decode pool keeps only evictable HBM its next prefill never reads, and registers no host
/// tier. TOTAL must be the prefill pool's HBM + DRAM, HOT the decode pool's HBM, never a
/// sum of both sides. Reading TOTAL from decode here would book seats on decode HBM alone.
#[tokio::test(start_paused = true)]
async fn kvcr_disagg_books_total_on_the_prefill_pool_and_hot_on_decode() {
    let worker = |id| WorkerWithDpRank::new(id, 0);
    let feed = Feed::new();
    for id in 0..4 {
        let prefill = with_dram(worker(id), Some(1_000), 20_000).with_used_kv_blocks(Some(0));
        feed.put(WorkerType::Prefill, prefill);
        let decode = PoolWorker::new(rank_info(worker(100 + id), 1_200));
        feed.put(WorkerType::Decode, decode);
    }
    // A prefill rank with no GPU total yet stays out of TOTAL.
    feed.put(WorkerType::Prefill, with_dram(worker(9), None, 20_000));
    let context = feed.serve(RequestClassifierContext::new(16, Vec::new));
    let pool = Inputs::live(&context).pool.snapshot();
    assert_eq!(
        pool,
        PoolSnapshot {
            hot_hbm_tokens: 4 * 1_200 * 16,
            total_hbm_tokens: 4 * 1_000 * 16,
            total_dram_tokens: 4 * 20_000 * 16,
            decode_workers: 4,
            decode_batch: None,
            decode_active: None,
            used_tokens: Some(0),
        }
    );
    assert!(!pool.total_has_no_dram());

    // The scheduler's caps follow: HOT on decode HBM, TOTAL on the larger prefill tier (DRAM
    // 20,000 per worker over HBM 1,000).
    let config = kv_only();
    let kv = config.admission.checks.kv_aware;
    let want = kv.total_headroom * (4 * 20_000 * 16) as f64;
    let s = SessionScheduler::new(config, Inputs::live(&context));
    s.tick();
    let state = s.inner().state.lock();
    let (hot, total) = state.seat_inputs_for_test(Instant::now()).caps();
    assert_eq!(hot, (kv.hot_share * (4 * 1_200 * 16) as f64) as u64);
    assert_eq!(total, want as u64);
    // So do the seat caps' sizing (the protect cap) and the idle-seat headroom.
    let (cap_hot, cap_total) = state.cap_budgets_for_test();
    assert_eq!(cap_hot, kv.hot_share * (4 * 1_200 * 16) as f64);
    assert_eq!(cap_total, want);
    assert_eq!(state.caps_total_for_test(), total);
    drop(state);
    assert!(!s.report().kv_no_dram);
}

/// The router's forward passes reach the forecast through the inputs a
/// host-built context yields, on the next sweep or classify; heartbeats do not.
#[tokio::test(start_paused = true)]
async fn forward_passes_from_the_router_reach_the_forecast() {
    let feed = Feed::new();
    let context = feed.serve(RequestClassifierContext::new(16, Vec::new));
    let config = m1();
    let s = SessionScheduler::new(config.clone(), Inputs::live(&context));
    let seen = |s: &SessionScheduler| {
        let state = s.inner().state.lock();
        let fit = &state.forecast.as_ref().unwrap().fitted;
        fit.workers.contains_key(&WorkerWithDpRank::new(1, 0))
    };
    let worker = WorkerWithDpRank::new(1, 0);

    let heartbeat = CoreForwardPass::new(worker, Duration::ZERO, Instant::now());
    feed.pass(&heartbeat);
    s.tick();
    assert!(!seen(&s), "a heartbeat is not a pass");

    let mut pass = CoreForwardPass::new(worker, Duration::from_millis(40), Instant::now());
    pass.scheduled_decode_requests = 8;
    pass.scheduled_decode_kv_tokens = 8 * 4_000;
    feed.pass(&pass);
    assert!(!seen(&s), "passes wait for the next drain");
    s.tick();
    assert!(seen(&s));
    assert_eq!(
        forecast_pass(&pass),
        crate::inputs::ForwardPass {
            worker,
            prefill_requests: 0,
            prefill_tokens: 0,
            prefill_prefix_tokens: 0,
            decode_batch: 8,
            mean_context_tokens: 4_000,
            queued_prefill_tokens: 0,
            step_s: 0.04,
        }
    );
    // A prefill pass carries the cached prefix it read.
    let mut prefill = CoreForwardPass::new(worker, Duration::from_millis(300), Instant::now());
    prefill.scheduled_prefill_tokens = 2_000;
    prefill.scheduled_prefill_kv_tokens = 60_000;
    let fp = forecast_pass(&prefill);
    assert_eq!(
        (fp.prefill_tokens, fp.prefill_prefix_tokens),
        (2_000, 60_000)
    );
}

/// The registered scheduler exports its report on the context's metrics registry.
#[tokio::test(start_paused = true)]
async fn the_registered_scheduler_exports_its_report_as_metrics() {
    use crate::metrics::tests::{labels, series};

    let mut registry = RouterPluginRegistry::default();
    crate::register(&mut registry).unwrap();
    let context = RequestClassifierContext::new(16, Vec::new);
    let metrics = context.metrics().clone();
    let mut classifier =
        crate::config::tests::m1_classifier(&registry, &m1_parameters_yaml(), context).unwrap();
    // The first classify sweeps, and the first sweep reports.
    classify(
        classifier.as_mut(),
        with_metadata(
            classify_request(100, Some("g1"), Some(ctx("g", "gold", false)), None),
            &tenant_and_tier("g", "gold"),
        ),
    )
    .unwrap();

    // The first report has no turns yet (they count once judged), so no pair rows; the
    // KV flag and the startup targets are set, and the first sweep set the state gauges.
    assert_eq!(series(&metrics, "kv_no_dram").len(), 1);
    let pair = labels(&[("tier", "gold"), ("policy_class", "standard")]);
    assert_eq!(
        series(&metrics, "attainment_target_ratio").get(&pair),
        Some(&0.9)
    );
    let gold = labels(&[("tier", "gold")]);
    assert_eq!(series(&metrics, "lobby_sessions").get(&gold), Some(&1.0));
}

/// The metadata the frontend keeps from `x-dynamo-meta-tenant` and `x-dynamo-meta-tier`.
fn tenant_and_tier(tenant: &str, tier: &str) -> BTreeMap<String, String> {
    [("tenant", tenant), ("tier", tier)]
        .map(|(key, value)| (key.to_owned(), value.to_owned()))
        .into()
}

/// The registered scheduler takes the tier from the request's metadata, never from the
/// session's agent headers, and reads the next turn from the client's hint headers.
#[tokio::test(start_paused = true)]
async fn the_registered_scheduler_reads_the_tier_from_metadata_not_agent_headers() {
    let mut registry = RouterPluginRegistry::default();
    crate::register(&mut registry).unwrap();
    let context = RequestClassifierContext::new(16, Vec::new);
    let mut classifier =
        crate::config::tests::m1_classifier(&registry, &m1_parameters_yaml(), context).unwrap();
    // Each tier's wait limit shows which tier a turn got.
    let limit = |tier: &str| m1().wait_limit(tier);
    assert_ne!(limit("bronze"), limit("silver"));
    assert_ne!(limit("bronze"), limit("gold"));

    // Gold in the agent headers only: the default tier.
    let claimed = classify(
        classifier.as_mut(),
        classify_request(100, Some("c1"), Some(ctx("c", "gold", false)), None),
    )
    .unwrap();
    assert_eq!(
        claimed.due_at(),
        Some(claimed.ingress_at() + limit("bronze"))
    );

    let headers = [
        (crate::inputs::NEXT_REQUEST_HEADER, "45000"),
        (crate::inputs::NEXT_NEW_TOKENS_HEADER, "300"),
    ]
    .map(|(name, value)| (name.to_owned(), vec![value.to_owned()]));
    let session = SessionContext::new("s".into(), None, None, None)
        .with_agent_headers(Arc::new(headers.into()));
    let request = classify_request(100, Some("s1"), Some(session), None);
    let hints = HeaderHints.hints(&request.info());
    assert_eq!(hints.next_think_s, Some(45.0));
    assert_eq!(hints.next_turn_tokens, Some(300));

    let silver = classify(
        classifier.as_mut(),
        with_metadata(request, &tenant_and_tier("acme", "silver")),
    )
    .unwrap();
    assert_eq!(silver.due_at(), Some(silver.ingress_at() + limit("silver")));
}

#[test]
fn registers_and_rejects_bad_parameters() {
    let mut registry = RouterPluginRegistry::default();
    crate::register(&mut registry).unwrap();
    let context = || RequestClassifierContext::new(16, Vec::new);
    assert!(
        crate::config::tests::m1_classifier(&registry, &m1_parameters_yaml(), context()).is_ok()
    );
    let bad = m1_parameters_yaml().replace("on_time: 0.9", "on_time: 1.9");
    assert!(crate::config::tests::m1_classifier(&registry, &bad, context()).is_err());
    assert!(crate::config::tests::m1_classifier(&registry, "", context()).is_err());
}
