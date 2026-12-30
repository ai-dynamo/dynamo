// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(deprecated)]

//! End-to-end tests driving the `prefix_primer` request classifier and dispatch gate through
//! the router's policy queue and local test scheduler.

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use dynamo_kv_router::KvRouterConfig;
use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
use dynamo_kv_router::plugins::request_classifier::RequestClassifierContext;
use dynamo_kv_router::plugins::{WorkerCapacity, WorkerInfo};
use dynamo_kv_router::protocols::WorkerWithDpRank;
use dynamo_kv_router::scheduling::config::RouterQueuePolicy;
use dynamo_kv_router::scheduling::{
    AdmittedSchedulingResponse, KvSchedulerError, PolicyClassConfig, PolicyProfile,
    RequestLifecycle, ScheduleMode, ScheduleRequest,
};
use dynamo_kv_router::test_utils::{
    SimpleWorkerConfig, TestScheduler as Scheduler, local_test_scheduler, test_schedule_request,
};
use tokio_util::sync::CancellationToken;

type Admission =
    Pin<Box<dyn Future<Output = Result<AdmittedSchedulingResponse, KvSchedulerError>>>>;

const BLOCK_SIZE: u32 = 64;

fn worker(id: u64) -> WorkerWithDpRank {
    WorkerWithDpRank::new(id, 0)
}

fn scheduler_with_prefix_primer(
    worker_count: u64,
    parameters_yaml: &str,
) -> (Arc<Scheduler>, CancellationToken) {
    scheduler_with_profile_and_prefix_primer(
        worker_count,
        16_384,
        PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs),
        parameters_yaml,
    )
}

fn scheduler_with_profile_and_prefix_primer(
    worker_count: u64,
    max_num_batched_tokens: u64,
    profile: PolicyProfile,
    parameters_yaml: &str,
) -> (Arc<Scheduler>, CancellationToken) {
    let configs_map = (0..worker_count)
        .map(|id| {
            (
                id,
                SimpleWorkerConfig {
                    max_num_batched_tokens: Some(max_num_batched_tokens),
                    total_kv_blocks: Some(10_000),
                    ..Default::default()
                },
            )
        })
        .collect();
    let cancel = CancellationToken::new();
    let (scheduler, configs) =
        local_test_scheduler(configs_map, profile, BLOCK_SIZE, cancel.clone());
    std::mem::forget(configs);

    let policy = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        policy.path(),
        format!(
            r#"
request_classifier:
  type: prefix_primer
  parameters:{parameters_yaml}
"#
        ),
    )
    .unwrap();
    let mut registry = dynamo_router_policies::default_registry();
    dynamo_router_policies::register(&mut registry).unwrap();
    let plugins = registry
        .resolve_plugins(&KvRouterConfig {
            router_policy_config: Some(policy.path().display().to_string()),
            ..Default::default()
        })
        .unwrap();
    let context = RequestClassifierContext::new(BLOCK_SIZE, move || {
        (0..worker_count)
            .map(|id| {
                WorkerInfo::new(
                    worker(id),
                    WorkerCapacity::new(Some(max_num_batched_tokens), Some(10_000)),
                )
            })
            .collect()
    });
    let classifier = plugins.request_classifier().unwrap()(context);
    assert!(scheduler.install_request_classifier(classifier, cancel.clone()));
    (scheduler, cancel)
}

fn req_with_prefix(request_id: &str, prefix_seed: u64, isl_tokens: usize) -> ScheduleRequest {
    let num_blocks = isl_tokens / BLOCK_SIZE as usize;
    let hashes: Vec<u64> = (0..num_blocks as u64)
        .map(|i| prefix_seed * 10_000 + i)
        .collect();
    let mut req = test_schedule_request(
        ScheduleMode::TrackedWithLifecycle {
            request_id: request_id.into(),
        },
        isl_tokens,
    );
    req.token_seq = Some(hashes);
    req
}

fn poll_once(admission: &mut Admission) -> Poll<WorkerWithDpRank> {
    match admission
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    {
        Poll::Ready(Ok(admitted)) => Poll::Ready(admitted.response.best_worker),
        Poll::Ready(Err(error)) => panic!("admission failed: {error}"),
        Poll::Pending => Poll::Pending,
    }
}

struct Harness {
    scheduler: Arc<Scheduler>,
    lifecycles: HashMap<String, RequestLifecycle>,
}

impl Harness {
    async fn submit(&mut self, request: ScheduleRequest) -> Admission {
        let request_id = request.mode.request_id().unwrap().to_owned();
        let lifecycle = self
            .scheduler
            .begin_request_lifecycle(&request_id)
            .unwrap()
            .unwrap();
        self.lifecycles.insert(request_id, lifecycle);
        let scheduler = Arc::clone(&self.scheduler);
        let mut admission: Admission =
            Box::pin(async move { scheduler.schedule_request_admitted(request).await });
        assert!(poll_once(&mut admission).is_pending());
        self.scheduler.admission_barrier().await.unwrap();
        admission
    }

    async fn admitted(&self, admission: &mut Admission) -> WorkerWithDpRank {
        // A barrier forces a full recheck and would hide a missing wake or hold timer.
        tokio::time::timeout(Duration::from_secs(2), admission)
            .await
            .expect("admission did not wake")
            .unwrap()
            .response
            .best_worker
    }
}

#[tokio::test]
async fn holds_cold_siblings_until_primer_responds_without_blocking_other_prefixes() {
    let (scheduler, cancel) = scheduler_with_prefix_primer(
        2,
        r#"
    prefix_blocks: 4
    min_uncached_tokens: 256
    max_hold_ms: 5000
    guide_to_primed_worker: true"#,
    );
    let mut h = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };

    // 1) Primer for prefix 1 dispatches immediately.
    let mut p1 = h.submit(req_with_prefix("p1", 1, 1024)).await;
    let primed_worker = h.admitted(&mut p1).await;

    // 2) Two siblings sharing prefix 1 are held while p1 is still in prefill.
    let mut s1 = h.submit(req_with_prefix("s1", 1, 1024)).await;
    let mut s2 = h.submit(req_with_prefix("s2", 1, 1024)).await;
    assert!(poll_once(&mut s1).is_pending());
    assert!(poll_once(&mut s2).is_pending());

    // 3) An unrelated prefix (prefix 2) is NOT blocked by prefix 1's held lane.
    let mut other = h.submit(req_with_prefix("other", 2, 1024)).await;
    let _other_worker = h.admitted(&mut other).await;

    // 4) Primer p1 finishes prefill (Responding) -> siblings wake and land on primed_worker.
    {
        let lc = h.lifecycles.get_mut("p1").unwrap();
        lc.sent(primed_worker);
        lc.responding();
    }
    assert_eq!(h.admitted(&mut s1).await, primed_worker);
    assert_eq!(h.admitted(&mut s2).await, primed_worker);

    cancel.cancel();
}

#[tokio::test]
async fn primer_abort_immediately_promotes_waiting_sibling() {
    let (scheduler, cancel) = scheduler_with_prefix_primer(
        2,
        r#"
    prefix_blocks: 4
    min_uncached_tokens: 256
    max_hold_ms: 30000"#,
    );
    let mut h = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };

    let mut p1 = h.submit(req_with_prefix("p1", 42, 1024)).await;
    let _w = h.admitted(&mut p1).await;

    let mut s1 = h.submit(req_with_prefix("s1", 42, 1024)).await;
    assert!(poll_once(&mut s1).is_pending());

    // Drop/abort p1 before Responding -> s1 must be promoted without waiting 30s!
    h.lifecycles.remove("p1");
    let _w_s1 = h.admitted(&mut s1).await;

    cancel.cancel();
}

#[tokio::test]
async fn retry_without_a_new_worker_does_not_warm_the_failed_worker() {
    let (scheduler, cancel) = scheduler_with_prefix_primer(2, " { max_hold_ms: 30000 }");
    let mut h = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };
    let mut first = h.submit(req_with_prefix("p", 42, 1024)).await;
    let failed = h.admitted(&mut first).await;
    let mut next = h.submit(req_with_prefix("next", 42, 1024)).await;
    let mut last = h.submit(req_with_prefix("last", 42, 1024)).await;
    let lc = h.lifecycles.get_mut("p").unwrap();
    lc.sent(failed);
    lc.prepare_retry();
    // A retry that skips the classified prefill hop reports no worker of its own.
    lc.complete();

    let replacement = h.admitted(&mut next).await;
    assert!(poll_once(&mut last).is_pending());
    let lc = h.lifecycles.get_mut("next").unwrap();
    lc.sent(replacement);
    // Clean tokenless completion on a known worker still warms the prefix.
    lc.complete();
    assert_eq!(h.admitted(&mut last).await, replacement);
    cancel.cancel();
}

#[tokio::test]
async fn disabled_reuse_does_not_join_an_active_primer() {
    let (scheduler, cancel) = scheduler_with_prefix_primer(2, " { max_hold_ms: 30000 }");
    let mut h = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };
    let mut first = h.submit(req_with_prefix("p", 23, 1024)).await;
    h.admitted(&mut first).await;
    let mut normal = h.submit(req_with_prefix("normal", 23, 1024)).await;
    let mut bypass = req_with_prefix("bypass", 23, 1024);
    bypass
        .router_config_override
        .get_or_insert_default()
        .assume_kv_reuse = Some(false);
    let mut uncached = h.submit(bypass).await;
    h.admitted(&mut uncached).await;
    assert!(poll_once(&mut normal).is_pending());
    cancel.cancel();
}

#[tokio::test(start_paused = true)]
async fn hold_timeout_releases_sibling_even_if_primer_never_responds() {
    let (scheduler, cancel) = scheduler_with_prefix_primer(
        2,
        r#"
    prefix_blocks: 4
    min_uncached_tokens: 256
    max_hold_ms: 80"#,
    );
    let mut h = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };

    let mut p1 = h.submit(req_with_prefix("p1", 99, 1024)).await;
    let _w = h.admitted(&mut p1).await;

    let mut s1 = h.submit(req_with_prefix("s1", 99, 1024)).await;
    assert!(poll_once(&mut s1).is_pending());

    tokio::time::advance(Duration::from_millis(79)).await;
    assert!(poll_once(&mut s1).is_pending());
    tokio::time::advance(Duration::from_millis(1)).await;
    let _w_s1 = h.admitted(&mut s1).await;

    cancel.cancel();
}

#[tokio::test]
async fn lcfs_sibling_never_blocks_capacity_queued_primer_and_abort_promotes_lcfs_head() {
    // One worker with room for one 1024-token prefill at a time (strictly > 0.5 * 1024),
    // under LCFS ordering.
    let (scheduler, cancel) = scheduler_with_profile_and_prefix_primer(
        1,
        1_024,
        PolicyProfile::synthetic(Some(0.5), RouterQueuePolicy::Lcfs),
        r#"
    prefix_blocks: 4
    min_uncached_tokens: 256
    max_hold_ms: 30000"#,
    );
    let mut h = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };

    // Saturate the single worker's prefill budget with an unrelated request.
    let mut blocker = h.submit(req_with_prefix("blocker", 1, 1024)).await;
    let _w = h.admitted(&mut blocker).await;

    // Submit cold primer p1 (queued on capacity), then siblings s1 and s2 (held by gate).
    // Under LCFS, s1/s2 have newer enqueue_seq than p1; they MUST NOT block p1.
    let mut p1 = h.submit(req_with_prefix("p1", 50, 1024)).await;
    let mut s1 = h.submit(req_with_prefix("s1", 50, 1024)).await;
    let mut s2 = h.submit(req_with_prefix("s2", 50, 1024)).await;
    assert!(poll_once(&mut p1).is_pending());
    assert!(poll_once(&mut s1).is_pending());
    assert!(poll_once(&mut s2).is_pending());

    // Free worker capacity -> p1 must dispatch immediately while s1 and s2 stay held.
    h.scheduler.mark_prefill_completed("blocker").await.unwrap();
    let _w_p1 = h.admitted(&mut p1).await;
    assert!(poll_once(&mut s1).is_pending());
    assert!(poll_once(&mut s2).is_pending());

    // Abort p1 before Responding and free its prefill slot -> under LCFS, newest sibling s2
    // must be promoted immediately while s1 remains held behind s2!
    h.scheduler.mark_prefill_completed("p1").await.unwrap();
    h.lifecycles.remove("p1");
    let _w_s2 = h.admitted(&mut s2).await;
    assert!(poll_once(&mut s1).is_pending());

    cancel.cancel();
}

#[tokio::test]
async fn default_policy_class_in_bypass_classes_never_waits_behind_primer() {
    let profile = PolicyProfile::from_classes(
        vec![
            PolicyClassConfig {
                name: "interactive".to_string(),
                queue_policy: RouterQueuePolicy::Fcfs,
                quantum: 600,
                slo_ttft_ms: None,
                controlled_delay: false,
                busy_thresholds: PolicyProfile::synthetic(Some(0.01), RouterQueuePolicy::Fcfs)
                    .default_class()
                    .busy_thresholds,
                request_queue_limit_per_worker: None,
                raw_isl_token_queue_limit_per_worker: None,
                cached_token_queue_limit_per_worker: None,
            },
            PolicyClassConfig {
                name: "background".to_string(),
                queue_policy: RouterQueuePolicy::Fcfs,
                quantum: 200,
                slo_ttft_ms: None,
                controlled_delay: false,
                busy_thresholds: Default::default(),
                request_queue_limit_per_worker: None,
                raw_isl_token_queue_limit_per_worker: None,
                cached_token_queue_limit_per_worker: None,
            },
        ],
        Some("interactive"),
    )
    .unwrap();
    let (scheduler, cancel) = scheduler_with_profile_and_prefix_primer(
        2,
        16_384,
        profile,
        r#"
    prefix_blocks: 4
    min_uncached_tokens: 256
    max_hold_ms: 30000
    bypass_classes: [interactive]"#,
    );
    let mut h = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };

    // A default-class first arrival must not become a primer for background requests.
    let mut first = h.submit(req_with_prefix("first", 76, 1024)).await;
    h.admitted(&mut first).await;
    let mut bg = req_with_prefix("other", 76, 1024);
    bg.policy_class = Some("background".into());
    let mut other = h.submit(bg).await;
    h.admitted(&mut other).await;
    for id in ["first", "other"] {
        h.scheduler.mark_prefill_completed(id).await.unwrap();
    }

    // Background primer starts priming prefix 77.
    let mut bg_primer = req_with_prefix("bg-primer", 77, 1024);
    bg_primer.policy_class = Some("background".to_string());
    let mut p1 = h.submit(bg_primer).await;
    let primed = h.admitted(&mut p1).await;

    // Background sibling IS held behind bg-primer.
    let mut bg_sib = req_with_prefix("bg-sib", 77, 1024);
    bg_sib.policy_class = Some("background".to_string());
    let mut s_bg = h.submit(bg_sib).await;
    assert!(poll_once(&mut s_bg).is_pending());

    // Unheadered request (policy_class = None) resolves to default_policy_class = "interactive"
    // and MUST dispatch immediately instead of waiting behind bg-primer.
    let mut unheadered = h.submit(req_with_prefix("inter-default", 77, 1024)).await;
    let inter = h.admitted(&mut unheadered).await;
    assert_ne!(inter, primed);
    assert!(poll_once(&mut s_bg).is_pending());
    h.scheduler
        .mark_prefill_completed("inter-default")
        .await
        .unwrap();

    let lc = h.lifecycles.get_mut("bg-primer").unwrap();
    lc.sent(primed);
    lc.responding();
    assert_eq!(h.admitted(&mut s_bg).await, primed);
    // The primed worker is still above the interactive threshold. Both forms
    // of the bypass class must go to the idle worker, even on a warm hit.
    for (id, class) in [("implicit", None), ("explicit", Some("interactive"))] {
        let mut req = req_with_prefix(id, 77, 1024);
        req.policy_class = class.map(str::to_owned);
        let mut admitted = h.submit(req).await;
        assert_eq!(h.admitted(&mut admitted).await, inter);
        h.scheduler.mark_prefill_completed(id).await.unwrap();
    }

    cancel.cancel();
}

#[tokio::test(start_paused = true)]
async fn warm_target_expires_while_waiting_for_worker_capacity() {
    let (scheduler, cancel) = scheduler_with_profile_and_prefix_primer(
        2,
        1_024,
        PolicyProfile::synthetic(Some(0.5), RouterQueuePolicy::Fcfs),
        " { warm_ttl_secs: 1, max_hold_ms: 30000 }",
    );
    let mut h = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };
    let mut first = h.submit(req_with_prefix("p", 91, 1024)).await;
    let a = h.admitted(&mut first).await;
    let mut witness = h.submit(req_with_prefix("witness", 91, 1024)).await;
    let mut sibling = h.submit(req_with_prefix("s", 91, 1024)).await;
    h.scheduler.mark_prefill_completed("p").await.unwrap();
    let lc = h.lifecycles.get_mut("p").unwrap();
    lc.sent(a);
    lc.responding();
    // The first sibling proves the warm event arrived and keeps A above the threshold.
    assert_eq!(h.admitted(&mut witness).await, a);
    let mut warm = h.submit(req_with_prefix("warm", 91, 1024)).await;
    assert!(poll_once(&mut sibling).is_pending());
    assert!(poll_once(&mut warm).is_pending());
    tokio::time::advance(Duration::from_secs(1)).await;
    assert_ne!(h.admitted(&mut sibling).await, a);
    h.scheduler.mark_prefill_completed("s").await.unwrap();
    assert_ne!(h.admitted(&mut warm).await, a);
    cancel.cancel();
}

#[tokio::test]
async fn only_identical_worker_pools_share_a_primer() {
    let (scheduler, cancel) = scheduler_with_prefix_primer(3, " { max_hold_ms: 30000 }");
    let mut h = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };
    let scoped = |id: &str, pool: &[u64]| {
        let mut request = req_with_prefix(id, 7, 1024);
        request.allowed_worker_ids = Some(pool.iter().copied().collect());
        request
    };
    let mut first = h.submit(scoped("first", &[0, 1])).await;
    let worker_a = h.admitted(&mut first).await;
    let mut same = h.submit(scoped("same", &[1, 0])).await;
    assert!(poll_once(&mut same).is_pending());
    let mut other = h.submit(scoped("other", &[2])).await;
    assert_eq!(h.admitted(&mut other).await, worker(2));
    let lc = h.lifecycles.get_mut("first").unwrap();
    lc.sent(worker_a);
    lc.responding();
    assert_eq!(h.admitted(&mut same).await, worker_a);
    cancel.cancel();
}

/// Reproducible zero-GPU 4-worker cold-herd A/B simulation:
/// Submits an 8-sibling cold-prefix burst (16k tokens each) to a 4-worker `LocalScheduler`
/// before any KV events exist.
/// - Baseline (no classifier): admits all 8 siblings immediately across multiple workers
///   before prefill finishes, causing redundant cold prefills on every worker.
/// - With `prefix_primer`: admits exactly 1 cold primer, holds all 7 siblings until the
///   primer emits `Responding`, then releases all 7 siblings onto the primed worker.
#[tokio::test]
async fn cold_herd_four_worker_ab_coalesces_siblings_onto_primed_worker() {
    const WORKERS: u64 = 4;
    const SIBLINGS: usize = 8;
    const ISL_TOKENS: usize = 16_384;

    // --- Arm A: Baseline (no prefix_primer classifier) ---
    let base_configs = (0..WORKERS)
        .map(|id| {
            (
                id,
                SimpleWorkerConfig {
                    max_num_batched_tokens: Some(16_384),
                    total_kv_blocks: Some(10_000),
                    ..Default::default()
                },
            )
        })
        .collect();
    let base_cancel = CancellationToken::new();
    let (base_sched, base_keep) = local_test_scheduler(
        base_configs,
        PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs),
        BLOCK_SIZE,
        base_cancel.clone(),
    );
    std::mem::forget(base_keep);

    let mut base_workers = Vec::with_capacity(SIBLINGS);
    for i in 0..SIBLINGS {
        let req = req_with_prefix(&format!("base-{i}"), 777, ISL_TOKENS);
        let admitted = base_sched.schedule_request_admitted(req).await.unwrap();
        base_workers.push(admitted.response.best_worker);
    }
    let base_unique_cold_workers: std::collections::HashSet<_> =
        base_workers.iter().copied().collect();
    assert!(
        base_unique_cold_workers.len() > 1,
        "baseline cold burst should scatter across multiple workers (got {base_workers:?})"
    );
    base_cancel.cancel();

    // --- Arm B: With `prefix_primer` ---
    let (primer_sched, primer_cancel) = scheduler_with_prefix_primer(
        WORKERS,
        r#"
    prefix_blocks: 8
    min_uncached_tokens: 512
    max_hold_ms: 5000
    guide_to_primed_worker: true"#,
    );
    let mut h = Harness {
        scheduler: primer_sched,
        lifecycles: HashMap::new(),
    };

    let mut admissions = Vec::with_capacity(SIBLINGS);
    for i in 0..SIBLINGS {
        admissions.push(
            h.submit(req_with_prefix(&format!("primed-{i}"), 777, ISL_TOKENS))
                .await,
        );
    }

    // Only the first request (primer) is admitted while prefill is in flight; all 7 siblings hold.
    let primed_worker = h.admitted(&mut admissions[0]).await;
    for sib in &mut admissions[1..] {
        assert!(
            poll_once(sib).is_pending(),
            "sibling must stay held until cold primer completes prefill"
        );
    }

    // Primer finishes prefill (Responding) -> all 7 siblings wake and coalesce onto primed_worker.
    {
        let lc = h.lifecycles.get_mut("primed-0").unwrap();
        lc.sent(primed_worker);
        lc.responding();
    }

    let mut primed_workers = vec![primed_worker];
    for sib in &mut admissions[1..] {
        primed_workers.push(h.admitted(sib).await);
    }
    let primer_unique_workers: std::collections::HashSet<_> =
        primed_workers.iter().copied().collect();
    assert_eq!(
        primer_unique_workers.len(),
        1,
        "all siblings should coalesce onto the single primed worker (got {primed_workers:?})"
    );
    eprintln!(
        "[cold_herd_4gpu_sim] baseline cold_prefill_workers={}/{WORKERS} vs prefix_primer cold_prefill_workers=1/{WORKERS} (coalesced_siblings={}/{})",
        base_unique_cold_workers.len(),
        SIBLINGS - 1,
        SIBLINGS - 1
    );

    primer_cancel.cancel();
}

#[test]
fn documented_example_yaml_resolves_cleanly() {
    let example = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../examples/router/prefix-primer.yaml");
    let mut registry = dynamo_router_policies::default_registry();
    dynamo_router_policies::register(&mut registry).unwrap();
    let plugins = registry
        .resolve_plugins(&KvRouterConfig {
            router_policy_config: Some(example.display().to_string()),
            ..Default::default()
        })
        .unwrap();
    assert!(plugins.request_classifier().is_some());
}
