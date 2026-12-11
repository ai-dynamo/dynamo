// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(deprecated)]

//! End-to-end tests driving the Duru request classifier and dispatch gate through the
//! router's policy queue and local test scheduler.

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
    AdmittedSchedulingResponse, KvSchedulerError, PolicyProfile, RequestLifecycle, ScheduleMode,
    ScheduleRequest, SessionContext,
};
use dynamo_kv_router::test_utils::{
    SimpleWorkerConfig, TestScheduler as Scheduler, local_test_scheduler, test_schedule_request,
};
use tokio_util::sync::CancellationToken;

type Admission =
    Pin<Box<dyn Future<Output = Result<AdmittedSchedulingResponse, KvSchedulerError>>>>;

const BLOCK_SIZE: u32 = 64;

fn worker() -> WorkerWithDpRank {
    WorkerWithDpRank::new(0, 0)
}

fn scheduler_with_duru(
    kv_blocks: u64,
    parameters_yaml: &str,
) -> (Arc<Scheduler>, CancellationToken) {
    let config = SimpleWorkerConfig {
        max_num_batched_tokens: Some(10_000),
        total_kv_blocks: Some(kv_blocks),
        ..Default::default()
    };
    let cancel = CancellationToken::new();
    let (scheduler, configs) = local_test_scheduler(
        HashMap::from([(0, config)]),
        PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs),
        BLOCK_SIZE,
        cancel.clone(),
    );
    std::mem::forget(configs);

    let policy = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        policy.path(),
        format!(
            r#"
request_classifier:
  type: duru
  parameters:{parameters_yaml}
worker_selection:
  aggregated: duru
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
        vec![WorkerInfo::new(
            worker(),
            WorkerCapacity::new(Some(10_000), Some(kv_blocks)),
        )]
    });
    let classifier = plugins.request_classifier().unwrap()(context);
    assert!(scheduler.install_request_classifier(classifier, cancel.clone()));
    (scheduler, cancel)
}

fn turn(
    request_id: &str,
    session_id: &str,
    parent_session_id: Option<&str>,
    isl_tokens: usize,
    last: bool,
) -> ScheduleRequest {
    let mode = ScheduleMode::TrackedWithLifecycle {
        request_id: request_id.into(),
    };
    ScheduleRequest {
        session_context: Some(SessionContext::new(
            session_id.into(),
            parent_session_id.map(str::to_owned),
            Some(last),
            None,
        )),
        ..test_schedule_request(mode, isl_tokens)
    }
}

fn poll_once(admission: &mut Admission) -> Poll<Option<WorkerWithDpRank>> {
    match admission
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    {
        Poll::Ready(Ok(admitted)) => Poll::Ready(Some(admitted.response.best_worker)),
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

    fn finish_with_context(&mut self, request_id: &str, context_tokens: usize) {
        let lifecycle = self.lifecycles.get_mut(request_id).unwrap();
        lifecycle.sent(worker());
        lifecycle.observe_context_tokens(context_tokens);
        lifecycle.complete();
    }

    async fn settle(&self) {
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
        self.scheduler.admission_barrier().await.unwrap();
    }
}

#[tokio::test(start_paused = true)]
async fn higher_priority_lane_head_can_dispatch_before_an_older_sibling() {
    let (scheduler, cancel) = scheduler_with_duru(
        10,
        "\n    alpha: null\n    thunderagent:\n      buffer_per_program: 0",
    );
    let mut harness = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };
    let mut blocker = harness
        .submit(turn("blocker", "other", None, 500, false))
        .await;
    assert_eq!(poll_once(&mut blocker), Poll::Ready(Some(worker())));
    let mut older = harness.submit(turn("older", "s", None, 400, false)).await;
    let mut urgent = turn("urgent", "s", None, 400, false);
    urgent.strict_priority = 10;
    let mut urgent = harness.submit(urgent).await;
    assert!(poll_once(&mut older).is_pending() && poll_once(&mut urgent).is_pending());
    harness.finish_with_context("blocker", 500);
    let mut end = harness.submit(turn("end", "other", None, 10, true)).await;
    assert_eq!(poll_once(&mut end), Poll::Ready(Some(worker())));
    harness.finish_with_context("end", 10);
    harness.settle().await;
    assert_eq!(poll_once(&mut urgent), Poll::Ready(Some(worker())));
    assert!(poll_once(&mut older).is_pending());
    cancel.cancel();
}

#[tokio::test(start_paused = true)]
async fn underserved_root_is_admitted_before_heavy_root() {
    // 10 blocks * 64 tokens = 640 token capacity.
    let (scheduler, cancel) = scheduler_with_duru(
        10,
        r#"
    alpha: null
    thunderagent:
      buffer_per_program: 0
      pause_threshold: 0.95
      resume_hysteresis: 0.05"#,
    );
    let mut harness = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };

    // 1. Occupy the worker with a blocker session (500 tokens).
    let mut blocker = harness
        .submit(turn("b1", "blocker", None, 500, false))
        .await;
    assert_eq!(poll_once(&mut blocker), Poll::Ready(Some(worker())));

    // 2. Give root "heavy" a completed turn with large decode work (500 -> 600 tokens)
    //    while root "light" completes a tiny turn (50 -> 51 tokens).
    let mut heavy_seed = harness.submit(turn("h0", "heavy", None, 50, false)).await;
    assert_eq!(poll_once(&mut heavy_seed), Poll::Ready(Some(worker())));
    tokio::time::advance(Duration::from_secs(2)).await;
    harness.finish_with_context("h0", 250);
    // Finalize h0's retained program so heavy competes fresh next.
    let mut heavy_end = harness
        .submit(turn("h0-end", "heavy", None, 10, true))
        .await;
    assert_eq!(poll_once(&mut heavy_end), Poll::Ready(Some(worker())));
    harness.finish_with_context("h0-end", 10);
    harness.settle().await;

    let mut light_seed = harness.submit(turn("l0", "light", None, 50, false)).await;
    assert_eq!(poll_once(&mut light_seed), Poll::Ready(Some(worker())));
    tokio::time::advance(Duration::from_secs(2)).await;
    harness.finish_with_context("l0", 51);
    let mut light_end = harness
        .submit(turn("l0-end", "light", None, 10, true))
        .await;
    assert_eq!(poll_once(&mut light_end), Poll::Ready(Some(worker())));
    harness.finish_with_context("l0-end", 10);
    harness.settle().await;

    // 3. Submit new turns for heavy (arrives FIRST) and light (arrives SECOND) — both held
    //    because blocker holds 500/640 tokens and each needs 400 tokens.
    let mut heavy_wait = harness
        .submit(turn("h1", "heavy-2", Some("heavy"), 400, false))
        .await;
    assert!(poll_once(&mut heavy_wait).is_pending());

    let mut light_wait = harness
        .submit(turn("l1", "light-2", Some("light"), 400, false))
        .await;
    assert!(poll_once(&mut light_wait).is_pending());

    tokio::time::advance(Duration::from_secs(5)).await;

    // 4. Release the blocker: room opens for ONE 400-token session.
    //    Duru must admit light_wait (higher U) ahead of heavy_wait (earlier arrival).
    harness.finish_with_context("b1", 500);
    let mut blocker_end = harness
        .submit(turn("b-end", "blocker", None, 10, true))
        .await;
    assert_eq!(poll_once(&mut blocker_end), Poll::Ready(Some(worker())));
    harness.finish_with_context("b-end", 10);
    harness.settle().await;

    assert_eq!(poll_once(&mut light_wait), Poll::Ready(Some(worker())));
    assert!(poll_once(&mut heavy_wait).is_pending());

    cancel.cancel();
}

#[tokio::test(start_paused = true)]
async fn final_turn_leaves_freed_room_for_the_higher_scoring_paused_waiter() {
    // 1,024 tokens of capacity, with a resume ceiling of 800.
    let (scheduler, cancel) = scheduler_with_duru(
        16,
        r#"
    alpha: null
    thunderagent:
      buffer_per_program: 0
      pause_threshold: 0.9375
      pause_target: 0.80
      resume_hysteresis: 0.15625"#,
    );
    let mut harness = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };

    // Both sessions have one completed turn. The smaller session did 300 decode
    // steps, so the same subsequent wait gives the larger session a higher U.
    for (id, session, prompt, end) in [("s1", "small", 100, 400), ("l1", "large", 500, 500)] {
        let mut seed = harness.submit(turn(id, session, None, prompt, false)).await;
        assert_eq!(poll_once(&mut seed), Poll::Ready(Some(worker())));
        harness.finish_with_context(id, end);
        harness.settle().await;
    }

    // The blocker's admission pauses the 400-token session. Its growth to 800
    // pauses the 500-token session too, leaving neither continuation room.
    let mut blocker = harness
        .submit(turn("b1", "blocker", None, 100, false))
        .await;
    assert_eq!(poll_once(&mut blocker), Poll::Ready(Some(worker())));
    harness.finish_with_context("b1", 800);
    harness.settle().await;
    let mut small = harness.submit(turn("s2", "small", None, 400, false)).await;
    let mut large = harness.submit(turn("l2", "large", None, 500, false)).await;
    tokio::time::advance(Duration::from_secs(1)).await;
    assert!(poll_once(&mut small).is_pending());
    assert!(poll_once(&mut large).is_pending());

    // Dispatching the final turn releases enough room for either waiter.
    let mut final_turn = harness.submit(turn("b2", "blocker", None, 1, true)).await;
    assert_eq!(poll_once(&mut final_turn), Poll::Ready(Some(worker())));
    harness.settle().await;
    assert_eq!(poll_once(&mut large), Poll::Ready(Some(worker())));
    assert!(poll_once(&mut small).is_pending());
    cancel.cancel();
}

#[tokio::test(start_paused = true)]
async fn capacity_backfill_admits_smaller_fitting_request() {
    // 10 blocks * 64 tokens = 640 token capacity.
    let (scheduler, cancel) = scheduler_with_duru(
        10,
        r#"
    thunderagent:
      buffer_per_program: 0"#,
    );
    let mut harness = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };

    // Occupy 500/640 tokens; 140 tokens remain free.
    let mut blocker = harness
        .submit(turn("b1", "blocker", None, 500, false))
        .await;
    assert_eq!(poll_once(&mut blocker), Poll::Ready(Some(worker())));

    // Large session (300 tokens) cannot fit and is held.
    let mut big_wait = harness.submit(turn("big", "s-big", None, 300, false)).await;
    assert!(poll_once(&mut big_wait).is_pending());

    // Smaller session (100 tokens) fits the remaining 140 tokens and backfills immediately.
    let mut small = harness
        .submit(turn("small", "s-small", None, 100, false))
        .await;
    assert_eq!(poll_once(&mut small), Poll::Ready(Some(worker())));
    assert!(poll_once(&mut big_wait).is_pending());

    cancel.cancel();
}

#[tokio::test(start_paused = true)]
async fn default_alpha_forces_underserved_waiter() {
    // 10 blocks * 64 tokens = 640 token capacity, alpha = 1.0.
    let (scheduler, cancel) = scheduler_with_duru(
        10,
        r#"
    thunderagent:
      buffer_per_program: 0"#,
    );
    let mut harness = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };

    // Occupy 600/640 tokens so normal admission has no room for a 300-token request.
    let mut blocker = harness
        .submit(turn("b1", "blocker", None, 600, false))
        .await;
    assert_eq!(poll_once(&mut blocker), Poll::Ready(Some(worker())));

    // Submit a waiter with zero prior work; at t=0 its entitlement is 0 so U=0 < alpha=1.0.
    let mut waiter = harness.submit(turn("w1", "waiter", None, 300, false)).await;
    assert!(poll_once(&mut waiter).is_pending());

    // Advance time so entitlement grows well above next_five (U >> alpha=1.0), then trigger
    // a recheck via a tiny unrelated final request.
    tokio::time::advance(Duration::from_secs(10)).await;
    let mut trigger = harness.submit(turn("t1", "trigger", None, 10, true)).await;
    assert_eq!(poll_once(&mut trigger), Poll::Ready(Some(worker())));
    harness.finish_with_context("t1", 10);
    harness.settle().await;

    // Waiter must now be force-admitted by the alpha exception despite blocker still holding 600/640.
    assert_eq!(poll_once(&mut waiter), Poll::Ready(Some(worker())));

    cancel.cancel();
}
