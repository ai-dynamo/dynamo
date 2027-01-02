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

use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
use dynamo_kv_router::plugins::request_classifier::RequestClassifierContext;
use dynamo_kv_router::plugins::worker_selection::{
    RoutingPartitionRef, SelectionConfig, WorkerSelectionPolicyContext, WorkerType,
};
use dynamo_kv_router::plugins::{WorkerCapacity, WorkerInfo};
use dynamo_kv_router::protocols::WorkerWithDpRank;
use dynamo_kv_router::scheduling::config::RouterQueuePolicy;
use dynamo_kv_router::scheduling::{
    AdmittedSchedulingResponse, KvSchedulerError, PolicyProfile, RequestLifecycle, ScheduleMode,
    ScheduleRequest, SessionContext,
};
use dynamo_kv_router::test_utils::{
    NoopSequencePublisher, SimpleWorkerConfig, test_schedule_request,
};
use dynamo_kv_router::{KvRouterConfig, WorkerId};
use dynamo_scheduler::host::LocalScheduler;
use dynamo_slot_tracker::ActiveSequencesMultiWorker;
use tokio_util::sync::CancellationToken;

type Scheduler = LocalScheduler<NoopSequencePublisher, SimpleWorkerConfig>;

type Admission =
    Pin<Box<dyn Future<Output = Result<AdmittedSchedulingResponse, KvSchedulerError>>>>;

type WorkerConfigs = tokio::sync::watch::Sender<HashMap<WorkerId, SimpleWorkerConfig>>;

const BLOCK_SIZE: u32 = 64;

fn worker() -> WorkerWithDpRank {
    WorkerWithDpRank::new(0, 0)
}

fn scheduler_with_duru(
    kv_blocks: u64,
    parameters_yaml: &str,
) -> (Arc<Scheduler>, CancellationToken, WorkerConfigs) {
    scheduler_with_duru_workers(1, kv_blocks, parameters_yaml)
}

fn scheduler_with_duru_workers(
    worker_count: u64,
    kv_blocks: u64,
    parameters_yaml: &str,
) -> (Arc<Scheduler>, CancellationToken, WorkerConfigs) {
    scheduler_with_duru_capacities(&vec![kv_blocks; worker_count as usize], parameters_yaml)
}

/// One worker per entry, with that many KV blocks.
fn scheduler_with_duru_capacities(
    kv_blocks: &[u64],
    parameters_yaml: &str,
) -> (Arc<Scheduler>, CancellationToken, WorkerConfigs) {
    let worker_count = kv_blocks.len() as u64;
    let kv_blocks = kv_blocks.to_vec();
    let config = |id: u64| SimpleWorkerConfig {
        max_num_batched_tokens: Some(10_000),
        total_kv_blocks: Some(kv_blocks[id as usize]),
        ..Default::default()
    };
    let cancel = CancellationToken::new();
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
    let router_config = KvRouterConfig {
        router_policy_config: Some(policy.path().display().to_string()),
        ..Default::default()
    };
    let plugins = registry.resolve_plugins(&router_config).unwrap();
    let selector = plugins.worker_selection().unwrap()(WorkerSelectionPolicyContext::new(
        &SelectionConfig::from(&router_config),
        WorkerType::Aggregated,
        RoutingPartitionRef::new("model", "default"),
    ));
    let slots = ActiveSequencesMultiWorker::new(
        NoopSequencePublisher,
        BLOCK_SIZE as usize,
        (0..worker_count).map(|id| (id, (0, 1))).collect(),
        false,
        0,
        "test",
    );
    let (configs, workers) =
        tokio::sync::watch::channel((0..worker_count).map(|id| (id, config(id))).collect());
    let scheduler = Arc::new(Scheduler::new(
        Arc::new(slots),
        workers,
        PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs),
        BLOCK_SIZE,
        selector,
        None,
        None,
        None,
        None,
        None,
        Duration::from_secs(60),
        true,
        cancel.clone(),
        "test",
        false,
    ));
    let context = RequestClassifierContext::new(BLOCK_SIZE, move || {
        (0..worker_count)
            .map(|id| {
                WorkerInfo::new(
                    WorkerWithDpRank::new(id, 0),
                    WorkerCapacity::new(Some(10_000), Some(kv_blocks[id as usize])),
                )
            })
            .collect()
    });
    let classifier = plugins.request_classifier().unwrap()(context);
    assert!(scheduler.install_request_classifier(classifier, cancel.clone()));
    (scheduler, cancel, configs)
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
    lifecycles: HashMap<String, (RequestLifecycle, usize)>,
}

impl Harness {
    async fn submit(&mut self, request: ScheduleRequest) -> Admission {
        let request_id = request.mode.request_id().unwrap().to_owned();
        let lifecycle = self
            .scheduler
            .begin_request_lifecycle(&request_id)
            .unwrap()
            .unwrap();
        self.lifecycles
            .insert(request_id, (lifecycle, request.isl_tokens));
        let scheduler = Arc::clone(&self.scheduler);
        let mut admission: Admission =
            Box::pin(async move { scheduler.schedule_request_admitted(request).await });
        assert!(poll_once(&mut admission).is_pending());
        self.scheduler.admission_barrier().await.unwrap();
        admission
    }

    fn finish_with_context(&mut self, request_id: &str, context_tokens: usize) {
        self.finish_on(request_id, worker(), context_tokens);
    }

    /// Complete a turn as the router reports it: the generated token IDs stream, then the
    /// engine reports the final context. Duru charges the streamed output.
    fn finish_on(&mut self, request_id: &str, target: WorkerWithDpRank, context_tokens: usize) {
        let (lifecycle, prompt_tokens) = self.lifecycles.get_mut(request_id).unwrap();
        lifecycle.sent(target);
        let output = context_tokens.saturating_sub(*prompt_tokens);
        lifecycle.observe_output_tokens(output);
        lifecycle.observe_output_token_ids(&vec![0; output]);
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
    let (scheduler, cancel, _configs) = scheduler_with_duru(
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
    let (scheduler, cancel, _configs) = scheduler_with_duru(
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
    let (scheduler, cancel, _configs) = scheduler_with_duru(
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
    let (scheduler, cancel, _configs) = scheduler_with_duru(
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
    let (scheduler, cancel, _configs) = scheduler_with_duru(
        10,
        r#"
    thunderagent:
      buffer_per_program: 0"#,
    );
    let mut harness = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };

    // Two running roots leave only 140 tokens of room. The third root needs 500.
    for id in ["b1", "b2"] {
        let mut blocker = harness.submit(turn(id, id, None, 250, false)).await;
        assert_eq!(poll_once(&mut blocker), Poll::Ready(Some(worker())));
    }
    let mut waiter = harness.submit(turn("w1", "waiter", None, 500, false)).await;
    assert!(poll_once(&mut waiter).is_pending());

    // At one third of capacity, the waiter's 85 ms of entitlement takes 255 ms.
    tokio::time::advance(Duration::from_millis(254)).await;
    assert!(poll_once(&mut waiter).is_pending());
    let admitted = tokio::time::timeout(Duration::from_millis(10), waiter)
        .await
        .expect("alpha timer must wake the waiter without another request")
        .unwrap();
    assert_eq!(admitted.response.best_worker, worker());

    cancel.cancel();
}

#[tokio::test(start_paused = true)]
async fn duru_selector_follows_the_gate_target_when_allowed() {
    let (scheduler, cancel, _configs) = scheduler_with_duru_workers(2, 100, "\n    alpha: null");
    let mut harness = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };
    let target = WorkerWithDpRank::new(1, 0);
    // Seed the session on worker 1. Only the first turn is pinned.
    for (id, pin) in [("seed", Some(target)), ("follow", None)] {
        let mut admission = harness
            .submit(ScheduleRequest {
                pinned_worker: pin,
                ..turn(id, "session", None, 128, false)
            })
            .await;
        assert_eq!(poll_once(&mut admission), Poll::Ready(Some(target)));
        harness.finish_on(id, target, 129);
        harness.settle().await;
    }

    // Both workers have room, but only worker 0 is allowed on this turn.
    let mut restricted = harness
        .submit(ScheduleRequest {
            allowed_worker_ids: Some([0].into()),
            ..turn("restricted", "session", None, 128, false)
        })
        .await;
    assert_eq!(poll_once(&mut restricted), Poll::Ready(Some(worker())));
    cancel.cancel();
}

#[tokio::test(start_paused = true)]
async fn ledger_room_is_checked_on_a_worker_the_allow_list_permits() {
    for alpha in [" null", " 1.0"] {
        let (scheduler, cancel, _configs) = scheduler_with_duru_workers(
            2,
            10,
            &format!("\n    alpha:{alpha}\n    thunderagent:\n      buffer_per_program: 0"),
        );
        let mut harness = Harness {
            scheduler,
            lifecycles: HashMap::new(),
        };
        let full = WorkerWithDpRank::new(1, 0);
        // Worker 1 keeps 140 of its 640 tokens free. Worker 0 is empty.
        let mut blocker = harness
            .submit(ScheduleRequest {
                pinned_worker: Some(full),
                ..turn("blocker", "blocker", None, 500, false)
            })
            .await;
        assert_eq!(poll_once(&mut blocker), Poll::Ready(Some(full)));

        // Only worker 0 has room for 400 tokens, but this turn may run only on worker 1.
        let mut restricted = harness
            .submit(ScheduleRequest {
                allowed_worker_ids: Some([1].into()),
                ..turn("restricted", "restricted", None, 400, false)
            })
            .await;
        assert!(poll_once(&mut restricted).is_pending());

        // A turn allowed on worker 0 goes there.
        let mut allowed = harness
            .submit(ScheduleRequest {
                allowed_worker_ids: Some([0].into()),
                ..turn("allowed", "allowed", None, 400, false)
            })
            .await;
        assert_eq!(poll_once(&mut allowed), Poll::Ready(Some(worker())));

        let forced = tokio::time::timeout(Duration::from_secs(5), &mut restricted).await;
        if alpha == " null" {
            // Without the alpha exception, nothing admits the turn past the ledger.
            assert!(forced.is_err());
        } else {
            // The alpha exception still admits the underserved turn, on the worker it may use.
            assert_eq!(forced.unwrap().unwrap().response.best_worker, full);
        }
        cancel.cancel();
    }
}

#[tokio::test(start_paused = true)]
async fn default_alpha_wakes_continuations_pinned_to_each_others_workers() {
    let (scheduler, cancel, _configs) = scheduler_with_duru_workers(2, 10, " {}");
    let mut harness = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };
    let a = worker();
    let b = WorkerWithDpRank::new(1, 0);
    let pinned = |id, session, target| ScheduleRequest {
        pinned_worker: Some(target),
        ..turn(id, session, None, 400, false)
    };
    for (id, session, target) in [("a1", "a", a), ("b1", "b", b)] {
        let mut seed = harness.submit(pinned(id, session, target)).await;
        assert_eq!(poll_once(&mut seed), Poll::Ready(Some(target)));
        harness.finish_on(id, target, 401);
    }
    harness.settle().await;

    // Both reservations fit alone, but neither worker has room for both.
    let mut a2 = harness.submit(pinned("a2", "a", b)).await;
    let mut b2 = harness.submit(pinned("b2", "b", a)).await;
    assert!(poll_once(&mut a2).is_pending());
    assert!(poll_once(&mut b2).is_pending());
    let (a2, b2) = tokio::time::timeout(Duration::from_millis(100), async {
        tokio::try_join!(a2, b2)
    })
    .await
    .expect("alpha must wake both continuations without external traffic")
    .unwrap();
    assert_eq!(a2.response.best_worker, b);
    assert_eq!(b2.response.best_worker, a);
    cancel.cancel();
}

#[tokio::test(start_paused = true)]
async fn disabled_alpha_keeps_waiter_queued_past_resume_timeout() {
    let (scheduler, cancel, _configs) = scheduler_with_duru(
        10,
        "\n    alpha: null\n    thunderagent:\n      buffer_per_program: 0",
    );
    let mut harness = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };
    let mut blocker = harness.submit(turn("b", "blocker", None, 500, false)).await;
    assert_eq!(poll_once(&mut blocker), Poll::Ready(Some(worker())));
    let mut waiter = harness.submit(turn("w", "waiter", None, 300, false)).await;
    assert!(poll_once(&mut waiter).is_pending());

    tokio::time::advance(Duration::from_secs(1_801)).await;
    harness.settle().await;
    assert!(poll_once(&mut waiter).is_pending());

    harness.finish_with_context("b", 500);
    let mut end = harness.submit(turn("end", "blocker", None, 1, true)).await;
    assert_eq!(poll_once(&mut end), Poll::Ready(Some(worker())));
    harness.settle().await;
    assert_eq!(poll_once(&mut waiter), Poll::Ready(Some(worker())));
    cancel.cancel();
}

#[tokio::test(start_paused = true)]
async fn impossible_resume_does_not_block_a_new_session() {
    let (scheduler, cancel, _configs) = scheduler_with_duru(10, "\n    alpha: null");
    let mut harness = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };
    let mut seed = harness.submit(turn("a1", "a", None, 520, false)).await;
    assert_eq!(poll_once(&mut seed), Poll::Ready(Some(worker())));
    harness.finish_with_context("a1", 521);
    harness.settle().await;

    // A needs 621 tokens, more than the 544-token resume ceiling even when idle.
    let mut paused = harness.submit(turn("a2", "a", None, 521, false)).await;
    assert!(poll_once(&mut paused).is_pending());
    // B needs 560 tokens and fits under the normal 640-token limit.
    let mut fresh = harness.submit(turn("b1", "b", None, 460, false)).await;
    assert_eq!(poll_once(&mut fresh), Poll::Ready(Some(worker())));
    assert!(poll_once(&mut paused).is_pending());
    cancel.cancel();
}

#[tokio::test(start_paused = true)]
async fn hidden_resumable_turn_does_not_block_a_new_session() {
    // Two idle ranks of 640 and 1,024 tokens. Resume ceilings are 544 and 870.
    let (scheduler, cancel, _configs) =
        scheduler_with_duru_capacities(&[10, 16], "\n    alpha: null");
    let mut harness = Harness {
        scheduler,
        lifecycles: HashMap::new(),
    };
    let small = worker();
    let on_small = |id, session, tokens| ScheduleRequest {
        pinned_worker: Some(small),
        ..turn(id, session, None, tokens, false)
    };
    // A's program grows past the small rank's pause threshold and pauses with 621 tokens.
    let mut seed = harness.submit(on_small("a1", "a", 520)).await;
    assert_eq!(poll_once(&mut seed), Poll::Ready(Some(small)));
    harness.finish_on("a1", small, 521);
    harness.settle().await;

    // A's head stays on the small rank, where 621 tokens never fit under the resume ceiling.
    // Its next turn could resume on the large rank but waits behind that head.
    let mut head = harness.submit(on_small("a2", "a", 521)).await;
    let mut hidden = harness.submit(turn("a3", "a", None, 521, false)).await;
    assert!(poll_once(&mut head).is_pending());
    assert!(poll_once(&mut hidden).is_pending());

    // B needs 560 tokens on the small rank. Only the full 640-token limit admits it.
    let mut fresh = harness.submit(on_small("b1", "b", 460)).await;
    assert_eq!(poll_once(&mut fresh), Poll::Ready(Some(small)));
    assert!(poll_once(&mut head).is_pending());
    assert!(poll_once(&mut hidden).is_pending());
    cancel.cancel();
}

#[tokio::test(start_paused = true)]
async fn two_queued_turns_reserve_resume_room_for_one_session() {
    let (scheduler, cancel, _configs) = scheduler_with_duru(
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
    let mut seed = harness.submit(turn("s0", "s", None, 400, false)).await;
    assert_eq!(poll_once(&mut seed), Poll::Ready(Some(worker())));
    harness.finish_with_context("s0", 400);
    harness.settle().await;
    let mut blocker = harness.submit(turn("b", "blocker", None, 600, false)).await;
    assert_eq!(poll_once(&mut blocker), Poll::Ready(Some(worker())));
    let mut first = harness.submit(turn("s1", "s", None, 400, false)).await;
    let mut second = harness.submit(turn("s2", "s", None, 400, false)).await;
    tokio::time::advance(Duration::from_secs(1)).await;
    // 600 + 420 fits the full capacity, but a feasible resume keeps the 800-token limit.
    let mut fresh = harness.submit(turn("f", "fresh", None, 420, false)).await;
    assert!(poll_once(&mut first).is_pending() && poll_once(&mut fresh).is_pending());

    harness.finish_with_context("b", 600);
    let mut end = harness.submit(turn("end", "blocker", None, 1, true)).await;
    assert_eq!(poll_once(&mut end), Poll::Ready(Some(worker())));
    harness.settle().await;
    assert_eq!(poll_once(&mut first), Poll::Ready(Some(worker())));
    assert!(poll_once(&mut second).is_pending());
    // 400 + 420 fits the worker's 1,024 tokens once the only paused session resumes.
    assert_eq!(poll_once(&mut fresh), Poll::Ready(Some(worker())));
    cancel.cancel();
}
