// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(target_os = "linux")]
#![allow(deprecated)]

use dynamo_kv_router::{
    KvRouterConfig,
    plugins::{
        WorkerCapacity, WorkerInfo,
        experimental::dispatch_gate::DispatchGate,
        host::RouterPluginRegistryHostExt,
        request_classifier::{RequestClassifierContext, TokenHistoryDomain},
    },
    protocols::WorkerWithDpRank,
    scheduling::{
        PolicyProfile, ScheduleMode, ScheduleRequest, SessionContext, config::RouterQueuePolicy,
    },
    test_utils::{SimpleWorkerConfig, TestScheduler, local_test_scheduler, test_schedule_request},
};
use dynamo_router_policies::duru::{
    events::{Event, EventData, monotonic_seconds},
    transport::channel_path,
};
use std::{
    collections::HashMap,
    io::Write,
    os::unix::net::UnixListener,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

struct Feed {
    stop: Arc<AtomicBool>,
    paused: Arc<Mutex<bool>>,
    gate: Option<Arc<dyn DispatchGate>>,
    thread: Option<std::thread::JoinHandle<()>>,
}
impl Drop for Feed {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.thread.take().unwrap().join().unwrap();
    }
}
fn feed(path: &std::path::Path) -> Feed {
    let listener = UnixListener::bind(path).unwrap();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stopped = stop.clone();
    let paused = Arc::new(Mutex::new(false));
    let pause = paused.clone();
    let thread = std::thread::spawn(move || {
        let mut peer = loop {
            if stopped.load(Ordering::Acquire) {
                return;
            }
            match listener.accept() {
                Ok((peer, _)) => break peer,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5))
                }
                Err(e) => panic!("{e}"),
            }
        };
        peer.set_write_timeout(Some(Duration::from_millis(100)))
            .unwrap();
        let mut sequence = 0;
        loop {
            // Holding this lock through the write makes pausing a barrier: no
            // worker timestamp can advance after the test has paused the feed.
            let paused = pause.lock().unwrap();
            let closed = stopped.load(Ordering::Acquire);
            if *paused && sequence > 0 && !closed {
                drop(paused);
                std::thread::sleep(Duration::from_millis(5));
                continue;
            }
            sequence += 1;
            let data = if sequence == 1 {
                EventData::Header { schema: 1 }
            } else if closed {
                EventData::StreamEnd
            } else {
                EventData::Watermark
            };
            let frame = serde_json::to_vec(&Event {
                sequence,
                time: monotonic_seconds(),
                data,
            })
            .unwrap();
            if peer
                .write_all(&(frame.len() as u32).to_be_bytes())
                .and_then(|_| peer.write_all(&frame))
                .is_err()
                || closed
            {
                break;
            }
            drop(paused);
            std::thread::sleep(Duration::from_millis(10));
        }
    });
    Feed {
        stop,
        paused,
        gate: None,
        thread: Some(thread),
    }
}

fn setup() -> (
    Arc<TestScheduler>,
    CancellationToken,
    Feed,
    tempfile::TempDir,
) {
    setup_with_alpha(None)
}

fn setup_with_alpha(
    alpha: Option<f64>,
) -> (
    Arc<TestScheduler>,
    CancellationToken,
    Feed,
    tempfile::TempDir,
) {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    let ledger = dir.path().join("worker");
    let mut feed = feed(&channel_path(dir.path(), &ledger).unwrap());
    let calibration = dir.path().join("calibration.json");
    std::fs::write(&calibration, include_str!("fixtures/duru-calibration.json")).unwrap();
    let policy = dir.path().join("policy.json");
    std::fs::write(&policy, serde_json::to_vec(&serde_json::json!({
        "request_classifier": {"type":"duru", "parameters": {
            "alpha": alpha,
            "accounting": {"ipc_dir":dir.path(), "ledgers":[ledger], "scores":dir.path().join("scores"),
                "calibration":calibration, "runtime_contract":{"model":"test"}, "capacity":1,
                "record_events":dir.path().join("events.jsonl")},
            "thunderagent":{"buffer_per_program":100}
        }}
    })).unwrap()).unwrap();
    let cancel = CancellationToken::new();
    let config = SimpleWorkerConfig {
        max_num_batched_tokens: Some(10000),
        total_kv_blocks: Some(8),
        ..Default::default()
    };
    let (scheduler, configs) = local_test_scheduler(
        HashMap::from([(0, config)]),
        PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs),
        64,
        cancel.clone(),
    );
    std::mem::forget(configs);
    let mut registry = dynamo_router_policies::default_registry();
    dynamo_router_policies::register(&mut registry).unwrap();
    let plugins = registry
        .resolve_plugins(&KvRouterConfig {
            router_policy_config: Some(policy.display().to_string()),
            ..Default::default()
        })
        .unwrap();
    let classifier =
        plugins.request_classifier().unwrap()(RequestClassifierContext::new(64, || {
            vec![WorkerInfo::new(
                WorkerWithDpRank::new(0, 0),
                WorkerCapacity::new(Some(10000), Some(8)),
            )]
        }));
    feed.gate = classifier.dispatch_gate();
    assert!(scheduler.install_request_classifier(classifier, cancel.clone()));
    (scheduler, cancel, feed, dir)
}

struct Turn {
    admitted: oneshot::Receiver<()>,
    finish: oneshot::Sender<()>,
    task: tokio::task::JoinHandle<()>,
}
fn turn(scheduler: Arc<TestScheduler>, id: &str, session: Option<&str>) -> Turn {
    let id = id.to_owned();
    let request = ScheduleRequest {
        session_context: session.map(|s| SessionContext::new(s.into(), None, None, None)),
        ..test_schedule_request(
            ScheduleMode::TrackedWithLifecycle {
                request_id: id.clone(),
            },
            200,
        )
    };
    let mut lifecycle = scheduler.begin_request_lifecycle(&id).unwrap().unwrap();
    lifecycle.set_token_prompt(
        TokenHistoryDomain {
            model: "test".into(),
            ..Default::default()
        },
        &Arc::new(vec![1; 200]),
    );
    let cancel = CancellationToken::new();
    let callback = cancel.clone();
    lifecycle.set_cancel_handler(Arc::new(move || callback.cancel()));
    let (admitted, admission) = oneshot::channel();
    let (finish, finished) = oneshot::channel();
    let task = tokio::spawn(async move {
        let response = tokio::select! {
            biased;
            _=cancel.cancelled()=>{ lifecycle.abort(None); return; },
            response=scheduler.schedule_request_admitted(request)=>response.unwrap(),
        };
        lifecycle.mark_dispatch_started();
        lifecycle.sent(response.response.best_worker);
        let _ = admitted.send(());
        tokio::select! {
            biased;
            _=cancel.cancelled()=>lifecycle.abort(None),
            _=finished=>lifecycle.complete(),
        }
        scheduler.free(&id).await.unwrap();
    });
    Turn {
        admitted: admission,
        finish,
        task,
    }
}

#[tokio::test]
async fn anonymous_requests_reserve_capacity_and_control_cancels_a_held_session() {
    let (scheduler, cancel, feed, _dir) = setup();
    let mut anonymous = turn(scheduler.clone(), "anonymous", None);
    tokio::time::timeout(Duration::from_secs(2), &mut anonymous.admitted)
        .await
        .unwrap()
        .unwrap();
    let mut held = turn(scheduler.clone(), "held", Some("session"));
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut held.admitted)
            .await
            .is_err()
    );
    let final_message = SessionContext::new("session".into(), None, Some(true), None);
    assert!(
        tokio::time::timeout(
            Duration::from_secs(2),
            scheduler.control_session(&final_message)
        )
        .await
        .unwrap()
        .unwrap()
    );
    held.task.await.unwrap();
    assert!(
        held.admitted.await.is_err(),
        "a control message must not dispatch the held turn"
    );
    assert!(
        scheduler.control_session(&final_message).await.unwrap(),
        "final is idempotent"
    );
    let mut next = turn(scheduler.clone(), "next", None);
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut next.admitted)
            .await
            .is_err()
    );
    anonymous.finish.send(()).unwrap();
    anonymous.task.await.unwrap();
    tokio::time::timeout(Duration::from_secs(2), &mut next.admitted)
        .await
        .unwrap()
        .unwrap();
    next.finish.send(()).unwrap();
    next.task.await.unwrap();
    drop(feed);
    cancel.cancel();
}

#[tokio::test]
async fn alpha_releases_a_request_that_exceeds_the_soft_reservation_budget() {
    let (scheduler, cancel, feed, _dir) = setup_with_alpha(Some(0.1));
    let mut first = turn(scheduler.clone(), "first", None);
    tokio::time::timeout(Duration::from_secs(2), &mut first.admitted)
        .await
        .unwrap()
        .unwrap();
    // Each turn reserves 200 input + 100 buffer tokens, against 512 capacity.
    // The first stays live; only the second request's score can admit its reservation.
    let mut second = turn(scheduler.clone(), "second", None);
    tokio::time::timeout(Duration::from_secs(2), &mut second.admitted)
        .await
        .unwrap()
        .unwrap();
    second.finish.send(()).unwrap();
    second.task.await.unwrap();
    first.finish.send(()).unwrap();
    first.task.await.unwrap();
    drop(feed);
    cancel.cancel();
}

#[tokio::test]
async fn normal_admission_does_not_wait_for_its_arrival_watermark_but_alpha_does() {
    let (scheduler, cancel, feed, _dir) = setup_with_alpha(Some(0.1));
    let gate = feed.gate.as_ref().unwrap();
    tokio::time::timeout(Duration::from_secs(2), async {
        while gate.queue_snapshot().unwrap().generation() == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    *feed.paused.lock().unwrap() = true;

    // A valid snapshot exists, but the stopped worker watermark predates both
    // arrivals. Neither request can appear in accounting until we resume it.
    let mut first = turn(scheduler.clone(), "before-watermark", None);
    tokio::time::timeout(Duration::from_secs(1), &mut first.admitted)
        .await
        .expect("a request that fits must not wait for its score row")
        .unwrap();

    // 300 + 300 exceeds the worker's 512-token reservation budget. Even with
    // alpha enabled, the missing request score must not authorize an exception.
    let mut second = turn(scheduler.clone(), "needs-alpha", None);
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut second.admitted)
            .await
            .is_err()
    );
    *feed.paused.lock().unwrap() = false;
    tokio::time::timeout(Duration::from_secs(2), &mut second.admitted)
        .await
        .unwrap()
        .unwrap();
    second.finish.send(()).unwrap();
    second.task.await.unwrap();
    first.finish.send(()).unwrap();
    first.task.await.unwrap();
    drop(feed);
    cancel.cancel();
}

#[tokio::test(flavor = "current_thread")]
async fn followup_uses_returned_tokens_before_prior_terminal_callback() {
    let (scheduler, cancel, feed, dir) = setup();
    let request = |id: &str, session: &str, tokens| ScheduleRequest {
        session_context: Some(SessionContext::new(session.into(), None, None, None)),
        ..test_schedule_request(
            ScheduleMode::TrackedWithLifecycle {
                request_id: id.into(),
            },
            tokens,
        )
    };
    let select = |req| {
        tokio::time::timeout(
            Duration::from_secs(3),
            scheduler.schedule_request_admitted(req),
        )
    };
    let base = TokenHistoryDomain {
        model: "test".into(),
        ..Default::default()
    };
    let mut first = scheduler.begin_request_lifecycle("a").unwrap().unwrap();
    first.set_token_prompt(base.clone(), &Arc::new(vec![10, 20]));
    let selected = select(request("a", "agent", 2)).await.unwrap().unwrap();
    first.sent(selected.response.best_worker);
    first.responding();
    first.observe_output_token_ids(&[30, 40]);
    first.complete();

    // Current-thread executor: classify a different ID without yielding to A's
    // queued callback. B extends the actual returned tokens into a new turn.
    let mut next = scheduler.begin_request_lifecycle("b").unwrap().unwrap();
    next.set_token_prompt(base.clone(), &Arc::new(vec![10, 20, 30, 40, 50]));
    let selected = select(request("b", "agent", 5)).await.unwrap().unwrap();
    next.sent(selected.response.best_worker);
    next.complete();
    scheduler.free("a").await.unwrap();
    scheduler.free("b").await.unwrap();
    for (id, session, domain) in [
        ("sibling", "other-agent", base.clone()),
        (
            "salted",
            "agent",
            TokenHistoryDomain {
                cache_namespace: Some("tenant".into()),
                ..base.clone()
            },
        ),
        (
            "adapter",
            "agent",
            TokenHistoryDomain {
                lora_name: Some("adapter".into()),
                ..base.clone()
            },
        ),
    ] {
        let mut isolated = scheduler.begin_request_lifecycle(id).unwrap().unwrap();
        isolated.set_token_prompt(domain, &Arc::new(vec![10, 20, 30, 40, 50]));
        let selected = select(request(id, session, 5)).await.unwrap().unwrap();
        isolated.sent(selected.response.best_worker);
        isolated.complete();
        scheduler.free(id).await.unwrap();
    }
    // Advance only the routing clock. The accounting feed keeps its real clock.
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(29 * 60)).await;
    tokio::time::resume();
    let mut child = scheduler.begin_request_lifecycle("child").unwrap().unwrap();
    child.set_token_prompt(base.clone(), &Arc::new(vec![10, 20]));
    let mut child_request = request("child", "child-agent", 2);
    child_request.session_context = Some(SessionContext::new(
        "child-agent".into(),
        Some("agent".into()),
        None,
        None,
    ));
    let selected = select(child_request).await.unwrap().unwrap();
    child.sent(selected.response.best_worker);
    child.observe_output_token_ids(&[30]);
    child.complete();
    scheduler.free("child").await.unwrap();
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(60)).await;
    tokio::time::resume();
    for (id, tokens) in [
        ("cold", vec![10, 20, 30, 40]),
        ("rewarmed", vec![10, 20, 30, 40, 99]),
    ] {
        let mut call = scheduler.begin_request_lifecycle(id).unwrap().unwrap();
        let len = tokens.len();
        call.set_token_prompt(base.clone(), &Arc::new(tokens));
        let selected = select(request(id, "agent", len)).await.unwrap().unwrap();
        call.sent(selected.response.best_worker);
        call.observe_output_token_ids(&[99]);
        call.complete();
        scheduler.free(id).await.unwrap();
    }
    drop((first, next, child, scheduler, feed));
    cancel.cancel();

    let events = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            if let Ok(contents) = std::fs::read_to_string(dir.path().join("events.jsonl"))
                && contents
                    .lines()
                    .last()
                    .is_some_and(|s| s.contains("stream_end") && s.contains("complete"))
            {
                break contents;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    let ingress: Vec<Event> = events
        .lines()
        .filter_map(|s| {
            let row: serde_json::Value = serde_json::from_str(s).unwrap();
            (row["source"] == 0).then(|| serde_json::from_value(row["event"].clone()).unwrap())
        })
        .collect();
    for id in ["sibling", "salted", "adapter"] {
        assert!(ingress.iter().any(|event| matches!(&event.data,
            EventData::RequestArrived { request_id, standalone_cached_tokens: 0, .. } if request_id == id
        )), "different logical cache domains must be cold");
    }
    for (id, cached) in [("cold", 0), ("rewarmed", 5)] {
        assert!(
            ingress.iter().any(|event| matches!(&event.data,
                EventData::RequestArrived { request_id, standalone_cached_tokens, .. }
                    if request_id == id && *standalone_cached_tokens == cached
            )),
            "unexpected isolated prefix after idle gap for {id}"
        );
    }
    let b = ingress.iter().position(|event| matches!(&event.data,
        EventData::RequestArrived {request_id, standalone_cached_tokens: 4, ..} if request_id == "b"
    )).expect("B must match all four prompt and output tokens");
    let a = ingress
        .iter()
        .position(|event| {
            matches!(&event.data,
                EventData::RequestCompleted {request_id} if request_id == "a"
            )
        })
        .unwrap();
    assert!(ingress[..a].iter().any(|event| matches!(
        &event.data, EventData::OutputProgress { request_id, output_tokens: 2 } if request_id == "a"
    )), "A's final returned-token count must precede its terminal journal event");
    assert!(
        b < a,
        "test must classify B before delivering A's terminal event"
    );
}
