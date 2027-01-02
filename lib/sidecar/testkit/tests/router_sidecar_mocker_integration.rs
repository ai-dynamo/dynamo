// SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::{Duration, Instant};

use dynamo_backend_common::{BackendError, DisaggregationMode, FinishReason, LLMEngine};
use dynamo_discovery::ModelManager;
use dynamo_frontend_protocols::worker::preprocessor::RoutingHints;
use dynamo_model_card::model_card::TokenizerKind;
use dynamo_router_host::PrefillRouter;
use dynamo_router_host::session_affinity::SessionAffinityMode;
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_runtime::pipeline::{AsyncEngine, AsyncEngineContextProvider, Operator, RouterMode};
use dynamo_sidecar_testkit::{
    assert::{failure, terminal},
    bounded,
    control::{
        Controller, Event, OpenAction, RequestHandle, RequestPlan, StreamAction, StreamFault,
        StreamPoint,
    },
};
use dynamo_state_sync::load::LoadThresholdHandle;
use futures::StreamExt;
use serde_json::{Value, json};

#[path = "support/process.rs"]
mod process;
#[allow(dead_code)]
mod support;

use process::{Environment, Frontend, Gate, outputs};
use support::{
    DiscoveryFixture, FixtureConfig, HandoffFixture, ProcessFixture, Rejection, SidecarFixture,
    lpx, sglang, vllm,
};

async fn healthy<F: ProcessFixture>(
    env: &Environment,
    router: &crate::process::Router,
    control: &Controller<F::Protocol>,
    id: &str,
) -> RequestHandle<F::Protocol> {
    healthy_with_model::<F>(env, router, control, id, &env.model).await
}

async fn healthy_with_model<F: ProcessFixture>(
    env: &Environment,
    router: &crate::process::Router,
    control: &Controller<F::Protocol>,
    id: &str,
    model: &str,
) -> RequestHandle<F::Protocol> {
    bounded("router fault recovery", async {
        while router.selectable_worker_ids().is_err() {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await;
    let handle = control.request(id, RequestPlan::default());
    let mut request = env.request(id, 3);
    request.model = model.into();
    F::configure_request(&mut request);
    let expected = request.content().clone();
    let stream = bounded("Dynamo request ingress", router.generate(request))
        .await
        .unwrap();
    let result = outputs(stream).await;
    assert_eq!(handle.tokens().len(), 3);
    F::assert_stream(&handle, &expected, &result);
    terminal(result, &handle.tokens(), 4, FinishReason::Length);
    bounded(
        "native healthy request release",
        handle.wait(Event::Dropped),
    )
    .await;
    handle
}

#[tokio::test]
async fn vllm_registration_and_errors_recover_through_worker_ingress() {
    tokio::time::timeout(
        Duration::from_secs(60),
        registration_and_errors_recover_through_worker_ingress::<vllm::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

async fn registration_and_errors_recover_through_worker_ingress<F: ProcessFixture>() {
    let env = Environment::new().await;
    let control = Controller::default();
    let mut peer = F::start(
        control.clone(),
        FixtureConfig {
            model: env.model.clone(),
            ..Default::default()
        },
    )
    .await;
    let mut child = env.spawn::<F>(&peer.endpoint(), DisaggregationMode::Aggregated, 5);
    let router = env.ready("backend").await;
    let cards = env.cards().await;
    assert_eq!(cards.len(), 1);
    let card = &cards[0];
    assert_eq!(card.name(), env.model);
    assert_eq!(card.worker_type, Some(WorkerType::Aggregated));
    assert!(card.tokenizer.is_some());
    assert!(card.prompt_formatter.is_some());
    F::assert_registration(card);
    healthy::<F>(&env, &router, &control, "registered").await;

    let rejected = control.request("unsupported", RequestPlan::default());
    let mut request = env.request("unsupported", 3);
    request.sampling_options.n = Some(2);
    let ingress = bounded("unsupported request ingress", router.generate(request)).await;
    let error = match (F::REJECTION, ingress) {
        (Rejection::Returned, Err(error)) => error
            .downcast::<dynamo_backend_common::DynamoError>()
            .unwrap(),
        (Rejection::Returned, Ok(_)) => {
            panic!("unsupported request must fail before a response stream")
        }
        (Rejection::FirstStreamItem, Ok(stream)) => {
            failure(outputs(stream).await, &[], BackendError::InvalidArgument)
        }
        (Rejection::FirstStreamItem, Err(error)) => {
            panic!("unsupported request must be refused inside its response stream: {error}")
        }
    };
    assert!(
        dynamo_runtime::error::match_error_chain(
            &error,
            &[dynamo_backend_common::ErrorType::Backend(
                BackendError::InvalidArgument
            )],
            &[],
        ),
        "{error}"
    );
    assert_eq!(
        error.class(),
        dynamo_backend_common::ErrorType::InvalidRequest,
        "{error}"
    );
    assert!(
        !dynamo_runtime::error::match_error_chain(
            &error,
            &[dynamo_backend_common::ErrorType::CannotConnect],
            &[],
        ),
        "{error}"
    );
    // Checked as soon as the refusal returns, well inside `process::INHIBITED_DURATION`,
    // so a wrongly inhibited worker is still out of rotation here.
    assert!(
        router
            .selectable_worker_ids()
            .is_ok_and(|ids| !ids.is_empty()),
        "a request-validation refusal must not quarantine the worker"
    );
    assert!(!rejected.reached(Event::Received));
    healthy::<F>(&env, &router, &control, "after-unsupported").await;

    for (id, plan, kind) in [
        (
            "open-error",
            RequestPlan {
                open: OpenAction::Fail,
                stream: None,
            },
            BackendError::CannotConnect,
        ),
        (
            "read-error",
            RequestPlan {
                open: OpenAction::Continue,
                stream: Some(StreamFault {
                    at: StreamPoint::TokenResponse(1),
                    action: StreamAction::Fail,
                    pause: false,
                }),
            },
            F::read_error(),
        ),
        (
            "early-eof",
            RequestPlan {
                open: OpenAction::Continue,
                stream: Some(StreamFault {
                    at: StreamPoint::TokenResponse(1),
                    action: StreamAction::Close,
                    pause: false,
                }),
            },
            F::eof_error(),
        ),
    ] {
        let handle = control.request(id, plan);
        match bounded(
            "failed request ingress",
            router.generate(env.request(id, 3)),
        )
        .await
        {
            Ok(stream) => {
                failure(outputs(stream).await, &handle.tokens(), kind);
            }
            Err(error) => {
                assert!(handle.tokens().is_empty());
                assert!(
                    dynamo_runtime::error::match_error_chain(
                        error.as_ref(),
                        &[dynamo_backend_common::ErrorType::Backend(kind)],
                        &[],
                    ),
                    "{error}"
                );
            }
        }
        bounded("failed native request release", handle.wait(Event::Dropped)).await;
        healthy::<F>(&env, &router, &control, &format!("after-{id}")).await;
    }
    child.shutdown().await;
    env.withdrawn("backend", &router).await;
    peer.shutdown().await;
}

fn sse_events(body: &str) -> impl Iterator<Item = Value> + '_ {
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str(data).ok())
}

async fn native_errors_reach_http_and_recover<F: ProcessFixture>() {
    let env = Environment::new().await;
    let control = Controller::default();
    let mut peer = F::start(
        control.clone(),
        FixtureConfig {
            model: env.model.clone(),
            ..Default::default()
        },
    )
    .await;
    let mut child = env.spawn::<F>(&peer.endpoint(), DisaggregationMode::Aggregated, 5);
    let router = env.ready("backend").await;
    let frontend = Frontend::start(&env).await;
    for is_streaming in [false, true] {
        let handle = control.next_request(if is_streaming {
            RequestPlan {
                stream: Some(StreamFault {
                    at: StreamPoint::TokenResponse(1),
                    action: StreamAction::Fail,
                    pause: true,
                }),
                ..Default::default()
            }
        } else {
            RequestPlan {
                open: OpenAction::Reject,
                ..Default::default()
            }
        });
        let mut response = bounded(
            "HTTP native failure response",
            frontend.generate(&env.model, is_streaming).send(),
        )
        .await
        .unwrap();
        if is_streaming {
            assert_eq!(response.status(), reqwest::StatusCode::OK);
            let mut body = String::new();
            bounded("HTTP client receives native token before failure", async {
                loop {
                    let chunk = response.chunk().await.unwrap().expect("token chunk");
                    body.push_str(&String::from_utf8_lossy(&chunk));
                    if sse_events(&body).any(|event| {
                        event["nvext"]["completion_token_ids"]
                            .as_array()
                            .is_some_and(|tokens| !tokens.is_empty())
                    }) {
                        break;
                    }
                }
            })
            .await;
            bounded("native failure checkpoint", handle.wait(Event::Checkpoint)).await;
            assert_eq!(handle.tokens().len(), 1);
            handle.release();
            body.push_str(
                &bounded("HTTP failed stream body", response.text())
                    .await
                    .unwrap(),
            );
            let events: Vec<_> = sse_events(&body).collect();
            let errors: Vec<_> = events
                .iter()
                .filter_map(|event| event.get("error"))
                .collect();
            assert_eq!(errors.len(), 1, "{body}");
            assert_eq!(errors[0]["code"], 503, "{body}");
            assert!(!body.contains("injected read failure"), "{body}");
            assert!(body.trim_end().ends_with("data: [DONE]"), "{body}");
            assert!(
                events
                    .iter()
                    .all(
                        |event| event["choices"].as_array().is_none_or(|choices| choices
                            .iter()
                            .all(|choice| choice["finish_reason"].is_null()))
                    ),
                "failed stream reported a successful finish: {body}"
            );
        } else {
            assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
            let body: Value = response.json().await.unwrap();
            assert_eq!(body["code"], 400, "{body}");
            assert_eq!(body["message"], "Invalid request", "{body}");
            assert!(
                handle.reached(Event::Received),
                "frontend rejected before native RPC"
            );
        }
        bounded(
            "failed native request released",
            handle.wait(Event::Dropped),
        )
        .await;
        peer.scheduler_idle().await;

        let recovered = control.next_request(RequestPlan::default());
        let response = tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                let response = bounded(
                    "HTTP recovery response",
                    frontend.generate(&env.model, false).send(),
                )
                .await
                .unwrap();
                if !is_streaming
                    || !F::QUARANTINES_ON_READ_ERROR
                    || response.status() == reqwest::StatusCode::OK
                {
                    break response;
                }
                // A quarantined worker returns after the router reconciles discovery.
                assert_eq!(response.status(), reqwest::StatusCode::SERVICE_UNAVAILABLE);
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        })
        .await
        .expect("HTTP recovery exceeded its deadline");
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        let body: Value = response.json().await.unwrap();
        assert_eq!(body["choices"][0]["finish_reason"], "length", "{body}");
        assert_eq!(body["usage"]["completion_tokens"], 3, "{body}");
        assert_eq!(recovered.tokens().len(), 3);
        bounded(
            "HTTP recovery request released",
            recovered.wait(Event::Dropped),
        )
        .await;
        peer.scheduler_idle().await;
    }
    frontend.shutdown().await;
    child.shutdown().await;
    env.withdrawn("backend", &router).await;
    peer.shutdown().await;
}

#[tokio::test]
async fn vllm_native_errors_reach_http_and_recover() {
    tokio::time::timeout(
        Duration::from_secs(60),
        native_errors_reach_http_and_recover::<vllm::Fixture>(),
    )
    .await
    .expect("HTTP error scenario exceeded its overall deadline");
}

#[tokio::test]
async fn sglang_native_errors_reach_http_and_recover() {
    tokio::time::timeout(
        Duration::from_secs(60),
        native_errors_reach_http_and_recover::<sglang::Fixture>(),
    )
    .await
    .expect("HTTP error scenario exceeded its overall deadline");
}

#[tokio::test]
async fn vllm_delayed_startup_publishes_only_after_native_readiness() {
    tokio::time::timeout(
        Duration::from_secs(60),
        delayed_startup_publishes_only_after_native_readiness::<vllm::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

async fn delayed_startup_publishes_only_after_native_readiness<F: ProcessFixture>() {
    let env = Environment::new().await;
    let control = Controller::default();
    let mut peer = F::start(
        control.clone(),
        FixtureConfig {
            model: env.model.clone(),
            ..Default::default()
        },
    )
    .await;
    let mut gate = Gate::new(&peer.endpoint()).await;
    let mut child = env.spawn_env::<F>(&gate.endpoint, DisaggregationMode::Aggregated, 5);
    gate.accepted().await;
    assert!(env.cards().await.is_empty());
    assert!(env.registrations("backend").await.is_empty());
    gate.release();
    let router = env.ready("backend").await;
    healthy::<F>(&env, &router, &control, "after-delayed-start").await;
    child.shutdown().await;
    env.withdrawn("backend", &router).await;
    gate.shutdown().await;
    peer.shutdown().await;
}

#[tokio::test]
async fn vllm_failed_and_interrupted_startup_leave_no_registration() {
    tokio::time::timeout(
        Duration::from_secs(60),
        failed_and_interrupted_startup_leave_no_registration::<vllm::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

async fn failed_and_interrupted_startup_leave_no_registration<F: ProcessFixture>() {
    let env = Environment::new().await;
    // Reserve the unavailable endpoint so another parallel mock cannot acquire it.
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let endpoint = format!("http://{}", socket.local_addr().unwrap());
    let mut child = env.spawn::<F>(&endpoint, DisaggregationMode::Aggregated, 1);
    assert!(!child.exit().await.success(), "{}", child.logs());
    assert!(env.cards().await.is_empty());
    assert!(env.registrations("backend").await.is_empty());
    drop(socket);
    for is_interrupted in [false, true] {
        let env = Environment::new().await;
        let mut gate = Gate::new("http://127.0.0.1:1").await;
        let deadline = if is_interrupted { 30 } else { 1 };
        let mut child = env.spawn::<F>(&gate.endpoint, DisaggregationMode::Aggregated, deadline);
        gate.accepted().await;
        if is_interrupted {
            child.signal(libc::SIGTERM);
        }
        let status = child.exit().await;
        if is_interrupted {
            assert!(
                status.success(),
                "interrupted startup did not shut down cleanly\n{}",
                child.logs()
            );
        } else {
            assert!(
                !status.success(),
                "startup unexpectedly succeeded\n{}",
                child.logs()
            );
        }
        assert!(env.cards().await.is_empty());
        assert!(env.registrations("backend").await.is_empty());
        gate.shutdown().await;
    }
}

fn hold_after_token() -> RequestPlan {
    RequestPlan {
        open: OpenAction::Continue,
        stream: Some(StreamFault {
            at: StreamPoint::TokenResponse(1),
            action: StreamAction::Continue,
            pause: true,
        }),
    }
}

#[tokio::test]
async fn vllm_worker_cancel_and_consumer_drop_release_only_the_target() {
    tokio::time::timeout(
        Duration::from_secs(60),
        worker_cancel_and_consumer_drop_release_only_the_target::<vllm::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

async fn worker_cancel_and_consumer_drop_release_only_the_target<F: ProcessFixture>() {
    let env = Environment::new().await;
    let control = Controller::default();
    let mut peer = F::start(
        control.clone(),
        FixtureConfig {
            model: env.model.clone(),
            speedup_ratio: 0.1,
            ..Default::default()
        },
    )
    .await;
    let mut child = env.spawn::<F>(&peer.endpoint(), DisaggregationMode::Aggregated, 5);
    let router = env.ready("backend").await;

    for (id, explicit, waiting_headers) in [
        ("cancel-open", true, true),
        ("cancel-stream", true, false),
        ("drop-stream", false, false),
    ] {
        let plan = if waiting_headers {
            RequestPlan {
                open: OpenAction::Hold,
                stream: None,
            }
        } else {
            hold_after_token()
        };
        let target = control.request(id, plan);
        let request = env.request(id, 10_000);
        let context = request.context();
        let generation = router.generate(request);
        tokio::pin!(generation);
        let mut stream = bounded("target request ingress", async {
            tokio::select! {
                result = &mut generation => Some(result.unwrap()),
                _ = target.wait(Event::Received) => None,
            }
        })
        .await;
        bounded("target native acceptance", target.wait(Event::Received)).await;
        if !waiting_headers {
            if stream.is_none() {
                stream = Some(
                    bounded("target response headers", &mut generation)
                        .await
                        .unwrap(),
                );
            }
            let first = bounded("target first token", stream.as_mut().unwrap().next())
                .await
                .unwrap()
                .into_data()
                .unwrap()
                .unwrap();
            assert_eq!(first.token_ids.len(), 1);
            bounded("target stream checkpoint", target.wait(Event::Checkpoint)).await;
            peer.scheduler_active().await;
        }
        let other_id = format!("other-{id}");
        let other = control.request(&other_id, hold_after_token());
        let mut other_stream = router.generate(env.request(&other_id, 3)).await.unwrap();
        let other_first = bounded("independent first token", other_stream.next())
            .await
            .unwrap()
            .into_data()
            .unwrap()
            .unwrap();
        bounded(
            "independent stream checkpoint",
            other.wait(Event::Checkpoint),
        )
        .await;
        if explicit {
            context.stop_generating();
            let cancelled = if let Some(stream) = stream {
                outputs(stream).await
            } else {
                let stream = bounded("cancel pending response headers", &mut generation)
                    .await
                    .unwrap();
                outputs(stream).await
            };
            assert!(
                cancelled
                    .iter()
                    .filter_map(|output| output.as_ref().ok())
                    .all(|output| !matches!(
                        output.finish_reason,
                        Some(FinishReason::Stop | FinishReason::Length)
                    ))
            );
        } else {
            assert!(
                !context.is_stopped(),
                "consumer drop must not call explicit cancellation"
            );
            drop(stream);
        }
        bounded("target remote release", target.wait(Event::Dropped)).await;
        assert!(!other.reached(Event::Dropped));
        assert_eq!(other.tokens().len(), 1);
        other.release();
        let mut other_outputs = vec![Ok(other_first)];
        other_outputs.extend(outputs(other_stream).await);
        terminal(other_outputs, &other.tokens(), 4, FinishReason::Length);
        peer.scheduler_idle().await;
        healthy::<F>(&env, &router, &control, &format!("recovery-{id}")).await;
    }
    child.shutdown().await;
    env.withdrawn("backend", &router).await;
    peer.shutdown().await;
}

#[tokio::test]
async fn vllm_sigterm_withdraws_worker_and_releases_active_native_request() {
    tokio::time::timeout(
        Duration::from_secs(60),
        sigterm_withdraws_worker_and_releases_active_native_request::<vllm::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

async fn sigterm_withdraws_worker_and_releases_active_native_request<F: ProcessFixture>() {
    let env = Environment::new().await;
    let control = Controller::default();
    let mut peer = F::start(
        control.clone(),
        FixtureConfig {
            model: env.model.clone(),
            speedup_ratio: 0.1,
            ..Default::default()
        },
    )
    .await;
    let mut child = env.spawn_with_grace::<F>(&peer.endpoint(), DisaggregationMode::Aggregated, 1);
    let router = env.ready("backend").await;
    let handle = control.request("shutdown-active", hold_after_token());
    let mut stream = router
        .generate(env.request("shutdown-active", 10_000))
        .await
        .unwrap();
    bounded("shutdown first token", stream.next())
        .await
        .unwrap()
        .into_data()
        .unwrap()
        .unwrap();
    bounded("shutdown native checkpoint", handle.wait(Event::Checkpoint)).await;
    peer.scheduler_active().await;
    child.signal(libc::SIGTERM);
    env.withdrawn("backend", &router).await;
    assert!(child.is_running(), "withdrawal must precede process exit");
    assert!(
        !handle.reached(Event::Dropped),
        "withdrawal must precede engine cleanup"
    );
    peer.scheduler_active().await;
    let tail = outputs(stream).await;
    assert!(
        tail.iter()
            .filter_map(|item| item.as_ref().ok())
            .all(|item| !matches!(
                item.finish_reason,
                Some(FinishReason::Stop | FinishReason::Length)
            ))
    );
    bounded("shutdown remote release", handle.wait(Event::Dropped)).await;
    peer.scheduler_idle().await;
    assert!(child.exit().await.success(), "{}", child.logs());
    let independent = peer.engine().await;
    independent.start(0).await.unwrap();
    independent.cleanup().await.unwrap();
    peer.shutdown().await;
}

#[derive(Clone, Copy)]
enum WorkerFault {
    /// The native engine goes away mid-stream; the sidecar stays up.
    EngineFailure,
    /// The native engine goes away before its first token, while the sidecar
    /// still waits for the stream to open.
    EngineFailureBeforeFirstToken,
    /// The sidecar drains on SIGTERM and ends what is left after its grace period.
    GracefulShutdown,
}

/// A request in flight on a faulted worker finishes on the other worker, with
/// the tokens it already streamed kept, as the frontend's migration does for
/// in-process workers.
async fn faulted_request_migrates<F: ProcessFixture>(fault: WorkerFault) {
    const MAX_TOKENS: usize = 8;
    let env = Environment::new().await;
    let controls = [Controller::default(), Controller::default()];
    let mut peers = Vec::new();
    for control in &controls {
        let config = FixtureConfig {
            model: env.model.clone(),
            ..Default::default()
        };
        peers.push(F::start(control.clone(), config).await);
    }
    let mut children: Vec<_> = peers
        .iter()
        .map(|peer| env.spawn_with_grace::<F>(&peer.endpoint(), DisaggregationMode::Aggregated, 1))
        .collect();
    let router = env.ready("backend").await;
    bounded("both workers selectable", async {
        while router.selectable_worker_ids().map_or(0, |ids| ids.len()) < 2 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    let frontend = Frontend::start_with_migration(&env, 3).await;

    // Either worker may take the request; whichever does holds it.
    let (plan, held) = match fault {
        WorkerFault::EngineFailureBeforeFirstToken => (
            RequestPlan {
                open: OpenAction::Hold,
                ..Default::default()
            },
            Event::Received,
        ),
        _ => (hold_after_token(), Event::Checkpoint),
    };
    let handles = controls
        .each_ref()
        .map(|control| control.next_request(plan));
    let response = tokio::spawn(
        frontend
            .generate_tokens(&env.model, true, MAX_TOKENS as u32)
            .send(),
    );
    let serving = bounded("a worker holds the request", async {
        tokio::select! {
            _ = handles[0].wait(held) => 0,
            _ = handles[1].wait(held) => 1,
        }
    })
    .await;
    let other = 1 - serving;
    // The migrated request must not pause on the surviving worker.
    handles[other].release();
    match fault {
        WorkerFault::EngineFailure | WorkerFault::EngineFailureBeforeFirstToken => {
            peers[serving].shutdown().await
        }
        WorkerFault::GracefulShutdown => children[serving].signal(libc::SIGTERM),
    }

    let response = bounded("HTTP response", response).await.unwrap().unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    let body = bounded("migrated stream body", response.text())
        .await
        .unwrap();
    let events: Vec<_> = sse_events(&body).collect();
    assert!(
        events.iter().all(|event| event.get("error").is_none()),
        "{body}"
    );
    let tokens: usize = events
        .iter()
        .filter_map(|event| event["nvext"]["completion_token_ids"].as_array())
        .map(Vec::len)
        .sum();
    assert_eq!(tokens, MAX_TOKENS, "{body}");
    assert!(
        events
            .iter()
            .any(|event| event["choices"][0]["finish_reason"] == "length"),
        "{body}"
    );
    assert!(
        handles[other].reached(Event::Received),
        "the request must continue on the other worker"
    );

    frontend.shutdown().await;
    for (index, child) in children.iter_mut().enumerate() {
        if index != serving {
            child.shutdown().await;
        } else if matches!(fault, WorkerFault::GracefulShutdown) {
            assert!(child.exit().await.success(), "{}", child.logs());
        } else {
            // Its engine is gone, so it cannot drain cleanly.
            child.signal(libc::SIGKILL);
            child.exit().await;
        }
    }
    for (index, peer) in peers.iter_mut().enumerate() {
        if index != serving || matches!(fault, WorkerFault::GracefulShutdown) {
            peer.shutdown().await;
        }
    }
}

macro_rules! migration_tests {
    ($backend:ident, $fixture:ty) => {
        mod $backend {
            use super::*;

            #[tokio::test]
            async fn engine_failure_migrates_the_request() {
                migration_scenario::<$fixture>(WorkerFault::EngineFailure).await;
            }

            #[tokio::test]
            async fn engine_failure_before_first_token_migrates_the_request() {
                migration_scenario::<$fixture>(WorkerFault::EngineFailureBeforeFirstToken).await;
            }

            #[tokio::test]
            async fn graceful_shutdown_migrates_the_request() {
                migration_scenario::<$fixture>(WorkerFault::GracefulShutdown).await;
            }
        }
    };
}

/// Each scenario runs two sidecar processes that watch file discovery. Running
/// them one at a time keeps the suite under the per-user inotify instance
/// limit (128 by default).
static MIGRATION_SCENARIO: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

async fn migration_scenario<F: ProcessFixture>(fault: WorkerFault) {
    let _serial = MIGRATION_SCENARIO.lock().await;
    tokio::time::timeout(
        Duration::from_secs(60),
        faulted_request_migrates::<F>(fault),
    )
    .await
    .expect("migration scenario exceeded its overall deadline");
}

migration_tests!(vllm_migration, vllm::Fixture);
migration_tests!(sglang_migration, sglang::Fixture);
migration_tests!(trtllm_migration, support::trtllm::Fixture);
migration_tests!(lpx_migration, lpx::Fixture);

/// Load that stays unavailable past the LPX sidecar's 30 s staleness limit
/// withdraws the worker, and the sidecar then exits with an error.
async fn load_loss_withdraws_worker_and_fails_the_process() {
    let env = Environment::new().await;
    let mut peer = lpx::Fixture::start(
        Controller::default(),
        FixtureConfig {
            model: env.model.clone(),
            ..Default::default()
        },
    )
    .await;
    // The grace keeps the withdrawn process up while the test observes it.
    let mut child =
        env.spawn_with_grace::<lpx::Fixture>(&peer.endpoint(), DisaggregationMode::Aggregated, 5);
    let router = env.ready("backend").await;
    // Valid load first, so the limit must count from the last valid answer
    // rather than from the sidecar's start.
    let warmed_up = Instant::now() + Duration::from_secs(5);
    bounded("GetLoad answered after warm-up", async {
        while peer.load_served_at().is_none_or(|at| at < warmed_up) {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    peer.lose_load();
    tokio::time::timeout(Duration::from_secs(40), async {
        while !env.registrations("backend").await.is_empty() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("load loss did not withdraw the worker\n{}", child.logs()));
    let withdrawn_after = peer
        .load_served_at()
        .expect("GetLoad served load before the loss")
        .elapsed();
    assert!(
        withdrawn_after >= Duration::from_secs(29),
        "withdrawn {withdrawn_after:?} after the last load, before the 30 s limit"
    );
    env.withdrawn("backend", &router).await;
    assert!(child.is_running(), "withdrawal must precede process exit");
    assert!(!child.exit().await.success(), "{}", child.logs());
    assert!(
        child
            .logs()
            .contains("Routing load remained unavailable for 30 seconds"),
        "{}",
        child.logs()
    );
    peer.shutdown().await;
}

#[tokio::test]
async fn vllm_engine_loss_withdraws_worker_and_fails_the_process() {
    tokio::time::timeout(
        Duration::from_secs(60),
        engine_loss_withdraws_worker_and_fails_the_process(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

/// A vLLM engine lost after startup withdraws the worker, and the sidecar then
/// exits with an error.
async fn engine_loss_withdraws_worker_and_fails_the_process() {
    let env = Environment::new().await;
    let mut peer = vllm::Fixture::start(
        Controller::default(),
        FixtureConfig {
            model: env.model.clone(),
            ..Default::default()
        },
    )
    .await;
    // The grace keeps the withdrawn process up while the test observes it.
    let mut child =
        env.spawn_with_grace::<vllm::Fixture>(&peer.endpoint(), DisaggregationMode::Aggregated, 5);
    let router = env.ready("backend").await;
    peer.shutdown().await;
    tokio::time::timeout(Duration::from_secs(20), async {
        while !env.registrations("backend").await.is_empty() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("engine loss did not withdraw the worker\n{}", child.logs()));
    env.withdrawn("backend", &router).await;
    assert!(child.is_running(), "withdrawal must precede process exit");
    // 1 is the engine-loss error; a forced shutdown (exit 911) would read 143.
    assert_eq!(child.exit().await.code(), Some(1), "{}", child.logs());
    assert!(
        child.logs().contains("vLLM engine lost"),
        "{}",
        child.logs()
    );
}

#[tokio::test]
async fn vllm_withdrawn_readiness_leaves_routing_and_returns() {
    tokio::time::timeout(
        Duration::from_secs(60),
        withdrawn_readiness_leaves_routing_and_returns(
            RouterMode::RoundRobin,
            HowWithdrawn::NotServing,
        ),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn vllm_withdrawn_readiness_leaves_kv_routing_and_returns() {
    tokio::time::timeout(
        Duration::from_secs(60),
        withdrawn_readiness_leaves_routing_and_returns(RouterMode::KV, HowWithdrawn::NotServing),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn vllm_unreadable_readiness_leaves_routing_and_returns() {
    tokio::time::timeout(
        Duration::from_secs(60),
        withdrawn_readiness_leaves_routing_and_returns(
            RouterMode::RoundRobin,
            HowWithdrawn::Unreadable,
        ),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[derive(Clone, Copy, Debug)]
enum HowWithdrawn {
    /// vLLM reports `readiness` NOT_SERVING.
    NotServing,
    /// vLLM's `readiness` service is gone, so the open watch ends and
    /// reopening it fails: the sidecar cannot read readiness, while
    /// vLLM's overall health stays SERVING.
    Unreadable,
}

/// A vLLM engine that withdraws readiness (paused, asleep, or faulted under
/// fault tolerance, for example), or whose readiness service is gone, leaves
/// routing while the sidecar keeps running, and serves again once readiness
/// returns. The model card stays, so the frontend answers 503 for the model
/// meanwhile, not 404.
async fn withdrawn_readiness_leaves_routing_and_returns(
    router_mode: RouterMode,
    how: HowWithdrawn,
) {
    let env = Environment::new().await;
    let control = Controller::default();
    let mut peer = vllm::Fixture::start(
        control.clone(),
        FixtureConfig {
            model: env.model.clone(),
            ..Default::default()
        },
    )
    .await;
    let mut child = env.spawn::<vllm::Fixture>(&peer.endpoint(), DisaggregationMode::Aggregated, 5);
    let router = env.ready("backend").await;
    let frontend = Frontend::start_with_router_mode(&env, router_mode).await;
    healthy::<vllm::Fixture>(&env, &router, &control, "before-withdrawal").await;

    match how {
        HowWithdrawn::NotServing => peer.set_readiness(false).await,
        HowWithdrawn::Unreadable => peer.remove_readiness().await,
    }
    bounded("withdrawn readiness leaves routing", async {
        while !env.registrations("backend").await.is_empty()
            || router.selectable_worker_ids().is_ok()
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    assert_eq!(env.cards().await.len(), 1, "the model card must stay");
    // The frontend follows discovery through its own client, apart from
    // `router`, so for a moment it may still route to the worker, which serves.
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let response = bounded(
                "HTTP request while withdrawn",
                frontend.generate(&env.model, false).send(),
            )
            .await
            .unwrap();
            let status = response.status();
            let body = response.text().await.unwrap();
            match status {
                reqwest::StatusCode::SERVICE_UNAVAILABLE => break,
                reqwest::StatusCode::OK => tokio::time::sleep(Duration::from_millis(50)).await,
                _ => panic!("unexpected status {status} while withdrawn: {body}"),
            }
        }
    })
    .await
    .expect("the frontend never answered 503 while the worker was withdrawn");
    assert!(
        child.is_running(),
        "withdrawn readiness must not stop the sidecar\n{}",
        child.logs()
    );

    peer.set_readiness(true).await;
    healthy::<vllm::Fixture>(&env, &router, &control, "after-readiness").await;
    let response = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let response = bounded(
                "HTTP request after readiness",
                frontend.generate(&env.model, false).send(),
            )
            .await
            .unwrap();
            if response.status() != reqwest::StatusCode::SERVICE_UNAVAILABLE {
                break response;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("the frontend never routed to the returned worker");
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    peer.scheduler_idle().await;
    frontend.shutdown().await;
    child.shutdown().await;
    env.withdrawn("backend", &router).await;
    peer.shutdown().await;
}

#[tokio::test]
async fn vllm_engine_loss_fails_the_process_while_following_readiness() {
    tokio::time::timeout(
        Duration::from_secs(60),
        engine_loss_while_following_readiness(false),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn vllm_engine_loss_after_withdrawn_readiness_fails_the_process() {
    tokio::time::timeout(
        Duration::from_secs(60),
        engine_loss_while_following_readiness(true),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

/// Following readiness leaves engine loss as it was: vLLM's overall health
/// (`""`) reporting NOT_SERVING withdraws the worker and the sidecar exits
/// with 1, also when withdrawn readiness already took it out of routing.
async fn engine_loss_while_following_readiness(withdraw_readiness_first: bool) {
    let env = Environment::new().await;
    let mut peer = vllm::Fixture::start(
        Controller::default(),
        FixtureConfig {
            model: env.model.clone(),
            ..Default::default()
        },
    )
    .await;
    // The grace keeps the withdrawn process up while the test observes it.
    let mut child =
        env.spawn_with_grace::<vllm::Fixture>(&peer.endpoint(), DisaggregationMode::Aggregated, 5);
    let router = env.ready("backend").await;
    if withdraw_readiness_first {
        peer.set_readiness(false).await;
        bounded("withdrawn readiness leaves discovery", async {
            while !env.registrations("backend").await.is_empty() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;
        assert!(child.is_running(), "{}", child.logs());
    }
    peer.set_overall_serving(false).await;
    if !withdraw_readiness_first {
        tokio::time::timeout(Duration::from_secs(20), async {
            while !env.registrations("backend").await.is_empty() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("engine loss did not withdraw the worker\n{}", child.logs()));
        env.withdrawn("backend", &router).await;
        assert!(child.is_running(), "withdrawal must precede process exit");
    }
    // 1 is the engine-loss error; a forced shutdown (exit 911) would read 143.
    assert_eq!(child.exit().await.code(), Some(1), "{}", child.logs());
    assert!(
        child.logs().contains("vLLM engine lost"),
        "{}",
        child.logs()
    );
    env.withdrawn("backend", &router).await;
    peer.shutdown().await;
}

#[tokio::test]
async fn vllm_without_readiness_serves_as_before() {
    tokio::time::timeout(
        Duration::from_secs(60),
        without_readiness_serves_as_before(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

/// vLLM before 0.34.0 has no `readiness` service: the sidecar starts,
/// registers and serves as before, following nothing.
async fn without_readiness_serves_as_before() {
    let env = Environment::new().await;
    let control = Controller::default();
    let mut peer = vllm::Fixture::start(
        control.clone(),
        FixtureConfig {
            model: env.model.clone(),
            ..Default::default()
        },
    )
    .await;
    peer.remove_readiness().await;
    let mut child = env.spawn::<vllm::Fixture>(&peer.endpoint(), DisaggregationMode::Aggregated, 5);
    let router = env.ready("backend").await;
    healthy::<vllm::Fixture>(&env, &router, &control, "without-readiness").await;
    assert!(child.is_running(), "{}", child.logs());
    child.signal(libc::SIGTERM);
    assert!(child.exit().await.success(), "{}", child.logs());
    peer.shutdown().await;
}

#[tokio::test]
async fn vllm_shutdown_while_withdrawn_never_registers_again() {
    tokio::time::timeout(
        Duration::from_secs(60),
        shutdown_while_withdrawn_never_registers_again(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

/// A sidecar that gets SIGTERM while withdrawn readiness holds it out of
/// routing stays out, even when readiness returns during its grace period.
async fn shutdown_while_withdrawn_never_registers_again() {
    let env = Environment::new().await;
    let mut peer = vllm::Fixture::start(
        Controller::default(),
        FixtureConfig {
            model: env.model.clone(),
            ..Default::default()
        },
    )
    .await;
    let mut child =
        env.spawn_with_grace::<vllm::Fixture>(&peer.endpoint(), DisaggregationMode::Aggregated, 5);
    let router = env.ready("backend").await;
    peer.set_readiness(false).await;
    bounded("withdrawn readiness leaves discovery", async {
        while !env.registrations("backend").await.is_empty() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    child.signal(libc::SIGTERM);
    bounded("graceful shutdown begins", async {
        while !child.logs().contains("orchestration") {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    peer.set_readiness(true).await;
    // Readiness is back while the 5 s grace period keeps the sidecar up.
    let watch_until = Instant::now() + Duration::from_millis(1500);
    while Instant::now() < watch_until {
        assert!(
            env.registrations("backend").await.is_empty(),
            "a shutting-down sidecar registered again\n{}",
            child.logs()
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(child.is_running(), "{}", child.logs());
    assert!(child.exit().await.success(), "{}", child.logs());
    env.withdrawn("backend", &router).await;
    peer.shutdown().await;
}

async fn ready(router: &PrefillRouter) {
    bounded("real PrefillRouter availability", async {
        loop {
            if let Ok(reservation) = router
                .reserve_prefill_worker(
                    "ready",
                    &[11, 22, 33, 44],
                    None,
                    None,
                    None,
                    0.0,
                    0,
                    None,
                    None,
                    Default::default(),
                )
                .await
            {
                reservation.release().await.unwrap();
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await;
}

async fn prefill_router_preserves_handoff_failure_and_cancellation<
    P: HandoffFixture<D>,
    D: ProcessFixture,
>() {
    let env = Environment::new().await;
    let prefill_control = Controller::default();
    let decode_control = Controller::default();
    let mut prefill_peer = P::start(
        prefill_control.clone(),
        FixtureConfig {
            model: env.model.clone(),
            disaggregation_mode: DisaggregationMode::Prefill,
            ..Default::default()
        },
    )
    .await;
    let mut decode_peer = D::start(
        decode_control.clone(),
        FixtureConfig {
            model: env.model.clone(),
            disaggregation_mode: DisaggregationMode::Decode,
            ..Default::default()
        },
    )
    .await;
    let mut prefill = env.spawn::<P>(&prefill_peer.endpoint(), DisaggregationMode::Prefill, 5);
    let mut decode = env.spawn::<D>(&decode_peer.endpoint(), DisaggregationMode::Decode, 5);
    let prefill_router = env.ready("prefill").await;
    let decode_router = env.ready("backend").await;
    let cards = env.cards().await;
    assert_eq!(cards.len(), 2);
    for role in [WorkerType::Prefill, WorkerType::Decode] {
        let card = cards
            .iter()
            .find(|card| card.worker_type == Some(role))
            .unwrap();
        assert_eq!(card.name(), env.model);
        assert_eq!(card.kv_cache_block_size, P::KV_BLOCK_SIZE);
        if P::HAS_BOOTSTRAP && role == WorkerType::Prefill {
            let endpoint = card.runtime_config.disaggregated_endpoint.as_ref().unwrap();
            assert!(
                endpoint
                    .bootstrap_host
                    .as_ref()
                    .is_some_and(|host| !host.is_empty())
            );
            assert_eq!(endpoint.bootstrap_port, Some(8998));
        }
    }
    let (activation, activated) = tokio::sync::oneshot::channel();
    let router = PrefillRouter::new(
        activated,
        Arc::new(ModelManager::new()),
        RouterMode::RoundRobin,
        P::KV_BLOCK_SIZE,
        None,
        None,
        None,
        SessionAffinityMode::Hard,
        env.model.clone(),
        env.namespace.clone(),
        LoadThresholdHandle::new(Default::default()),
        env.runtime.primary_token(),
    );
    activation.send(env.endpoint("prefill")).unwrap();
    ready(&router).await;
    let prefill_plan = RequestPlan {
        open: if P::HAS_BOOTSTRAP {
            OpenAction::Hold
        } else {
            OpenAction::Continue
        },
        stream: None,
    };

    for id in ["handoff", "handoff-repeat"] {
        let observed_prefill = prefill_control.request(id, prefill_plan);
        let observed_decode = decode_control.request(id, RequestPlan::default());
        let stream = bounded(
            "prefill/decode handoff",
            router.generate(env.request(id, 3), decode_router.clone()),
        )
        .await
        .unwrap();
        if P::HAS_BOOTSTRAP {
            bounded(
                "prefill native acceptance",
                observed_prefill.wait(Event::Received),
            )
            .await;
            bounded(
                "decode native acceptance",
                observed_decode.wait(Event::Received),
            )
            .await;
            assert!(observed_prefill.tokens().is_empty());
            assert!(!observed_prefill.reached(Event::Dropped));
            observed_prefill.release();
        }
        terminal(
            outputs(stream).await,
            &observed_decode.tokens(),
            4,
            FinishReason::Length,
        );
        P::assert_handoff(&observed_prefill, &observed_decode, id);
    }

    let failed = prefill_control.request(
        "failed-prefill",
        RequestPlan {
            open: OpenAction::Fail,
            stream: None,
        },
    );
    let unsubmitted = decode_control.request("failed-prefill", RequestPlan::default());
    let result = bounded(
        "failed prefill",
        router.generate(env.request("failed-prefill", 3), decode_router.clone()),
    )
    .await;
    if !P::HAS_BOOTSTRAP {
        assert!(
            result.is_err(),
            "failed prefill must not produce a successful handoff"
        );
    }
    match result {
        Err(_) => {}
        Ok(stream) => {
            let response = outputs(stream).await;
            assert!(response.iter().any(Result::is_err));
            assert!(
                response
                    .iter()
                    .filter_map(|item| item.as_ref().ok())
                    .all(|output| {
                        !matches!(
                            output.finish_reason,
                            Some(FinishReason::Stop | FinishReason::Length)
                        )
                    })
            );
        }
    }
    if !P::HAS_BOOTSTRAP {
        assert!(!unsubmitted.reached(Event::Received));
    }
    bounded("failed prefill native release", failed.wait(Event::Dropped)).await;
    ready(&router).await;

    let prefill_observation = prefill_control.request("cancel-handoff", prefill_plan);
    let decode_observation = decode_control.request(
        "cancel-handoff",
        RequestPlan {
            open: OpenAction::Hold,
            stream: None,
        },
    );
    let request = env.request("cancel-handoff", 3);
    let context = request.context();
    let generation = router.generate(request, decode_router.clone());
    tokio::pin!(generation);
    let stream = bounded("decode request accepted during handoff", async {
        tokio::select! {
            result = &mut generation => {
                let stream = result.unwrap();
                decode_observation.wait(Event::Received).await;
                Some(stream)
            }
            _ = decode_observation.wait(Event::Received) => None,
        }
    })
    .await;
    bounded(
        "prefill accepted before handoff cancellation",
        prefill_observation.wait(Event::Received),
    )
    .await;
    context.stop_generating();
    assert!(prefill_observation.reached(Event::Received));
    if P::HAS_BOOTSTRAP {
        assert!(!prefill_observation.reached(Event::Dropped));
        P::assert_handoff(&prefill_observation, &decode_observation, "cancel-handoff");
        prefill_observation.release();
    } else {
        // The prefill has finished, so only the decode leg releases its KV.
        // Nothing reports when the stop reaches the decode worker, so allow it
        // a settle period: a Worker or sidecar that abandoned the pending
        // Generate would drop the held native call well within it.
        assert!(
            tokio::time::timeout(
                Duration::from_millis(500),
                decode_observation.wait(Event::Dropped)
            )
            .await
            .is_err(),
            "the decode leg's Generate must stay open after the client leaves"
        );
    }
    decode_observation.release();
    bounded("handoff cancellation completion", async {
        let stream = match stream {
            Some(stream) => stream,
            None => generation.await.unwrap(),
        };
        assert!(
            outputs(stream)
                .await
                .iter()
                .filter_map(|item| item.as_ref().ok())
                .all(|output| !matches!(
                    output.finish_reason,
                    Some(FinishReason::Stop | FinishReason::Length)
                ))
        );
    })
    .await;
    bounded("prefill release", prefill_observation.wait(Event::Dropped)).await;
    bounded("decode release", decode_observation.wait(Event::Dropped)).await;
    prefill_peer.scheduler_idle().await;
    decode_peer.scheduler_idle().await;
    let p = prefill_control.request("after-handoff-cancel", RequestPlan::default());
    let d = decode_control.request("after-handoff-cancel", RequestPlan::default());
    let stream = router
        .generate(
            env.request("after-handoff-cancel", 3),
            decode_router.clone(),
        )
        .await
        .unwrap();
    terminal(outputs(stream).await, &d.tokens(), 4, FinishReason::Length);
    assert!(p.reached(Event::Received));
    prefill.shutdown().await;
    decode.shutdown().await;
    env.withdrawn("backend", &decode_router).await;
    env.withdrawn("prefill", &prefill_router).await;
    prefill_peer.shutdown().await;
    decode_peer.shutdown().await;
}

#[tokio::test]
async fn vllm_prefill_router_preserves_handoff_failure_and_cancellation() {
    tokio::time::timeout(
        std::time::Duration::from_secs(60),
        prefill_router_preserves_handoff_failure_and_cancellation::<vllm::Fixture, vllm::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn sglang_registration_and_errors_recover_through_worker_ingress() {
    tokio::time::timeout(
        std::time::Duration::from_secs(60),
        registration_and_errors_recover_through_worker_ingress::<support::sglang::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn sglang_delayed_startup_publishes_only_after_native_readiness() {
    tokio::time::timeout(
        std::time::Duration::from_secs(60),
        delayed_startup_publishes_only_after_native_readiness::<support::sglang::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn sglang_failed_and_interrupted_startup_leave_no_registration() {
    tokio::time::timeout(
        std::time::Duration::from_secs(60),
        failed_and_interrupted_startup_leave_no_registration::<support::sglang::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn sglang_worker_cancel_and_consumer_drop_release_only_the_target() {
    tokio::time::timeout(
        std::time::Duration::from_secs(60),
        worker_cancel_and_consumer_drop_release_only_the_target::<support::sglang::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn sglang_sigterm_withdraws_worker_and_releases_active_native_request() {
    tokio::time::timeout(
        std::time::Duration::from_secs(60),
        sigterm_withdraws_worker_and_releases_active_native_request::<support::sglang::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn sglang_prefill_router_preserves_handoff_failure_and_cancellation() {
    tokio::time::timeout(
        std::time::Duration::from_secs(60),
        prefill_router_preserves_handoff_failure_and_cancellation::<
            sglang::Fixture,
            sglang::Fixture,
        >(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn vllm_served_model_alias_is_published() {
    tokio::time::timeout(
        Duration::from_secs(60),
        served_model_alias_is_published::<vllm::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn sglang_served_model_alias_is_published() {
    tokio::time::timeout(
        Duration::from_secs(60),
        served_model_alias_is_published::<sglang::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn sglang_distinct_model_tokenizer_and_alias_are_published() {
    tokio::time::timeout(
        std::time::Duration::from_secs(60),
        distinct_model_tokenizer_and_alias_are_published(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn vllm_health_readiness_precedes_publication() {
    tokio::time::timeout(
        Duration::from_secs(60),
        health_readiness_precedes_publication::<vllm::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn sglang_health_readiness_precedes_publication() {
    tokio::time::timeout(
        std::time::Duration::from_secs(60),
        health_readiness_precedes_publication::<sglang::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn vllm_unhealthy_worker_never_registers() {
    tokio::time::timeout(
        Duration::from_secs(60),
        unhealthy_worker_never_registers::<vllm::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn sglang_unhealthy_worker_never_registers() {
    tokio::time::timeout(
        Duration::from_secs(60),
        unhealthy_worker_never_registers::<sglang::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn sglang_changed_role_never_registers() {
    tokio::time::timeout(
        std::time::Duration::from_secs(60),
        changed_role_never_registers(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn sglang_engine_loss_withdraws_worker_and_fails_the_process() {
    tokio::time::timeout(
        Duration::from_secs(60),
        sglang_engine_loss_withdraws_worker_and_fails_the_process_scenario(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

/// An SGLang engine lost after startup withdraws the worker, and the sidecar
/// then exits with an error.
async fn sglang_engine_loss_withdraws_worker_and_fails_the_process_scenario() {
    let env = Environment::new().await;
    let mut peer = sglang::Fixture::start(
        Controller::default(),
        FixtureConfig {
            model: env.model.clone(),
            ..Default::default()
        },
    )
    .await;
    // The grace keeps the withdrawn process up while the test observes it.
    let mut child = env.spawn_with_grace::<sglang::Fixture>(
        &peer.endpoint(),
        DisaggregationMode::Aggregated,
        5,
    );
    let router = env.ready("backend").await;
    peer.shutdown().await;
    tokio::time::timeout(Duration::from_secs(20), async {
        while !env.registrations("backend").await.is_empty() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("engine loss did not withdraw the worker\n{}", child.logs()));
    env.withdrawn("backend", &router).await;
    assert!(child.is_running(), "withdrawal must precede process exit");
    // 1 is the engine-loss error; a forced shutdown (exit 911) would read 143.
    assert_eq!(child.exit().await.code(), Some(1), "{}", child.logs());
    assert!(
        child.logs().contains("SGLang engine lost"),
        "{}",
        child.logs()
    );
}

async fn served_model_alias_is_published<F: DiscoveryFixture>() {
    let env = Environment::new().await;
    let control = Controller::default();
    let mut peer = F::start(
        control.clone(),
        FixtureConfig {
            model: env.model.clone(),
            ..Default::default()
        },
    )
    .await;
    peer.set_served_model_name("public-alias");
    let mut child = env.spawn::<F>(&peer.endpoint(), DisaggregationMode::Aggregated, 5);
    let router = env.ready("backend").await;
    let cards = env.cards().await;
    assert_eq!(cards.len(), 1);
    let card = &cards[0];
    assert_eq!(card.name(), "public-alias");
    assert_eq!(card.source_path(), env.model);
    assert_eq!(card.worker_type, Some(WorkerType::Aggregated));
    assert!(card.tokenizer.is_some());
    assert!(card.prompt_formatter.is_some());
    F::assert_registration(card);
    healthy_with_model::<F>(&env, &router, &control, "alias-request", "public-alias").await;
    child.shutdown().await;
    env.withdrawn("backend", &router).await;
    peer.shutdown().await;
}

async fn distinct_model_tokenizer_and_alias_are_published() {
    let env = Environment::new().await;
    let tokenizer = std::path::Path::new(&env.model).join("separate-tokenizer");
    std::fs::create_dir(&tokenizer).unwrap();
    for file in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        std::fs::copy(
            std::path::Path::new(&env.model).join(file),
            tokenizer.join(file),
        )
        .unwrap();
    }
    let tokenizer_file = tokenizer.join("tokenizer.json");
    let mut tokenizer_json: Value =
        serde_json::from_str(&std::fs::read_to_string(&tokenizer_file).unwrap()).unwrap();
    tokenizer_json["model"]["vocab"]["separate"] = json!(3);
    std::fs::write(&tokenizer_file, tokenizer_json.to_string()).unwrap();
    let control = Controller::default();
    let mut peer = sglang::Fixture::start(
        control.clone(),
        FixtureConfig {
            model: env.model.clone(),
            ..Default::default()
        },
    )
    .await;
    // SGLang reports the parsers in GetModelInfo and the alias in GetServerInfo.
    let tokenizer_path = tokenizer.to_str().unwrap().to_string();
    peer.override_discovery(
        Some(Box::new(move |info| {
            info.tokenizer_path = tokenizer_path.clone();
            info.tool_call_parser = Some("sglang-native-tools".into());
            info.reasoning_parser = Some("sglang-native-reasoning".into());
        })),
        vec![Box::new(|info| {
            info.served_model_name = "public-alias".into()
        })],
    );
    let mut child =
        env.spawn::<sglang::Fixture>(&peer.endpoint(), DisaggregationMode::Aggregated, 5);
    let router = env.ready("backend").await;
    let cards = env.cards().await;
    assert_eq!(cards.len(), 1);
    let card = &cards[0];
    assert_eq!(card.name(), "public-alias");
    assert_eq!(card.source_path(), tokenizer.to_str().unwrap());
    assert_eq!(card.worker_type, Some(WorkerType::Aggregated));
    assert_eq!(card.kv_cache_block_size, 4);
    assert_eq!(card.effective_context_length(), 32_768);
    assert_eq!(
        card.runtime_config.tool_call_parser.as_deref(),
        Some("sglang-native-tools")
    );
    assert_eq!(
        card.runtime_config.reasoning_parser.as_deref(),
        Some("sglang-native-reasoning")
    );
    let TokenizerKind::HfTokenizerJson(file) = card.tokenizer.as_ref().unwrap() else {
        panic!("expected the discovered tokenizer.json");
    };
    assert!(file.checksum_matches(&tokenizer_file));
    assert!(!file.checksum_matches(std::path::Path::new(&env.model).join("tokenizer.json")));
    assert!(card.prompt_formatter.is_some());
    healthy::<sglang::Fixture>(&env, &router, &control, "distinct-metadata").await;
    child.shutdown().await;
    env.withdrawn("backend", &router).await;
    peer.shutdown().await;
}

async fn health_readiness_precedes_publication<F: DiscoveryFixture>() {
    let env = Environment::new().await;
    let control = Controller::default();
    let mut peer = F::start(
        control.clone(),
        FixtureConfig {
            model: env.model.clone(),
            ..Default::default()
        },
    )
    .await;
    peer.set_health(None);
    let mut child = env.spawn::<F>(&peer.endpoint(), DisaggregationMode::Aggregated, 5);
    peer.health_check_received().await;
    assert!(env.cards().await.is_empty());
    assert!(env.registrations("backend").await.is_empty());
    peer.set_health(Some(true));
    let router = env.ready("backend").await;
    healthy::<F>(&env, &router, &control, "after-health-readiness").await;
    child.shutdown().await;
    env.withdrawn("backend", &router).await;
    peer.shutdown().await;
}

async fn unhealthy_worker_never_registers<F: DiscoveryFixture>() {
    let env = Environment::new().await;
    let mut peer = F::start(
        Controller::default(),
        FixtureConfig {
            model: env.model.clone(),
            ..Default::default()
        },
    )
    .await;
    peer.set_health(Some(false));
    let mut child = env.spawn::<F>(&peer.endpoint(), DisaggregationMode::Aggregated, 1);
    peer.health_check_received().await;
    assert!(!child.exit().await.success(), "{}", child.logs());
    assert!(env.cards().await.is_empty());
    assert!(env.registrations("backend").await.is_empty());
    F::assert_unhealthy_startup(&child.logs());
    peer.shutdown().await;
}

async fn changed_role_never_registers() {
    let env = Environment::new().await;
    let mut peer = sglang::Fixture::start(
        Controller::default(),
        FixtureConfig {
            model: env.model.clone(),
            ..Default::default()
        },
    )
    .await;
    peer.override_discovery(
        None,
        vec![
            Box::new(|_| {}),
            Box::new(|info| info.disaggregation_mode = "prefill".into()),
        ],
    );
    let mut child =
        env.spawn::<sglang::Fixture>(&peer.endpoint(), DisaggregationMode::Aggregated, 1);
    peer.health_check_received().await;
    assert!(!child.exit().await.success(), "{}", child.logs());
    assert!(env.cards().await.is_empty());
    assert!(env.registrations("backend").await.is_empty());
    assert!(
        child.logs().contains("role changed since bootstrap"),
        "{}",
        child.logs()
    );
    peer.shutdown().await;
}

/// Start the listeners of one SGLang node in `mode`.
async fn node(
    env: &Environment,
    control: &Controller<sglang::Adapter>,
    mode: DisaggregationMode,
    node: sglang::NodeConfig,
) -> Vec<sglang::Fixture> {
    sglang::Fixture::start_node(
        control.clone(),
        FixtureConfig {
            model: env.model.clone(),
            disaggregation_mode: mode,
            ..Default::default()
        },
        node,
    )
    .await
}

async fn shutdown_node(node: &mut [sglang::Fixture]) {
    for listener in node {
        listener.shutdown().await;
    }
}

/// Wait until `env` has `count` model cards.
async fn worker_cards(env: &Environment, count: usize) {
    bounded("worker registrations", async {
        loop {
            if env.worker_cards().await.len() == count {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
}

/// A PD deployment: `prefill` nodes and one decode listener, a sidecar child
/// per node, and a real round-robin PrefillRouter.
struct PdDeployment {
    env: Environment,
    prefill_control: Controller<sglang::Adapter>,
    decode_control: Controller<sglang::Adapter>,
    prefill: Vec<Vec<sglang::Fixture>>,
    decode: Vec<sglang::Fixture>,
    children: Vec<crate::process::Process>,
    prefill_router: Arc<crate::process::Router>,
    decode_router: Arc<crate::process::Router>,
    router: Arc<PrefillRouter>,
}

impl PdDeployment {
    async fn start(nodes: Vec<sglang::NodeConfig>) -> Self {
        let env = Environment::new().await;
        let prefill_control = Controller::default();
        let decode_control = Controller::default();
        let mut prefill = Vec::new();
        for config in nodes {
            prefill.push(node(&env, &prefill_control, DisaggregationMode::Prefill, config).await);
        }
        let decode = node(
            &env,
            &decode_control,
            DisaggregationMode::Decode,
            Default::default(),
        )
        .await;
        let mut children: Vec<_> = prefill
            .iter()
            .map(|listeners| {
                env.spawn::<sglang::Fixture>(
                    &listeners[0].endpoint(),
                    DisaggregationMode::Prefill,
                    5,
                )
            })
            .collect();
        children.push(env.spawn::<sglang::Fixture>(
            &decode[0].endpoint(),
            DisaggregationMode::Decode,
            5,
        ));
        let prefill_router = env.ready("prefill").await;
        let decode_router = env.ready("backend").await;
        worker_cards(&env, prefill.len() + 1).await;
        let (activation, activated) = tokio::sync::oneshot::channel();
        let router = PrefillRouter::new(
            activated,
            Arc::new(ModelManager::new()),
            RouterMode::RoundRobin,
            sglang::Fixture::KV_BLOCK_SIZE,
            None,
            None,
            None,
            SessionAffinityMode::Hard,
            env.model.clone(),
            env.namespace.clone(),
            LoadThresholdHandle::new(Default::default()),
            env.runtime.primary_token(),
        );
        activation.send(env.endpoint("prefill")).unwrap();
        Self {
            env,
            prefill_control,
            decode_control,
            prefill,
            decode,
            children,
            prefill_router,
            decode_router,
            router,
        }
    }

    /// The prefill workers by their first rank.
    async fn prefill_workers(&self) -> std::collections::BTreeMap<u32, u64> {
        self.env
            .worker_cards()
            .await
            .into_iter()
            .filter(|(_, card)| card.worker_type == Some(WorkerType::Prefill))
            .map(|(worker_id, card)| (card.runtime_config.data_parallel_start_rank, worker_id))
            .collect()
    }

    /// Hand one request through prefill to decode, and return what each leg
    /// put on the wire. A prefill worker with several DP ranks registers no
    /// bootstrap port, so the router dispatches decode only after the
    /// prefill's first response; the prefill is not held.
    async fn handoff(
        &self,
        id: &str,
        routing: Option<RoutingHints>,
    ) -> (
        dynamo_sglang::proto::GenerateRequest,
        dynamo_sglang::proto::GenerateRequest,
    ) {
        let prefill = self.prefill_control.request(id, RequestPlan::default());
        let decode = self.decode_control.request(id, RequestPlan::default());
        let mut request = self.env.request(id, 3);
        request.routing = routing;
        let stream = bounded(
            "prefill/decode handoff",
            self.router.generate(request, self.decode_router.clone()),
        )
        .await
        .unwrap();
        bounded("prefill native acceptance", prefill.wait(Event::Received)).await;
        bounded("decode native acceptance", decode.wait(Event::Received)).await;
        terminal(
            outputs(stream).await,
            &decode.tokens(),
            4,
            FinishReason::Length,
        );
        (
            prefill.native_request().unwrap(),
            decode.native_request().unwrap(),
        )
    }

    async fn shutdown(mut self) {
        for child in &mut self.children {
            child.shutdown().await;
        }
        self.env.withdrawn("backend", &self.decode_router).await;
        self.env.withdrawn("prefill", &self.prefill_router).await;
        for listeners in &mut self.prefill {
            shutdown_node(listeners).await;
        }
        shutdown_node(&mut self.decode).await;
    }
}

/// `(bootstrap_port, bootstrap_room)` on the wire.
fn port_and_room(wire: &dynamo_sglang::proto::GenerateRequest) -> (i64, i64) {
    use dynamo_sglang::proto as pb;
    let one = |value: Option<&pb::OptionalInt64OrList>| match value
        .and_then(|value| value.value.as_ref())
    {
        Some(pb::optional_int64_or_list::Value::One(value)) => value.value.unwrap(),
        other => panic!("expected one integer: {other:?}"),
    };
    (
        one(wire.bootstrap_port.as_ref()),
        one(wire.bootstrap_room.as_ref()),
    )
}

/// The prefill ran on one listener, and both legs carry that rank's bootstrap
/// port and a room congruent to it modulo `dp_size`; they name the rank only
/// when the router named it. Every node here has two listeners.
fn assert_named_rank(
    deployment: &PdDeployment,
    id: &str,
    dp_size: u32,
    router_named: bool,
    prefill: &dynamo_sglang::proto::GenerateRequest,
    decode: &dynamo_sglang::proto::GenerateRequest,
) -> u32 {
    let served: Vec<_> = (0..deployment.prefill.len())
        .flat_map(|node| (0..2).map(move |offset| (node, offset)))
        .filter(|&(node, offset)| {
            deployment.prefill[node][offset]
                .received()
                .contains(&id.to_string())
        })
        .collect();
    let [(node, offset)] = served[..] else {
        panic!("{id} reached prefill listeners {served:?}");
    };
    let rank = (2 * node + offset) as u32;
    let named = router_named.then_some(i64::from(rank));
    assert_eq!(prefill.disagg_prefill_dp_rank, named, "{id}");
    assert_eq!(decode.disagg_prefill_dp_rank, named, "{id}");
    let (port, room) = port_and_room(prefill);
    assert_eq!(port, 8998 + offset as i64, "{id}: the rank's own registry");
    assert_eq!(port_and_room(decode), (port, room));
    assert_eq!(room % i64::from(dp_size), i64::from(rank), "{id}");
    assert_eq!(prefill.routed_dp_rank, None);
    rank
}

// Built-in prefill routing picks a worker, not a rank. A worker with several
// DP ranks registers no bootstrap port, so the router takes each prefill's
// handoff, on either node; a pinned rank keeps its rank and port.
#[tokio::test]
async fn sglang_round_robin_prefill_hands_off_on_both_nodes() {
    tokio::time::timeout(Duration::from_secs(60), async {
        let deployment = PdDeployment::start(vec![
            sglang::NodeConfig {
                dp_size: Some(4),
                ..sglang::NodeConfig::listeners(2)
            },
            sglang::NodeConfig {
                dp_rank: 2,
                dp_size: Some(4),
                ..sglang::NodeConfig::listeners(2)
            },
        ])
        .await;
        let workers = deployment.prefill_workers().await;
        assert_eq!(workers.keys().copied().collect::<Vec<_>>(), [0, 2]);
        for card in deployment.env.cards().await {
            if card.worker_type == Some(WorkerType::Prefill) {
                assert_eq!(
                    card.runtime_config
                        .disaggregated_endpoint
                        .and_then(|endpoint| endpoint.bootstrap_port),
                    None
                );
            }
        }
        ready(&deployment.router).await;
        let mut ranks = std::collections::BTreeSet::new();
        for index in 0..16 {
            let id = format!("round-robin-{index}");
            let (prefill, decode) = deployment.handoff(&id, None).await;
            ranks.insert(assert_named_rank(
                &deployment,
                &id,
                4,
                false,
                &prefill,
                &decode,
            ));
            if ranks.len() == 4 {
                break;
            }
        }
        // Each node spreads unranked prefills over both of its ranks.
        assert_eq!(ranks, std::collections::BTreeSet::from([0, 1, 2, 3]));
        // `x-dynamo-prefill-instance-id` + `x-dynamo-prefill-dp-rank`.
        let routing = RoutingHints {
            prefill_worker_id: Some(workers[&2]),
            prefill_dp_rank: Some(3),
            ..Default::default()
        };
        let (prefill, decode) = deployment.handoff("pinned-3", Some(routing)).await;
        assert_eq!(
            assert_named_rank(&deployment, "pinned-3", 4, true, &prefill, &decode),
            3
        );
        deployment.shutdown().await;
    })
    .await
    .expect("process scenario exceeded its overall deadline");
}

// Losing one listener of a node withdraws the node's worker, and the sidecar
// then exits with an error naming that listener's DP rank.
#[tokio::test]
async fn sglang_node_listener_loss_withdraws_worker_and_fails_the_process() {
    tokio::time::timeout(Duration::from_secs(60), async {
        let env = Environment::new().await;
        let mut listeners = node(
            &env,
            &Controller::default(),
            DisaggregationMode::Aggregated,
            sglang::NodeConfig::listeners(2),
        )
        .await;
        // The grace keeps the withdrawn process up while the test observes it.
        let mut child = env.spawn_with_grace::<sglang::Fixture>(
            &listeners[0].endpoint(),
            DisaggregationMode::Aggregated,
            5,
        );
        let router = env.ready("backend").await;
        listeners[1].shutdown().await;
        tokio::time::timeout(Duration::from_secs(20), async {
            while !env.registrations("backend").await.is_empty() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "listener loss did not withdraw the worker\n{}",
                child.logs()
            )
        });
        env.withdrawn("backend", &router).await;
        assert!(child.is_running(), "withdrawal must precede process exit");
        assert_eq!(child.exit().await.code(), Some(1), "{}", child.logs());
        assert!(
            child
                .logs()
                .contains("SGLang engine lost: listener for DP rank 1 at "),
            "{}",
            child.logs()
        );
        listeners[0].shutdown().await;
    })
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn trtllm_registration_and_errors_recover_through_worker_ingress() {
    tokio::time::timeout(
        Duration::from_secs(60),
        registration_and_errors_recover_through_worker_ingress::<support::trtllm::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn trtllm_delayed_startup_publishes_only_after_native_readiness() {
    tokio::time::timeout(
        Duration::from_secs(60),
        delayed_startup_publishes_only_after_native_readiness::<support::trtllm::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn trtllm_failed_and_interrupted_startup_leave_no_registration() {
    tokio::time::timeout(
        Duration::from_secs(60),
        failed_and_interrupted_startup_leave_no_registration::<support::trtllm::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn trtllm_worker_cancel_and_consumer_drop_release_only_the_target() {
    tokio::time::timeout(
        Duration::from_secs(60),
        worker_cancel_and_consumer_drop_release_only_the_target::<support::trtllm::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn trtllm_sigterm_withdraws_worker_and_releases_active_native_request() {
    tokio::time::timeout(
        Duration::from_secs(60),
        sigterm_withdraws_worker_and_releases_active_native_request::<support::trtllm::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn trtllm_prefill_router_preserves_handoff_failure_and_cancellation() {
    tokio::time::timeout(
        Duration::from_secs(60),
        prefill_router_preserves_handoff_failure_and_cancellation::<
            support::trtllm::Fixture,
            support::trtllm::Fixture,
        >(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn trtllm_native_errors_reach_http_and_recover() {
    tokio::time::timeout(
        Duration::from_secs(60),
        native_errors_reach_http_and_recover::<support::trtllm::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn trtllm_engine_loss_withdraws_worker_and_fails_the_process() {
    tokio::time::timeout(
        Duration::from_secs(60),
        liveness_loss_withdraws_worker_and_fails_the_process(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

/// A TensorRT-LLM engine lost after startup ends its `liveness` watch, which
/// withdraws the worker, and the sidecar then exits with an error.
async fn liveness_loss_withdraws_worker_and_fails_the_process() {
    let env = Environment::new().await;
    let mut peer = support::trtllm::Fixture::start(
        Controller::default(),
        FixtureConfig {
            model: env.model.clone(),
            ..Default::default()
        },
    )
    .await;
    // The grace keeps the withdrawn process up while the test observes it.
    let mut child = env.spawn_with_grace::<support::trtllm::Fixture>(
        &peer.endpoint(),
        DisaggregationMode::Aggregated,
        5,
    );
    let router = env.ready("backend").await;
    peer.shutdown().await;
    tokio::time::timeout(Duration::from_secs(20), async {
        while !env.registrations("backend").await.is_empty() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("engine loss did not withdraw the worker\n{}", child.logs()));
    env.withdrawn("backend", &router).await;
    assert!(child.is_running(), "withdrawal must precede process exit");
    // 1 is the engine-loss error; a forced shutdown (exit 911) would read 143.
    assert_eq!(child.exit().await.code(), Some(1), "{}", child.logs());
    assert!(
        child.logs().contains("TensorRT-LLM engine lost"),
        "{}",
        child.logs()
    );
}

#[tokio::test]
async fn lpx_native_errors_reach_http_and_recover() {
    tokio::time::timeout(
        Duration::from_secs(60),
        native_errors_reach_http_and_recover::<lpx::Fixture>(),
    )
    .await
    .expect("HTTP error scenario exceeded its overall deadline");
}

#[tokio::test]
async fn lpx_structural_tag_scope_reaches_the_frontend_through_registration() {
    use dynamo_model_card::local_model::runtime_config::StructuralTagScope;
    use dynamo_trtllm::proto::guided_decoding::Guide;

    tokio::time::timeout(Duration::from_secs(90), async {
        for (flag, scope) in [
            (
                Some(r#"{"scope":"always"}"#),
                Some(StructuralTagScope::Always),
            ),
            (Some(r#"{"scope":"auto"}"#), Some(StructuralTagScope::Auto)),
            (Some("false"), None),
            (None, None),
        ] {
            let env = Environment::new().await;
            let control = Controller::default();
            let mut peer = lpx::Fixture::start(
                control.clone(),
                FixtureConfig {
                    model: env.model.clone(),
                    ..Default::default()
                },
            )
            .await;
            peer.advertise_structural_tags();
            let mut args = vec!["--dyn-tool-call-parser", "hermes"];
            if let Some(flag) = flag {
                args.extend(["--dyn-structural-tag", flag]);
            }
            let mut child = env.spawn_with_args::<lpx::Fixture>(
                &peer.endpoint(),
                DisaggregationMode::Aggregated,
                5,
                &args,
            );
            let router = env.ready("backend").await;
            let mut cards = env.cards().await;
            assert_eq!(cards.len(), 1);
            let card = cards.pop().unwrap();
            let worker = dynamo_discovery::WorkerSet::new(
                env.namespace.clone(),
                card.mdcsum().to_owned(),
                card,
            );
            let options = worker.parsing_options();
            assert_eq!(options.tool_call_parser.as_deref(), Some("hermes"));
            assert_eq!(
                options.structural_tag.as_ref().map(|config| config.scope),
                scope
            );
            let frontend = Frontend::start(&env).await;
            // The mock engine records the guide but does not implement it.
            // Use an ordinary auto tool to distinguish always from auto.
            for strict in [false, true] {
                let handle = control.next_request(RequestPlan::default());
                let response = frontend
                    .chat(&json!({
                        "model":env.model,"max_tokens":3,"temperature":0,
                        "messages":[{"role":"user","content":"hello"}],
                        "tool_choice":"auto",
                        "tools":[{"type":"function","function":{"name":"clock","strict":strict,
                            "parameters":{"type":"object","properties":{"city":{"type":"string"}},
                                "required":["city"],"additionalProperties":false}}}]
                    }))
                    .send()
                    .await
                    .unwrap();
                assert!(
                    response.status().is_success(),
                    "{}",
                    response.text().await.unwrap()
                );
                let native = handle
                    .native_request()
                    .expect("the frontend dispatched Generate");
                let expected = scope == Some(StructuralTagScope::Always)
                    || (strict && scope == Some(StructuralTagScope::Auto));
                match native
                    .guided
                    .as_ref()
                    .and_then(|guided| guided.guide.as_ref())
                {
                    Some(Guide::StructuralTag(tag)) if expected => {
                        let parsed: Value = serde_json::from_str(tag).unwrap();
                        assert!(
                            parsed.is_object()
                                && tag.contains("clock")
                                && tag.contains("<tool_call>")
                        );
                    }
                    None if !expected => {}
                    guide => {
                        panic!("unexpected guide {guide:?} for flag {flag:?}, strict={strict}")
                    }
                }
            }
            frontend.shutdown().await;
            child.shutdown().await;
            env.withdrawn("backend", &router).await;
            peer.shutdown().await;
        }
    })
    .await
    .expect("LPX registration exceeded its deadline");
}

#[tokio::test]
async fn lpx_registration_and_errors_recover_through_worker_ingress() {
    tokio::time::timeout(
        Duration::from_secs(60),
        registration_and_errors_recover_through_worker_ingress::<lpx::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn lpx_delayed_startup_publishes_only_after_native_readiness() {
    tokio::time::timeout(
        Duration::from_secs(60),
        delayed_startup_publishes_only_after_native_readiness::<lpx::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn lpx_failed_and_interrupted_startup_leave_no_registration() {
    tokio::time::timeout(
        Duration::from_secs(60),
        failed_and_interrupted_startup_leave_no_registration::<lpx::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn lpx_worker_cancel_and_consumer_drop_release_only_the_target() {
    tokio::time::timeout(
        Duration::from_secs(60),
        worker_cancel_and_consumer_drop_release_only_the_target::<lpx::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn lpx_sigterm_withdraws_worker_and_releases_active_native_request() {
    tokio::time::timeout(
        Duration::from_secs(60),
        sigterm_withdraws_worker_and_releases_active_native_request::<lpx::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

#[tokio::test]
async fn lpx_load_loss_withdraws_worker_and_fails_the_process() {
    tokio::time::timeout(
        Duration::from_secs(60),
        load_loss_withdraws_worker_and_fails_the_process(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}

/// LPX has no prefill role, so a vLLM prefill worker hands off to it.
#[tokio::test]
async fn vllm_lpx_prefill_router_preserves_handoff_failure_and_cancellation() {
    tokio::time::timeout(
        Duration::from_secs(60),
        prefill_router_preserves_handoff_failure_and_cancellation::<vllm::Fixture, lpx::Fixture>(),
    )
    .await
    .expect("process scenario exceeded its overall deadline");
}
