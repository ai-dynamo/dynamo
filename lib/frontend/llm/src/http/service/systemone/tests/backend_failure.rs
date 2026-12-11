// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn derives_only_a_proven_single_data_parallel_rank() {
    assert_eq!(resolve_dp_rank(None, 7, 1), Some(7));
    assert_eq!(resolve_dp_rank(None, 7, 2), None);
    assert_eq!(resolve_dp_rank(Some(9), 7, 2), Some(9));
}

#[tokio::test]
async fn missing_sglang_terminal_precedes_missing_worker_placement() {
    for has_nonterminal_frame in [false, true] {
        let outputs = has_nonterminal_frame.then(|| {
            Annotated::from_data(LLMEngineOutput {
                engine_data: Some(Box::new(json!({"sglang_response": {
                    "output_ids": [],
                    "meta_info": {"finish_reason": null}
                }}))),
                ..Default::default()
            })
        });
        let stream =
            ResponseStream::new(Box::pin(stream::iter(outputs)), Context::new(()).context());
        let result = finish_branch(
            started_branch(
                prepared_noul_branch(0),
                Arc::new(RequestTracker::new()),
                stream,
            ),
            0,
            1,
            Context::new(()).context(),
        )
        .await;
        let Err(error) = result else {
            panic!("incomplete stream must not produce an answer")
        };
        assert_eq!(error.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(error.public_message, "malformed scoring response");
        assert_eq!(error.detail, "missing terminal SGLang scoring frame");
    }
}

#[tokio::test]
async fn backend_overload_preserves_retry_status_and_releases_admission() {
    for behavior in [EngineBehavior::RejectGenerate, EngineBehavior::RejectStream] {
        let (response, parent, semaphore) =
            dispatch_request(TestEngine::new(behavior), 2, "request").await;
        assert_eq!(
            response.status(),
            dynamo_error::http::overload_status_code()
        );
        assert_eq!(response.headers()["retry-after"], "1");
        assert!(
            response
                .extensions()
                .get::<super::super::DecisionCapacityRejection>()
                .is_some()
        );
        let body = response_body(response).await;
        assert!(body.get("answers").is_none());
        assert!(!body.to_string().contains("private worker detail"));
        assert!(parent.is_killed());
        assert_eq!(semaphore.available_permits(), 2);
    }
}

#[tokio::test]
async fn deterministic_worker_rejections_match_for_first_and_pinned_branches() {
    use dynamo_runtime::error::ErrorClass;
    for (class, status) in [
        (ErrorClass::InvalidRequest, StatusCode::UNPROCESSABLE_ENTITY),
        (ErrorClass::NotFound, StatusCode::NOT_FOUND),
    ] {
        for branch in [0, 1] {
            for in_stream in [false, true] {
                let (response, parent, admission) = dispatch_request(
                    TestEngine::new(EngineBehavior::RejectRequest {
                        class,
                        branch,
                        in_stream,
                    }),
                    2,
                    "invalid-request",
                )
                .await;
                assert_eq!(response.status(), status);
                assert!(!response.headers().contains_key("retry-after"));
                let body = response_body(response).await;
                assert!(body.get("answers").is_none());
                assert!(
                    !body
                        .to_string()
                        .contains("private deterministic worker detail")
                );
                assert!(parent.is_killed());
                assert_eq!(admission.available_permits(), 2);
            }
        }
    }
}

#[tokio::test]
async fn unclassified_transport_stream_failure_is_unavailable() {
    let (response, parent, admission) = dispatch_request(
        TestEngine::new(EngineBehavior::TransportFailure),
        1,
        "transport-failure",
    )
    .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = response_body(response).await;
    assert!(body.get("answers").is_none());
    assert!(!body.to_string().contains("private transport detail"));
    assert!(parent.is_killed());
    assert_eq!(admission.available_permits(), 1);
}

#[tokio::test]
async fn admitted_worker_removal_during_fanout_does_not_reroute_siblings() {
    let (admissions, receiver) = tokio::sync::watch::channel(vec![41, 99]);
    let engine = Arc::new(TestEngine {
        behavior: EngineBehavior::RemoveWorkerDuringFanout,
        observations: Mutex::new(Vec::new()),
        started: Notify::new(),
        sibling_started: Notify::new(),
        admissions: Some(admissions),
    });
    let selection = SystemOneExecutionSelection {
        admitted_ids: Some(receiver),
        ..selection(engine.clone())
    };
    let parent = Context::new(()).context();
    let admission = Arc::new(Semaphore::new(3));
    let permit = admission.clone().acquire_many_owned(3).await.unwrap();
    let response = dispatch(
        selection,
        PreparedDecision::DynamoFrontend((0..3).map(prepared_noul_branch).collect()),
        "worker-removal".into(),
        parent.clone(),
        permit,
        Arc::new(dynamo_metrics::request::Metrics::new()),
        canonical_request(3),
    )
    .await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(response_body(response).await.get("answers").is_none());
    assert!(parent.is_killed());
    assert_eq!(admission.available_permits(), 3);
    let observations = engine.observations.lock().unwrap();
    assert_eq!(observations.len(), 2);
    assert_eq!(observations[1].routing.backend_instance_id, Some(41));
}

#[tokio::test(start_paused = true)]
async fn pinned_worker_removal_cancels_an_already_stalled_branch() {
    let (admissions, receiver) = tokio::sync::watch::channel(vec![41, 99]);
    let engine = TestEngine::new(EngineBehavior::PendingSiblings);
    let selection = SystemOneExecutionSelection {
        admitted_ids: Some(receiver),
        ..selection(engine.clone())
    };
    let parent = Context::new(()).context();
    let admission = Arc::new(Semaphore::new(2));
    let permit = admission.clone().acquire_many_owned(2).await.unwrap();
    let task = tokio::spawn(dispatch(
        selection,
        PreparedDecision::DynamoFrontend((0..2).map(prepared_noul_branch).collect()),
        "stalled-worker-removal".into(),
        parent.clone(),
        permit,
        Arc::new(dynamo_metrics::request::Metrics::new()),
        canonical_request(2),
    ));
    tokio::time::timeout(Duration::from_secs(1), engine.sibling_started.notified())
        .await
        .expect("the sibling must begin before removing its pinned worker");
    admissions.send_replace(vec![99]);
    let response = tokio::time::timeout(Duration::from_secs(1), task)
        .await
        .expect("worker removal must end dispatch before the request deadline")
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(response_body(response).await.get("answers").is_none());
    assert!(parent.is_killed());
    assert_eq!(admission.available_permits(), 2);
    let observations = engine.observations.lock().unwrap();
    assert_eq!(observations.len(), 2);
    assert_eq!(observations[1].routing.backend_instance_id, Some(41));
    assert!(observations[1].request_context.is_killed());
    assert!(observations[1].stream_context.is_killed());
}

#[test]
fn backend_error_status_override_applies_only_to_invalid_requests() {
    use dynamo_runtime::error::{DynamoError, ErrorClass};
    for invalid_request_status in [StatusCode::BAD_REQUEST, StatusCode::UNPROCESSABLE_ENTITY] {
        for (class, expected) in [
            (ErrorClass::InvalidRequest, invalid_request_status),
            (ErrorClass::NotFound, StatusCode::NOT_FOUND),
            (ErrorClass::Internal, StatusCode::INTERNAL_SERVER_ERROR),
            (ErrorClass::Cancelled, StatusCode::from_u16(499).unwrap()),
            (
                ErrorClass::CapacityExhausted,
                dynamo_error::http::overload_status_code(),
            ),
        ] {
            let cause = DynamoError::builder().class(class).build();
            assert_eq!(
                super::super::backend_error::classify(&cause, invalid_request_status).status,
                expected
            );
        }
    }
}
