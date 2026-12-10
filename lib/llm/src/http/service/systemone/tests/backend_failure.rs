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
async fn backend_overload_preserves_retry_status_and_releases_admission() {
    for behavior in [EngineBehavior::RejectGenerate, EngineBehavior::RejectStream] {
        let (response, parent, semaphore) =
            dispatch_request(TestEngine::new(behavior), 2, "request").await;
        assert_eq!(
            response.status(),
            super::super::super::error::overload_status_code()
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
        (ErrorClass::InvalidRequest, StatusCode::BAD_REQUEST),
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
        Arc::new(super::super::super::metrics::Metrics::new()),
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
                crate::http::service::error::overload_status_code(),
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
