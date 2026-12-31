// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    future::pending,
    sync::{Arc, Mutex},
    time::Duration,
};

use super::PreparedDecision;
use crate::entrypoint::ingress::{IngressDecision, IngressDecisionMetrics};
use async_trait::async_trait;
use axum::{body::to_bytes, http::StatusCode, response::Response};
use base64::Engine as _;
use dynamo_model_card::model_card::ScoringBackend;
use dynamo_runtime::{
    engine::{AsyncEngine, AsyncEngineContext, AsyncEngineContextProvider},
    pipeline::{Context, Error, ManyOut, ResponseStream, SingleIn},
};
use futures::{StreamExt, stream};
use serde_json::{Value, json};
use tokio::sync::{Notify, Semaphore};

#[path = "tests/backend_failure.rs"]
mod backend_failure;
#[path = "tests/native_abort.rs"]
mod native_abort;
#[path = "tests/preflight.rs"]
mod preflight;
#[path = "tests/vllm.rs"]
mod vllm;

#[tokio::test]
async fn empty_canonical_questions_are_rejected_before_admission() {
    let service = super::service_v2::HttpService::builder().build().unwrap();
    let state = service.state_clone();
    let admission = state.systemone_admission();
    let before = admission.available_permits();
    for dialect in [
        dynamo_decisions::Dialect::OpenAi,
        dynamo_decisions::Dialect::Jev,
    ] {
        let request = dynamo_decisions::CanonicalRequest {
            dialect,
            questions: Vec::new(),
            ..canonical_request(1).as_ref().clone()
        };
        let response = super::handle_request(state.clone(), "empty".into(), request).await;
        assert_eq!(
            response.status().as_u16(),
            if dialect == dynamo_decisions::Dialect::Jev {
                422
            } else {
                400
            }
        );
        let body = response_body(response).await;
        if dialect == dynamo_decisions::Dialect::Jev {
            assert!(body["detail"].is_array());
        } else {
            assert_eq!(body["error"]["type"], "invalid_request_error");
        }
        assert_eq!(admission.available_permits(), before);
    }
}

#[tokio::test]
async fn dialect_errors_preserve_request_ids_and_validation_envelopes() {
    use dynamo_decisions::{DecisionError, Dialect};
    for dialect in [Dialect::OpenAi, Dialect::Jev] {
        let mut response =
            super::decision_error(DecisionError::validation(dialect, "invalid questions"));
        super::attach_request_ids(&mut response, "fixture-request");
        assert_eq!(response.headers()["x-request-id"], "fixture-request");
        assert_eq!(response.headers()["x-dynamo-systemone-version"], "1");
        assert_eq!(
            response.headers()["x-typesafe-request-id"],
            "fixture-request"
        );
        assert_eq!(
            response.status().as_u16(),
            if dialect == Dialect::Jev { 422 } else { 400 }
        );
        let body = response_body(response).await;
        match dialect {
            Dialect::OpenAi => assert_eq!(body["error"]["type"], "invalid_request_error"),
            Dialect::Jev => assert!(body["detail"].is_array()),
        }
    }
}

#[test]
fn missing_cache_measurement_is_not_zero() {
    assert_eq!(
        super::measured_cached_tokens(&json!({"meta_info":{}}), 4).unwrap(),
        None
    );
    assert_eq!(
        super::measured_cached_tokens(&json!({"meta_info":{"cached_tokens":0}}), 4).unwrap(),
        Some(0)
    );
    assert!(super::measured_cached_tokens(&json!({"meta_info":{"cached_tokens":5}}), 4).is_err());
    assert!(super::measured_cached_tokens(&json!({"meta_info":{"cached_tokens":-1}}), 4).is_err());
}

#[tokio::test]
async fn deadline_kills_stalled_dispatch_and_releases_local_admission() {
    let engine = TestEngine::new(EngineBehavior::PendingStream);
    let parent = Context::new(()).context();
    let admission = Arc::new(Semaphore::new(1));
    let permit = admission.clone().acquire_owned().await.unwrap();
    let task = tokio::spawn(dispatch(
        IngressDecision::for_test(selection(engine.clone())),
        PreparedDecision::DynamoFrontend(vec![prepared_noul_branch(0)]),
        "deadline".into(),
        parent.clone(),
        permit,
        IngressDecisionMetrics::for_test(Arc::new(dynamo_metrics::request::Metrics::new())),
        canonical_request(1),
    ));
    tokio::time::timeout(Duration::from_secs(2), engine.started.notified())
        .await
        .unwrap();
    let response = super::response::dispatch_with_deadline(
        task,
        tokio::time::Instant::now() + Duration::from_millis(20),
        parent.clone(),
        dynamo_decisions::Dialect::Jev,
    )
    .await;
    assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
    assert!(parent.is_killed());
    let recovered = tokio::time::timeout(Duration::from_secs(1), admission.clone().acquire_owned())
        .await
        .unwrap()
        .unwrap();
    drop(recovered);
    assert_eq!(admission.available_permits(), 1);
    assert!(
        engine
            .observations
            .lock()
            .unwrap()
            .iter()
            .all(|o| o.request_context.is_killed())
    );
}

#[tokio::test]
async fn empty_and_closed_admission_are_not_capacity_rejections() {
    for dialect in [
        dynamo_decisions::Dialect::Jev,
        dynamo_decisions::Dialect::OpenAi,
    ] {
        let admission = Arc::new(Semaphore::new(1));
        let empty = *super::acquire_admission(admission.clone(), 0, 1, dialect).unwrap_err();
        assert_eq!(
            empty.status().as_u16(),
            if dialect == dynamo_decisions::Dialect::Jev {
                422
            } else {
                400
            }
        );
        assert!(
            empty
                .headers()
                .get(axum::http::header::RETRY_AFTER)
                .is_none()
        );
        admission.close();
        let closed = *super::acquire_admission(admission, 1, 1, dialect).unwrap_err();
        assert_eq!(closed.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(
            closed
                .headers()
                .get(axum::http::header::RETRY_AFTER)
                .is_none()
        );
        let body = response_body(closed).await;
        assert_ne!(body["code"], "rate_limit_exceeded");
        assert_ne!(body["error"]["code"], "rate_limit_exceeded");
    }
}

use super::{
    Placement, PreparedBranch, StartedBranch, add_input_tokens, bind_native, dispatch,
    finish_branch, pin_to_placement, resolve_dp_rank,
};
use dynamo_discovery::SystemOneExecutionSelection;
use dynamo_frontend_protocols::{
    Annotated,
    request_state::tracker::RequestTracker,
    systemone::build_native_score_request,
    worker::{
        llm_backend::LLMEngineOutput,
        preprocessor::{PreprocessedRequest, RoutingHints},
    },
};
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_preprocessor::OpenAIPreprocessor;

#[test]
fn cumulative_input_limit_is_checked_without_overflow() {
    assert_eq!(add_input_tokens(7, 5, 12), Ok(12));
    assert_eq!(add_input_tokens(65_536, 1, 131_072), Ok(65_537));
    assert!(add_input_tokens(7, 6, 12).is_err());
    assert!(add_input_tokens(usize::MAX, 1, usize::MAX).is_err());
}

#[test]
fn impossible_admission_is_not_retryable_but_busy_capacity_is() {
    let admission = Arc::new(Semaphore::new(2));
    let response =
        super::acquire_admission(admission.clone(), 3, 2, dynamo_decisions::Dialect::Jev)
            .unwrap_err();
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert!(!response.headers().contains_key("retry-after"));
    assert!(
        response
            .extensions()
            .get::<super::DecisionCapacityRejection>()
            .is_none()
    );
    let permit =
        super::acquire_admission(admission.clone(), 2, 2, dynamo_decisions::Dialect::Jev).unwrap();
    let response =
        super::acquire_admission(admission.clone(), 1, 2, dynamo_decisions::Dialect::Jev)
            .unwrap_err();
    assert_eq!(
        response.status(),
        dynamo_error::http::overload_status_code()
    );
    assert_eq!(response.headers()["retry-after"], "1");
    assert!(
        response
            .extensions()
            .get::<super::DecisionCapacityRejection>()
            .is_some()
    );
    drop(permit);
    assert!(super::acquire_admission(admission, 1, 2, dynamo_decisions::Dialect::Jev).is_ok());
}

#[tokio::test]
async fn capacity_error_code_is_independent_of_configured_status() {
    for dialect in [
        dynamo_decisions::Dialect::OpenAi,
        dynamo_decisions::Dialect::Jev,
    ] {
        for status in [429, 503, 529] {
            let parent = Context::new(()).context();
            let response = super::dispatch_error(
                "capacity",
                &parent,
                super::DispatchError {
                    status: StatusCode::from_u16(status).unwrap(),
                    public_message: "capacity exhausted",
                    detail: "private detail".into(),
                    retry_after: true,
                    is_capacity_exhausted: true,
                },
                dialect,
            );
            assert_eq!(response.status().as_u16(), status);
            assert_eq!(response.headers()["retry-after"], "1");
            assert!(
                response
                    .extensions()
                    .get::<super::DecisionCapacityRejection>()
                    .is_some()
            );
            let body = response_body(response).await;
            let code = if dialect == dynamo_decisions::Dialect::Jev {
                &body["code"]
            } else {
                &body["error"]["code"]
            };
            assert_eq!(code, "rate_limit_exceeded");
            assert!(!body.to_string().contains("private detail"));
        }
    }
}

#[tokio::test]
async fn unavailable_with_retry_after_does_not_claim_capacity() {
    for dialect in [
        dynamo_decisions::Dialect::OpenAi,
        dynamo_decisions::Dialect::Jev,
    ] {
        let parent = Context::new(()).context();
        let response = super::dispatch_error(
            "unavailable",
            &parent,
            super::DispatchError {
                retry_after: true,
                ..super::DispatchError::unavailable("private detail")
            },
            dialect,
        );
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(response.headers()["retry-after"], "1");
        assert!(
            response
                .extensions()
                .get::<super::DecisionCapacityRejection>()
                .is_none()
        );
        let body = response_body(response).await;
        let code = if dialect == dynamo_decisions::Dialect::Jev {
            &body["code"]
        } else {
            &body["error"]["code"]
        };
        assert_eq!(code, "server_error");
    }
}

#[test]
fn placement_pin_sets_both_worker_and_rank() {
    dynamo_generate_format::test_formats::install();
    let native = build_native_score_request(&[1], &[2], "test-salt").unwrap();
    let mut preprocessed = bind_native(
        ScoringBackend::Sglang,
        "test-model",
        16,
        &native,
        "request-1",
    )
    .unwrap()
    .request;
    pin_to_placement(
        &mut preprocessed,
        Placement {
            worker_id: 41,
            dp_rank: 3,
        },
    );
    let routing = preprocessed.routing.unwrap();
    assert_eq!(routing.backend_instance_id, Some(41));
    assert_eq!(routing.dp_rank, Some(3));
}

fn prepared_noul_branch(index: usize) -> PreparedBranch {
    let prompt_ids = vec![1, 2];
    let label_ids = vec![17 + index as u32 * 100, 4 + index as u32 * 100];
    let native = build_native_score_request(&prompt_ids, &label_ids, "validation").unwrap();
    PreparedBranch {
        index,
        temperature: 1.0,
        prompt_ids,
        label_ids,
        native: Some(native),
    }
}

fn started_branch(
    prepared: PreparedBranch,
    tracker: Arc<RequestTracker>,
    stream: ManyOut<Annotated<LLMEngineOutput>>,
) -> StartedBranch {
    dynamo_generate_format::test_formats::install();
    let native = build_native_score_request(&prepared.prompt_ids, &prepared.label_ids, "salt");
    let exchange = bind_native(
        ScoringBackend::Sglang,
        "test-model",
        16,
        &native.unwrap(),
        "branch-0",
    )
    .unwrap()
    .exchange;
    StartedBranch {
        backend: ScoringBackend::Sglang,
        prepared,
        tracker,
        stream,
        exchange,
    }
}

fn terminal_output(label_ids: &[u32]) -> Annotated<LLMEngineOutput> {
    Annotated::from_data(LLMEngineOutput {
        engine_data: Some(Box::new(json!({
            "sglang_response": {
                "output_ids": [],
                "meta_info": {
                    "finish_reason": {"type": "length"},
                    "prompt_tokens": 999,
                    "completion_tokens": 0,
                    "output_token_ids_logprobs": [[
                        [-0.3, label_ids[0], null],
                        [-1.4, label_ids[1], null]
                    ]]
                }
            }
        }))),
        ..Default::default()
    })
}

#[tokio::test]
async fn finish_branch_parses_terminal_scores_and_tracker_placement() {
    let tracker = Arc::new(RequestTracker::new());
    tracker.record_worker(41, Some(3), "decode");
    let stream = ResponseStream::new(
        Box::pin(stream::iter([terminal_output(&[17, 4])])),
        Context::new(()).context(),
    );
    let parent = Context::new(());
    let result = finish_branch(
        started_branch(prepared_noul_branch(0), tracker, stream),
        0,
        4,
        parent.context(),
    )
    .await;
    let Ok(result) = result else {
        panic!("valid terminal branch should succeed")
    };
    assert_eq!(result.placement.worker_id, 41);
    assert_eq!(result.placement.dp_rank, 3);
    assert_eq!(result.input_tokens, 2);
    assert!(matches!(
        result.answer,
        dynamo_decisions::QuestionOutcome::Answer(_)
    ));
}

#[tokio::test]
async fn finish_branch_stops_when_parent_is_cancelled() {
    for backend in [ScoringBackend::Sglang, ScoringBackend::Vllm] {
        let tracker = Arc::new(RequestTracker::new());
        tracker.record_worker(41, Some(0), "decode");
        let stream = ResponseStream::new(
            Box::pin(stream::pending::<Annotated<LLMEngineOutput>>()),
            Context::new(()).context(),
        );
        let parent = Context::new(());
        let parent_context = parent.context();
        parent_context.kill();
        let mut started = started_branch(prepared_noul_branch(0), tracker, stream);
        started.backend = backend;
        let result = finish_branch(started, 0, 1, parent_context).await;
        let Err(error) = result else {
            panic!("cancelled parent should stop branch completion")
        };
        assert_eq!(error.status.as_u16(), 499);
    }
}

#[tokio::test]
async fn cancelled_stream_completion_is_not_a_malformed_response() {
    for backend in [ScoringBackend::Sglang, ScoringBackend::Vllm] {
        let parent = Context::new(()).context();
        let stream_parent = parent.clone();
        let stream = stream::poll_fn(move |_| {
            stream_parent.kill();
            std::task::Poll::Ready(None::<Annotated<LLMEngineOutput>>)
        });
        let mut started = started_branch(
            prepared_noul_branch(0),
            Arc::new(RequestTracker::new()),
            ResponseStream::new(Box::pin(stream), Context::new(()).context()),
        );
        started.backend = backend;
        let result = finish_branch(started, 0, 1, parent).await;
        let Err(error) = result else {
            panic!("cancelled stream must not produce an answer")
        };
        assert_eq!(error.status.as_u16(), 499);
    }
}

#[derive(Clone, Copy)]
enum EngineBehavior {
    Success,
    Vllm(vllm::Outcome),
    PlacementMismatch,
    MalformedWithPendingSibling,
    PendingGenerate,
    PendingStream,
    PendingSiblings,
    RejectGenerate,
    RejectStream,
    RejectRequest {
        class: dynamo_runtime::error::ErrorClass,
        branch: usize,
        in_stream: bool,
    },
    TransportFailure,
    RemoveWorkerDuringFanout,
    NativeAbort {
        status: Option<u16>,
        branch: usize,
    },
}

struct ObservedBranch {
    index: usize,
    routing: RoutingHints,
    native: Value,
    request_context: Arc<dyn AsyncEngineContext>,
    stream_context: Arc<dyn AsyncEngineContext>,
}

struct TestEngine {
    behavior: EngineBehavior,
    observations: Mutex<Vec<ObservedBranch>>,
    started: Notify,
    sibling_started: Notify,
    admissions: Option<tokio::sync::watch::Sender<Vec<u64>>>,
}

impl TestEngine {
    fn new(behavior: EngineBehavior) -> Arc<Self> {
        Arc::new(Self {
            behavior,
            observations: Mutex::new(Vec::new()),
            started: Notify::new(),
            sibling_started: Notify::new(),
            admissions: None,
        })
    }
}

#[async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
    for TestEngine
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        let index: usize = request.id().rsplit('-').next().unwrap().parse().unwrap();
        let is_vllm = request
            .extra_args
            .as_ref()
            .unwrap()
            .get("vllm_tito")
            .is_some();
        let (native, label_ids): (Value, Vec<u32>) = if is_vllm {
            let native = request.extra_args.as_ref().unwrap()["vllm_tito"].clone();
            let ids =
                serde_json::from_value(native["sampling_params"]["logprob_token_ids"].clone())
                    .unwrap();
            (native, ids)
        } else {
            let native = request.extra_args.as_ref().unwrap()["sglang_tito"].clone();
            let ids = serde_json::from_value(native["token_ids_logprob"].clone()).unwrap();
            (native, ids)
        };
        let stream_context = Context::new(()).context();
        self.observations.lock().unwrap().push(ObservedBranch {
            index,
            routing: request.routing.clone().unwrap(),
            native,
            request_context: request.context(),
            stream_context: stream_context.clone(),
        });
        let worker_id = if matches!(self.behavior, EngineBehavior::PlacementMismatch) && index == 1
        {
            99
        } else {
            41
        };
        request
            .tracker
            .as_ref()
            .unwrap()
            .record_worker(worker_id, Some(3), "decode");
        self.started.notify_one();
        if matches!(self.behavior, EngineBehavior::PendingStream)
            || (matches!(self.behavior, EngineBehavior::PendingSiblings) && index > 0)
        {
            return Ok(ResponseStream::new(
                Box::pin(stream::pending()),
                stream_context,
            ));
        }
        if is_vllm {
            let outcome = match self.behavior {
                EngineBehavior::Vllm(outcome) => outcome,
                _ => vllm::Outcome::Success,
            };
            let output = vllm::terminal(&label_ids, request.token_ids.len(), index + 1, outcome);
            let outputs = stream::iter([Annotated::from_data(output)]);
            if matches!(outcome, vllm::Outcome::Cancelled | vllm::Outcome::Error) {
                return Ok(ResponseStream::new(
                    Box::pin(outputs.chain(stream::pending())),
                    stream_context,
                ));
            }
            return Ok(ResponseStream::new(Box::pin(outputs), stream_context));
        }
        if let EngineBehavior::RejectRequest {
            class,
            branch,
            in_stream,
        } = self.behavior
            && index == branch
        {
            let error = dynamo_runtime::error::DynamoError::builder()
                .class(class)
                .message("private deterministic worker detail")
                .build();
            if !in_stream {
                return Err(error.into());
            }
            return Ok(ResponseStream::new(
                Box::pin(stream::iter([Annotated {
                    data: None,
                    id: None,
                    event: Some("error".to_string()),
                    comment: None,
                    error: Some(error),
                }])),
                stream_context,
            ));
        }
        if matches!(self.behavior, EngineBehavior::TransportFailure) {
            let transport = std::io::Error::new(
                std::io::ErrorKind::ConnectionReset,
                "private transport detail",
            );
            let error = dynamo_runtime::error::DynamoError::from(
                &transport as &(dyn std::error::Error + 'static),
            );
            return Ok(ResponseStream::new(
                Box::pin(stream::iter([Annotated {
                    data: None,
                    id: None,
                    event: Some("error".to_string()),
                    comment: None,
                    error: Some(error),
                }])),
                stream_context,
            ));
        }
        if matches!(self.behavior, EngineBehavior::RemoveWorkerDuringFanout) && index == 1 {
            self.admissions.as_ref().unwrap().send_replace(vec![99]);
        }
        if matches!(
            self.behavior,
            EngineBehavior::RejectGenerate | EngineBehavior::RejectStream
        ) {
            let error = dynamo_runtime::error::DynamoError::builder()
                .class(dynamo_runtime::error::ErrorClass::CapacityExhausted)
                .message("private worker detail")
                .build();
            if matches!(self.behavior, EngineBehavior::RejectGenerate) {
                return Err(error.into());
            }
            return Ok(ResponseStream::new(
                Box::pin(stream::iter([Annotated {
                    data: None,
                    id: None,
                    event: Some("error".to_string()),
                    comment: None,
                    error: Some(error),
                }])),
                stream_context,
            ));
        }
        if matches!(self.behavior, EngineBehavior::PendingGenerate) {
            return pending().await;
        }
        if let EngineBehavior::NativeAbort { status, branch } = self.behavior {
            if index == branch + 1 {
                self.sibling_started.notify_one();
                return Ok(ResponseStream::new(
                    Box::pin(stream::pending()),
                    stream_context,
                ));
            }
            if index == branch {
                if branch > 0 {
                    self.sibling_started.notified().await;
                }
                let abort = Annotated::from_data(LLMEngineOutput {
                    engine_data: Some(Box::new(json!({"sglang_response": {
                        "output_ids": [],
                        "meta_info": {"finish_reason": {
                            "type": "abort",
                            "status_code": status,
                            "message": "private worker detail"
                        }}
                    }}))),
                    ..Default::default()
                });
                if branch == 0 {
                    return Ok(ResponseStream::new(
                        Box::pin(stream::iter([abort])),
                        stream_context,
                    ));
                }
                return Ok(ResponseStream::new(
                    Box::pin(stream::iter([abort]).chain(stream::pending())),
                    stream_context,
                ));
            }
        }
        if matches!(self.behavior, EngineBehavior::MalformedWithPendingSibling) {
            if index == 2 {
                self.sibling_started.notify_one();
                return Ok(ResponseStream::new(
                    Box::pin(stream::pending()),
                    stream_context,
                ));
            }
            if index == 1 {
                self.sibling_started.notified().await;
                return Ok(ResponseStream::new(
                    Box::pin(stream::iter([Annotated::from_data(
                        LLMEngineOutput::default(),
                    )])),
                    stream_context,
                ));
            }
        }
        Ok(ResponseStream::new(
            Box::pin(stream::iter([terminal_output(&label_ids)])),
            stream_context,
        ))
    }
}

fn selection(engine: Arc<TestEngine>) -> SystemOneExecutionSelection {
    dynamo_generate_format::test_formats::install();
    let mut card = ModelDeploymentCard::load_from_disk(
        "tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    card.set_name("test-model");
    card.runtime_config.data_parallel_size = 4;
    let preprocessor = OpenAIPreprocessor::new(card.clone()).unwrap();
    SystemOneExecutionSelection {
        engine: dynamo_discovery::DecisionEngine::DynamoFrontend {
            backend: ScoringBackend::Sglang,
            engine,
            preprocessor,
        },
        capabilities: ScoringBackend::Sglang.decision_capabilities(),
        canonical_model: "test-model".to_string(),
        card,
        admitted_ids: None,
        lifecycle_cancellation: None,
    }
}

async fn response_body(response: Response) -> Value {
    let body = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
    serde_json::from_slice(&body).unwrap()
}

fn canonical_request(branch_count: usize) -> Arc<dynamo_decisions::CanonicalRequest> {
    let questions: serde_json::Map<String, Value> = (0..branch_count)
        .map(|index| {
            (
                format!("question-{index}"),
                json!({"type":"noul", "instructions":"urgent?"}),
            )
        })
        .collect();
    Arc::new(
        dynamo_decisions::parse_request(
            &serde_json::to_vec(
                &json!({"model":"test-model", "state":"test", "questions":questions}),
            )
            .unwrap(),
            dynamo_decisions::Route::SystemOne,
        )
        .unwrap(),
    )
}

async fn dispatch_request(
    engine: Arc<TestEngine>,
    branch_count: usize,
    request_id: &str,
) -> (Response, Arc<dyn AsyncEngineContext>, Arc<Semaphore>) {
    let parent = Context::new(()).context();
    let semaphore = Arc::new(Semaphore::new(branch_count));
    let permit = semaphore
        .clone()
        .acquire_many_owned(branch_count as u32)
        .await
        .unwrap();
    let response = dispatch(
        IngressDecision::for_test(selection(engine)),
        PreparedDecision::DynamoFrontend((0..branch_count).map(prepared_noul_branch).collect()),
        request_id.to_string(),
        parent.clone(),
        permit,
        IngressDecisionMetrics::for_test(Arc::new(dynamo_metrics::request::Metrics::new())),
        canonical_request(branch_count),
    )
    .await;
    (response, parent, semaphore)
}

#[tokio::test]
async fn dispatch_limits_active_siblings_and_cancels_queued_work() {
    for backend in [ScoringBackend::Sglang, ScoringBackend::Vllm] {
        assert_bounded_fanout(backend).await;
    }
}

async fn assert_bounded_fanout(backend: ScoringBackend) {
    let engine = TestEngine::new(EngineBehavior::PendingSiblings);
    let mut selected = selection(engine.clone());
    if backend == ScoringBackend::Vllm {
        vllm::configure_selection(&mut selected);
    }
    let branches = (0..20)
        .map(|index| match backend {
            ScoringBackend::Sglang => prepared_noul_branch(index),
            ScoringBackend::Vllm => vllm::prepared_branch(index),
        })
        .collect();
    let parent = Context::new(()).context();
    let admission = Arc::new(Semaphore::new(20));
    let permit = admission.clone().acquire_many_owned(20).await.unwrap();
    let task = tokio::spawn(dispatch(
        IngressDecision::for_test(selected),
        PreparedDecision::DynamoFrontend(branches),
        "bounded-fanout".to_string(),
        parent.clone(),
        permit,
        IngressDecisionMetrics::for_test(Arc::new(dynamo_metrics::request::Metrics::new())),
        canonical_request(20),
    ));
    tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if engine.observations.lock().unwrap().len() >= 5 {
                break;
            }
            engine.started.notified().await;
        }
    })
    .await
    .unwrap();
    tokio::time::sleep(Duration::from_millis(20)).await;
    {
        let observations = engine.observations.lock().unwrap();
        assert_eq!(observations.len(), 5);
        for sibling in &observations[1..] {
            assert_eq!(sibling.routing.backend_instance_id, Some(41));
            assert_eq!(sibling.routing.dp_rank, Some(3));
        }
    }
    parent.kill();
    let response = tokio::time::timeout(Duration::from_secs(2), task)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(response.status().as_u16(), 499);
    let observations = engine.observations.lock().unwrap();
    assert_eq!(observations.len(), 5);
    for sibling in &observations[1..] {
        assert!(sibling.request_context.is_killed());
        assert!(sibling.stream_context.is_killed());
    }
    assert_eq!(admission.available_permits(), 20);
}

#[tokio::test]
async fn dispatch_pins_siblings_and_isolates_request_salts() {
    let engine = TestEngine::new(EngineBehavior::Success);
    let (response, parent, semaphore) = dispatch_request(engine.clone(), 3, "request-one").await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["x-dynamo-systemone-version"], "1");
    let body = response_body(response).await;
    assert_eq!(
        body["usage"],
        json!({"input_tokens": 6, "output_tokens": 0})
    );
    assert_eq!(
        body["answers"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        ["question-0", "question-1", "question-2"]
    );
    assert!(!parent.is_killed());
    assert_eq!(semaphore.available_permits(), 3);
    let salt = {
        let observations = engine.observations.lock().unwrap();
        assert_eq!(observations.len(), 3);
        let salt = observations[0].native["cache_salt"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(
            base64::engine::general_purpose::URL_SAFE_NO_PAD
                .decode(&salt)
                .unwrap()
                .len(),
            16
        );
        for observation in observations.iter() {
            assert_eq!(
                observation.routing.cache_namespace.as_deref(),
                Some(salt.as_str())
            );
            assert_eq!(observation.native["cache_salt"], salt);
            assert_eq!(
                observation.native["token_ids_logprob"],
                json!([
                    17 + observation.index as u32 * 100,
                    4 + observation.index as u32 * 100
                ])
            );
            assert_eq!(observation.routing.expected_output_tokens, Some(0));
            if observation.index == 0 {
                assert_eq!(observation.routing.backend_instance_id, None);
                assert_eq!(observation.routing.dp_rank, None);
            } else {
                assert_eq!(observation.routing.backend_instance_id, Some(41));
                assert_eq!(observation.routing.dp_rank, Some(3));
            }
        }
        salt
    };
    let (response, _, _) = dispatch_request(engine.clone(), 1, "request-two").await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_ne!(
        engine.observations.lock().unwrap()[3].native["cache_salt"],
        salt
    );
}

#[tokio::test]
async fn sibling_failure_is_atomic_and_cancels_pending_peer() {
    let engine = TestEngine::new(EngineBehavior::MalformedWithPendingSibling);
    let (response, parent, semaphore) = tokio::time::timeout(
        Duration::from_secs(2),
        dispatch_request(engine.clone(), 3, "request"),
    )
    .await
    .expect("sibling failure must terminate without draining the pending peer");
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert!(response_body(response).await.get("answers").is_none());
    assert!(parent.is_killed());
    assert_eq!(semaphore.available_permits(), 3);
    let observations = engine.observations.lock().unwrap();
    let pending_peer = observations
        .iter()
        .find(|observation| observation.index == 2)
        .unwrap();
    assert!(pending_peer.request_context.is_killed());
    assert!(pending_peer.stream_context.is_killed());
}

#[tokio::test]
async fn placement_mismatch_fails_with_unavailable_without_answers() {
    let engine = TestEngine::new(EngineBehavior::PlacementMismatch);
    let (response, parent, semaphore) = dispatch_request(engine, 2, "request").await;
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = response_body(response).await;
    assert!(body.get("answers").is_none());
    assert_eq!(body["detail"], "scoring worker is unavailable");
    assert!(parent.is_killed());
    assert_eq!(semaphore.available_permits(), 2);
}

async fn assert_cancellation(behavior: EngineBehavior) {
    let engine = TestEngine::new(behavior);
    let parent = Context::new(()).context();
    let semaphore = Arc::new(Semaphore::new(2));
    let permit = semaphore.clone().acquire_many_owned(2).await.unwrap();
    let task = tokio::spawn(dispatch(
        IngressDecision::for_test(selection(engine.clone())),
        PreparedDecision::DynamoFrontend(vec![prepared_noul_branch(0), prepared_noul_branch(1)]),
        "request".to_string(),
        parent.clone(),
        permit,
        IngressDecisionMetrics::for_test(Arc::new(dynamo_metrics::request::Metrics::new())),
        canonical_request(2),
    ));
    tokio::time::timeout(Duration::from_secs(2), engine.started.notified())
        .await
        .unwrap();
    parent.kill();
    let response = tokio::time::timeout(Duration::from_secs(2), task)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(response.status().as_u16(), 499);
    assert!(response_body(response).await.get("answers").is_none());
    assert_eq!(semaphore.available_permits(), 2);
    let observations = engine.observations.lock().unwrap();
    assert_eq!(observations.len(), 1);
    assert!(observations[0].request_context.is_killed());
    if matches!(behavior, EngineBehavior::PendingStream) {
        assert!(observations[0].stream_context.is_killed());
    }
}

#[tokio::test]
async fn parent_cancel_interrupts_actual_generate_and_releases_admission() {
    assert_cancellation(EngineBehavior::PendingGenerate).await;
}

#[tokio::test]
async fn parent_cancel_interrupts_actual_stream_and_releases_admission() {
    assert_cancellation(EngineBehavior::PendingStream).await;
}
