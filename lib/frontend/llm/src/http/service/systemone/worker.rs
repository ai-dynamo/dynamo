// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use dynamo_discovery::DecisionEngine;
use dynamo_frontend_protocols::worker::decision::{
    CanonicalDecisionProtocol, DecisionWorkerRequest,
};

pub(super) fn prepare(
    request: Arc<CanonicalRequest>,
    max_input_tokens: usize,
    read_kwargs: serde_json::Map<String, serde_json::Value>,
) -> DecisionWorkerRequest {
    DecisionWorkerRequest {
        protocol: CanonicalDecisionProtocol::V1,
        request,
        max_input_tokens,
        read_kwargs,
    }
}

pub(super) async fn execute(
    selection: &SystemOneExecutionSelection,
    worker_request: DecisionWorkerRequest,
    request_id: &str,
    parent: Arc<dyn AsyncEngineContext>,
) -> Result<(Vec<QuestionOutcome>, Usage), DispatchError> {
    selection.validate_dispatch(None).map_err(|_| {
        DispatchError::unavailable("selected worker revision is no longer available")
    })?;
    let DecisionEngine::WorkerCanonicalV1(engine) = &selection.engine else {
        return Err(DispatchError::malformed("incorrect worker execution mode"));
    };
    let request = worker_request.request.clone();
    let max_input_tokens = worker_request.max_input_tokens;
    let context =
        Context::with_id_and_metadata(worker_request, request_id.to_string(), Default::default());
    let child = context.context();
    parent.link_child(child.clone());
    if parent.is_killed() {
        child.kill();
        return Err(DispatchError::cancelled());
    }
    let invalid_request_status = StatusCode::UNPROCESSABLE_ENTITY;
    let mut stream = run_until_killed(parent.as_ref(), engine.generate(context))
        .await
        .ok_or_else(DispatchError::cancelled)?
        .map_err(|cause| backend_error::classify(cause.as_ref(), invalid_request_status))?;
    let stream_context = stream.context();
    if !Arc::ptr_eq(&child, &stream_context) {
        parent.link_child(stream_context.clone());
    }
    if parent.is_killed() {
        stream_context.kill();
        return Err(DispatchError::cancelled());
    }
    let mut result = None;
    loop {
        if parent.is_killed() {
            return Err(DispatchError::cancelled());
        }
        let frame = run_until_killed(parent.as_ref(), stream.next())
            .await
            .ok_or_else(DispatchError::cancelled)?;
        let Some(frame) = frame else { break };
        let Some(output) = frame
            .into_data()
            .map_err(|cause| backend_error::classify_stream(cause, invalid_request_status))?
        else {
            continue;
        };
        if result.replace(output).is_some() {
            return Err(DispatchError::malformed(
                "multiple canonical worker execution results",
            ));
        }
    }
    if parent.is_killed() {
        return Err(DispatchError::cancelled());
    }
    let result = result
        .ok_or_else(|| DispatchError::malformed("missing canonical worker execution result"))?;
    if result.outcomes.len() != request.questions.len()
        || result.usage.input_tokens > max_input_tokens as u64
        || result
            .usage
            .input_tokens
            .checked_add(result.usage.output_tokens)
            .is_none()
        || result
            .usage
            .cached_tokens
            .is_some_and(|cached| cached > result.usage.input_tokens)
        || result.usage.reasoning_tokens > result.usage.output_tokens
        || (selection.capabilities.measured_cache_reads && result.usage.cached_tokens.is_none())
    {
        return Err(DispatchError::malformed(
            "invalid canonical worker outcome count or usage",
        ));
    }
    let outcomes = result
        .outcomes
        .into_iter()
        .zip(&request.questions)
        .map(|(outcome, question)| {
            if outcome.ordinal != question.ordinal {
                return Err(DispatchError::malformed(
                    "canonical worker outcome order differs from request",
                ));
            }
            if let QuestionOutcome::Answer(distribution) = &outcome.outcome {
                distribution
                    .validate(question.candidates.len())
                    .map_err(|cause| DispatchError::malformed(cause.to_string()))?;
            }
            Ok(outcome.outcome)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((outcomes, result.usage))
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use axum::{
        body::{Body, to_bytes},
        http::Request,
    };
    use dynamo_decisions::Distribution;
    use dynamo_frontend_protocols::worker::decision::{
        DecisionWorkerResponse, WorkerDecisionOutcome,
    };
    use dynamo_model_card::decision::{DECISION_WORKER_V1, DecisionExecution};
    use dynamo_runtime::{
        engine::AsyncEngine,
        pipeline::{Error, ResponseStream, SingleIn},
    };
    use serde_json::json;
    use std::sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    };
    use tower::ServiceExt;

    #[derive(Clone, Copy)]
    enum Reply {
        Good,
        Duplicate,
        Missing,
        ErrorAfterResult,
        InvalidDistribution,
        WrongOrdinal,
        InvalidUsage,
        MissingCache,
        ZeroOutput,
        Refusal,
        Cancel,
        CancelOnMetadata,
    }

    struct CanonicalWorker {
        reply: Reply,
        parent: Option<Arc<dyn AsyncEngineContext>>,
        stream_context: Mutex<Option<Arc<dyn AsyncEngineContext>>>,
        stream_polls: Arc<AtomicUsize>,
        requested_model: Mutex<Option<String>>,
        read_kwargs: Mutex<Option<serde_json::Map<String, serde_json::Value>>>,
    }

    impl CanonicalWorker {
        fn new(reply: Reply, parent: Option<Arc<dyn AsyncEngineContext>>) -> Arc<Self> {
            Arc::new(Self {
                reply,
                parent,
                stream_context: Mutex::new(None),
                stream_polls: Arc::new(AtomicUsize::new(0)),
                requested_model: Mutex::new(None),
                read_kwargs: Mutex::new(None),
            })
        }
    }

    #[async_trait]
    impl
        AsyncEngine<
            SingleIn<DecisionWorkerRequest>,
            ManyOut<Annotated<DecisionWorkerResponse>>,
            Error,
        > for CanonicalWorker
    {
        async fn generate(
            &self,
            request: SingleIn<DecisionWorkerRequest>,
        ) -> Result<ManyOut<Annotated<DecisionWorkerResponse>>, Error> {
            assert!(request.max_input_tokens > 0);
            *self.requested_model.lock().unwrap() = Some(request.request.model.clone());
            *self.read_kwargs.lock().unwrap() = Some(request.read_kwargs.clone());

            if let Some(parent) = &self.parent {
                let child = Context::new(()).context();
                *self.stream_context.lock().unwrap() = Some(child.clone());
                if matches!(self.reply, Reply::CancelOnMetadata) {
                    let parent = parent.clone();
                    let polls = self.stream_polls.clone();
                    return Ok(ResponseStream::new(
                        Box::pin(futures::stream::poll_fn(move |_| {
                            let frame = if polls.fetch_add(1, Ordering::SeqCst) == 0 {
                                parent.kill();
                                Annotated::from_annotation("heartbeat", &true).unwrap()
                            } else {
                                Annotated::from_error("collection continued after cancellation")
                            };
                            std::task::Poll::Ready(Some(frame))
                        })),
                        child,
                    ));
                }
                parent.kill();
                return Ok(ResponseStream::new(
                    Box::pin(futures::stream::pending()),
                    child,
                ));
            }
            let outcomes = request
                .request
                .questions
                .iter()
                .map(|question| {
                    let probabilities = if matches!(self.reply, Reply::InvalidDistribution) {
                        vec![0.8, 0.3]
                    } else if question.candidates.len() == 2 {
                        vec![0.8, 0.2]
                    } else {
                        vec![1.0 / question.candidates.len() as f64; question.candidates.len()]
                    };
                    WorkerDecisionOutcome {
                        ordinal: if matches!(self.reply, Reply::WrongOrdinal) {
                            999
                        } else {
                            question.ordinal
                        },
                        outcome: if matches!(self.reply, Reply::Refusal) {
                            QuestionOutcome::Refusal("policy".into())
                        } else {
                            QuestionOutcome::Answer(Distribution {
                                probabilities,
                                label_mass: None,
                            })
                        },
                    }
                })
                .collect();
            let output = DecisionWorkerResponse {
                protocol: CanonicalDecisionProtocol::V1,
                outcomes,
                usage: Usage {
                    input_tokens: 10,
                    output_tokens: if matches!(self.reply, Reply::ZeroOutput) {
                        0
                    } else {
                        7
                    },
                    cached_tokens: if matches!(self.reply, Reply::MissingCache) {
                        None
                    } else if matches!(self.reply, Reply::InvalidUsage) {
                        Some(11)
                    } else {
                        Some(2)
                    },
                    reasoning_tokens: if matches!(self.reply, Reply::ZeroOutput) {
                        0
                    } else {
                        3
                    },
                },
            };
            let frames = match self.reply {
                Reply::Duplicate => vec![
                    Annotated::from_data(output.clone()),
                    Annotated::from_data(output),
                ],
                Reply::Missing => vec![],
                Reply::ErrorAfterResult => vec![
                    Annotated::from_data(output),
                    Annotated::from_error("worker failed after its result"),
                ],
                _ => vec![Annotated::from_data(output)],
            };
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter(frames)),
                request.context(),
            ))
        }
    }

    fn descriptor() -> serde_json::Value {
        json!({"max_questions":8,"max_candidates":64,"question_types":["Predicate","Choice","Score"],
            "measured_cache_reads":true,"prompt_format_version":1})
    }

    fn register(
        state: &Arc<service_v2::State>,
        engine: Arc<CanonicalWorker>,
    ) -> tokio::sync::watch::Sender<Vec<u64>> {
        register_with(state, engine, "worker", descriptor())
    }

    fn register_with(
        state: &Arc<service_v2::State>,
        engine: Arc<CanonicalWorker>,
        namespace: &str,
        capabilities: serde_json::Value,
    ) -> tokio::sync::watch::Sender<Vec<u64>> {
        use dynamo_discovery::WorkerSet;
        use dynamo_model_card::{
            model_card::ModelDeploymentCard,
            model_type::{ModelInput, ModelType},
        };
        use dynamo_router_protocol::worker_type::WorkerType;
        let mut card = ModelDeploymentCard::load_from_disk(
            "tests/data/sample-models/mock-llama-3.1-8b-instruct",
            None,
        )
        .unwrap();
        card.set_name("test-model");
        card.model_input = ModelInput::Tokens;
        card.model_type = ModelType::empty();
        card.worker_type = Some(WorkerType::Aggregated);
        card.runtime_config.max_num_seqs = Some(8);
        card.runtime_config.data_parallel_size = 4;
        let mut capabilities = capabilities;
        if let Some(value) = capabilities
            .as_object_mut()
            .unwrap()
            .remove("supports_read_kwargs")
        {
            card.runtime_config.runtime_data.insert(
                dynamo_model_card::decision::DECISION_READ_KWARGS.into(),
                value,
            );
        }
        card.runtime_config
            .runtime_data
            .insert(DECISION_WORKER_V1.into(), capabilities);
        assert!(matches!(
            card.decision_profile(),
            Some((DecisionExecution::WorkerCanonicalV1, _))
        ));
        let mut workers = WorkerSet::new(namespace.into(), namespace.into(), card);
        workers.set_canonical_decision_engine(engine);
        let (members, receiver) = tokio::sync::watch::channel(vec![41]);
        workers.set_instance_watcher(receiver);
        assert!(
            state
                .manager()
                .add_worker_set("test-model", namespace, workers)
        );
        state.manager().register_alias("public-model", "test-model");
        members
    }

    #[test]
    fn canonical_worker_readiness_uses_enabled_decision_routes() {
        for enabled in [false, true] {
            let mut api = dynamo_model_card::frontend_config::FrontendApiConfig::default();
            api.set_systemone_enabled(enabled);
            let service = service_v2::HttpService::builder()
                .frontend_api_config(api)
                .build()
                .unwrap();
            let state = service.state_clone();
            let _members = register(&state, CanonicalWorker::new(Reply::Good, None));
            let model = state.manager().get_model("test-model").unwrap();
            assert!(model.has_decision_engine());
            assert!(!model.has_chat_engine());
            assert!(!model.has_generate_engine());
            assert!(
                !service.model_endpoint_enabled(
                    dynamo_model_card::endpoint_type::EndpointType::Generate
                )
            );
            assert_eq!(state.model_http_routes_ready(&model), enabled);
        }
    }

    #[tokio::test]
    async fn both_existing_routes_project_native_results_and_retire_workers() {
        let service = service_v2::HttpService::builder().build().unwrap();
        let state = service.state_clone();
        let registry = prometheus::Registry::new();
        state.metrics_clone().register(&registry).unwrap();
        let engine = CanonicalWorker::new(Reply::Good, None);
        let members = register(&state, engine.clone());
        let (_, app) = super::super::router(state.clone(), None);
        let available = state.systemone_admission().available_permits();
        for (path, body) in [
            (
                "/v1/systemone",
                json!({"model":"public-model","state":"test","questions":{
                    "route":{"type":"choice","instructions":"Choose","criteria":{"a":"A","b":"B"}},
                    "urgent":{"type":"noul","instructions":"Urgent?"},
                    "score":{"type":"score","instructions":"Rate","criteria":["Low","High"]}
                }}),
            ),
            (
                "/v1/decisions",
                json!({"model":"public-model","input":"test","questions":[
                    {"type":"choice","instructions":"Choose","choices":[{"value":"a"},{"value":"b"}]},
                    {"type":"predicate","instructions":"Urgent?"},
                    {"type":"score","instructions":"Rate","levels":[{"label":"Low"},{"label":"High"}]}
                ]}),
            ),
        ] {
            let response = tokio::time::timeout(
                std::time::Duration::from_secs(2),
                app.clone().oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(path)
                        .header("content-type", "application/json")
                        .header("x-request-id", "native-http-test")
                        .body(Body::from(serde_json::to_vec(&body).unwrap()))
                        .unwrap(),
                ),
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                engine.requested_model.lock().unwrap().as_deref(),
                Some("test-model"),
            );
            assert!(
                uuid::Uuid::parse_str(response.headers()["x-request-id"].to_str().unwrap()).is_ok()
            );
            assert_eq!(
                response.headers()["x-request-id"],
                response.headers()["x-typesafe-request-id"]
            );
            let body: serde_json::Value =
                serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                    .unwrap();
            assert_eq!(body["model"], "test-model");
            if path == "/v1/decisions" {
                assert_eq!(body["usage"]["output_tokens"], 7);
                assert_eq!(body["usage"]["input_tokens_details"]["cached_tokens"], 2);
                assert_eq!(
                    body["usage"]["output_tokens_details"]["reasoning_tokens"],
                    3
                );
                assert!((body["answers"][0]["confidence"].as_f64().unwrap() - 0.6).abs() < 1e-9);
                assert_eq!(body["answers"][1]["probability"], 0.8);
                assert!((body["answers"][2]["confidence"].as_f64().unwrap() - 0.6).abs() < 1e-9);
            } else {
                assert_eq!(body["answers"]["urgent"]["noul"], 0.8);
            }
            assert_eq!(state.systemone_admission().available_permits(), available);
        }
        let families = registry.gather();
        for (suffix, expected) in [("questions", 6.0), ("input_tokens", 20.0)] {
            let family = families
                .iter()
                .find(|family| family.name().ends_with(&format!("_systemone_{suffix}")))
                .unwrap();
            let histogram = family.get_metric()[0].get_histogram();
            assert_eq!(histogram.sample_count(), 2);
            assert_eq!(histogram.sample_sum(), expected);
        }
        let phases = families
            .iter()
            .find(|family| family.name().ends_with("_systemone_phase_seconds"))
            .unwrap();
        assert!(!phases.get_metric().iter().any(|metric| {
            metric
                .get_label()
                .iter()
                .any(|label| label.name() == "phase" && label.value() == "first_branch")
        }));
        assert!(
            !families
                .iter()
                .any(|family| family.name().ends_with("_systemone_cached_tokens")
                    || family.name().ends_with("_systemone_candidate_ids"))
        );
        let admitted = families
            .iter()
            .find(|family| {
                family
                    .name()
                    .ends_with("_systemone_admitted_branches_total")
            })
            .unwrap();
        assert_eq!(admitted.get_metric()[0].get_counter().value(), 6.0);
        members.send_replace(vec![]);
        assert!(matches!(
            state
                .manager()
                .get_systemone_execution_selection("public-model", |caps| caps.max_candidates >= 2),
            Err(dynamo_discovery::SystemOneSelectionError::Unavailable)
        ));
    }

    #[tokio::test]
    async fn canonical_admission_is_counted_when_worker_results_fail() {
        for (reply, expected) in [
            (Reply::Good, StatusCode::OK),
            (Reply::ErrorAfterResult, StatusCode::SERVICE_UNAVAILABLE),
            (Reply::InvalidUsage, StatusCode::INTERNAL_SERVER_ERROR),
        ] {
            let service = service_v2::HttpService::builder().build().unwrap();
            let state = service.state_clone();
            let registry = prometheus::Registry::new();
            state.metrics_clone().register(&registry).unwrap();
            let _members = register(&state, CanonicalWorker::new(reply, None));
            let available = state.systemone_admission().available_permits();
            let request = dynamo_decisions::parse_request(
                &serde_json::to_vec(&json!({
                    "model":"public-model", "input":"test", "questions":[
                        {"type":"predicate", "instructions":"First?"},
                        {"type":"predicate", "instructions":"Second?"}
                    ]
                }))
                .unwrap(),
                dynamo_decisions::Route::Decisions,
            )
            .unwrap();
            let response = tokio::time::timeout(
                std::time::Duration::from_secs(2),
                super::super::handle_request(
                    state.clone(),
                    "admission-metrics".into(),
                    request,
                    Default::default(),
                ),
            )
            .await
            .unwrap();
            assert_eq!(response.status(), expected);
            assert_eq!(state.systemone_admission().available_permits(), available);
            let families = registry.gather();
            let admitted = families
                .iter()
                .find(|family| {
                    family
                        .name()
                        .ends_with("_systemone_admitted_branches_total")
                })
                .unwrap();
            assert_eq!(admitted.get_metric()[0].get_counter().value(), 2.0);
            let questions = families
                .iter()
                .find(|family| family.name().ends_with("_systemone_questions"))
                .unwrap()
                .get_metric()[0]
                .get_histogram();
            assert_eq!(questions.sample_count(), 1);
            assert_eq!(questions.sample_sum(), 2.0);
            for suffix in ["input_tokens", "candidate_ids"] {
                let work = families
                    .iter()
                    .find(|family| family.name().ends_with(&format!("_systemone_{suffix}")));
                if expected.is_success() && suffix == "input_tokens" {
                    let histogram = work.unwrap().get_metric()[0].get_histogram();
                    assert_eq!(histogram.sample_count(), 1);
                    assert_eq!(histogram.sample_sum(), 10.0);
                } else {
                    assert!(work.is_none());
                }
            }
        }
    }

    fn canonical_request() -> CanonicalRequest {
        dynamo_decisions::parse_request(
            &serde_json::to_vec(&json!({"model":"public-model","input":"test", "questions":[
                {"type":"predicate","instructions":"Urgent?"}
            ]}))
            .unwrap(),
            dynamo_decisions::Route::Decisions,
        )
        .unwrap()
    }

    #[tokio::test]
    async fn worker_capabilities_are_cohort_local_and_controls_are_forwarded() {
        let service = service_v2::HttpService::builder().build().unwrap();
        let state = service.state_clone();
        let mut narrow = descriptor();
        narrow["max_candidates"] = json!(2);
        let _narrow = register_with(
            &state,
            CanonicalWorker::new(Reply::Good, None),
            "narrow",
            narrow,
        );
        let worker = CanonicalWorker::new(Reply::Good, None);
        let mut options_capable = descriptor();
        options_capable["supports_read_kwargs"] = json!(true);
        let wide = register_with(&state, worker.clone(), "wide", options_capable);
        let selection = state
            .manager()
            .get_systemone_execution_selection("public-model", |caps| caps.max_candidates >= 40)
            .unwrap();
        assert_eq!(selection.execution(), DecisionExecution::WorkerCanonicalV1);
        assert_eq!(selection.capabilities.max_candidates, 64);
        let mut request = dynamo_decisions::parse_request(&serde_json::to_vec(&json!({
            "model":"public-model","input":"test","questions":[{"type":"choice","instructions":"Choose",
            "choices":(0..40).map(|i| json!({"value":i.to_string()})).collect::<Vec<_>>()}]
        })).unwrap(),dynamo_decisions::Route::Decisions).unwrap();
        request.temperature = 2.0;
        request
            .chat_template_kwargs
            .insert("worker_policy".into(), json!(true));
        let prepared = prepare(Arc::new(request.clone()), 100, Default::default());
        assert_eq!(prepared.request.temperature, 2.0);
        assert_eq!(prepared.request.chat_template_kwargs["worker_policy"], true);
        let response = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            super::super::handle_request(
                state.clone(),
                "generic-policy".into(),
                request,
                serde_json::from_value(json!({"framework_option":true})).unwrap(),
            ),
        )
        .await
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            worker.read_kwargs.lock().unwrap().as_ref().unwrap()["framework_option"],
            true
        );
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                .unwrap();
        assert_eq!(
            body["answers"][0]["probabilities"]
                .as_array()
                .unwrap()
                .len(),
            40
        );
        wide.send_replace(vec![]);
        assert!(matches!(
            state
                .manager()
                .get_systemone_execution_selection("public-model", |caps| caps.max_candidates
                    >= 40),
            Err(SystemOneSelectionError::Unavailable)
        ));
    }

    #[tokio::test]
    async fn old_workers_cannot_silently_ignore_request_options() {
        let service = service_v2::HttpService::builder().build().unwrap();
        let state = service.state_clone();
        let worker = CanonicalWorker::new(Reply::Good, None);
        let _members = register(&state, worker.clone());
        let before = state.systemone_admission().available_permits();
        let response = super::super::handle_request(
            state.clone(),
            "old-worker-options".into(),
            canonical_request(),
            serde_json::from_value(json!({"framework_option":true})).unwrap(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        assert!(worker.read_kwargs.lock().unwrap().is_none());
        assert_eq!(state.systemone_admission().available_permits(), before);
    }

    #[tokio::test]
    async fn generic_usage_and_refusals_preserve_public_contracts() {
        for (reply, path, expected) in [
            (Reply::ZeroOutput, "/v1/decisions", StatusCode::OK),
            (Reply::Refusal, "/v1/decisions", StatusCode::OK),
            (
                Reply::Refusal,
                "/v1/systemone",
                StatusCode::UNPROCESSABLE_ENTITY,
            ),
            (Reply::MissingCache, "/v1/systemone", StatusCode::OK),
            (
                Reply::MissingCache,
                "/v1/decisions",
                StatusCode::BAD_REQUEST,
            ),
        ] {
            let service = service_v2::HttpService::builder().build().unwrap();
            let state = service.state_clone();
            let mut capabilities = descriptor();
            if matches!(reply, Reply::MissingCache) {
                capabilities["measured_cache_reads"] = json!(false);
            }
            let _members = register_with(
                &state,
                CanonicalWorker::new(reply, None),
                "worker",
                capabilities,
            );
            let (_, app) = super::super::router(state.clone(), None);
            let body = if path == "/v1/decisions" {
                json!({"model":"public-model","input":"test","questions":[{"type":"predicate","instructions":"Question?"}]})
            } else {
                json!({"model":"public-model","state":"test","questions":{"q":{"type":"noul","instructions":"Question?"}}})
            };
            let response = tokio::time::timeout(
                std::time::Duration::from_secs(2),
                app.oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(path)
                        .header("content-type", "application/json")
                        .body(Body::from(serde_json::to_vec(&body).unwrap()))
                        .unwrap(),
                ),
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(response.status(), expected);
            let body: serde_json::Value =
                serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
                    .unwrap();
            if matches!(reply, Reply::ZeroOutput) {
                assert_eq!(body["usage"]["output_tokens"], 0);
            }
            if matches!(reply, Reply::Refusal) && path == "/v1/decisions" {
                assert_eq!(body["answers"][0]["type"], "refusal");
            }
        }
    }

    #[tokio::test]
    async fn cohort_selection_checks_question_types_and_question_limits() {
        let mut predicate_only = descriptor();
        predicate_only["question_types"] = json!(["Predicate"]);
        let mut single_question = descriptor();
        single_question["max_questions"] = json!(1);
        for limited in [predicate_only, single_question] {
            let service = service_v2::HttpService::builder().build().unwrap();
            let state = service.state_clone();
            let _limited = register_with(
                &state,
                CanonicalWorker::new(Reply::Good, None),
                "limited",
                limited,
            );
            let capable = register_with(
                &state,
                CanonicalWorker::new(Reply::Good, None),
                "capable",
                descriptor(),
            );
            let question = json!({"type":"choice","instructions":"Choose", "choices":[{"value":"a"},{"value":"b"}]});
            let request = dynamo_decisions::parse_request(
                &serde_json::to_vec(&json!({"model":"public-model","input":"test", "questions":[question.clone(),question]})).unwrap(),
                dynamo_decisions::Route::Decisions,
            ).unwrap();
            for _ in 0..16 {
                let selection = state
                    .manager()
                    .get_systemone_execution_selection(&request.model, |caps| {
                        request.validate_capabilities(caps).is_ok()
                    })
                    .unwrap();
                assert!(selection.capabilities.supports_choice);
                assert_eq!(selection.capabilities.max_questions, 8);
            }
            capable.send_replace(vec![]);
            assert!(matches!(
                state
                    .manager()
                    .get_systemone_execution_selection(&request.model, |caps| request
                        .validate_capabilities(caps)
                        .is_ok(),),
                Err(SystemOneSelectionError::Unavailable)
            ));
        }
    }

    #[tokio::test]
    async fn malformed_results_are_rejected_after_terminal_collection() {
        for reply in [
            Reply::Duplicate,
            Reply::Missing,
            Reply::ErrorAfterResult,
            Reply::InvalidDistribution,
            Reply::WrongOrdinal,
            Reply::InvalidUsage,
            Reply::MissingCache,
        ] {
            let service = service_v2::HttpService::builder().build().unwrap();
            let state = service.state_clone();
            let _members = register(&state, CanonicalWorker::new(reply, None));
            let selection = state
                .manager()
                .get_systemone_execution_selection("public-model", |caps| caps.max_candidates >= 2)
                .unwrap();
            let request = canonical_request();
            let result = execute(
                &selection,
                prepare(Arc::new(request), 100, Default::default()),
                "test",
                Context::new(()).context(),
            )
            .await;
            let expected = if matches!(reply, Reply::ErrorAfterResult) {
                StatusCode::SERVICE_UNAVAILABLE
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            assert_eq!(result.err().unwrap().status, expected);
        }
    }

    #[tokio::test]
    async fn cancellation_stops_ready_metadata_collection_and_releases_admission() {
        let parent = Context::new(()).context();
        let engine = CanonicalWorker::new(Reply::CancelOnMetadata, Some(parent.clone()));
        let service = service_v2::HttpService::builder().build().unwrap();
        let state = service.state_clone();
        let _members = register(&state, engine.clone());
        let selection = state
            .manager()
            .get_systemone_execution_selection("public-model", |_| true)
            .unwrap();
        let admission = state.systemone_admission();
        let available = admission.available_permits();
        let permit = admission.clone().try_acquire_owned().unwrap();
        let request = Arc::new(canonical_request());
        let response = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            super::super::dispatch(
                selection,
                PreparedDecision::WorkerCanonicalV1(prepare(
                    request.clone(),
                    100,
                    Default::default(),
                )),
                "cancel-ready-metadata".into(),
                parent,
                permit,
                state.metrics_clone(),
                request,
            ),
        )
        .await
        .unwrap();
        assert_eq!(response.status().as_u16(), 499);
        assert_eq!(engine.stream_polls.load(Ordering::SeqCst), 1);
        assert_eq!(admission.available_permits(), available);
        assert!(
            engine
                .stream_context
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .is_killed()
        );
    }

    #[tokio::test]
    async fn cancellation_is_replayed_to_a_late_linked_stream() {
        let parent = Context::new(()).context();
        let engine = CanonicalWorker::new(Reply::Cancel, Some(parent.clone()));
        let service = service_v2::HttpService::builder().build().unwrap();
        let state = service.state_clone();
        let _members = register(&state, engine.clone());
        let selection = state
            .manager()
            .get_systemone_execution_selection("public-model", |caps| caps.max_candidates >= 2)
            .unwrap();
        let request = canonical_request();
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            execute(
                &selection,
                prepare(Arc::new(request), 100, Default::default()),
                "test",
                parent,
            ),
        )
        .await
        .unwrap();
        assert_eq!(result.err().unwrap().status.as_u16(), 499);
        assert!(
            engine
                .stream_context
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .is_killed()
        );
    }
    #[tokio::test]
    async fn canonical_requests_bypass_frontend_preprocessing_but_keep_question_admission() {
        let service = service_v2::HttpService::builder().build().unwrap();
        let state = service.state_clone();
        let _members = register(&state, CanonicalWorker::new(Reply::Good, None));
        let (_, app) = super::super::router(state.clone(), None);
        let preflight = state.systemone_preflight_admission();
        let _preprocessing = preflight
            .clone()
            .try_acquire_many_owned(preflight.available_permits() as u32)
            .unwrap();
        let admission = state.systemone_admission();
        let available = admission.available_permits();
        let request = || {
            Request::builder()
                .method("POST")
                .uri("/v1/decisions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&json!({
                        "model":"public-model", "input":"test", "questions":[{
                            "type":"predicate", "instructions":"Is this a test?"
                        }]
                    }))
                    .unwrap(),
                ))
                .unwrap()
        };
        let response = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            app.clone().oneshot(request()),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(admission.available_permits(), available);
        assert_eq!(preflight.available_permits(), 0);

        let held_admission = admission
            .clone()
            .try_acquire_many_owned(available as u32)
            .unwrap();
        let response = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            app.clone().oneshot(request()),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(
            response.status(),
            dynamo_error::http::overload_status_code()
        );
        assert_eq!(admission.available_permits(), 0);

        drop(held_admission);
        let response =
            tokio::time::timeout(std::time::Duration::from_secs(2), app.oneshot(request()))
                .await
                .unwrap()
                .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(admission.available_permits(), available);
        assert_eq!(preflight.available_permits(), 0);
    }
}
