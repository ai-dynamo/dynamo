// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Namespace admission exercised through real discovery, TCP workers, and HTTP requests.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;

use anyhow::Result;
use dynamo_decisions::{Distribution, QuestionKind, QuestionOutcome, Usage};
use dynamo_discovery::{ModelManager, ModelWatcher};
use dynamo_error::{DynamoError, ErrorClass, MaybeError};
use dynamo_frontend_protocols::Annotated;
use dynamo_frontend_protocols::openai::chat_completions::{
    NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
};
use dynamo_frontend_protocols::worker::decision::{
    CanonicalDecisionProtocol, DecisionWorkerRequest, DecisionWorkerResponse, WorkerDecisionOutcome,
};
use dynamo_llm::http::service::service_v2::HttpService;
use dynamo_model_card::decision::DECISION_WORKER_V1;
use dynamo_model_card::frontend_config::FrontendApiConfig;
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_model_card::model_type::{ModelInput, ModelType};
use dynamo_model_card::router_config::RouterConfig;
use dynamo_router_protocol::worker_type::WorkerType;
use dynamo_runtime::component::StartedEndpoint;
use dynamo_runtime::discovery::{
    DiscoveryInstance, DiscoveryQuery, DiscoverySpec, EventTransportKind,
};
use dynamo_runtime::distributed::{DiscoveryBackend, DistributedConfig, RequestPlaneMode};
use dynamo_runtime::namespace::{NamespaceFilter, NamespacePrefixMode};
use dynamo_runtime::pipeline::network::Ingress;
use dynamo_runtime::pipeline::{
    AsyncEngine, AsyncEngineContextProvider, ManyOut, ResponseStream, SingleIn, async_trait,
};
use dynamo_runtime::storage::kv;
use dynamo_runtime::{CancellationToken, DistributedRuntime, Runtime};
use reqwest::StatusCode;
use serde_json::{Value, json};

#[path = "common/ports.rs"]
mod ports;

const WINDOW: Duration = Duration::from_secs(10);

// The shared TCP listener is process-global; each test needs its own lifetime.
async fn in_fresh_process(name: &str) -> bool {
    if std::env::var("DYNAMO_NAMESPACE_SCOPE_TEST").as_deref() == Ok(name) {
        return false;
    }
    let output = tokio::time::timeout(
        Duration::from_secs(45),
        tokio::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture"])
            .env("DYNAMO_NAMESPACE_SCOPE_TEST", name)
            .env("DYN_TCP_RPC_HOST", "127.0.0.1")
            .env("DYN_TCP_RPC_PORT", "0")
            .env("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
            .env("DYN_TCP_RESPONSE_STREAM_PORT", "0")
            // CI's Datadog harness reruns a test in the same process, where the shared TCP
            // listener stopped with the first run's runtime. Leave reruns to the parent.
            .env("DD_CIVISIBILITY_ENABLED", "false")
            .kill_on_drop(true)
            .output(),
    )
    .await
    .expect("namespace test subprocess must finish")
    .unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed"),
        "subprocess must execute the selected test: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    true
}

struct EchoWorker(&'static str);

#[async_trait]
impl
    AsyncEngine<
        SingleIn<NvCreateChatCompletionRequest>,
        ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
        anyhow::Error,
    > for EchoWorker
{
    async fn generate(
        &self,
        request: SingleIn<NvCreateChatCompletionRequest>,
    ) -> Result<ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>> {
        let (request, context) = request.transfer(());
        let response = serde_json::from_value(json!({
            "id": "namespace-echo",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": request.inner.model,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": self.0}, "finish_reason": "stop"}],
        }))?;
        Ok(ResponseStream::new(
            Box::pin(futures::stream::once(async move {
                Annotated::from_data(response)
            })),
            context.context(),
        ))
    }
}

fn config() -> DistributedConfig {
    DistributedConfig {
        discovery_backend: DiscoveryBackend::KvStore(kv::Selector::Memory),
        nats_config: None,
        request_plane: RequestPlaneMode::Tcp,
        response_plane: None,
        event_transport_kind: EventTransportKind::Zmq,
    }
}

struct Worker {
    drt: DistributedRuntime,
    serving: StartedEndpoint,
    registration: DiscoveryInstance,
}

impl Worker {
    async fn start(
        runtime: &DistributedRuntime,
        namespace: &str,
        model: &str,
        origin: &'static str,
    ) -> Self {
        let drt = runtime.clone();
        let endpoint = drt
            .namespace(namespace)
            .unwrap()
            .component("workers")
            .unwrap()
            .endpoint("generate");
        let serving = endpoint
            .endpoint_builder()
            .handler(Ingress::for_engine(Arc::new(EchoWorker(origin))).unwrap())
            .start_with_registration()
            .await
            .unwrap();
        let mut card = ModelDeploymentCard::with_name_only(model);
        card.model_input = ModelInput::Text;
        card.model_type = ModelType::Chat;
        card.worker_type = Some(WorkerType::Aggregated);
        card.source_path = Some(format!("namespace-fixture/{model}"));
        Self::register(drt, namespace, serving, &card).await
    }

    async fn register(
        drt: DistributedRuntime,
        namespace: &str,
        serving: StartedEndpoint,
        card: &ModelDeploymentCard,
    ) -> Self {
        let registration = drt
            .discovery()
            .register(
                DiscoverySpec::from_model(
                    namespace.into(),
                    "workers".into(),
                    "generate".into(),
                    card,
                )
                .unwrap(),
            )
            .await
            .unwrap();
        Self {
            drt,
            serving,
            registration,
        }
    }

    async fn shutdown(self) {
        self.drt
            .discovery()
            .unregister(self.registration)
            .await
            .unwrap();
        self.serving.shutdown().await.unwrap();
    }
}

struct Frontend {
    base_url: String,
    client: reqwest::Client,
    manager: Arc<ModelManager>,
    cancel: CancellationToken,
    watch: tokio::task::JoinHandle<()>,
    http: tokio::task::JoinHandle<Result<()>>,
}

impl Frontend {
    async fn start(
        runtime: &DistributedRuntime,
        scope: NamespaceFilter,
        prefix_mode: NamespacePrefixMode,
        decisions_enabled: bool,
    ) -> Self {
        let drt = runtime.clone();
        let (listener, port) = ports::bind_random_port().await;
        let mut api = FrontendApiConfig::default();
        api.set_systemone_enabled(decisions_enabled);
        let service = HttpService::builder()
            .frontend_api_config(api)
            .host("127.0.0.1")
            .port(port)
            .enable_chat_endpoints(true)
            .build()
            .unwrap();
        let manager = service.state().manager_clone();
        let cancel = CancellationToken::new();
        let stream = drt
            .discovery()
            .list_and_watch(DiscoveryQuery::AllModels, Some(cancel.clone()))
            .await
            .unwrap();
        let mut watcher = ModelWatcher::new(
            drt,
            manager.clone(),
            RouterConfig {
                router_mode: dynamo_runtime::pipeline::RouterMode::RoundRobin,
                ..Default::default()
            },
            0,
            None,
            None,
            None,
            service.state().metrics_clone(),
        );
        watcher.set_namespace_prefix_mode(prefix_mode);
        watcher.set_systemone_enabled(decisions_enabled);
        let watcher = Arc::new(watcher);
        let watch = tokio::spawn(watcher.watch(stream, scope));
        let http = service.spawn_with_listener(cancel.clone(), listener).await;
        Self {
            base_url: format!("http://127.0.0.1:{port}"),
            client: reqwest::Client::builder()
                .no_proxy()
                .timeout(WINDOW)
                .build()
                .unwrap(),
            manager,
            cancel,
            watch,
            http,
        }
    }

    async fn wait_namespaces(&self, name: &str, namespaces: &[&str]) {
        tokio::time::timeout(WINDOW, async {
            loop {
                if let Some(model) = self.manager.get_model(name)
                    && self.manager.is_model_ready_to_serve(name)
                    && model.distinct_namespaces_sorted() == namespaces
                {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("expected worker namespaces must become ready");
    }

    async fn chat(&self, model: &str) -> (StatusCode, Value) {
        self.post("chat/completions", &json!({
            "model": model, "messages": [{"role": "user", "content": "identify worker"}], "stream": false, "max_tokens": 1,
        })).await
    }

    async fn post(&self, route: &str, request: &Value) -> (StatusCode, Value) {
        let response = self.post_response(route, request).await;
        (response.status(), response.json().await.unwrap())
    }

    async fn post_response(&self, route: &str, request: &Value) -> reqwest::Response {
        self.client
            .post(format!("{}/v1/{route}", self.base_url))
            .json(request)
            .send()
            .await
            .unwrap()
    }

    async fn assert_origin(&self, model: &str, origin: &str) {
        let (status, response) = self.chat(model).await;
        assert_eq!(status, StatusCode::OK, "{response}");
        assert_eq!(
            response["choices"][0]["message"]["content"], origin,
            "{response}"
        );
    }

    async fn shutdown(self) {
        self.cancel.cancel();
        tokio::time::timeout(WINDOW, self.watch)
            .await
            .unwrap()
            .unwrap();
        tokio::time::timeout(WINDOW, self.http)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }
}

#[tokio::test]
async fn namespace_scope_controls_http_routing_and_worker_rollover() {
    if in_fresh_process("namespace_scope_controls_http_routing_and_worker_rollover").await {
        return;
    }
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_test_writer()
        .try_init();
    let runtime = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(runtime.clone(), config())
        .await
        .unwrap();
    let base = Worker::start(&drt, "default-foo", "foo-model", "base").await;
    let sibling = Worker::start(&drt, "default-foo-bar", "bar-model", "sibling").await;
    let legacy = Worker::start(&drt, "default-foo-legacy", "legacy-model", "legacy").await;
    let literal = NamespaceFilter::from_namespace_and_prefix(None, Some("default-foo"));
    let strict = Frontend::start(
        &drt,
        literal.clone(),
        NamespacePrefixMode::WorkerGeneration,
        false,
    )
    .await;
    let manual = Frontend::start(&drt, literal, NamespacePrefixMode::Literal, false).await;
    let exact = Frontend::start(
        &drt,
        NamespaceFilter::Exact("default-foo".into()),
        NamespacePrefixMode::WorkerGeneration,
        false,
    )
    .await;

    strict.wait_namespaces("foo-model", &["default-foo"]).await;
    strict
        .wait_namespaces("legacy-model", &["default-foo-legacy"])
        .await;
    manual
        .wait_namespaces("bar-model", &["default-foo-bar"])
        .await;
    exact.wait_namespaces("foo-model", &["default-foo"]).await;
    strict.assert_origin("foo-model", "base").await;
    strict.assert_origin("legacy-model", "legacy").await;
    manual.assert_origin("bar-model", "sibling").await;
    exact.assert_origin("foo-model", "base").await;
    assert_eq!(strict.chat("bar-model").await.0, StatusCode::NOT_FOUND);
    assert_eq!(exact.chat("legacy-model").await.0, StatusCode::NOT_FOUND);

    let generation = Worker::start(&drt, "default-foo-1a2b3c4d", "foo-model", "generation").await;
    strict
        .wait_namespaces("foo-model", &["default-foo", "default-foo-1a2b3c4d"])
        .await;
    exact.wait_namespaces("foo-model", &["default-foo"]).await;
    exact.assert_origin("foo-model", "base").await;
    base.shutdown().await;
    strict
        .wait_namespaces("foo-model", &["default-foo-1a2b3c4d"])
        .await;
    for _ in 0..3 {
        strict.assert_origin("foo-model", "generation").await;
        assert_eq!(strict.chat("bar-model").await.0, StatusCode::NOT_FOUND);
    }

    generation.shutdown().await;
    legacy.shutdown().await;
    sibling.shutdown().await;
    strict.shutdown().await;
    manual.shutdown().await;
    exact.shutdown().await;
    runtime.shutdown();
}

#[derive(Default)]
struct CanonicalWorker(AtomicUsize);

#[async_trait]
impl
    AsyncEngine<
        SingleIn<DecisionWorkerRequest>,
        ManyOut<Annotated<DecisionWorkerResponse>>,
        anyhow::Error,
    > for CanonicalWorker
{
    async fn generate(
        &self,
        request: SingleIn<DecisionWorkerRequest>,
    ) -> Result<ManyOut<Annotated<DecisionWorkerResponse>>> {
        self.0.fetch_add(1, Ordering::Relaxed);
        assert_eq!(request.request.model, "decision-model");
        assert!(request.max_input_tokens > 10);
        let [question] = request.request.questions.as_slice() else {
            panic!("only admitted single-question requests should reach the worker");
        };
        assert_eq!(question.kind, QuestionKind::Predicate);
        let input = request.request.input.as_str().expect("expected text input");
        if matches!(input, "reject before stream" | "reject in stream") {
            let error = DynamoError::builder()
                .class(ErrorClass::InvalidRequest)
                .diagnostic("private worker input validation detail")
                .build();
            if input == "reject before stream" {
                return Err(error.into());
            }
            return Ok(ResponseStream::new(
                Box::pin(futures::stream::iter([Annotated::from_err(error)])),
                request.context(),
            ));
        }
        assert_eq!(input, "evidence");
        let result = DecisionWorkerResponse {
            protocol: CanonicalDecisionProtocol::V1,
            outcomes: vec![WorkerDecisionOutcome {
                ordinal: question.ordinal,
                outcome: QuestionOutcome::Answer(Distribution {
                    probabilities: vec![0.75, 0.25],
                    label_mass: None,
                }),
            }],
            usage: Usage {
                input_tokens: 10,
                output_tokens: 7,
                cached_tokens: Some(2),
                reasoning_tokens: 3,
            },
        };
        Ok(ResponseStream::new(
            Box::pin(futures::stream::iter([Annotated::from_data(result)])),
            request.context(),
        ))
    }
}

#[tokio::test]
async fn both_decision_apis_reach_the_canonical_worker_over_tcp() {
    if in_fresh_process("both_decision_apis_reach_the_canonical_worker_over_tcp").await {
        return;
    }
    let runtime = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(runtime.clone(), config())
        .await
        .unwrap();
    let namespace = "canonical-decisions";
    let handler = Arc::new(CanonicalWorker::default());
    let serving = drt
        .namespace(namespace)
        .unwrap()
        .component("workers")
        .unwrap()
        .endpoint("generate")
        .endpoint_builder()
        .handler(Ingress::for_engine(handler.clone()).unwrap())
        .start_with_registration()
        .await
        .unwrap();
    let mut card = ModelDeploymentCard::with_name_only("decision-model");
    card.set_aliases(vec!["public-model".into()]);
    card.model_input = ModelInput::Text;
    card.model_type = ModelType::empty();
    card.worker_type = Some(WorkerType::Aggregated);
    card.runtime_config.runtime_data.insert(
        DECISION_WORKER_V1.into(),
        json!({
            "max_questions": 1, "max_candidates": 2, "question_types": ["Predicate"],
            "measured_cache_reads": true, "prompt_format_version": 1
        }),
    );
    let worker = Worker::register(drt.clone(), namespace, serving, &card).await;
    let frontend = Frontend::start(
        &drt,
        NamespaceFilter::Exact(namespace.into()),
        NamespacePrefixMode::Literal,
        true,
    )
    .await;
    frontend.wait_namespaces(card.name(), &[namespace]).await;

    let predicate = json!({"type": "predicate", "instructions": "Is this evidence?"});
    let noul = json!({"type": "noul", "instructions": "Is this evidence?"});
    for (route, mut request, probability_path, over_limit, error_status, error_code_path) in [
        (
            "decisions",
            json!({"model": "public-model", "input": "evidence", "questions": [predicate]}),
            "/answers/0/probability",
            json!([predicate, predicate]),
            StatusCode::BAD_REQUEST,
            "/error/code",
        ),
        (
            "systemone",
            json!({"model": "public-model", "state": "evidence", "questions": {"evidence": noul}}),
            "/answers/evidence/noul",
            json!({"evidence": noul, "extra": noul}),
            StatusCode::UNPROCESSABLE_ENTITY,
            "/detail/0/type",
        ),
    ] {
        let (status, body) = frontend.post(route, &request).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["model"], "decision-model");
        assert_eq!(body.pointer(probability_path), Some(&json!(0.75)));
        assert_eq!(body["usage"]["output_tokens"], 7);

        let (input_field, expected_error) = if route == "systemone" {
            (
                "state",
                json!({"detail":[{
                    "loc":["body"], "msg":"Invalid request", "type":"invalid_request_error"
                }]}),
            )
        } else {
            (
                "input",
                json!({"error":{
                    "message":"Invalid request", "type":"invalid_request_error",
                    "param":null, "code":"invalid_request_error"
                }}),
            )
        };
        for input in ["reject before stream", "reject in stream"] {
            request[input_field] = json!(input);
            let calls = handler.0.load(Ordering::Relaxed);
            let response = frontend.post_response(route, &request).await;
            assert_eq!(handler.0.load(Ordering::Relaxed), calls + 1);
            assert_eq!(response.status(), error_status, "{route}: {input}");
            let headers = response.headers();
            assert!(uuid::Uuid::parse_str(headers["x-request-id"].to_str().unwrap()).is_ok());
            assert_eq!(headers["x-typesafe-request-id"], headers["x-request-id"]);
            assert_eq!(headers["x-dynamo-systemone-version"], "1");
            assert!(!headers.contains_key("retry-after"));
            assert_eq!(response.json::<Value>().await.unwrap(), expected_error);
        }

        request[input_field] = json!("evidence");
        let calls = handler.0.load(Ordering::Relaxed);
        request["questions"] = over_limit;
        let (status, body) = frontend.post(route, &request).await;
        assert_eq!(status, error_status, "{body}");
        assert_eq!(
            body.pointer(error_code_path).and_then(Value::as_str),
            Some("unsupported_capability")
        );
        assert_eq!(handler.0.load(Ordering::Relaxed), calls);
    }
    assert_eq!(handler.0.load(Ordering::Relaxed), 6);

    worker.shutdown().await;
    frontend.shutdown().await;
    runtime.shutdown();
}
