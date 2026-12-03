// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end tests exercising pluggable model selection in Global Frontend
//! across all three deployment modes (in-process, HTTP webhook, Envoy
//! `ext_proc` gRPC + upstream gateway header) as well as resilience,
//! `/v1/models`, and `/metrics`.

use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue};
use axum::routing::post;
use axum::{Json, Router};
use dynamo_global_common::PoolKey;
use dynamo_global_frontend::{Metrics, PoolSnapshot, ProxyOptions, app_with_options, serve};
use dynamo_global_router::{InFlightTracker, Pool, RoundRobinSelector};
use dynamo_model_selector::proto::envoy::config::core::v3::{
    HeaderValue as EnvoyHeaderValue, HeaderValueOption,
};
use dynamo_model_selector::proto::envoy::service::ext_proc::v3::external_processor_server::{
    ExternalProcessor, ExternalProcessorServer,
};
use dynamo_model_selector::proto::envoy::service::ext_proc::v3::{
    BodyResponse, CommonResponse, HeaderMutation, HeadersResponse, ProcessingRequest,
    ProcessingResponse, processing_request, processing_response,
};
use dynamo_model_selector::{
    BreakerConfig, ExtProcModelSelector, ExtProcSelectorConfig, FailurePolicy, HeaderModelSelector,
    HeaderSelectorConfig, HttpModelSelector, HttpSelectorConfig, ModelCatalogView,
    ModelSelectionDecision, ModelSelectionError, ModelSelectionOutcome, ModelSelectionRequest,
    ModelSelector, ResilienceConfig, ResilientModelSelector, SelectorInputs, SelectorStats,
    VirtualModel,
};
use reqwest::StatusCode;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::{Mutex, mpsc, watch};
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tokio_stream::{Stream, StreamExt};
use tokio_util::sync::CancellationToken;
use tonic::transport::Server as GrpcServer;
use tonic::{Request, Response, Status, Streaming};
use url::Url;

const SMALL_MODEL: &str = "Qwen/Qwen3.5-27B";
const LARGE_MODEL: &str = "Qwen/Qwen3.5-397B-A17B";
const REGION: &str = "us-east-2";

struct Server {
    url: Url,
    cancel: CancellationToken,
}

impl Drop for Server {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap()
}

async fn bind() -> (TcpListener, Url) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    (
        listener,
        format!("http://127.0.0.1:{port}/").parse().unwrap(),
    )
}

async fn wait_until_ok(url: &Url) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while !client()
            .get(url.clone())
            .send()
            .await
            .is_ok_and(|response| response.status().is_success())
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("server did not come up");
}

/// A mock pool frontend that echoes back which pool handled the request,
/// the `model` field it received in the JSON body, and its `content-length`.
async fn mock_pool(pool_name: &'static str) -> Server {
    let app = Router::new().route(
        "/v1/chat/completions",
        post(
            move |headers: HeaderMap, body: axum::body::Bytes| async move {
                let payload: Value = serde_json::from_slice(&body).unwrap();
                let content_length = headers
                    .get("content-length")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned);
                Json(json!({
                    "pool": pool_name,
                    "received_model": payload["model"],
                    "body_len": body.len(),
                    "content_length": content_length,
                }))
            },
        ),
    );
    let (listener, url) = bind().await;
    let cancel = CancellationToken::new();
    let stop = cancel.clone();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(stop.cancelled_owned())
            .await;
    });
    Server { url, cancel }
}

fn make_pool(name: &str, model: &str, url: &Url) -> Pool {
    Pool::new(
        &PoolKey::new(REGION, "dynamo", name).unwrap(),
        model,
        REGION,
        vec![url.clone()],
    )
}

async fn start_global_frontend(
    pools: Vec<Pool>,
    model_selector: Arc<dyn ModelSelector>,
    stats: Option<Arc<SelectorStats>>,
) -> Server {
    let (_tx, rx) = watch::channel(Arc::new(PoolSnapshot::new(pools)));
    let in_flight = Arc::new(InFlightTracker::new());
    let mut metrics = Metrics::new(Some(REGION.to_owned()), in_flight.clone());
    if let Some(stats) = stats {
        metrics = metrics.with_model_selector(stats);
    }
    let router = app_with_options(
        rx,
        Arc::new(RoundRobinSelector::new()),
        in_flight,
        client(),
        metrics,
        ProxyOptions::default().with_model_selector(model_selector),
    );
    let (listener, url) = bind().await;
    let cancel = CancellationToken::new();
    let stop = cancel.clone();
    tokio::spawn(async move {
        let _ = serve(listener, router, stop).await;
    });
    wait_until_ok(&url.join("live").unwrap()).await;
    // Keep `_tx` alive until cancellation so the watch channel does not close.
    let keepalive = cancel.clone();
    tokio::spawn(async move {
        keepalive.cancelled().await;
        drop(_tx);
    });
    Server { url, cancel }
}

/// Custom in-process `ModelSelector` plugin for testing trait integration.
struct InProcessSwitchSelector {
    virtual_models: Vec<VirtualModel>,
    select_calls: Arc<AtomicUsize>,
    outcomes: Arc<Mutex<Vec<ModelSelectionOutcome>>>,
}

#[async_trait]
impl ModelSelector for InProcessSwitchSelector {
    fn name(&self) -> &str {
        "in-process-test"
    }

    fn virtual_models(&self) -> &[VirtualModel] {
        &self.virtual_models
    }

    fn handles_model(&self, requested_model: &str) -> bool {
        requested_model == "auto"
    }

    fn required_inputs(&self) -> SelectorInputs {
        SelectorInputs::HEADERS
            | SelectorInputs::BODY
            | SelectorInputs::CATALOG
            | SelectorInputs::OUTCOME
    }

    async fn select(
        &self,
        request: &ModelSelectionRequest<'_>,
        catalog: &dyn ModelCatalogView,
    ) -> Result<ModelSelectionDecision, ModelSelectionError> {
        self.select_calls.fetch_add(1, Ordering::SeqCst);
        let body_text = request
            .raw_body
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default();
        let chosen = if body_text.contains("hard_task") && catalog.has_model(LARGE_MODEL) {
            LARGE_MODEL
        } else {
            SMALL_MODEL
        };
        Ok(ModelSelectionDecision::new(chosen)
            .with_decision_id("dec-42")
            .with_response_header(
                HeaderName::from_static("x-model-selector"),
                HeaderValue::from_static("in-process-test"),
            ))
    }

    async fn on_outcome(&self, outcome: ModelSelectionOutcome) {
        self.outcomes.lock().await.push(outcome);
    }
}

#[tokio::test]
async fn in_process_selector_rewrites_body_merges_models_and_records_outcome() {
    let small_pool = mock_pool("small").await;
    let large_pool = mock_pool("large").await;

    let select_calls = Arc::new(AtomicUsize::new(0));
    let outcomes = Arc::new(Mutex::new(Vec::new()));
    let selector = Arc::new(InProcessSwitchSelector {
        virtual_models: vec![VirtualModel::new("auto")],
        select_calls: select_calls.clone(),
        outcomes: outcomes.clone(),
    });

    let frontend = start_global_frontend(
        vec![
            make_pool("small", SMALL_MODEL, &small_pool.url),
            make_pool("large", LARGE_MODEL, &large_pool.url),
        ],
        selector,
        None,
    )
    .await;

    // 1. GET /v1/models includes virtual "auto" plus both concrete models.
    let models: Value = client()
        .get(frontend.url.join("v1/models").unwrap())
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let ids: Vec<&str> = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["id"].as_str().unwrap())
        .collect();
    assert!(ids.contains(&"auto"), "missing virtual model: {ids:?}");
    assert!(ids.contains(&SMALL_MODEL));
    assert!(ids.contains(&LARGE_MODEL));

    // 2. Virtual model "auto" with hard_task routes to large pool with rewritten body.
    let resp = client()
        .post(frontend.url.join("v1/chat/completions").unwrap())
        .json(&json!({
            "model": "auto",
            "messages": [{"role": "user", "content": "solve hard_task"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-model-selector")
            .and_then(|v| v.to_str().ok()),
        Some("in-process-test")
    );
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["pool"], "large");
    assert_eq!(body["received_model"], LARGE_MODEL);
    assert_eq!(
        body["content_length"].as_str().unwrap(),
        body["body_len"].as_u64().unwrap().to_string()
    );
    assert_eq!(select_calls.load(Ordering::SeqCst), 1);

    // 3. Concrete model request bypasses the selector completely.
    let resp = client()
        .post(frontend.url.join("v1/chat/completions").unwrap())
        .json(&json!({
            "model": SMALL_MODEL,
            "messages": [{"role": "user", "content": "direct call"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["pool"], "small");
    assert_eq!(body["received_model"], SMALL_MODEL);
    assert_eq!(select_calls.load(Ordering::SeqCst), 1);

    // 4. Async on_outcome callback completes with status 200 and cancelled=false.
    tokio::time::timeout(Duration::from_secs(2), async {
        while outcomes.lock().await.is_empty() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("on_outcome was not invoked");
    let recorded = outcomes.lock().await;
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].requested_model, "auto");
    assert_eq!(recorded[0].selected_model, LARGE_MODEL);
    assert_eq!(recorded[0].decision_id.as_deref(), Some("dec-42"));
    assert_eq!(recorded[0].status, Some(200));
    assert!(!recorded[0].cancelled);
}

#[tokio::test]
async fn http_webhook_selector_routes_strips_credentials_and_posts_outcome() {
    let small_pool = mock_pool("small").await;
    let large_pool = mock_pool("large").await;

    #[derive(Clone, Default)]
    struct WebhookState {
        seen_select: Arc<Mutex<Vec<Value>>>,
        seen_outcomes: Arc<Mutex<Vec<Value>>>,
    }
    let state = WebhookState::default();
    let webhook = Router::new()
        .route(
            "/select",
            post(
                |State(st): State<WebhookState>, Json(payload): Json<Value>| async move {
                    st.seen_select.lock().await.push(payload.clone());
                    let chosen = if payload["body"]["messages"][0]["content"]
                        .as_str()
                        .unwrap_or("")
                        .contains("escalate")
                    {
                        LARGE_MODEL
                    } else {
                        SMALL_MODEL
                    };
                    Json(json!({
                        "model": chosen,
                        "decision_id": "http-dec-1",
                        "response_headers": {
                            "x-router-mode": "http-webhook",
                            "content-length": "0"
                        }
                    }))
                },
            ),
        )
        .route(
            "/outcome",
            post(
                |State(st): State<WebhookState>, Json(payload): Json<Value>| async move {
                    st.seen_outcomes.lock().await.push(payload);
                    StatusCode::NO_CONTENT
                },
            ),
        )
        .with_state(state.clone());

    let (listener, webhook_url) = bind().await;
    let webhook_cancel = CancellationToken::new();
    let stop = webhook_cancel.clone();
    tokio::spawn(async move {
        let _ = axum::serve(listener, webhook)
            .with_graceful_shutdown(stop.cancelled_owned())
            .await;
    });

    let selector = Arc::new(
        HttpModelSelector::new(HttpSelectorConfig {
            url: webhook_url.join("select").unwrap(),
            outcome_url: Some(webhook_url.join("outcome").unwrap()),
            virtual_models: vec!["auto".to_owned()],
            handle_all: false,
            include_body: true,
            include_catalog: true,
            forward_headers: vec![],
            static_headers: Default::default(),
            allow_insecure_http_credentials: false,
            outcome_timeout_ms: 5_000,
        })
        .unwrap(),
    );

    let frontend = start_global_frontend(
        vec![
            make_pool("small", SMALL_MODEL, &small_pool.url),
            make_pool("large", LARGE_MODEL, &large_pool.url),
        ],
        selector,
        None,
    )
    .await;

    let resp = client()
        .post(frontend.url.join("v1/chat/completions").unwrap())
        .header("authorization", "Bearer super-secret-token")
        .header("x-dynamo-session-id", "sess-http-1")
        .json(&json!({
            "model": "auto",
            "messages": [{"role": "user", "content": "please escalate"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-router-mode")
            .and_then(|v| v.to_str().ok()),
        Some("http-webhook")
    );
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["pool"], "large");
    assert_eq!(body["received_model"], LARGE_MODEL);

    // Verify credentials were stripped and session ID + catalog were sent.
    let seen = state.seen_select.lock().await;
    assert_eq!(seen.len(), 1);
    assert!(seen[0]["headers"].get("authorization").is_none());
    assert_eq!(seen[0]["headers"]["x-dynamo-session-id"], "sess-http-1");
    assert_eq!(seen[0]["session"]["session_id"], "sess-http-1");
    assert_eq!(seen[0]["candidates"].as_array().unwrap().len(), 2);

    // Wait for async outcome webhook delivery.
    tokio::time::timeout(Duration::from_secs(2), async {
        while state.seen_outcomes.lock().await.is_empty() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("outcome webhook was not called");
    let outcomes = state.seen_outcomes.lock().await;
    assert_eq!(outcomes[0]["decision_id"], "http-dec-1");
    assert_eq!(outcomes[0]["status"], 200);

    webhook_cancel.cancel();
}

struct MockSwitchyardExtProc {
    active_streams: Arc<AtomicUsize>,
}

fn envoy_hdr(key: &str, value: &str) -> EnvoyHeaderValue {
    EnvoyHeaderValue {
        key: key.to_owned(),
        value: String::new(),
        raw_value: value.as_bytes().to_vec(),
    }
}

#[tonic::async_trait]
impl ExternalProcessor for MockSwitchyardExtProc {
    type ProcessStream =
        Pin<Box<dyn Stream<Item = Result<ProcessingResponse, Status>> + Send + 'static>>;

    async fn process(
        &self,
        request: Request<Streaming<ProcessingRequest>>,
    ) -> Result<Response<Self::ProcessStream>, Status> {
        let mut inbound = request.into_inner();
        let active = self.active_streams.clone();
        active.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = mpsc::channel(4);

        tokio::spawn(async move {
            while let Some(Ok(msg)) = inbound.next().await {
                match msg.request {
                    Some(processing_request::Request::RequestHeaders(_)) => {
                        let _ = tx
                            .send(Ok(ProcessingResponse {
                                response: Some(processing_response::Response::RequestHeaders(
                                    HeadersResponse {
                                        response: Some(CommonResponse::default()),
                                    },
                                )),
                                ..Default::default()
                            }))
                            .await;
                    }
                    Some(processing_request::Request::RequestBody(body)) => {
                        let text = String::from_utf8_lossy(&body.body);
                        let chosen = if text.contains("Traceback") {
                            LARGE_MODEL
                        } else {
                            SMALL_MODEL
                        };
                        let _ = tx
                            .send(Ok(ProcessingResponse {
                                response: Some(processing_response::Response::RequestBody(
                                    BodyResponse {
                                        response: Some(CommonResponse {
                                            header_mutation: Some(HeaderMutation {
                                                set_headers: vec![
                                                    HeaderValueOption {
                                                        header: Some(envoy_hdr(
                                                            "X-Gateway-Model-Name",
                                                            chosen,
                                                        )),
                                                        ..Default::default()
                                                    },
                                                    HeaderValueOption {
                                                        header: Some(envoy_hdr(
                                                            "X-Switchyard-Policy",
                                                            "efficient_first",
                                                        )),
                                                        ..Default::default()
                                                    },
                                                ],
                                                remove_headers: vec![],
                                            }),
                                            ..Default::default()
                                        }),
                                    },
                                )),
                                ..Default::default()
                            }))
                            .await;
                    }
                    _ => {}
                }
            }
            active.fetch_sub(1, Ordering::SeqCst);
        });

        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}

#[tokio::test]
async fn ext_proc_switchyard_selector_routes_end_to_end_and_closes_streams() {
    let small_pool = mock_pool("small").await;
    let large_pool = mock_pool("large").await;

    let active_streams = Arc::new(AtomicUsize::new(0));
    let grpc_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let grpc_addr = grpc_listener.local_addr().unwrap();
    let grpc_server = tokio::spawn({
        let active_streams = active_streams.clone();
        async move {
            GrpcServer::builder()
                .add_service(ExternalProcessorServer::new(MockSwitchyardExtProc {
                    active_streams,
                }))
                .serve_with_incoming(TcpListenerStream::new(grpc_listener))
                .await
                .unwrap();
        }
    });

    let selector = Arc::new(
        ExtProcModelSelector::new(ExtProcSelectorConfig {
            endpoint: format!("http://{grpc_addr}").parse().unwrap(),
            virtual_models: vec!["auto".to_owned()],
            handle_all: false,
            model_header: "x-gateway-model-name".to_owned(),
            forward_headers: vec![],
            connect_timeout_ms: 2_000,
            authority: None,
        })
        .unwrap(),
    );

    let frontend = start_global_frontend(
        vec![
            make_pool("small", SMALL_MODEL, &small_pool.url),
            make_pool("large", LARGE_MODEL, &large_pool.url),
        ],
        selector,
        None,
    )
    .await;

    // Simple prompt -> small pool.
    let resp = client()
        .post(frontend.url.join("v1/chat/completions").unwrap())
        .json(&json!({
            "model": "auto",
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("x-switchyard-policy")
            .and_then(|v| v.to_str().ok()),
        Some("efficient_first")
    );
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["pool"], "small");
    assert_eq!(body["received_model"], SMALL_MODEL);

    // Traceback prompt -> large pool.
    let resp = client()
        .post(frontend.url.join("v1/chat/completions").unwrap())
        .json(&json!({
            "model": "auto",
            "messages": [{"role": "tool", "content": "Traceback (most recent call last):"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["pool"], "large");
    assert_eq!(body["received_model"], LARGE_MODEL);

    // Stream closed immediately after request phase.
    tokio::time::timeout(Duration::from_secs(2), async {
        while active_streams.load(Ordering::SeqCst) != 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("ext_proc streams did not close");

    grpc_server.abort();
}

#[tokio::test]
async fn header_selector_trusts_upstream_envoy_gateway_header() {
    let small_pool = mock_pool("small").await;
    let large_pool = mock_pool("large").await;

    let selector = Arc::new(
        HeaderModelSelector::new(HeaderSelectorConfig {
            header_name: "x-gateway-model-name".to_owned(),
            virtual_models: vec!["auto".to_owned()],
            handle_all: false,
            passthrough_if_missing: true,
        })
        .unwrap(),
    );

    let frontend = start_global_frontend(
        vec![
            make_pool("small", SMALL_MODEL, &small_pool.url),
            make_pool("large", LARGE_MODEL, &large_pool.url),
        ],
        selector,
        None,
    )
    .await;

    // Upstream Envoy stamped X-Gateway-Model-Name -> routes to large pool with rewritten body.
    let resp = client()
        .post(frontend.url.join("v1/chat/completions").unwrap())
        .header("x-gateway-model-name", LARGE_MODEL)
        .json(&json!({
            "model": "auto",
            "messages": [{"role": "user", "content": "routed by envoy"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["pool"], "large");
    assert_eq!(body["received_model"], LARGE_MODEL);
}

struct SlowOrFailingSelector {
    virtual_models: Vec<VirtualModel>,
    delay: Duration,
}

#[async_trait]
impl ModelSelector for SlowOrFailingSelector {
    fn name(&self) -> &str {
        "slow-selector"
    }

    fn virtual_models(&self) -> &[VirtualModel] {
        &self.virtual_models
    }

    fn handles_model(&self, requested_model: &str) -> bool {
        requested_model == "auto"
    }

    async fn select(
        &self,
        _request: &ModelSelectionRequest<'_>,
        _catalog: &dyn ModelCatalogView,
    ) -> Result<ModelSelectionDecision, ModelSelectionError> {
        tokio::time::sleep(self.delay).await;
        Err(ModelSelectionError::Unavailable("backend down".to_owned()))
    }
}

#[tokio::test]
async fn resilient_selector_falls_back_on_timeout_and_exports_metrics() {
    let small_pool = mock_pool("small").await;
    let stats = Arc::new(SelectorStats::default());
    let inner = Arc::new(SlowOrFailingSelector {
        virtual_models: vec![VirtualModel::new("auto")],
        delay: Duration::from_secs(5),
    });
    let selector = Arc::new(ResilientModelSelector::with_stats(
        inner,
        ResilienceConfig {
            timeout_ms: 30,
            max_body_bytes: Some(1024 * 1024),
            breaker: BreakerConfig {
                failures: 3,
                cooldown_ms: 5_000,
            },
            on_failure: FailurePolicy::Fallback {
                model: SMALL_MODEL.to_owned(),
            },
        },
        stats.clone(),
    ));

    let frontend = start_global_frontend(
        vec![make_pool("small", SMALL_MODEL, &small_pool.url)],
        selector,
        Some(stats),
    )
    .await;

    let resp = client()
        .post(frontend.url.join("v1/chat/completions").unwrap())
        .json(&json!({
            "model": "auto",
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["pool"], "small");
    assert_eq!(body["received_model"], SMALL_MODEL);

    let metrics_text = client()
        .get(frontend.url.join("metrics").unwrap())
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        metrics_text
            .contains(r#"dynamo_global_frontend_model_selection_total{outcome="fallback"} 1"#),
        "missing fallback counter:\n{metrics_text}"
    );
    assert!(
        metrics_text
            .contains(r#"dynamo_global_frontend_model_selection_errors_total{kind="timeout"} 1"#),
        "missing timeout counter:\n{metrics_text}"
    );
    assert!(
        metrics_text.contains("dynamo_global_frontend_overhead_model_selection_seconds_count 1"),
        "missing overhead histogram:\n{metrics_text}"
    );
}

#[tokio::test]
async fn resilient_selector_fail_closed_returns_503() {
    let small_pool = mock_pool("small").await;
    let inner = Arc::new(SlowOrFailingSelector {
        virtual_models: vec![VirtualModel::new("auto")],
        delay: Duration::ZERO,
    });
    let selector = Arc::new(ResilientModelSelector::new(
        inner,
        ResilienceConfig {
            timeout_ms: 200,
            max_body_bytes: Some(1024 * 1024),
            breaker: BreakerConfig::default(),
            on_failure: FailurePolicy::FailClosed,
        },
    ));

    let frontend = start_global_frontend(
        vec![make_pool("small", SMALL_MODEL, &small_pool.url)],
        selector,
        None,
    )
    .await;

    let resp = client()
        .post(frontend.url.join("v1/chat/completions").unwrap())
        .json(&json!({
            "model": "auto",
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
}
