// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::engine::PreprocessedRequest;
use async_trait::async_trait;
use dynamo_runtime::discovery::DiscoveryQuery;
#[cfg(feature = "integration")]
use dynamo_runtime::discovery::{DiscoveryInstance, DiscoverySpec};
#[cfg(feature = "integration")]
use dynamo_runtime::distributed_test_utils::create_test_drt_async;
use futures::stream::BoxStream;
use std::sync::Mutex as StdMutex;
use tokio::sync::Notify;

#[tokio::test]
#[serial_test::serial]
async fn encode_ingress_releases_outputs_while_inference_admission_is_full() {
    use crate::engine::{GenerateContext, LLMEngineOutput};
    use dynamo_frontend_protocols::worker::FinishReason;
    use dynamo_runtime::pipeline::{
        InstanceSelector, PushRouter, PushRouterOptions, RouterMode, SingleIn,
    };
    use dynamo_runtime::protocols::{annotated::Annotated, maybe_error::MaybeError};
    use futures::StreamExt;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct OnlyWorker;
    impl InstanceSelector for OnlyWorker {
        fn reads_active_requests(&self) -> bool {
            false
        }
        fn select_instance(
            &self,
            ids: &[u64],
            _: &dyn Fn(u64) -> u64,
            _: &dyn Fn(u64) -> Option<dynamo_runtime::component::DeviceType>,
            _: bool,
        ) -> Option<u64> {
            assert_eq!(ids.len(), 1);
            ids.first().copied()
        }
    }

    // The process-wide TCP listener must outlive every runtime that uses it.
    const CHILD: &str = "DYNAMO_ENCODE_INGRESS_TEST";
    let test_name = concat!(
        module_path!(),
        "::encode_ingress_releases_outputs_while_inference_admission_is_full"
    )
    .split_once("::")
    .unwrap()
    .1;
    if std::env::var(CHILD).as_deref() != Ok(test_name) {
        let mut child = tokio::process::Command::new(std::env::current_exe().unwrap());
        child
            .args(["--exact", test_name, "--nocapture"])
            .env(CHILD, test_name)
            .env("DYN_TCP_RPC_HOST", "127.0.0.1")
            .env("DYN_TCP_RPC_PORT", "0")
            .env("DYN_TCP_RESPONSE_STREAM_HOST", "127.0.0.1")
            .env("DYN_TCP_RESPONSE_STREAM_PORT", "0")
            .kill_on_drop(true);
        let output = tokio::time::timeout(Duration::from_secs(30), child.output())
            .await
            .expect("Encode admission subprocess must finish")
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stdout}\n{stderr}");
        assert!(
            stdout.contains("test result: ok. 1 passed; 0 failed; 0 ignored;"),
            "Encode admission subprocess must run its test: {stdout}\n{stderr}"
        );
        return;
    }

    struct Producer(Arc<AtomicUsize>);

    #[async_trait]
    impl LLMEngine for Producer {
        async fn start(&self, _: u64) -> Result<EngineConfig, DynamoError> {
            Ok(EngineConfig::default())
        }

        fn is_cleanup_request(&self, _: &PreprocessedRequest) -> bool {
            true
        }

        async fn generate(
            &self,
            request: PreprocessedRequest,
            _: GenerateContext,
        ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            if request.is_encoder_result_release() {
                Ok(Box::pin(futures::stream::iter([Ok(
                    LLMEngineOutput::stop(),
                )])))
            } else {
                Ok(Box::pin(futures::stream::pending()))
            }
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            Ok(())
        }
    }

    fn request() -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("producer".to_string())
            .token_ids(Vec::new())
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap()
    }

    temp_env::async_with_vars(
        [
            ("DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT", Some("1")),
            ("DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT", Some("0")),
            (GRACE_PERIOD_ENV, Some("0")),
        ],
        async {
            let endpoint = test_local_endpoint().await;
            let calls = Arc::new(AtomicUsize::new(0));
            let mut worker = Worker::new(
                Arc::new(Producer(calls.clone())),
                WorkerConfig {
                    disaggregation_mode: DisaggregationMode::Encode,
                    ..WorkerConfig::default()
                },
            );
            let engine_config = EngineConfig {
                model: "producer".to_string(),
                ..EngineConfig::default()
            };
            let shutdown = CancellationToken::new();
            let serve = tokio::spawn({
                let shutdown = shutdown.clone();
                let endpoint = endpoint.clone();
                async move {
                    worker
                        .serve_with_orchestrator(&engine_config, endpoint, shutdown)
                        .await
                }
            });
            let client = endpoint.client().await.unwrap();
            tokio::time::timeout(Duration::from_secs(5), async {
                let mut instances = client.instance_source.as_ref().clone();
                while instances.borrow_and_update().is_empty() {
                    instances.changed().await.unwrap();
                }
            })
            .await
            .expect("Encode worker must register");
            let router =
                PushRouter::<PreprocessedRequest, Annotated<LLMEngineOutput>>::from_client_with_options(
                    client,
                    RouterMode::RoundRobin,
                    PushRouterOptions {
                        selectors: Some(Arc::new(|_| Some(Arc::new(OnlyWorker)))),
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            let (cleanup, held) = router
                .select_and_dispatch_with_pinned_route(SingleIn::new(request()))
                .await
                .unwrap();
            let refused = router.round_robin(SingleIn::new(request())).await;
            let error = match refused {
                Err(error) => error.downcast::<DynamoError>().unwrap(),
                Ok(mut stream) => tokio::time::timeout(Duration::from_secs(5), stream.next())
                    .await
                    .expect("ordinary inference must be rejected")
                    .unwrap()
                    .err()
                    .expect("ordinary inference cannot bypass admission"),
            };
            assert_eq!(calls.load(Ordering::SeqCst), 1, "inference was admitted: {error}");
            let mut release = request();
            release.encoder_result = Some(serde_json::json!({"ref": "producer-owned"}));
            release.extra_args = Some(serde_json::json!({"release_encoder_result": true}));
            let mut stream = cleanup.dispatch(SingleIn::new(release)).await.unwrap();
            let ack = tokio::time::timeout(Duration::from_secs(5), stream.next())
                .await
                .expect("release must bypass the full Encode gate")
                .unwrap();
            assert_eq!(ack.data.unwrap().finish_reason, Some(FinishReason::Stop));
            assert_eq!(calls.load(Ordering::SeqCst), 2);
            let refused = cleanup.dispatch(SingleIn::new(request())).await;
            let error = match refused {
                Err(error) => error.downcast::<DynamoError>().unwrap(),
                Ok(mut stream) => tokio::time::timeout(Duration::from_secs(5), stream.next())
                    .await
                    .expect("cleanup must not free the held inference permit")
                    .unwrap()
                    .err()
                    .expect("held inference still fills the gate"),
            };
            assert_eq!(calls.load(Ordering::SeqCst), 2, "inference was admitted: {error}");
            drop(stream);
            drop(held);
            shutdown.cancel();
            tokio::time::timeout(Duration::from_secs(10), serve)
                .await
                .expect("Encode worker must stop")
                .unwrap()
                .unwrap();
        },
    )
    .await;
}

/// Build a real serving `Endpoint` from a test DRT, mirroring how
/// `run_inner` resolves namespace → component → endpoint.
#[cfg(feature = "integration")]
async fn test_endpoint() -> dynamo_runtime::component::Endpoint {
    let drt = create_test_drt_async().await;
    drt.namespace("handoff_ns")
        .unwrap()
        .component("handoff_comp")
        .unwrap()
        .endpoint("generate")
}

/// Build an endpoint with in-memory discovery and the local TCP request
/// plane so lifecycle tests do not require an external NATS server.
async fn test_local_endpoint() -> dynamo_runtime::component::Endpoint {
    let runtime = dynamo_runtime::Runtime::from_current().unwrap();
    let config = dynamo_runtime::distributed::DistributedConfig::process_local();
    let drt = dynamo_runtime::DistributedRuntime::new(runtime, config)
        .await
        .unwrap();
    drt.namespace("lifecycle_ns")
        .unwrap()
        .component("lifecycle_comp")
        .unwrap()
        .endpoint("generate")
}

/// Mock engine that records endpoint/control lifecycle calls, lets a test
/// force `on_endpoint_ready` to fail, and advertises configurable
/// control/update sets.
struct HandoffMockEngine {
    log: Arc<StdMutex<Vec<&'static str>>>,
    endpoint_ready_should_fail: bool,
    controls: Vec<String>,
    updates: Vec<String>,
    readiness: Option<tokio::sync::watch::Receiver<bool>>,
}

impl HandoffMockEngine {
    fn new(
        endpoint_ready_should_fail: bool,
        controls: Vec<String>,
        updates: Vec<String>,
    ) -> (Arc<Self>, Arc<StdMutex<Vec<&'static str>>>) {
        let log = Arc::new(StdMutex::new(Vec::new()));
        let eng = Arc::new(Self {
            log: log.clone(),
            endpoint_ready_should_fail,
            controls,
            updates,
            readiness: None,
        });
        (eng, log)
    }

    /// A mock that reports `readiness` and advertises `controls`.
    fn with_readiness(
        controls: Vec<String>,
        readiness: tokio::sync::watch::Receiver<bool>,
    ) -> (Arc<Self>, Arc<StdMutex<Vec<&'static str>>>) {
        let log = Arc::new(StdMutex::new(Vec::new()));
        let eng = Arc::new(Self {
            log: log.clone(),
            endpoint_ready_should_fail: false,
            controls,
            updates: Vec::new(),
            readiness: Some(readiness),
        });
        (eng, log)
    }
}

#[async_trait]
impl LLMEngine for HandoffMockEngine {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        Ok(EngineConfig {
            model: "mock".to_string(),
            ..EngineConfig::default()
        })
    }

    async fn generate(
        &self,
        _request: PreprocessedRequest,
        _ctx: crate::engine::GenerateContext,
    ) -> Result<BoxStream<'static, Result<crate::engine::LLMEngineOutput, DynamoError>>, DynamoError>
    {
        unreachable!("not used in handoff tests")
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        Ok(())
    }

    async fn supported_controls(&self) -> Result<Vec<String>, DynamoError> {
        self.log.lock().unwrap().push("supported_controls");
        Ok(self.controls.clone())
    }

    fn validate_engine_control(
        &self,
        control: &str,
        body: &serde_json::Value,
    ) -> Result<(), DynamoError> {
        self.log.lock().unwrap().push("validate_engine_control");
        if control == "pause_generation"
            && body.get("mode").and_then(serde_json::Value::as_str) == Some("malformed")
        {
            return Err(err(
                ErrorType::Backend(BackendError::InvalidArgument),
                "pause_generation mode must be abort, wait, or keep",
            ));
        }
        Ok(())
    }

    async fn engine_control(
        &self,
        control: String,
        body: serde_json::Value,
    ) -> Result<serde_json::Value, DynamoError> {
        self.log.lock().unwrap().push("engine_control");
        self.validate_engine_control(&control, &body)?;
        if control == "wake_up"
            && body
                .get("tags")
                .and_then(serde_json::Value::as_array)
                .is_some_and(|tags| !tags.is_empty())
        {
            Ok(serde_json::json!({
                "status": "partially_awake",
                "is_sleeping": true,
            }))
        } else if control == "wake_up" {
            Ok(serde_json::json!({"status": "awake"}))
        } else {
            Ok(serde_json::json!({"status": "paused"}))
        }
    }

    async fn supported_updates(&self) -> Result<Vec<String>, DynamoError> {
        self.log.lock().unwrap().push("supported_updates");
        Ok(self.updates.clone())
    }

    async fn engine_update(
        &self,
        _update: String,
        _body: serde_json::Value,
    ) -> Result<serde_json::Value, DynamoError> {
        self.log.lock().unwrap().push("engine_update");
        Ok(serde_json::json!({"status": "updated"}))
    }

    async fn on_endpoint_ready(
        &self,
        _endpoint: dynamo_runtime::component::Endpoint,
    ) -> Result<(), DynamoError> {
        self.log.lock().unwrap().push("on_endpoint_ready");
        if self.endpoint_ready_should_fail {
            Err(err(
                ErrorType::Backend(BackendError::Unknown),
                "synthetic on_endpoint_ready failure",
            ))
        } else {
            Ok(())
        }
    }

    fn readiness(&self) -> Option<tokio::sync::watch::Receiver<bool>> {
        self.readiness.clone()
    }
}

/// Engine that overrides only the required methods, so it inherits the
/// trait-default `on_endpoint_ready` / `supported_controls`.
struct DefaultsEngine;

#[async_trait]
impl LLMEngine for DefaultsEngine {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        Ok(EngineConfig::default())
    }

    async fn generate(
        &self,
        _request: PreprocessedRequest,
        _ctx: crate::engine::GenerateContext,
    ) -> Result<BoxStream<'static, Result<crate::engine::LLMEngineOutput, DynamoError>>, DynamoError>
    {
        unreachable!("not used in handoff tests")
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        Ok(())
    }
}

/// The trait default `on_endpoint_ready` is a no-op that succeeds against a
/// real `Endpoint`.
#[cfg(feature = "integration")]
#[tokio::test]
async fn default_on_endpoint_ready_is_noop() {
    let endpoint = test_endpoint().await;
    let engine = Arc::new(DefaultsEngine);
    engine
        .on_endpoint_ready(endpoint)
        .await
        .expect("default on_endpoint_ready must succeed");
}

/// `serve_with_orchestrator` runs `on_endpoint_ready` before
/// `register_engine_controls` and `register_engine_updates`. Drive the same
/// three production calls in that order and assert: (1) the handoff is
/// observed before the engine is asked for its controls/updates, and (2) the
/// advertised control lands under `control/<name>` and the advertised update
/// under `update/<name>` in the DRT's engine-route registry, so
/// `/engine/control/<name>` and `/engine/update/<name>` become routable.
#[cfg(feature = "integration")]
#[tokio::test]
async fn handoff_precedes_registration_and_populates_namespaced_registry() {
    let endpoint = test_endpoint().await;
    let (engine, log) = HandoffMockEngine::new(
        false,
        vec!["start_profile".to_string()],
        vec!["load_lora".to_string()],
    );
    let worker = Worker::new(engine, WorkerConfig::default());

    // Mirror serve_with_orchestrator's handoff + registration calls exactly.
    worker
        .engine
        .on_endpoint_ready(endpoint.clone())
        .await
        .expect("handoff should succeed");
    worker
        .register_engine_controls(&endpoint)
        .await
        .expect("control registration should succeed");
    worker
        .register_engine_updates(&endpoint)
        .await
        .expect("update registration should succeed");
    worker.register_model_taint_update_route(&endpoint);

    let recorded = log.lock().unwrap().clone();
    assert_eq!(
        recorded,
        vec![
            "on_endpoint_ready",
            "supported_controls",
            "supported_updates"
        ],
        "endpoint handoff must happen before controls/updates are enumerated/registered"
    );
    let routes = endpoint.drt().engine_routes();
    assert!(
        routes.get("control/start_profile").is_some(),
        "advertised control must be registered under control/<name>"
    );
    assert!(
        routes.get("update/load_lora").is_some(),
        "advertised update must be registered under update/<name>"
    );
    assert!(
        routes.get(MODEL_TAINT_UPDATE_ROUTE).is_some(),
        "model taint updates must be registered for every common worker"
    );
    // Bare (unprefixed) keys must NOT be registered by the unified Worker.
    assert!(
        routes.get("start_profile").is_none(),
        "control must not be registered under its bare name"
    );
    assert!(
        routes.get("load_lora").is_none(),
        "update must not be registered under its bare name"
    );
}

/// Regression: malformed pause fields could unregister a serving worker
/// before validation, removing healthy capacity; this test catches it at
/// the engine-route/discovery boundary.
#[tokio::test]
async fn malformed_pause_does_not_execute_or_unregister_worker() {
    let endpoint = test_local_endpoint().await;
    endpoint.register_endpoint_instance().await.unwrap();
    let (engine, log) =
        HandoffMockEngine::new(false, vec!["pause_generation".to_string()], Vec::new());
    let worker = Worker::new(engine, WorkerConfig::default());
    worker
        .register_engine_controls(&endpoint)
        .await
        .expect("control registration should succeed");

    let callback = endpoint
        .drt()
        .engine_routes()
        .get("control/pause_generation")
        .unwrap();
    let response = callback(serde_json::json!({"mode": "malformed"}))
        .await
        .unwrap();

    assert!(control_response_is_error(&response));
    assert!(
        !log.lock().unwrap().contains(&"engine_control"),
        "malformed input must be rejected before engine execution"
    );
    let endpoint_id = endpoint.id();
    let instances = endpoint
        .drt()
        .discovery()
        .list(DiscoveryQuery::Endpoint {
            namespace: endpoint_id.namespace,
            component: endpoint_id.component,
            endpoint: endpoint_id.name,
        })
        .await
        .unwrap();
    assert_eq!(instances.len(), 1, "worker must remain in discovery");
}

/// Regression: known system URLs could reach an unstarted engine during
/// startup or mutate it after shutdown began; this test catches both at the
/// registered engine-route boundary.
#[tokio::test]
async fn administrative_routes_reject_outside_the_serving_lifecycle() {
    let endpoint = test_local_endpoint().await;
    let (engine, log) = HandoffMockEngine::new(
        false,
        vec!["start_profile".to_string()],
        vec!["load_lora".to_string()],
    );
    let worker = Worker::new(engine, WorkerConfig::default());
    worker.register_engine_controls(&endpoint).await.unwrap();
    worker.register_engine_updates(&endpoint).await.unwrap();
    let routes = endpoint.drt().engine_routes();
    let control = routes.get("control/start_profile").unwrap();
    let update = routes.get("update/load_lora").unwrap();

    for expected_state in ["starting", "shutting down"] {
        for callback in [&control, &update] {
            let response = callback(serde_json::json!({})).await.unwrap();
            assert!(control_response_is_error(&response));
            assert!(
                response["message"]
                    .as_str()
                    .is_some_and(|message| message.contains(expected_state)),
                "unexpected lifecycle response: {response}"
            );
        }
        if expected_state == "starting" {
            worker.begin_engine_route_shutdown().await;
        }
    }

    let recorded = log.lock().unwrap();
    assert!(!recorded.contains(&"engine_control"));
    assert!(!recorded.contains(&"engine_update"));
}

/// Regression: a tags-only wake could re-advertise a worker whose KV cache
/// or scheduler remained asleep, sending generation traffic to an unusable
/// engine; this test catches it at the discovery boundary.
#[tokio::test]
async fn partial_wake_does_not_register_the_serving_endpoint() {
    let endpoint = test_local_endpoint().await;
    let (engine, _) = HandoffMockEngine::new(false, vec!["wake_up".to_string()], Vec::new());
    let worker = Worker::new(engine, WorkerConfig::default());
    worker.register_engine_controls(&endpoint).await.unwrap();
    worker.activate_engine_routes().await;

    let callback = endpoint
        .drt()
        .engine_routes()
        .get("control/wake_up")
        .unwrap();
    let response = callback(serde_json::json!({"tags": ["weights"]}))
        .await
        .unwrap();
    assert_eq!(
        response,
        serde_json::json!({"status": "partially_awake", "is_sleeping": true})
    );

    let endpoint_id = endpoint.id();
    let instances = endpoint
        .drt()
        .discovery()
        .list(DiscoveryQuery::Endpoint {
            namespace: endpoint_id.namespace,
            component: endpoint_id.component,
            endpoint: endpoint_id.name,
        })
        .await
        .unwrap();
    assert!(
        instances.is_empty(),
        "partially awake worker must stay hidden"
    );
}

/// Regression: shutdown could unregister an endpoint while an in-flight
/// resume later re-registered it, leaving a stale routable worker. The
/// callback must be cancelled and release the lifecycle guard promptly.
#[tokio::test]
async fn shutdown_cancels_inflight_resume_before_final_unregister() {
    let endpoint = test_local_endpoint().await;
    endpoint.register_endpoint_instance().await.unwrap();
    let worker = Worker::new(Arc::new(DefaultsEngine), WorkerConfig::default());
    worker.activate_engine_routes().await;

    let entered = Arc::new(Notify::new());
    let callback: EngineRouteCallback = Arc::new({
        let entered = entered.clone();
        move |_| {
            let entered = entered.clone();
            Box::pin(async move {
                entered.notify_one();
                std::future::pending::<()>().await;
                unreachable!("pending callback must be cancelled by shutdown")
            })
        }
    });
    let callback = wrap_engine_control_callback(
        "resume_generation".to_string(),
        callback,
        EngineKind::Llm(Arc::new(DefaultsEngine)),
        endpoint.clone(),
        worker.engine_route_lifecycle.clone(),
        worker.engine_route_mutation.clone(),
        worker.engine_route_shutdown.clone(),
    );
    let request = tokio::spawn(async move { callback(serde_json::json!({})).await.unwrap() });
    entered.notified().await;

    tokio::time::timeout(Duration::from_secs(1), worker.begin_engine_route_shutdown())
        .await
        .expect("shutdown must cancel the in-flight control");
    endpoint.unregister_endpoint_instance().await.unwrap();
    let response = request.await.unwrap();
    assert!(control_response_is_error(&response));

    let endpoint_id = endpoint.id();
    let instances = endpoint
        .drt()
        .discovery()
        .list(DiscoveryQuery::Endpoint {
            namespace: endpoint_id.namespace,
            component: endpoint_id.component,
            endpoint: endpoint_id.name,
        })
        .await
        .unwrap();
    assert!(
        instances.is_empty(),
        "shutdown must leave no stale endpoint"
    );
}

/// Regression: independent administrative calls could queue behind a slow
/// discovery-mutating control when all routes shared one exclusive mutex,
/// causing unbounded operator-visible latency; this test catches it at the
/// registered route-callback boundary.
#[tokio::test]
async fn direct_control_does_not_wait_for_discovery_mutation() {
    let endpoint = test_local_endpoint().await;
    let worker = Worker::new(Arc::new(DefaultsEngine), WorkerConfig::default());
    worker.activate_engine_routes().await;

    let entered = Arc::new(Notify::new());
    let resume_callback: EngineRouteCallback = Arc::new({
        let entered = entered.clone();
        move |_| {
            let entered = entered.clone();
            Box::pin(async move {
                entered.notify_one();
                std::future::pending::<()>().await;
                unreachable!("pending callback must be cancelled by shutdown")
            })
        }
    });
    let resume_callback = wrap_engine_control_callback(
        "resume_generation".to_string(),
        resume_callback,
        EngineKind::Llm(Arc::new(DefaultsEngine)),
        endpoint.clone(),
        worker.engine_route_lifecycle.clone(),
        worker.engine_route_mutation.clone(),
        worker.engine_route_shutdown.clone(),
    );
    let resume_request =
        tokio::spawn(async move { resume_callback(serde_json::json!({})).await.unwrap() });
    entered.notified().await;

    let direct_callback: EngineRouteCallback =
        Arc::new(|_| Box::pin(async { Ok(serde_json::json!({"status": "profiled"})) }));
    let direct_callback = wrap_engine_control_callback(
        "start_profile".to_string(),
        direct_callback,
        EngineKind::Llm(Arc::new(DefaultsEngine)),
        endpoint,
        worker.engine_route_lifecycle.clone(),
        worker.engine_route_mutation.clone(),
        worker.engine_route_shutdown.clone(),
    );
    let response = tokio::time::timeout(
        Duration::from_secs(1),
        direct_callback(serde_json::json!({})),
    )
    .await
    .expect("direct control must not wait for discovery mutation")
    .unwrap();
    assert_eq!(response, serde_json::json!({"status": "profiled"}));

    worker.begin_engine_route_shutdown().await;
    assert!(control_response_is_error(&resume_request.await.unwrap()));
}

async fn serving_instances(endpoint: &dynamo_runtime::component::Endpoint) -> usize {
    let endpoint_id = endpoint.id();
    endpoint
        .drt()
        .discovery()
        .list(DiscoveryQuery::Endpoint {
            namespace: endpoint_id.namespace,
            component: endpoint_id.component,
            endpoint: endpoint_id.name,
        })
        .await
        .unwrap()
        .len()
}

async fn wait_for_serving_instances(
    endpoint: &dynamo_runtime::component::Endpoint,
    expected: usize,
) {
    tokio::time::timeout(Duration::from_secs(5), async {
        while serving_instances(endpoint).await != expected {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("discovery never reached {expected} serving instances"));
}

/// A serving worker with pause and resume controls, registered in discovery.
async fn pausable_worker() -> (dynamo_runtime::component::Endpoint, Worker) {
    let endpoint = test_local_endpoint().await;
    endpoint.register_endpoint_instance().await.unwrap();
    let (engine, _) = HandoffMockEngine::new(
        false,
        vec![
            "pause_generation".to_string(),
            "resume_generation".to_string(),
        ],
        Vec::new(),
    );
    let worker = Worker::new(engine, WorkerConfig::default());
    worker.register_engine_controls(&endpoint).await.unwrap();
    worker.activate_engine_routes().await;
    (endpoint, worker)
}

async fn control_answer(
    endpoint: &dynamo_runtime::component::Endpoint,
    name: &str,
) -> serde_json::Value {
    let callback = endpoint
        .drt()
        .engine_routes()
        .get(&format!("control/{name}"))
        .unwrap();
    callback(serde_json::json!({})).await.unwrap()
}

async fn control(endpoint: &dynamo_runtime::component::Endpoint, name: &str) {
    let response = control_answer(endpoint, name).await;
    assert!(!control_response_is_error(&response), "{response}");
}

/// A serving worker whose engine reports readiness (`true` at first), with
/// pause and resume controls, registered in discovery.
struct ReadinessWorker {
    endpoint: dynamo_runtime::component::Endpoint,
    worker: Worker,
    ready: tokio::sync::watch::Sender<bool>,
    log: Arc<StdMutex<Vec<&'static str>>>,
}

async fn readiness_worker() -> ReadinessWorker {
    let endpoint = test_local_endpoint().await;
    endpoint.register_endpoint_instance().await.unwrap();
    let (ready, readiness) = tokio::sync::watch::channel(true);
    let (engine, log) = HandoffMockEngine::with_readiness(
        vec![
            "pause_generation".to_string(),
            "resume_generation".to_string(),
        ],
        readiness,
    );
    let worker = Worker::new(engine, WorkerConfig::default());
    worker.register_engine_controls(&endpoint).await.unwrap();
    worker.activate_engine_routes().await;
    ReadinessWorker {
        endpoint,
        worker,
        ready,
        log,
    }
}

/// Follow the engine's readiness as a serving worker does, and let the
/// follower take the receiver and make its first pass before returning.
async fn start_following(w: &ReadinessWorker) -> tokio::task::JoinHandle<()> {
    let endpoint = w.endpoint.clone();
    let lifecycle = w.worker.engine_route_lifecycle.clone();
    let mutation = w.worker.engine_route_mutation.clone();
    let shutdown = w.worker.engine_route_shutdown.clone();
    let following = tokio::spawn(async move {
        follow_engine_readiness(&endpoint, &lifecycle, &mutation, &shutdown).await
    });
    settle(&w.worker).await;
    following
}

/// Let the follower act on what was sent or asked, then wait behind it for
/// the discovery lock (granted in order), so a check after this sees its
/// pass.
async fn settle(worker: &Worker) {
    yield_to_others().await;
    drop(worker.engine_route_mutation.lock().await);
}

/// Wait, with a time limit, until a gate step or a held callback is
/// reached, so a regression fails the test instead of hanging it.
async fn wait_entered(entered: &Notify) {
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("the call never reached its hold");
}

/// Join a task, with a time limit, so a regression fails the test
/// instead of hanging it.
async fn join<T>(task: tokio::task::JoinHandle<T>, what: &str) -> T {
    tokio::time::timeout(Duration::from_secs(5), task)
        .await
        .unwrap_or_else(|_| panic!("{what} never finished"))
        .unwrap()
}

/// Begin shutting down engine routes, with a time limit.
async fn shut_down(worker: &Worker) {
    tokio::time::timeout(Duration::from_secs(5), worker.begin_engine_route_shutdown())
        .await
        .expect("shutdown never finished");
}

async fn install_gate(worker: &Worker, steps: Vec<GateStep>) -> Arc<DiscoveryGate> {
    let gate = DiscoveryGate::new(steps);
    worker.engine_route_mutation.lock().await.discovery_gate = Some(gate.clone());
    gate
}

/// A `Hold` step (before the call) and its two notifies.
fn hold() -> (GateStep, Arc<Notify>, Arc<Notify>) {
    let (entered, release) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
    let step = GateStep::Hold {
        entered: entered.clone(),
        release: release.clone(),
    };
    (step, entered, release)
}

/// A `HoldAfterCall` step (after the call took effect) and its two
/// notifies.
fn hold_after_call() -> (GateStep, Arc<Notify>, Arc<Notify>) {
    let (entered, release) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
    let step = GateStep::HoldAfterCall {
        entered: entered.clone(),
        release: release.clone(),
    };
    (step, entered, release)
}

/// A resume control whose engine call notifies `entered`, then waits for
/// `release`, while it holds the discovery lock.
fn held_resume(
    w: &ReadinessWorker,
    entered: Arc<Notify>,
    release: Arc<Notify>,
) -> EngineRouteCallback {
    let callback: EngineRouteCallback = Arc::new(move |_| {
        let (entered, release) = (entered.clone(), release.clone());
        Box::pin(async move {
            entered.notify_one();
            release.notified().await;
            Ok(serde_json::json!({"status": "resumed"}))
        })
    });
    wrap_engine_control_callback(
        "resume_generation".to_string(),
        callback,
        EngineKind::Llm(Arc::new(DefaultsEngine)),
        w.endpoint.clone(),
        w.worker.engine_route_lifecycle.clone(),
        w.worker.engine_route_mutation.clone(),
        w.worker.engine_route_shutdown.clone(),
    )
}

/// An endpoint whose discovery is the file store, which refuses to remove
/// an instance that is not there.
async fn file_store_endpoint(store: &std::path::Path) -> dynamo_runtime::component::Endpoint {
    let config = dynamo_runtime::distributed::DistributedConfig {
        discovery_backend: dynamo_runtime::distributed::DiscoveryBackend::KvStore(
            dynamo_runtime::storage::kv::Selector::File(store.to_path_buf()),
        ),
        ..dynamo_runtime::distributed::DistributedConfig::process_local()
    };
    let drt = dynamo_runtime::DistributedRuntime::new(
        dynamo_runtime::Runtime::from_current().unwrap(),
        config,
    )
    .await
    .unwrap();
    drt.namespace("lifecycle_ns")
        .unwrap()
        .component("lifecycle_comp")
        .unwrap()
        .endpoint("generate")
}

/// A worker paused through a control stays out of discovery when the engine
/// reports ready again; only the resume control returns it.
#[tokio::test]
async fn engine_readiness_never_registers_a_control_paused_worker() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;

    control(&w.endpoint, "pause_generation").await;
    settle(&w.worker).await;
    assert_eq!(serving_instances(&w.endpoint).await, 0);
    // The engine withdraws readiness while paused, then reports it again
    // before the operator resumes.
    w.ready.send_replace(false);
    settle(&w.worker).await;
    w.ready.send_replace(true);
    settle(&w.worker).await;
    assert_eq!(
        serving_instances(&w.endpoint).await,
        0,
        "engine readiness must not undo a control pause"
    );

    control(&w.endpoint, "resume_generation").await;
    assert_eq!(serving_instances(&w.endpoint).await, 1);
    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// While the engine takes no new requests, a resume control leaves the
/// worker out of discovery; the engine's return registers it.
#[tokio::test]
async fn resume_waits_for_engine_readiness() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;

    w.ready.send_replace(false);
    wait_for_serving_instances(&w.endpoint, 0).await;
    control(&w.endpoint, "pause_generation").await;
    control(&w.endpoint, "resume_generation").await;
    assert_eq!(
        serving_instances(&w.endpoint).await,
        0,
        "a resume must not register an engine that takes no new requests"
    );

    w.ready.send_replace(true);
    wait_for_serving_instances(&w.endpoint, 1).await;
    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// A follower already waiting for the discovery-mutation lock when shutdown
/// begins never registers the worker, although readiness is back. (A
/// serving `Worker` drops its follower before shutdown; this covers the
/// lock and the shutdown token on their own.)
#[tokio::test]
async fn engine_readiness_registers_nothing_after_shutdown_begins() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;

    w.ready.send_replace(false);
    wait_for_serving_instances(&w.endpoint, 0).await;
    let held = w.worker.engine_route_mutation.lock().await;
    w.ready.send_replace(true);
    // The test runtime has one thread, so yielding runs the follower until
    // it waits for the held lock.
    for _ in 0..10 {
        tokio::task::yield_now().await;
    }
    assert!(!following.is_finished());
    let shutdown = w.worker.begin_engine_route_shutdown();
    tokio::pin!(shutdown);
    // Shutdown cancels engine routes, then waits for the held lock.
    tokio::time::timeout(Duration::from_millis(50), &mut shutdown)
        .await
        .expect_err("shutdown waits for the held lock");
    drop(held);
    tokio::time::timeout(Duration::from_secs(1), shutdown)
        .await
        .expect("shutdown must not wait for following");
    tokio::time::timeout(Duration::from_secs(1), following)
        .await
        .expect("following must stop once shutdown begins")
        .unwrap();
    assert_eq!(serving_instances(&w.endpoint).await, 0);
}

/// The test runtime has one thread, so yielding runs the other tasks until
/// each waits, for example for a held lock.
async fn yield_to_others() {
    for _ in 0..10 {
        tokio::task::yield_now().await;
    }
}

/// Wait for the discovery lock behind the tasks already waiting for it
/// (the lock is granted in order), then count the serving instances.
fn probe_discovery(
    worker: &Worker,
    endpoint: &dynamo_runtime::component::Endpoint,
) -> tokio::task::JoinHandle<usize> {
    let mutation = worker.engine_route_mutation.clone();
    let endpoint = endpoint.clone();
    tokio::spawn(async move {
        let _held = mutation.lock().await;
        serving_instances(&endpoint).await
    })
}

/// While the follower waits for the lock behind a control, readiness turns
/// `true` and then `false`, and a resume waits behind the follower. The
/// resume reads the latest value under the lock, so it leaves the endpoint
/// out of discovery.
#[tokio::test]
async fn resume_waits_for_readiness_that_changed_while_following_waited() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;
    w.ready.send_replace(false);
    wait_for_serving_instances(&w.endpoint, 0).await;
    control(&w.endpoint, "pause_generation").await;
    settle(&w.worker).await;

    // The held lock stands for a control that is still running.
    let held = w.worker.engine_route_mutation.lock().await;
    w.ready.send_replace(true);
    yield_to_others().await;
    w.ready.send_replace(false);
    let resume = tokio::spawn({
        let endpoint = w.endpoint.clone();
        async move { control(&endpoint, "resume_generation").await }
    });
    yield_to_others().await;
    let probe = probe_discovery(&w.worker, &w.endpoint);
    yield_to_others().await;
    drop(held);
    join(resume, "the resume").await;
    assert_eq!(
        join(probe, "the probe").await,
        0,
        "a resume must not register an engine whose latest readiness is false"
    );

    w.ready.send_replace(true);
    wait_for_serving_instances(&w.endpoint, 1).await;
    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// The follower applies the readiness it reads under the lock, not a value
/// that changed while it waited for the lock.
#[tokio::test]
async fn engine_readiness_never_applies_a_value_that_changed_while_it_waited() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;

    let held = w.worker.engine_route_mutation.lock().await;
    w.ready.send_replace(false);
    yield_to_others().await;
    w.ready.send_replace(true);
    let probe = probe_discovery(&w.worker, &w.endpoint);
    yield_to_others().await;
    drop(held);
    assert_eq!(
        join(probe, "the probe").await,
        1,
        "following must not withdraw an engine whose latest readiness is true"
    );

    // Following still follows.
    w.ready.send_replace(false);
    wait_for_serving_instances(&w.endpoint, 0).await;
    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// Readiness that turns "not ready" and back before the follower runs
/// wakes it once, and it applies the latest value: the endpoint stays.
#[tokio::test]
async fn readiness_that_returns_before_the_follower_runs_keeps_the_endpoint() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;

    let held = w.worker.engine_route_mutation.lock().await;
    w.ready.send_replace(false);
    w.ready.send_replace(true);
    yield_to_others().await; // the follower waits first
    let probe = probe_discovery(&w.worker, &w.endpoint);
    yield_to_others().await; // the probe waits second
    drop(held);
    assert_eq!(
        join(probe, "the probe").await,
        1,
        "following must apply the latest readiness, not one it replaced"
    );

    w.ready.send_replace(false);
    wait_for_serving_instances(&w.endpoint, 0).await;
    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// Several readiness changes before the follower runs end at the latest
/// value, here "not ready", which withdraws the endpoint.
#[tokio::test]
async fn readiness_that_ends_not_ready_after_several_changes_withdraws() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;

    let held = w.worker.engine_route_mutation.lock().await;
    w.ready.send_replace(false);
    w.ready.send_replace(true);
    w.ready.send_replace(false);
    yield_to_others().await; // the follower waits first
    let probe = probe_discovery(&w.worker, &w.endpoint);
    yield_to_others().await; // the probe waits second
    drop(held);
    assert_eq!(
        join(probe, "the probe").await,
        0,
        "following must apply the latest readiness"
    );

    w.ready.send_replace(true);
    wait_for_serving_instances(&w.endpoint, 1).await;
    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// After a resume left registering to the follower, several readiness
/// changes in a row end at the latest value each time.
#[tokio::test]
async fn several_changes_after_a_deferred_resume_end_at_the_latest_value() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;
    w.ready.send_replace(false);
    wait_for_serving_instances(&w.endpoint, 0).await;
    // Neither control makes a discovery call: the endpoint is already
    // out, and the resume reads "not ready".
    control(&w.endpoint, "pause_generation").await;
    control(&w.endpoint, "resume_generation").await;
    assert_eq!(serving_instances(&w.endpoint).await, 0);

    for (values, expected) in [([true, false, true], 1), ([false, true, false], 0)] {
        let held = w.worker.engine_route_mutation.lock().await;
        for value in values {
            w.ready.send_replace(value);
        }
        yield_to_others().await; // the follower waits first
        let probe = probe_discovery(&w.worker, &w.endpoint);
        yield_to_others().await; // the probe waits second
        drop(held);
        assert_eq!(
            join(probe, "the probe").await,
            expected,
            "following must apply the latest of {values:?}"
        );
    }

    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// A resume that takes the discovery lock before the follower has seen
/// "not ready" leaves the endpoint out; readiness returning registers it.
#[tokio::test]
async fn resume_before_the_follower_sees_not_ready_stays_out() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;
    control(&w.endpoint, "pause_generation").await;
    settle(&w.worker).await;
    assert_eq!(serving_instances(&w.endpoint).await, 0);

    // The held lock stands for a control that is still running.
    let held = w.worker.engine_route_mutation.lock().await;
    let resume = tokio::spawn({
        let endpoint = w.endpoint.clone();
        async move { control_answer(&endpoint, "resume_generation").await }
    });
    yield_to_others().await; // the resume waits first
    let probe = probe_discovery(&w.worker, &w.endpoint);
    yield_to_others().await; // the probe waits second
    w.ready.send_replace(false);
    yield_to_others().await; // the follower waits third
    drop(held);

    let answer = join(resume, "the resume").await;
    assert!(!control_response_is_error(&answer), "{answer}");
    assert_eq!(
        join(probe, "the probe").await,
        0,
        "a resume must not register an engine whose latest readiness is not SERVING"
    );

    w.ready.send_replace(true);
    wait_for_serving_instances(&w.endpoint, 1).await;
    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// A resume while the endpoint is in discovery, before the follower has
/// seen "not ready", leaves the endpoint out: it withdraws it itself.
#[tokio::test]
async fn a_resume_before_the_follower_sees_not_ready_withdraws_a_registered_endpoint() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;

    // The held lock stands for a control that is still running.
    let held = w.worker.engine_route_mutation.lock().await;
    let resume = tokio::spawn({
        let endpoint = w.endpoint.clone();
        async move { control_answer(&endpoint, "resume_generation").await }
    });
    yield_to_others().await; // the resume waits first
    let probe = probe_discovery(&w.worker, &w.endpoint);
    yield_to_others().await; // the probe waits second
    w.ready.send_replace(false);
    yield_to_others().await; // the follower waits third
    drop(held);

    let answer = join(resume, "the resume").await;
    assert!(!control_response_is_error(&answer), "{answer}");
    assert_eq!(
        join(probe, "the probe").await,
        0,
        "a resume must not keep an engine whose latest readiness is not SERVING in discovery"
    );

    w.ready.send_replace(true);
    wait_for_serving_instances(&w.endpoint, 1).await;
    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// Readiness that turns "not ready" while a resume's engine call runs
/// keeps the endpoint out: the resume reads it after the call.
#[tokio::test]
async fn readiness_lost_during_a_resume_keeps_the_endpoint_out() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;
    control(&w.endpoint, "pause_generation").await;
    settle(&w.worker).await;
    assert_eq!(serving_instances(&w.endpoint).await, 0);

    let (entered, release) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
    let resume = held_resume(&w, entered.clone(), release.clone());
    let resume = tokio::spawn(async move { resume(serde_json::json!({})).await.unwrap() });
    wait_entered(&entered).await; // the resume holds the lock, inside the engine call
    let probe = probe_discovery(&w.worker, &w.endpoint);
    yield_to_others().await; // the probe waits first
    w.ready.send_replace(false);
    yield_to_others().await; // the follower waits second
    release.notify_one();

    let answer = join(resume, "the resume").await;
    assert!(!control_response_is_error(&answer), "{answer}");
    assert_eq!(
        join(probe, "the probe").await,
        0,
        "a resume must not register an engine whose readiness turned NOT_SERVING during the resume call"
    );

    w.ready.send_replace(true);
    wait_for_serving_instances(&w.endpoint, 1).await;
    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// Readiness that returns while the follower's unregister is in flight
/// gets another pass, which registers the endpoint again.
#[tokio::test]
async fn readiness_back_during_an_unregister_ends_registered() {
    let w = readiness_worker().await;
    let (first, first_entered, first_release) = hold();
    let (second, second_entered, second_release) = hold();
    let gate = install_gate(&w.worker, vec![first, second]).await;
    let following = start_following(&w).await;

    w.ready.send_replace(false);
    wait_entered(&first_entered).await; // the unregister is in flight
    w.ready.send_replace(true);
    first_release.notify_one();
    wait_entered(&second_entered).await; // another pass started a register
    second_release.notify_one();
    settle(&w.worker).await;

    assert_eq!(gate.attempts(), [false, true]);
    assert_eq!(serving_instances(&w.endpoint).await, 1);
    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// Readiness lost while the follower's register is in flight gets another
/// pass, which withdraws the endpoint again.
#[tokio::test]
async fn readiness_lost_during_a_register_ends_withdrawn() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;
    w.ready.send_replace(false);
    wait_for_serving_instances(&w.endpoint, 0).await;
    let (first, first_entered, first_release) = hold();
    let (second, second_entered, second_release) = hold();
    let gate = install_gate(&w.worker, vec![first, second]).await;

    w.ready.send_replace(true);
    wait_entered(&first_entered).await; // the register is in flight
    w.ready.send_replace(false);
    // The register lands: for a moment the endpoint is in while readiness
    // is "not ready".
    first_release.notify_one();
    wait_entered(&second_entered).await; // another pass started an unregister
    second_release.notify_one();
    settle(&w.worker).await;

    assert_eq!(gate.attempts(), [true, false]);
    assert_eq!(serving_instances(&w.endpoint).await, 0);
    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// Readiness lost while a resume's register is in flight: the resume
/// answers OK, and the follower's next pass withdraws the endpoint.
#[tokio::test]
async fn readiness_lost_during_a_resume_register_ends_withdrawn() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;
    control(&w.endpoint, "pause_generation").await;
    settle(&w.worker).await;
    let (step, entered, release) = hold();
    let gate = install_gate(&w.worker, vec![step]).await;

    let resume = tokio::spawn({
        let endpoint = w.endpoint.clone();
        async move { control_answer(&endpoint, "resume_generation").await }
    });
    wait_entered(&entered).await; // the resume read "ready"; its register is in flight
    w.ready.send_replace(false);
    release.notify_one();

    let answer = join(resume, "the resume").await;
    assert!(!control_response_is_error(&answer), "{answer}");
    wait_for_serving_instances(&w.endpoint, 0).await;
    assert_eq!(gate.attempts(), [true, false]);
    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// A follower change that fails leaves discovery as it was, and the
/// follower makes it again after the retry interval.
#[tokio::test]
async fn a_failed_follower_change_is_retried_until_discovery_matches() {
    let w = readiness_worker().await;
    let gate = install_gate(&w.worker, vec![GateStep::Fail]).await;
    let following = start_following(&w).await;
    tokio::time::pause();

    w.ready.send_replace(false);
    settle(&w.worker).await;
    // Nothing went idle since the pause, so the retry timer has not fired.
    assert_eq!(gate.attempts(), [false]);
    assert_eq!(
        serving_instances(&w.endpoint).await,
        1,
        "a failed unregister leaves the endpoint where it was"
    );

    // Virtual time: the runtime goes idle and the clock jumps to the
    // follower's retry timer.
    tokio::time::sleep(READINESS_RETRY_INTERVAL).await;
    settle(&w.worker).await;
    assert_eq!(gate.attempts(), [false, false]);
    assert_eq!(serving_instances(&w.endpoint).await, 0);

    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// A follower unregister that failed leaves discovery unknown, so a pause
/// right after still makes its own unregister call.
#[tokio::test]
async fn a_pause_after_a_failed_follower_change_still_unregisters() {
    let w = readiness_worker().await;
    let gate = install_gate(&w.worker, vec![GateStep::Fail]).await;
    let following = start_following(&w).await;
    tokio::time::pause();

    w.ready.send_replace(false);
    settle(&w.worker).await;
    assert_eq!(serving_instances(&w.endpoint).await, 1);

    // Nothing goes idle, so the retry timer cannot fire first.
    control(&w.endpoint, "pause_generation").await;
    assert_eq!(serving_instances(&w.endpoint).await, 0);
    settle(&w.worker).await;
    assert_eq!(
        gate.attempts(),
        [false, false],
        "the pause must make its own unregister call"
    );

    control(&w.endpoint, "resume_generation").await;
    assert_eq!(
        serving_instances(&w.endpoint).await,
        0,
        "the live readiness is still not SERVING"
    );
    w.ready.send_replace(true);
    wait_for_serving_instances(&w.endpoint, 1).await;
    assert_eq!(gate.attempts(), [false, false, true]);
    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// A pause whose unregister fails answers the error and never reaches the
/// engine. It holds nothing: the follower makes the call for the wanted
/// state again, and readiness alone still moves the endpoint.
#[tokio::test]
async fn a_pause_whose_unregister_fails_does_not_run_and_changes_nothing() {
    let w = readiness_worker().await;
    let gate = install_gate(&w.worker, vec![GateStep::Fail]).await;
    let following = start_following(&w).await;

    let answer = control_answer(&w.endpoint, "pause_generation").await;
    assert!(control_response_is_error(&answer), "{answer}");
    assert!(
        answer["message"].as_str().is_some_and(|message| message
            .contains("failed to unregister endpoint before /engine/control/pause_generation")),
        "{answer}"
    );
    // The follower's pass that the pause asked for registers again,
    // because the failed call's outcome is unknown.
    settle(&w.worker).await;
    assert!(!w.log.lock().unwrap().contains(&"engine_control"));
    assert_eq!(serving_instances(&w.endpoint).await, 1);
    assert_eq!(gate.attempts(), [false, true]);

    w.ready.send_replace(false);
    wait_for_serving_instances(&w.endpoint, 0).await;
    // No hold was left behind: readiness alone returns the endpoint.
    w.ready.send_replace(true);
    wait_for_serving_instances(&w.endpoint, 1).await;
    assert_eq!(gate.attempts(), [false, true, false, true]);
    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// A resume whose register fails answers with the error, and the
/// follower, asked before the call, registers the endpoint at once.
#[tokio::test]
async fn a_resume_whose_register_fails_answers_the_error_and_following_retries() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;
    control(&w.endpoint, "pause_generation").await;
    settle(&w.worker).await;
    let gate = install_gate(&w.worker, vec![GateStep::Fail]).await;

    let answer = control_answer(&w.endpoint, "resume_generation").await;
    assert!(control_response_is_error(&answer), "{answer}");
    let message = answer["message"].as_str().unwrap_or_default();
    assert!(
        message.contains(
            "engine resumed but re-registration failed after /engine/control/resume_generation"
        ) && message.contains("retry /engine/control/resume_generation to rejoin discovery"),
        "{answer}"
    );
    // No readiness change and no retry timer: only the resume's request
    // for a pass registers the endpoint.
    wait_for_serving_instances(&w.endpoint, 1).await;
    assert_eq!(gate.attempts(), [true, true]);
    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// Without readiness there is no follower: a resume whose register fails
/// answers with the error, and retrying the resume registers, as before.
#[tokio::test]
async fn without_readiness_a_failed_resume_register_waits_for_a_retried_resume() {
    let (endpoint, worker) = pausable_worker().await;
    control(&endpoint, "pause_generation").await;
    let gate = install_gate(&worker, vec![GateStep::Fail]).await;

    let answer = control_answer(&endpoint, "resume_generation").await;
    assert!(control_response_is_error(&answer), "{answer}");
    assert_eq!(serving_instances(&endpoint).await, 0);
    control(&endpoint, "resume_generation").await;
    assert_eq!(serving_instances(&endpoint).await, 1);
    assert_eq!(gate.attempts(), [true, true]);
    worker.begin_engine_route_shutdown().await;
}

/// A follower change that took effect and then failed leaves discovery
/// unknown, so the next pass makes its call even when readiness has
/// already turned back.
#[tokio::test]
async fn a_change_that_took_effect_but_failed_is_made_again() {
    let w = readiness_worker().await;
    let gate = install_gate(&w.worker, vec![GateStep::FailAfterCall]).await;
    let following = start_following(&w).await;
    tokio::time::pause();

    w.ready.send_replace(false);
    settle(&w.worker).await; // the unregister took effect, then failed
    assert_eq!(serving_instances(&w.endpoint).await, 0);

    // Readiness returns before the retry timer, as when vLLM's readiness
    // watch reconnects. Nothing goes idle, so only the change wakes the
    // follower.
    w.ready.send_replace(true);
    settle(&w.worker).await;
    assert_eq!(gate.attempts(), [false, true]);
    assert_eq!(
        serving_instances(&w.endpoint).await,
        1,
        "a call whose outcome is unknown must be made again"
    );

    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// A resume that reads "not ready" while the endpoint is still in (the
/// follower's unregister failed), and fails to withdraw it, answers OK;
/// the follower, asked before the call, withdraws it at once.
#[tokio::test]
async fn a_resume_that_cannot_withdraw_a_lagging_endpoint_answers_ok_and_following_retries() {
    let w = readiness_worker().await;
    let gate = install_gate(&w.worker, vec![GateStep::Fail, GateStep::Fail]).await;
    let following = start_following(&w).await;
    tokio::time::pause();

    w.ready.send_replace(false);
    settle(&w.worker).await; // the follower's unregister failed; its timer is armed
    assert_eq!(serving_instances(&w.endpoint).await, 1);

    let answer = control_answer(&w.endpoint, "resume_generation").await;
    assert!(!control_response_is_error(&answer), "{answer}");
    assert_eq!(serving_instances(&w.endpoint).await, 1);
    // Nothing went idle, so the retry timer has not fired: only the
    // resume's request for a pass withdraws the endpoint.
    settle(&w.worker).await;
    assert_eq!(serving_instances(&w.endpoint).await, 0);
    assert_eq!(gate.attempts(), [false, false, false]);

    w.ready.send_replace(true);
    wait_for_serving_instances(&w.endpoint, 1).await;
    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// Without readiness, a resume whose register took effect but failed
/// leaves discovery unknown, so the next pause still unregisters.
#[tokio::test]
async fn without_readiness_a_pause_after_a_register_that_took_effect_but_failed_unregisters() {
    let (endpoint, worker) = pausable_worker().await;
    control(&endpoint, "pause_generation").await;
    let gate = install_gate(&worker, vec![GateStep::FailAfterCall]).await;

    let answer = control_answer(&endpoint, "resume_generation").await;
    assert!(control_response_is_error(&answer), "{answer}");
    assert_eq!(
        serving_instances(&endpoint).await,
        1,
        "the register took effect"
    );
    control(&endpoint, "pause_generation").await;
    assert_eq!(
        serving_instances(&endpoint).await,
        0,
        "a paused engine must not stay in discovery"
    );
    assert_eq!(gate.attempts(), [true, false]);
    worker.begin_engine_route_shutdown().await;
}

/// A second pause-type control while the endpoint is already out of
/// discovery does not remove it again, so it also succeeds on a store that
/// refuses to remove a missing instance.
#[tokio::test]
async fn two_pause_controls_in_a_row_on_a_file_store_both_succeed() {
    let store = tempfile::tempdir().unwrap();
    let endpoint = file_store_endpoint(store.path()).await;
    endpoint.register_endpoint_instance().await.unwrap();
    let (engine, log) = HandoffMockEngine::new(
        false,
        vec![
            "pause_generation".to_string(),
            "sleep".to_string(),
            "resume_generation".to_string(),
        ],
        Vec::new(),
    );
    let worker = Worker::new(engine, WorkerConfig::default());
    worker.register_engine_controls(&endpoint).await.unwrap();
    worker.activate_engine_routes().await;

    control(&endpoint, "pause_generation").await;
    wait_for_serving_instances(&endpoint, 0).await;
    control(&endpoint, "sleep").await;
    let engine_calls = log
        .lock()
        .unwrap()
        .iter()
        .filter(|call| **call == "engine_control")
        .count();
    assert_eq!(engine_calls, 2, "both controls reach the engine");
    control(&endpoint, "resume_generation").await;
    wait_for_serving_instances(&endpoint, 1).await;
    worker.begin_engine_route_shutdown().await;
    endpoint.drt().shutdown();
}

/// An engine that drops its readiness sender while ready stops the
/// following and leaves the endpoint in; the controls still work, on the
/// last value.
#[tokio::test]
async fn a_dropped_readiness_sender_while_ready_keeps_the_endpoint() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;
    let ReadinessWorker {
        endpoint,
        worker,
        ready,
        ..
    } = w;
    drop(ready);

    tokio::time::timeout(Duration::from_secs(1), following)
        .await
        .expect("following must stop once the sender drops")
        .unwrap();
    assert_eq!(serving_instances(&endpoint).await, 1);
    control(&endpoint, "pause_generation").await;
    assert_eq!(serving_instances(&endpoint).await, 0);
    control(&endpoint, "resume_generation").await;
    assert_eq!(serving_instances(&endpoint).await, 1);
    worker.begin_engine_route_shutdown().await;
}

/// A sender dropped while the endpoint is withdrawn leaves it out: the
/// last value, "not ready", stays in force, so a resume does not register.
#[tokio::test]
async fn a_dropped_readiness_sender_while_withdrawn_keeps_the_endpoint_out() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;
    w.ready.send_replace(false);
    wait_for_serving_instances(&w.endpoint, 0).await;
    let ReadinessWorker {
        endpoint,
        worker,
        ready,
        ..
    } = w;
    drop(ready);

    tokio::time::timeout(Duration::from_secs(1), following)
        .await
        .expect("following must stop once the sender drops")
        .unwrap();
    control(&endpoint, "resume_generation").await;
    assert_eq!(serving_instances(&endpoint).await, 0);
    worker.begin_engine_route_shutdown().await;
}

/// A value sent right before the sender drops is still applied before the
/// following stops.
#[tokio::test]
async fn a_value_sent_just_before_the_sender_drops_is_applied() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;
    let ReadinessWorker {
        endpoint,
        worker,
        ready,
        ..
    } = w;
    ready.send_replace(false);
    drop(ready);

    tokio::time::timeout(Duration::from_secs(1), following)
        .await
        .expect("following must stop once the sender drops")
        .unwrap();
    assert_eq!(serving_instances(&endpoint).await, 0);
    worker.begin_engine_route_shutdown().await;
}

/// A sender dropped right after a failed call does not end the following
/// at once: the follower retries the call on its schedule, with the last
/// value in force, and stops only once it succeeds.
#[tokio::test]
async fn a_dropped_readiness_sender_after_a_failed_call_retries_it_first() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;
    let gate = install_gate(&w.worker, vec![GateStep::Fail]).await;
    let ReadinessWorker {
        endpoint,
        worker,
        ready,
        ..
    } = w;
    ready.send_replace(false);
    settle(&worker).await; // the follower's unregister fails
    assert_eq!(gate.attempts(), [false]);
    assert_eq!(serving_instances(&endpoint).await, 1);
    drop(ready);

    join(following, "the follower").await;
    assert_eq!(
        gate.attempts(),
        [false, false],
        "the failed unregister must be retried before following stops"
    );
    assert_eq!(serving_instances(&endpoint).await, 0);
    shut_down(&worker).await;
}

/// Shutdown during the follower's register cancels it: nothing registers.
#[tokio::test]
async fn shutdown_during_a_follower_register_registers_nothing() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;
    w.ready.send_replace(false);
    wait_for_serving_instances(&w.endpoint, 0).await;
    let (step, entered, release) = hold();
    let gate = install_gate(&w.worker, vec![step]).await;

    w.ready.send_replace(true);
    wait_entered(&entered).await; // the register waits before discovery
    tokio::time::timeout(
        Duration::from_secs(1),
        w.worker.begin_engine_route_shutdown(),
    )
    .await
    .expect("shutdown must cancel the register in flight");
    tokio::time::timeout(Duration::from_secs(1), following)
        .await
        .expect("following must stop once shutdown begins")
        .unwrap();
    release.notify_one();
    yield_to_others().await;

    assert_eq!(gate.attempts(), [true]);
    assert_eq!(serving_instances(&w.endpoint).await, 0);
}

/// Shutdown during a resume's register cancels it: the resume answers
/// that the worker is shutting down, and nothing registers.
#[tokio::test]
async fn shutdown_during_a_resume_register_registers_nothing() {
    let (endpoint, worker) = pausable_worker().await;
    control(&endpoint, "pause_generation").await;
    let (step, entered, release) = hold();
    let gate = install_gate(&worker, vec![step]).await;

    let resume = tokio::spawn({
        let endpoint = endpoint.clone();
        async move { control_answer(&endpoint, "resume_generation").await }
    });
    wait_entered(&entered).await; // the register waits before discovery
    tokio::time::timeout(Duration::from_secs(1), worker.begin_engine_route_shutdown())
        .await
        .expect("shutdown must cancel the register in flight");
    let answer = join(resume, "the resume").await;
    assert!(control_response_is_error(&answer), "{answer}");
    assert!(
        answer["message"]
            .as_str()
            .is_some_and(|message| message.contains("shutting down")),
        "{answer}"
    );
    release.notify_one();
    yield_to_others().await;

    assert_eq!(gate.attempts(), [true]);
    assert_eq!(serving_instances(&endpoint).await, 0);
}

/// A pause whose client goes away after its unregister took effect holds
/// nothing: the follower registers the endpoint again, and the engine
/// call never ran.
#[tokio::test]
async fn a_pause_dropped_after_its_unregister_took_effect_returns_the_endpoint() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;
    let (step, entered, _release) = hold_after_call();
    let gate = install_gate(&w.worker, vec![step]).await;

    let pause = tokio::spawn({
        let endpoint = w.endpoint.clone();
        async move { control_answer(&endpoint, "pause_generation").await }
    });
    wait_entered(&entered).await; // the unregister took effect
    assert_eq!(serving_instances(&w.endpoint).await, 0);
    pause.abort(); // as the HTTP server does when the client disconnects
    settle(&w.worker).await;

    assert!(pause.await.unwrap_err().is_cancelled());
    assert_eq!(
        serving_instances(&w.endpoint).await,
        1,
        "a dropped pause must not leave the endpoint out while the engine serves"
    );
    assert_eq!(gate.attempts(), [false, true]);
    assert!(!w.log.lock().unwrap().contains(&"engine_control"));
    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// A resume whose client goes away while its register waits has already
/// cleared its hold: the follower, asked before the call, registers the
/// endpoint.
#[tokio::test]
async fn a_resume_dropped_before_its_register_leaves_following_to_register() {
    let w = readiness_worker().await;
    let following = start_following(&w).await;
    control(&w.endpoint, "pause_generation").await;
    settle(&w.worker).await;
    let (step, entered, _release) = hold();
    let gate = install_gate(&w.worker, vec![step]).await;

    let resume = tokio::spawn({
        let endpoint = w.endpoint.clone();
        async move { control_answer(&endpoint, "resume_generation").await }
    });
    wait_entered(&entered).await; // the register waits before discovery
    resume.abort(); // as the HTTP server does when the client disconnects
    settle(&w.worker).await;

    assert!(resume.await.unwrap_err().is_cancelled());
    assert_eq!(
        serving_instances(&w.endpoint).await,
        1,
        "a dropped resume must leave registering to the follower"
    );
    assert_eq!(gate.attempts(), [true, true]);
    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// The trait default reports no readiness, so the `Worker` follows nothing
/// for an engine that does not opt in.
#[test]
fn llm_engine_reports_no_readiness_by_default() {
    assert!(
        EngineKind::Llm(Arc::new(DefaultsEngine))
            .readiness()
            .is_none()
    );
}

/// Assemble a worker whose engine supplies no health-check payload — the
/// `LLMEngine` trait default — over the in-memory discovery runtime, and
/// hand back the health handle the runtime's health route reads. With no
/// payload there is no canary target, so the route resolves to whichever of
/// the remaining branches the caller's environment selects.
async fn payload_free_serving_worker() -> (
    dynamo_runtime::component::Endpoint,
    Arc<parking_lot::Mutex<dynamo_runtime::SystemHealth>>,
    Worker,
    EngineConfig,
) {
    let endpoint = test_local_endpoint().await;
    let system_health = endpoint.drt().system_health();
    let worker = Worker::new(Arc::new(DefaultsEngine), WorkerConfig::default());
    let engine_config = EngineConfig {
        model: "payload-free-mock".to_string(),
        ..EngineConfig::default()
    };
    (endpoint, system_health, worker, engine_config)
}

async fn health_reaches(
    system_health: &Arc<parking_lot::Mutex<dynamo_runtime::SystemHealth>>,
    expected: bool,
) -> bool {
    for _ in 0..600 {
        if system_health.lock().get_health_status().0 == expected {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    false
}

/// `DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS` as the operator renders it on a
/// worker base container. Selects the endpoint-health branch of
/// `SystemHealth::get_health_status`; absent, the process-wide fallback
/// branch runs instead, which is the shape a failover engine container gets.
const WORKER_CONTAINER_ENDPOINT_HEALTH: &str = r#"["generate"]"#;

/// Read the runtime's health route the way an orchestrator probe does, and
/// return the two things a probe acts on: the HTTP status and the `status`
/// field of the body.
async fn probe_health_route(client: &reqwest::Client, url: &str) -> (u16, String) {
    let response = client
        .get(url)
        .send()
        .await
        .expect("health route must answer");
    let status = response.status().as_u16();
    let body: serde_json::Value = response
        .json()
        .await
        .expect("health route must return a JSON body");
    let reported = body["status"].as_str().unwrap_or_default().to_string();
    (status, reported)
}

async fn health_route_reaches(client: &reqwest::Client, url: &str, expected: u16) -> bool {
    for _ in 0..600 {
        if probe_health_route(client, url).await.0 == expected {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    false
}

/// Run `case` under each health-route shape the operator renders, so a
/// readiness write that lands on only one layer of the cascade fails here.
async fn with_each_health_route_shape<F, Fut>(case: F)
where
    F: Fn() -> Fut,
    Fut: std::future::Future<Output = ()>,
{
    use dynamo_runtime::config::environment_names::runtime::system::DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS;

    for endpoint_health in [None, Some(WORKER_CONTAINER_ENDPOINT_HEALTH)] {
        temp_env::async_with_vars(
            [(DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS, endpoint_health)],
            case(),
        )
        .await;
    }
}

/// A pause control leaves the endpoint out of discovery, so readiness must
/// be withdrawn with it and restored only once a resume control has
/// re-registered.
#[tokio::test]
#[serial_test::serial]
async fn engine_controls_track_readiness_with_discovery() {
    with_each_health_route_shape(engine_controls_track_readiness_case).await;
}

async fn engine_controls_track_readiness_case() {
    let endpoint = test_local_endpoint().await;
    let system_health = endpoint.drt().system_health();
    let (engine, _) = HandoffMockEngine::new(
        false,
        vec!["sleep".to_string(), "wake_up".to_string()],
        Vec::new(),
    );
    let worker = Worker::new(engine, WorkerConfig::default());
    worker.register_engine_controls(&endpoint).await.unwrap();
    worker.activate_engine_routes().await;
    endpoint.register_endpoint_instance().await.unwrap();
    set_worker_health(&endpoint, HealthStatus::Ready);

    let routes = endpoint.drt().engine_routes();
    let response = routes.get("control/sleep").unwrap()(serde_json::json!({}))
        .await
        .unwrap();
    assert_eq!(response, serde_json::json!({"status": "paused"}));
    assert!(
        !system_health.lock().get_health_status().0,
        "an unregistered worker must not keep reporting ready"
    );

    let response = routes.get("control/wake_up").unwrap()(serde_json::json!({}))
        .await
        .unwrap();
    assert_eq!(response, serde_json::json!({"status": "awake"}));
    assert!(
        system_health.lock().get_health_status().0,
        "a re-registered worker must report ready again"
    );

    worker.begin_engine_route_shutdown().await;
}

/// A resume that withdraws the endpoint before following starts can be
/// followed by the start-up Ready write. The follower's first pass then
/// sets health from what discovery holds.
#[tokio::test]
#[serial_test::serial]
async fn the_first_following_pass_sets_health_from_discovery() {
    with_each_health_route_shape(first_following_pass_health_case).await;
}

async fn first_following_pass_health_case() {
    let w = readiness_worker().await;
    let system_health = w.endpoint.drt().system_health();
    w.ready.send_replace(false);
    control(&w.endpoint, "resume_generation").await;
    assert_eq!(serving_instances(&w.endpoint).await, 0);
    // Stands for the start-up health write, which comes after the resume.
    set_worker_health(&w.endpoint, HealthStatus::Ready);
    assert!(system_health.lock().get_health_status().0);

    let following = start_following(&w).await;
    assert!(
        health_reaches(&system_health, false).await,
        "a withdrawn worker must not keep reporting ready"
    );
    assert_eq!(serving_instances(&w.endpoint).await, 0);
    shut_down(&w.worker).await;
    join(following, "the follower").await;
}

/// The canary-backed row: with verification enabled and a target registered,
/// a resume must not publish endpoint readiness on the worker's say-so. This
/// is the one configuration where writing `Ready` straight to the endpoint
/// layer would differ from deferring to `set_endpoint_registered`.
#[tokio::test]
#[serial_test::serial]
async fn resume_defers_to_the_canary_when_a_target_is_registered() {
    temp_env::async_with_vars(
        [("DYN_HEALTH_CHECK_ENABLED", Some("true"))],
        resume_defers_to_the_canary_case(),
    )
    .await;
}

async fn resume_defers_to_the_canary_case() {
    let endpoint = test_local_endpoint().await;
    let system_health = endpoint.drt().system_health();
    assert!(
        system_health.lock().health_check_enabled(),
        "this case is only meaningful with canary verification enabled"
    );
    let instance = dynamo_runtime::component::Instance {
        component: endpoint.component().name().to_string(),
        endpoint: endpoint.name().to_string(),
        namespace: "lifecycle_ns".to_string(),
        instance_id: 1,
        transport: dynamo_runtime::component::TransportType::Tcp("127.0.0.1:0".to_string()),
        device_type: None,
        request_plane_codec: None,
    };
    system_health.lock().register_health_check_target(
        endpoint.name(),
        instance,
        serde_json::json!({}),
    );

    let (engine, _) = HandoffMockEngine::new(
        false,
        vec!["sleep".to_string(), "wake_up".to_string()],
        Vec::new(),
    );
    let worker = Worker::new(engine, WorkerConfig::default());
    worker.register_engine_controls(&endpoint).await.unwrap();
    worker.activate_engine_routes().await;
    endpoint.register_endpoint_instance().await.unwrap();

    // The worker asserting readiness must not override an unverified canary.
    set_worker_health(&endpoint, HealthStatus::Ready);
    assert!(
        !system_health.lock().get_health_status().0,
        "a canary-backed endpoint must wait for verification, not the worker"
    );

    // Stand in for a successful canary probe.
    system_health
        .lock()
        .set_endpoint_health_status(endpoint.name(), HealthStatus::Ready);
    assert!(system_health.lock().get_health_status().0);

    let routes = endpoint.drt().engine_routes();
    routes.get("control/sleep").unwrap()(serde_json::json!({}))
        .await
        .unwrap();
    assert!(
        !system_health.lock().get_health_status().0,
        "a paused worker must not keep reporting ready"
    );

    routes.get("control/wake_up").unwrap()(serde_json::json!({}))
        .await
        .unwrap();
    assert!(
        !system_health.lock().get_health_status().0,
        "resume must leave readiness to the canary while a target is registered"
    );

    system_health
        .lock()
        .set_endpoint_health_status(endpoint.name(), HealthStatus::Ready);
    assert!(
        system_health.lock().get_health_status().0,
        "the canary's verification is what restores readiness"
    );

    worker.begin_engine_route_shutdown().await;
}

#[derive(Default)]
struct LostEngineState {
    lost: CancellationToken,
    cleanup_calls: std::sync::atomic::AtomicUsize,
}

impl LostEngineState {
    fn config() -> EngineConfig {
        EngineConfig {
            model: "lost-mock".to_string(),
            ..EngineConfig::default()
        }
    }

    fn cleanup(&self) {
        self.cleanup_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }

    async fn engine_lost(&self) -> DynamoError {
        self.lost.cancelled().await;
        DynamoError::builder()
            .error_type(ErrorType::Backend(BackendError::EngineShutdown))
            .message("synthetic engine loss")
            .build()
    }
}

async fn lost_engine_stops_the_worker(worker: Worker, engine: &LostEngineState) {
    let runtime = dynamo_runtime::Runtime::from_current().unwrap();
    let config = dynamo_runtime::distributed::DistributedConfig::process_local();
    let drt = DistributedRuntime::new(runtime, config).await.unwrap();
    let query = DiscoveryQuery::Endpoint {
        namespace: worker.config.namespace.clone(),
        component: worker.config.component.clone(),
        endpoint: worker.config.endpoint.clone(),
    };
    let shutdown = CancellationToken::new();
    let run = tokio::spawn(worker.run_with_drt(drt.clone(), shutdown.clone()));
    tokio::time::timeout(Duration::from_secs(30), async {
        while drt
            .discovery()
            .list(query.clone())
            .await
            .unwrap()
            .is_empty()
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("worker registers its endpoint");

    engine.lost.cancel();
    let error = tokio::time::timeout(Duration::from_secs(30), run)
        .await
        .expect("a lost engine stops the worker")
        .unwrap()
        .expect_err("a lost engine fails the worker");
    assert_eq!(
        error.error_type(),
        ErrorType::Backend(BackendError::EngineShutdown)
    );
    assert!(
        error.to_string().contains("synthetic engine loss"),
        "{error}"
    );
    assert!(
        drt.discovery().list(query).await.unwrap().is_empty(),
        "a lost engine must leave no endpoint"
    );
    assert_eq!(
        engine
            .cleanup_calls
            .load(std::sync::atomic::Ordering::SeqCst),
        1
    );
    assert!(shutdown.is_cancelled(), "engine loss uses the SIGTERM path");
}

/// A lost engine withdraws the serving worker, runs cleanup, and makes the
/// worker return the engine's error.
#[tokio::test]
#[serial_test::serial]
async fn lost_engine_withdraws_the_worker_and_returns_its_error() {
    struct LostEngine(Arc<LostEngineState>);

    #[async_trait]
    impl LLMEngine for LostEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            Ok(LostEngineState::config())
        }

        async fn generate(
            &self,
            _request: PreprocessedRequest,
            _ctx: crate::engine::GenerateContext,
        ) -> Result<
            BoxStream<'static, Result<crate::engine::LLMEngineOutput, DynamoError>>,
            DynamoError,
        > {
            unreachable!("not used in engine-loss tests")
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            self.0.cleanup();
            Ok(())
        }

        async fn engine_lost(&self) -> DynamoError {
            self.0.engine_lost().await
        }
    }

    let state = Arc::new(LostEngineState::default());
    let worker = Worker::new(Arc::new(LostEngine(state.clone())), WorkerConfig::default());
    lost_engine_stops_the_worker(worker, &state).await;
}

#[tokio::test]
#[serial_test::serial]
async fn lost_raw_engine_withdraws_the_worker_and_returns_its_error() {
    struct LostRawEngine(Arc<LostEngineState>);

    #[async_trait]
    impl RawEngine for LostRawEngine {
        async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
            Ok(LostEngineState::config())
        }

        async fn generate(
            &self,
            _request: serde_json::Value,
            _ctx: crate::engine::GenerateContext,
        ) -> Result<BoxStream<'static, Result<serde_json::Value, DynamoError>>, DynamoError>
        {
            unreachable!("not used in engine-loss tests")
        }

        async fn cleanup(&self) -> Result<(), DynamoError> {
            self.0.cleanup();
            Ok(())
        }

        async fn engine_lost(&self) -> DynamoError {
            self.0.engine_lost().await
        }
    }

    let state = Arc::new(LostEngineState::default());
    let config = WorkerConfig {
        model_input: ModelInput::Text,
        endpoint_types: "images".to_string(),
        ..WorkerConfig::default()
    };
    let worker = Worker::new_raw(Arc::new(LostRawEngine(state.clone())), config);
    lost_engine_stops_the_worker(worker, &state).await;
}

/// Ensures a payload-free Rust backend publishes readiness while it is
/// serviceable and withdraws it again on shutdown.
#[tokio::test]
#[serial_test::serial]
async fn shutdown_returns_the_serving_worker_to_not_ready() {
    with_each_health_route_shape(shutdown_returns_the_serving_worker_to_not_ready_case).await;
}

async fn shutdown_returns_the_serving_worker_to_not_ready_case() {
    let (endpoint, system_health, mut worker, engine_config) = payload_free_serving_worker().await;

    let shutdown = CancellationToken::new();
    let serve = tokio::spawn({
        let shutdown = shutdown.clone();
        async move {
            worker
                .serve_with_orchestrator(&engine_config, endpoint, shutdown)
                .await
        }
    });

    let became_ready = health_reaches(&system_health, true).await;
    shutdown.cancel();
    let outcome = tokio::time::timeout(Duration::from_secs(120), serve)
        .await
        .expect("serve loop must finish after shutdown");
    assert!(
        became_ready,
        "shutdown case needs a ready worker to start from; serve loop returned {outcome:?}"
    );
    assert!(
        !system_health.lock().get_health_status().0,
        "worker must report not ready again after the shutdown path runs"
    );
}

/// An orchestrator probes the runtime's `/health` route over HTTP, not
/// `SystemHealth::get_health_status`. This drives the same serve path with
/// the system status server running and asserts the served route moves from
/// `503 notready` to `200 ready` and back, so the wiring between this
/// crate's readiness writes and the route a probe reads is covered too.
#[tokio::test]
#[serial_test::serial]
async fn the_health_route_follows_the_serving_worker() {
    use dynamo_runtime::config::environment_names::runtime::system::{
        DYN_SYSTEM_HOST, DYN_SYSTEM_PORT,
    };

    with_each_health_route_shape(|| {
        // Port 0 takes whatever port is free, and loopback keeps the
        // server off the host's other interfaces.
        temp_env::async_with_vars(
            [
                (DYN_SYSTEM_HOST, Some("127.0.0.1")),
                (DYN_SYSTEM_PORT, Some("0")),
            ],
            the_health_route_follows_the_serving_worker_case(),
        )
    })
    .await;
}

async fn the_health_route_follows_the_serving_worker_case() {
    let (endpoint, _system_health, mut worker, engine_config) = payload_free_serving_worker().await;
    let health_url = {
        let server = endpoint
            .drt()
            .system_status_server_info()
            .expect("DYN_SYSTEM_PORT=0 must start the system status server");
        format!("http://{}/health", server.socket_addr)
    };
    let client = reqwest::Client::new();

    assert_eq!(
        probe_health_route(&client, &health_url).await,
        (503, "notready".to_string()),
        "a worker that has not begun serving must fail the readiness probe"
    );

    let shutdown = CancellationToken::new();
    let serve = tokio::spawn({
        let shutdown = shutdown.clone();
        async move {
            worker
                .serve_with_orchestrator(&engine_config, endpoint, shutdown)
                .await
        }
    });

    let served_ready = health_route_reaches(&client, &health_url, 200).await;
    shutdown.cancel();
    let outcome = tokio::time::timeout(Duration::from_secs(120), serve)
        .await
        .expect("serve loop must finish after shutdown");
    assert!(
        served_ready,
        "health route must pass the probe while the worker is serving; serve loop returned {outcome:?}"
    );
    assert_eq!(
        probe_health_route(&client, &health_url).await,
        (503, "notready".to_string()),
        "health route must fail the probe again after the shutdown path runs"
    );
}

#[cfg(feature = "integration")]
#[tokio::test]
async fn engine_update_cannot_replace_model_taint_route() {
    let endpoint = test_endpoint().await;
    let (engine, _) = HandoffMockEngine::new(
        false,
        Vec::new(),
        vec!["load_lora".to_string(), "model_taints".to_string()],
    );
    let worker = Worker::new(engine, WorkerConfig::default());

    let error = worker.register_engine_updates(&endpoint).await.unwrap_err();

    assert!(
        error
            .to_string()
            .contains("conflicts with reserved Dynamo route")
    );
    let routes = endpoint.drt().engine_routes();
    assert!(
        routes.get("update/load_lora").is_none(),
        "validation must happen before any engine update is registered"
    );
    assert!(routes.get(MODEL_TAINT_UPDATE_ROUTE).is_none());
}

#[cfg(feature = "integration")]
#[tokio::test]
async fn model_taint_update_route_updates_registered_base_model() {
    let endpoint = test_endpoint().await;
    let endpoint_id = endpoint.id();
    endpoint
        .drt()
        .discovery()
        .register(DiscoverySpec::Model {
            namespace: endpoint_id.namespace.clone(),
            component: endpoint_id.component.clone(),
            endpoint: endpoint_id.name.clone(),
            card_json: serde_json::json!({
                "display_name": "mock",
                "runtime_config": {
                    "taints": ["old", "dynamo.topology/zone=west"],
                    "topology_domains": {"zone": "west"},
                },
            }),
            model_suffix: None,
        })
        .await
        .unwrap();

    let worker = Worker::new(Arc::new(DefaultsEngine), WorkerConfig::default());
    worker.register_model_taint_update_route(&endpoint);
    worker.activate_engine_routes().await;
    let callback = endpoint
        .drt()
        .engine_routes()
        .get(MODEL_TAINT_UPDATE_ROUTE)
        .unwrap();

    let response = callback(serde_json::json!({
        "taints": ["capacity/fast", "capacity/fast"]
    }))
    .await
    .unwrap();
    assert_eq!(
        response,
        serde_json::json!({"status": "ok", "taints": ["capacity/fast"]})
    );

    let models = endpoint
        .drt()
        .discovery()
        .list(DiscoveryQuery::EndpointModels {
            namespace: endpoint_id.namespace,
            component: endpoint_id.component,
            endpoint: endpoint_id.name,
        })
        .await
        .unwrap();
    let [DiscoveryInstance::Model { card_json, .. }] = models.as_slice() else {
        panic!("expected one registered model");
    };
    let taints = card_json["runtime_config"]["taints"].as_array().unwrap();
    assert!(taints.contains(&serde_json::json!("capacity/fast")));
    assert!(taints.contains(&serde_json::json!("dynamo.topology/zone=west")));
    assert!(!taints.contains(&serde_json::json!("old")));
}

/// A failing `on_endpoint_ready` aborts startup: the `?` in
/// `serve_with_orchestrator` propagates the error before
/// `register_engine_controls`/`register_engine_updates` run, so nothing is
/// registered.
#[cfg(feature = "integration")]
#[tokio::test]
async fn failed_handoff_is_fatal_and_skips_registration() {
    let endpoint = test_endpoint().await;
    let (engine, log) = HandoffMockEngine::new(
        true,
        vec!["start_profile".to_string()],
        vec!["load_lora".to_string()],
    );
    let worker = Worker::new(engine, WorkerConfig::default());

    let result = worker.engine.on_endpoint_ready(endpoint.clone()).await;
    assert!(result.is_err(), "failed handoff must surface as an error");

    // Production code returns here via `?`; we do NOT call
    // register_engine_controls/register_engine_updates. Confirm nothing
    // was registered.
    let recorded = log.lock().unwrap().clone();
    assert_eq!(recorded, vec!["on_endpoint_ready"]);
    let routes = endpoint.drt().engine_routes();
    assert!(
        routes.get("control/start_profile").is_none(),
        "no controls should be registered after a fatal handoff"
    );
    assert!(
        routes.get("update/load_lora").is_none(),
        "no updates should be registered after a fatal handoff"
    );
    assert!(
        routes.get(MODEL_TAINT_UPDATE_ROUTE).is_none(),
        "model taint updates must not be registered after a fatal handoff"
    );
}
