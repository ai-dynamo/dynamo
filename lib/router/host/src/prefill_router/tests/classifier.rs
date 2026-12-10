// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::KvRouter;
use crate::LlmDispatch;
use crate::prefill_router::provider::TestEndpointProvider;
use dynamo_frontend_protocols::request_state::migration::MigrationState;
use dynamo_frontend_protocols::worker::preprocessor::AgentContext;
use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
use dynamo_kv_router::plugins::request_classifier::{
    ClassifyEvent, ClassifyRequest, RequestClassifier, RequestClassifierError,
};
use dynamo_kv_router::plugins::worker_selection::WorkerCandidates;
use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
use dynamo_router_protocol::worker::WorkerWithDpRank;
use dynamo_runtime::{
    DistributedRuntime, Runtime,
    distributed::{DiscoveryBackend, DistributedConfig, RequestPlaneMode},
    error::{DynamoError, ErrorType},
    pipeline::{AddressedRequest, Context, Operator, StreamingDispatch},
    storage::kv::Selector,
    transports::event_plane::EventTransportKind,
};
use dynamo_state_sync::load::LoadThresholdHandle;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tokio::sync::{Notify, mpsc};

#[derive(Debug, Clone, PartialEq, Eq)]
enum ObservedEvent {
    Classify {
        request_id: String,
    },
    Sent {
        request_id: String,
        worker: WorkerWithDpRank,
    },
    Responding {
        request_id: String,
        worker: WorkerWithDpRank,
    },
    Completed {
        request_id: String,
        worker: WorkerWithDpRank,
        context_tokens: Option<usize>,
    },
    Aborted {
        request_id: String,
        worker: Option<WorkerWithDpRank>,
        has_error: bool,
    },
}

struct RecordingClassifier {
    events: mpsc::UnboundedSender<ObservedEvent>,
    backend_priority: Option<i32>,
    reject_with: Option<DynamoError>,
}

#[async_trait]
impl RequestClassifier for RecordingClassifier {
    fn classify(
        &mut self,
        mut request: ClassifyRequest,
        _workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        let request_id = request.info().request_id().unwrap_or_default().to_string();
        let _ = self.events.send(ObservedEvent::Classify { request_id });
        if let Some(error) = &self.reject_with {
            return Err(Box::new(error.clone()));
        }
        if let Some(priority) = self.backend_priority {
            request.set_backend_priority(priority);
        }
        Ok(request)
    }

    async fn on_event(&mut self, event: ClassifyEvent) {
        let observed = match event {
            ClassifyEvent::Sent { request_id, worker } => {
                ObservedEvent::Sent { request_id, worker }
            }
            ClassifyEvent::Responding { request_id, worker } => {
                ObservedEvent::Responding { request_id, worker }
            }
            ClassifyEvent::Completed {
                request_id,
                worker,
                context_tokens,
            } => ObservedEvent::Completed {
                request_id,
                worker,
                context_tokens,
            },
            ClassifyEvent::Aborted {
                request_id,
                worker,
                error,
            } => ObservedEvent::Aborted {
                request_id,
                worker,
                has_error: error.is_some(),
            },
            _ => return,
        };
        let _ = self.events.send(observed);
    }
}

type MockResponseFn = Box<
    dyn Fn(
            PreprocessedRequest,
            Arc<dyn dynamo_runtime::pipeline::AsyncEngineContext>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error>
        + Send
        + Sync,
>;

struct ScriptedDispatch {
    calls: AtomicUsize,
    priorities: Mutex<Vec<Option<i32>>>,
    responses: Mutex<VecDeque<MockResponseFn>>,
    on_dispatch: Notify,
}

impl ScriptedDispatch {
    fn new(responses: Vec<MockResponseFn>) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            priorities: Mutex::new(Vec::new()),
            responses: Mutex::new(responses.into()),
            on_dispatch: Notify::new(),
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::Acquire)
    }
}

#[async_trait]
impl StreamingDispatch<PreprocessedRequest, Annotated<LLMEngineOutput>> for ScriptedDispatch {
    async fn generate(
        &self,
        request: SingleIn<AddressedRequest<PreprocessedRequest>>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        let (addressed, context) = request.transfer(());
        let (req, _, _) = addressed.into_parts();
        self.calls.fetch_add(1, Ordering::AcqRel);
        self.priorities
            .lock()
            .push(req.routing.as_ref().and_then(|r| r.priority));
        self.on_dispatch.notify_waiters();
        let next = self
            .responses
            .lock()
            .pop_front()
            .expect("unexpected extra dispatch call");
        next(req, context.context())
    }

    async fn generate_bidirectional(
        &self,
        _instance: dynamo_runtime::component::Instance,
        _address: String,
        _input: dynamo_runtime::pipeline::ManyIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
        unreachable!("routing host dispatches unary requests")
    }
}

fn prefill_handoff_response() -> MockResponseFn {
    Box::new(|_req, ctx| {
        let output = Annotated::from_data(LLMEngineOutput {
            token_ids: vec![1],
            disaggregated_params: Some(Box::new(serde_json::json!({"ctx_request_id": 42}))),
            ..LLMEngineOutput::length()
        });
        Ok(ResponseStream::new(
            Box::pin(stream::once(async move { output })),
            ctx,
        ))
    })
}

fn prefill_terminal_response() -> MockResponseFn {
    Box::new(|_req, ctx| {
        let output = Annotated::from_data(LLMEngineOutput {
            token_ids: vec![99],
            finish_reason: Some(FinishReason::Stop),
            ..Default::default()
        });
        Ok(ResponseStream::new(
            Box::pin(stream::once(async move { output })),
            ctx,
        ))
    })
}

fn prefill_error_response(error: DynamoError) -> MockResponseFn {
    Box::new(move |_req, _ctx| Err(error.clone().into()))
}

fn decode_gated_response(release: Arc<Notify>, tokens: Vec<u32>) -> MockResponseFn {
    Box::new(move |_req, ctx| {
        let release = release.clone();
        let tokens = tokens.clone();
        let stream = async_stream::stream! {
            release.notified().await;
            yield Annotated::from_data(LLMEngineOutput {
                token_ids: tokens,
                finish_reason: Some(FinishReason::Stop),
                ..Default::default()
            });
        };
        Ok(ResponseStream::new(Box::pin(stream), ctx))
    })
}

fn decode_immediate_response(tokens: Vec<u32>) -> MockResponseFn {
    Box::new(move |_req, ctx| {
        let tokens = tokens.clone();
        let output = Annotated::from_data(LLMEngineOutput {
            token_ids: tokens,
            finish_reason: Some(FinishReason::Stop),
            ..Default::default()
        });
        Ok(ResponseStream::new(
            Box::pin(stream::once(async move { output })),
            ctx,
        ))
    })
}

fn decode_error_response(error: DynamoError) -> MockResponseFn {
    Box::new(move |_req, _ctx| Err(error.clone().into()))
}

async fn shared_drt(runtime: Runtime, store_path: &std::path::Path) -> DistributedRuntime {
    DistributedRuntime::new(
        runtime,
        DistributedConfig {
            discovery_backend: DiscoveryBackend::KvStore(Selector::File(store_path.to_path_buf())),
            nats_config: None,
            request_plane: RequestPlaneMode::Tcp,
            response_plane: None,
            event_transport_kind: EventTransportKind::Zmq,
        },
    )
    .await
    .unwrap()
}

struct DisaggFixture {
    _runtime: Runtime,
    _store: tempfile::TempDir,
    _distributed: DistributedRuntime,
    _decode1_drt: DistributedRuntime,
    _decode2_drt: DistributedRuntime,
    _prefill_workers_tx: watch::Sender<HashMap<u64, ModelRuntimeConfig>>,
    _decode_workers_tx: watch::Sender<HashMap<u64, ModelRuntimeConfig>>,
    prefill_worker_id: u64,
    prefill_router: Arc<PrefillRouter>,
    decode_host: Arc<RoutingHost>,
}

impl DisaggFixture {
    async fn new(
        namespace: &str,
        classifier: Box<dyn RequestClassifier>,
        prefill_dispatch: Arc<ScriptedDispatch>,
        decode_dispatch: Arc<ScriptedDispatch>,
        prefill_config: KvRouterConfig,
        decode_config: KvRouterConfig,
    ) -> Self {
        let runtime = Runtime::from_current().unwrap();
        let store = tempfile::tempdir().unwrap();
        let distributed = shared_drt(runtime.clone(), store.path()).await;
        let decode1_drt = shared_drt(runtime.clone(), store.path()).await;
        let decode2_drt = shared_drt(runtime.clone(), store.path()).await;

        let prefill_ep = distributed
            .namespace(namespace)
            .unwrap()
            .component("prefill")
            .unwrap()
            .endpoint("generate");
        let prefill_client = prefill_ep.client().await.unwrap();
        prefill_ep.register_endpoint_instance().await.unwrap();
        let prefill_worker_id = prefill_client.wait_for_instances().await.unwrap()[0].id();
        let mut prefill_worker_cfg = ModelRuntimeConfig::default();
        prefill_worker_cfg.total_kv_blocks = Some(1024);
        prefill_worker_cfg.max_num_batched_tokens = Some(10_000);
        let (prefill_workers_tx, prefill_workers) =
            watch::channel(HashMap::from([(prefill_worker_id, prefill_worker_cfg)]));

        let prefill_chooser = KvRouter::new(
            prefill_ep.clone(),
            prefill_client.clone(),
            prefill_workers,
            None,
            16,
            SelectionPolicySource::Registry,
            Some(prefill_config),
            None,
            "prefill",
            None,
            false,
            None,
            None,
        )
        .await
        .unwrap();
        prefill_chooser
            .install_request_classifier(classifier)
            .unwrap();
        let prefill_host = Arc::new(
            RoutingHost::builder(prefill_client, RouterMode::KV)
                .kv_router(Arc::new(prefill_chooser))
                .dispatch(prefill_dispatch.clone() as LlmDispatch)
                .build()
                .await
                .unwrap(),
        );

        let decode_ep_for = |drt: &DistributedRuntime| {
            drt.namespace(namespace)
                .unwrap()
                .component("decode")
                .unwrap()
                .endpoint("generate")
        };
        decode_ep_for(&decode1_drt)
            .register_endpoint_instance()
            .await
            .unwrap();
        decode_ep_for(&decode2_drt)
            .register_endpoint_instance()
            .await
            .unwrap();
        let decode_ep = decode_ep_for(&distributed);
        let decode_client = decode_ep.client().await.unwrap();
        let decode_instances = tokio::time::timeout(Duration::from_secs(5), async {
            let mut source = decode_client.instance_source.as_ref().clone();
            loop {
                let instances = source.borrow_and_update().clone();
                if instances.len() == 2 {
                    return instances;
                }
                source.changed().await.unwrap();
            }
        })
        .await
        .expect("timed out waiting for two decode instances");
        let mut decode_worker_cfg = ModelRuntimeConfig::default();
        decode_worker_cfg.total_kv_blocks = Some(1024);
        decode_worker_cfg.max_num_batched_tokens = Some(10_000);
        let (decode_workers_tx, decode_workers) = watch::channel(
            decode_instances
                .iter()
                .map(|inst| (inst.id(), decode_worker_cfg.clone()))
                .collect(),
        );

        let decode_chooser = KvRouter::new(
            decode_ep.clone(),
            decode_client.clone(),
            decode_workers,
            None,
            16,
            SelectionPolicySource::Registry,
            Some(decode_config),
            None,
            "decode",
            None,
            false,
            None,
            None,
        )
        .await
        .unwrap();
        let decode_host = Arc::new(
            RoutingHost::builder(decode_client, RouterMode::KV)
                .kv_router(Arc::new(decode_chooser))
                .dispatch(decode_dispatch.clone() as LlmDispatch)
                .build()
                .await
                .unwrap(),
        );

        let (_activation_tx, activation_rx) = oneshot::channel();
        let prefill_router = PrefillRouter::new_with_selection_policy(
            Some(activation_rx),
            Arc::new(TestEndpointProvider::default()),
            RouterMode::KV,
            false,
            16,
            None,
            SelectionPolicySource::Registry,
            None,
            None,
            SessionAffinityMode::Hard,
            "model".to_string(),
            namespace.to_string(),
            LoadThresholdHandle::new(Default::default()),
            CancellationToken::new(),
            None,
        );
        let binding = Arc::new(PrefillBinding {
            target_id: WorkerSetTargetId::Legacy(prefill_ep.id()),
            endpoint_id: prefill_ep.id(),
            router: prefill_host,
            prefill_router_mode: RouterMode::KV,
            encoder_result_requires_prefill: false,
        });
        prefill_router.binding.store(Some(binding));
        prefill_router
            .lifecycle
            .store(PrefillLifecycleState::Active as u8, Ordering::Release);

        Self {
            _runtime: runtime,
            _store: store,
            _distributed: distributed,
            _decode1_drt: decode1_drt,
            _decode2_drt: decode2_drt,
            _prefill_workers_tx: prefill_workers_tx,
            _decode_workers_tx: decode_workers_tx,
            prefill_worker_id,
            prefill_router,
            decode_host,
        }
    }

    fn run(
        &self,
        request_id: &str,
        req: PreprocessedRequest,
    ) -> impl std::future::Future<Output = Result<ManyOut<Annotated<LLMEngineOutput>>>> + '_ {
        let context =
            Context::with_id_and_metadata(req, request_id.to_string(), Default::default());
        self.prefill_router
            .generate(context, self.decode_host.clone())
    }
}

fn default_prefill_config() -> KvRouterConfig {
    KvRouterConfig {
        skip_initial_worker_wait: true,
        use_kv_events: false,
        router_track_active_blocks: false,
        router_track_output_blocks: false,
        ..Default::default()
    }
}

fn passthrough_decode_config() -> KvRouterConfig {
    KvRouterConfig {
        skip_initial_worker_wait: true,
        use_kv_events: false,
        router_queue_threshold: Some(0.0),
        disable_queueing: true,
        ..Default::default()
    }
}

fn test_request(tokens: Vec<u32>) -> PreprocessedRequest {
    PreprocessedRequest::builder()
        .model("model".to_string())
        .token_ids(tokens)
        .stop_conditions(Default::default())
        .sampling_options(Default::default())
        .output_options(Default::default())
        .build()
        .unwrap()
}

async fn next_event(rx: &mut mpsc::UnboundedReceiver<ObservedEvent>) -> ObservedEvent {
    tokio::time::timeout(Duration::from_secs(5), rx.recv())
        .await
        .expect("timed out waiting for classifier event")
        .expect("classifier event channel closed")
}

#[tokio::test]
async fn prefill_classifier_lifecycle_completes_on_decode_eof_not_prefill_eof() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let decode_release = Arc::new(Notify::new());
    let prefill_dispatch = Arc::new(ScriptedDispatch::new(vec![prefill_handoff_response()]));
    let decode_dispatch = Arc::new(ScriptedDispatch::new(vec![decode_gated_response(
        decode_release.clone(),
        vec![10, 11, 12],
    )]));

    let fixture = DisaggFixture::new(
        "test-prefill-cls-eof",
        Box::new(RecordingClassifier {
            events: tx,
            backend_priority: Some(7),
            reject_with: None,
        }),
        prefill_dispatch.clone(),
        decode_dispatch.clone(),
        default_prefill_config(),
        passthrough_decode_config(),
    )
    .await;

    let stream = fixture
        .run("req-1", test_request(vec![1, 2, 3, 4]))
        .await
        .unwrap();

    // Prefill ran and completed handoff; Decode has been dispatched (not queued),
    // and its stream is still open.
    assert_eq!(prefill_dispatch.calls(), 1);
    assert_eq!(decode_dispatch.calls(), 1);
    assert_eq!(*prefill_dispatch.priorities.lock(), vec![Some(7)]);
    assert_eq!(*decode_dispatch.priorities.lock(), vec![Some(7)]);

    let prefill_worker = WorkerWithDpRank::new(fixture.prefill_worker_id, 0);
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Classify {
            request_id: "req-1".to_string()
        }
    );
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Sent {
            request_id: "req-1".to_string(),
            worker: prefill_worker,
        }
    );

    // Crucial: 1-token prefill EOF must NOT have emitted Completed yet.
    assert!(
        tokio::time::timeout(Duration::from_millis(50), rx.recv())
            .await
            .is_err(),
        "classifier must not complete before decode finishes"
    );

    // Release decode tokens and drain stream to EOF.
    decode_release.notify_one();
    let outputs: Vec<_> = stream.collect().await;
    assert_eq!(outputs.len(), 1);

    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Responding {
            request_id: "req-1".to_string(),
            worker: prefill_worker,
        }
    );
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Completed {
            request_id: "req-1".to_string(),
            worker: prefill_worker,
            context_tokens: Some(7),
        }
    );
}

#[tokio::test]
async fn prefill_classifier_rejection_prevents_prefill_and_decode_dispatch() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let prefill_dispatch = Arc::new(ScriptedDispatch::new(vec![]));
    let decode_dispatch = Arc::new(ScriptedDispatch::new(vec![]));
    let rejection = DynamoError::builder()
        .error_type(ErrorType::ResourceExhausted)
        .message("shed before prefill")
        .build();

    let fixture = DisaggFixture::new(
        "test-prefill-cls-reject",
        Box::new(RecordingClassifier {
            events: tx,
            backend_priority: None,
            reject_with: Some(rejection),
        }),
        prefill_dispatch.clone(),
        decode_dispatch.clone(),
        default_prefill_config(),
        passthrough_decode_config(),
    )
    .await;

    let err = match fixture.run("req-reject", test_request(vec![1, 2])).await {
        Ok(_) => panic!("classifier rejection must fail the request"),
        Err(err) => err,
    };
    assert!(err.to_string().contains("shed before prefill"));
    assert_eq!(prefill_dispatch.calls(), 0);
    assert_eq!(decode_dispatch.calls(), 0);

    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Classify {
            request_id: "req-reject".to_string()
        }
    );
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Aborted {
            request_id: "req-reject".to_string(),
            worker: None,
            has_error: true,
        }
    );
}

#[tokio::test]
async fn prefill_classifier_terminal_one_token_prefill_completes_lifecycle() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let prefill_dispatch = Arc::new(ScriptedDispatch::new(vec![prefill_terminal_response()]));
    let decode_dispatch = Arc::new(ScriptedDispatch::new(vec![]));

    let fixture = DisaggFixture::new(
        "test-prefill-cls-terminal",
        Box::new(RecordingClassifier {
            events: tx,
            backend_priority: None,
            reject_with: None,
        }),
        prefill_dispatch.clone(),
        decode_dispatch.clone(),
        default_prefill_config(),
        passthrough_decode_config(),
    )
    .await;

    let stream = fixture
        .run("req-term", test_request(vec![1, 2, 3]))
        .await
        .unwrap();
    let outputs: Vec<_> = stream.collect().await;
    assert_eq!(outputs.len(), 1);
    assert_eq!(prefill_dispatch.calls(), 1);
    assert_eq!(decode_dispatch.calls(), 0);

    let prefill_worker = WorkerWithDpRank::new(fixture.prefill_worker_id, 0);
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Classify {
            request_id: "req-term".to_string()
        }
    );
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Sent {
            request_id: "req-term".to_string(),
            worker: prefill_worker,
        }
    );
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Responding {
            request_id: "req-term".to_string(),
            worker: prefill_worker,
        }
    );
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Completed {
            request_id: "req-term".to_string(),
            worker: prefill_worker,
            context_tokens: Some(4),
        }
    );
}

#[tokio::test]
async fn prefill_failure_aborts_classifier_lifecycle_without_migration() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let prefill_err = DynamoError::builder()
        .error_type(ErrorType::Unknown)
        .message("prefill failed")
        .build();
    let prefill_dispatch = Arc::new(ScriptedDispatch::new(vec![prefill_error_response(
        prefill_err,
    )]));
    let decode_dispatch = Arc::new(ScriptedDispatch::new(vec![]));

    let fixture = DisaggFixture::new(
        "test-prefill-cls-fail",
        Box::new(RecordingClassifier {
            events: tx,
            backend_priority: None,
            reject_with: None,
        }),
        prefill_dispatch.clone(),
        decode_dispatch.clone(),
        default_prefill_config(),
        passthrough_decode_config(),
    )
    .await;

    assert!(
        fixture
            .run("req-fail", test_request(vec![1, 2]))
            .await
            .is_err()
    );
    assert_eq!(prefill_dispatch.calls(), 1);
    assert_eq!(decode_dispatch.calls(), 0);

    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Classify {
            request_id: "req-fail".to_string()
        }
    );
    let prefill_worker = WorkerWithDpRank::new(fixture.prefill_worker_id, 0);
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Aborted {
            request_id: "req-fail".to_string(),
            worker: Some(prefill_worker),
            has_error: true,
        }
    );
}

#[tokio::test]
async fn decode_failure_migration_retry_reuses_one_prefill_classifier_lifecycle() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let migratable_err = DynamoError::builder()
        .error_type(ErrorType::Disconnected)
        .message("decode worker disconnected")
        .build();
    let prefill_dispatch = Arc::new(ScriptedDispatch::new(vec![
        prefill_handoff_response(),
        prefill_handoff_response(),
    ]));
    let decode_dispatch = Arc::new(ScriptedDispatch::new(vec![
        decode_error_response(migratable_err),
        decode_immediate_response(vec![20, 21]),
    ]));

    let fixture = DisaggFixture::new(
        "test-prefill-cls-retry",
        Box::new(RecordingClassifier {
            events: tx,
            backend_priority: None,
            reject_with: None,
        }),
        prefill_dispatch.clone(),
        decode_dispatch.clone(),
        default_prefill_config(),
        passthrough_decode_config(),
    )
    .await;

    let migration_state = MigrationState::default();
    let mut attempt1 = test_request(vec![1, 2, 3]);
    attempt1.migration_state = Some(migration_state.clone());
    assert!(fixture.run("req-retry", attempt1).await.is_err());

    // Retry with the same MigrationState and request_id: must NOT re-classify or abort.
    let mut attempt2 = test_request(vec![1, 2, 3]);
    attempt2.migration_state = Some(migration_state);
    let stream = fixture.run("req-retry", attempt2).await.unwrap();
    let outputs: Vec<_> = stream.collect().await;
    assert_eq!(outputs.len(), 1);
    assert_eq!(prefill_dispatch.calls(), 2);
    assert_eq!(decode_dispatch.calls(), 2);

    let prefill_worker = WorkerWithDpRank::new(fixture.prefill_worker_id, 0);
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Classify {
            request_id: "req-retry".to_string()
        }
    );
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Sent {
            request_id: "req-retry".to_string(),
            worker: prefill_worker,
        }
    );
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Sent {
            request_id: "req-retry".to_string(),
            worker: prefill_worker,
        }
    );
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Responding {
            request_id: "req-retry".to_string(),
            worker: prefill_worker,
        }
    );
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Completed {
            request_id: "req-retry".to_string(),
            worker: prefill_worker,
            context_tokens: Some(5),
        }
    );
}

#[tokio::test]
async fn thunderagent_dispatch_gate_holds_second_turn_before_prefill_until_decode_completes() {
    let policy_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        policy_file.path(),
        r#"
request_classifier:
  type: thunderagent
  parameters:
    buffer_per_program: 100
    resume_timeout_seconds: 600
worker_selection:
  prefill: thunderagent
  instances:
    - name: thunderagent
      type: thunderagent
"#,
    )
    .unwrap();

    let mut registry = dynamo_router_policies::default_registry();
    dynamo_router_policies::register(&mut registry).unwrap();

    let prefill_config = KvRouterConfig {
        skip_initial_worker_wait: true,
        use_kv_events: false,
        router_track_active_blocks: false,
        router_track_output_blocks: false,
        router_policy_config: Some(policy_file.path().display().to_string()),
        ..Default::default()
    };
    let plugins = registry.resolve_plugins(&prefill_config).unwrap();
    let classifier_factory = plugins
        .request_classifier()
        .expect("thunderagent classifier must resolve")
        .clone();

    let turn1_decode_release = Arc::new(Notify::new());
    let prefill_dispatch = Arc::new(ScriptedDispatch::new(vec![
        prefill_handoff_response(),
        prefill_handoff_response(),
    ]));
    let decode_dispatch = Arc::new(ScriptedDispatch::new(vec![
        decode_gated_response(turn1_decode_release.clone(), vec![10, 11]),
        decode_immediate_response(vec![20, 21]),
    ]));

    // Build prefill & decode routers with ThunderAgent installed on Prefill via its own context.
    let runtime = Runtime::from_current().unwrap();
    let distributed = DistributedRuntime::new(runtime.clone(), DistributedConfig::process_local())
        .await
        .unwrap();
    let prefill_ep = distributed
        .namespace("test-thunderagent-pd")
        .unwrap()
        .component("prefill")
        .unwrap()
        .endpoint("generate");
    let prefill_client = prefill_ep.client().await.unwrap();
    prefill_ep.register_endpoint_instance().await.unwrap();
    let prefill_worker_id = prefill_client.wait_for_instances().await.unwrap()[0].id();
    let mut prefill_worker_cfg = ModelRuntimeConfig::default();
    prefill_worker_cfg.total_kv_blocks = Some(1024);
    prefill_worker_cfg.max_num_batched_tokens = Some(10_000);
    let (_prefill_workers_tx, prefill_workers) =
        watch::channel(HashMap::from([(prefill_worker_id, prefill_worker_cfg)]));

    let prefill_chooser = KvRouter::new(
        prefill_ep.clone(),
        prefill_client.clone(),
        prefill_workers,
        None,
        16,
        SelectionPolicySource::Registry,
        Some(prefill_config),
        None,
        "prefill",
        None,
        false,
        None,
        None,
    )
    .await
    .unwrap();
    let classifier = classifier_factory(prefill_chooser.request_classifier_context());
    prefill_chooser
        .install_request_classifier(classifier)
        .unwrap();
    let prefill_chooser = Arc::new(prefill_chooser);
    let prefill_host = Arc::new(
        RoutingHost::builder(prefill_client, RouterMode::KV)
            .kv_router(prefill_chooser.clone())
            .dispatch(prefill_dispatch.clone() as LlmDispatch)
            .build()
            .await
            .unwrap(),
    );

    let decode_ep = distributed
        .namespace("test-thunderagent-pd")
        .unwrap()
        .component("decode")
        .unwrap()
        .endpoint("generate");
    let decode_client = decode_ep.client().await.unwrap();
    decode_ep.register_endpoint_instance().await.unwrap();
    let decode_worker_id = decode_client.wait_for_instances().await.unwrap()[0].id();
    let mut decode_worker_cfg = ModelRuntimeConfig::default();
    decode_worker_cfg.total_kv_blocks = Some(1024);
    decode_worker_cfg.max_num_batched_tokens = Some(10_000);
    let (_decode_workers_tx, decode_workers) =
        watch::channel(HashMap::from([(decode_worker_id, decode_worker_cfg)]));
    let decode_chooser = KvRouter::new(
        decode_ep.clone(),
        decode_client.clone(),
        decode_workers,
        None,
        16,
        SelectionPolicySource::Registry,
        Some(passthrough_decode_config()),
        None,
        "decode",
        None,
        false,
        None,
        None,
    )
    .await
    .unwrap();
    let decode_host = Arc::new(
        RoutingHost::builder(decode_client, RouterMode::KV)
            .kv_router(Arc::new(decode_chooser))
            .dispatch(decode_dispatch.clone() as LlmDispatch)
            .build()
            .await
            .unwrap(),
    );

    let (_activation_tx, activation_rx) = oneshot::channel();
    let prefill_router = PrefillRouter::new_with_selection_policy(
        Some(activation_rx),
        Arc::new(TestEndpointProvider::default()),
        RouterMode::KV,
        false,
        16,
        None,
        SelectionPolicySource::Registry,
        None,
        None,
        SessionAffinityMode::Hard,
        "model".to_string(),
        "test-thunderagent-pd".to_string(),
        LoadThresholdHandle::new(Default::default()),
        CancellationToken::new(),
        None,
    );
    prefill_router.binding.store(Some(Arc::new(PrefillBinding {
        target_id: WorkerSetTargetId::Legacy(prefill_ep.id()),
        endpoint_id: prefill_ep.id(),
        router: prefill_host,
        prefill_router_mode: RouterMode::KV,
        encoder_result_requires_prefill: false,
    })));
    prefill_router
        .lifecycle
        .store(PrefillLifecycleState::Active as u8, Ordering::Release);

    let session_req = || {
        let mut req = test_request(vec![1, 2, 3, 4]);
        req.agent_context = Some(
            AgentContext::builder()
                .session_id("sess-ta-1".to_string())
                .build()
                .unwrap(),
        );
        req
    };

    // Turn 1: passes ThunderAgent gate, runs prefill, and enters decode (held open).
    let turn1_stream = prefill_router
        .generate(
            Context::with_id_and_metadata(
                session_req(),
                "ta-turn-1".to_string(),
                Default::default(),
            ),
            decode_host.clone(),
        )
        .await
        .unwrap();
    assert_eq!(prefill_dispatch.calls(), 1);
    assert_eq!(decode_dispatch.calls(), 1);

    // Turn 2 of the SAME session arrives while Turn 1 is still decoding.
    // ThunderAgent's DispatchGate on Prefill must hold Turn 2 BEFORE prefill runs!
    let turn2_router = prefill_router.clone();
    let turn2_decode = decode_host.clone();
    let turn2_handle = tokio::spawn(async move {
        let stream = turn2_router
            .generate(
                Context::with_id_and_metadata(
                    session_req(),
                    "ta-turn-2".to_string(),
                    Default::default(),
                ),
                turn2_decode,
            )
            .await
            .unwrap();
        let outputs: Vec<_> = stream.collect().await;
        outputs.len()
    });

    // Wait deterministically until Turn 2 is queued in Prefill's scheduler behind the gate.
    tokio::time::timeout(Duration::from_secs(5), async {
        while prefill_chooser.pending_count() == 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("Turn 2 should enqueue behind ThunderAgent DispatchGate");
    assert_eq!(
        prefill_dispatch.calls(),
        1,
        "Turn 2 must be held by ThunderAgent DispatchGate before prefill dispatch"
    );
    assert_eq!(decode_dispatch.calls(), 1);

    // Complete Turn 1's decode stream -> RequestGuard emits Completed -> wakes Prefill's gate.
    turn1_decode_release.notify_one();
    let turn1_outputs: Vec<_> = turn1_stream.collect().await;
    assert_eq!(turn1_outputs.len(), 1);

    // Turn 2 should now be released, prefill, decode, and complete.
    let turn2_count = tokio::time::timeout(Duration::from_secs(5), turn2_handle)
        .await
        .expect("Turn 2 was not released after Turn 1 decode completed")
        .unwrap();
    assert_eq!(turn2_count, 1);
    assert_eq!(prefill_dispatch.calls(), 2);
    assert_eq!(decode_dispatch.calls(), 2);
}

#[tokio::test]
async fn kv_prefill_classifier_with_round_robin_decode_completes_on_decode_eof() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let decode_release = Arc::new(Notify::new());
    let prefill_dispatch = Arc::new(ScriptedDispatch::new(vec![prefill_handoff_response()]));
    let decode_dispatch = Arc::new(ScriptedDispatch::new(vec![decode_gated_response(
        decode_release.clone(),
        vec![30, 31],
    )]));

    let runtime = Runtime::from_current().unwrap();
    let store = tempfile::tempdir().unwrap();
    let distributed = shared_drt(runtime.clone(), store.path()).await;
    let decode_drt = shared_drt(runtime.clone(), store.path()).await;

    let prefill_ep = distributed
        .namespace("test-kv-prefill-rr-decode")
        .unwrap()
        .component("prefill")
        .unwrap()
        .endpoint("generate");
    let prefill_client = prefill_ep.client().await.unwrap();
    prefill_ep.register_endpoint_instance().await.unwrap();
    let prefill_worker_id = prefill_client.wait_for_instances().await.unwrap()[0].id();
    let (_prefill_workers_tx, prefill_workers) = watch::channel(HashMap::from([(
        prefill_worker_id,
        ModelRuntimeConfig::default(),
    )]));
    let prefill_chooser = KvRouter::new(
        prefill_ep.clone(),
        prefill_client.clone(),
        prefill_workers,
        None,
        16,
        SelectionPolicySource::Registry,
        Some(default_prefill_config()),
        None,
        "prefill",
        None,
        false,
        None,
        None,
    )
    .await
    .unwrap();
    prefill_chooser
        .install_request_classifier(Box::new(RecordingClassifier {
            events: tx,
            backend_priority: None,
            reject_with: None,
        }))
        .unwrap();
    let prefill_host = Arc::new(
        RoutingHost::builder(prefill_client, RouterMode::KV)
            .kv_router(Arc::new(prefill_chooser))
            .dispatch(prefill_dispatch.clone() as LlmDispatch)
            .build()
            .await
            .unwrap(),
    );

    let decode_ep_for = |drt: &DistributedRuntime| {
        drt.namespace("test-kv-prefill-rr-decode")
            .unwrap()
            .component("decode")
            .unwrap()
            .endpoint("generate")
    };
    decode_ep_for(&decode_drt)
        .register_endpoint_instance()
        .await
        .unwrap();
    let decode_client = decode_ep_for(&distributed).client().await.unwrap();
    decode_client.wait_for_instances().await.unwrap();
    let decode_load_context = dynamo_state_sync::load::RoutingLoadContext::start(
        decode_client.clone(),
        dynamo_state_sync::load::RouterLoadSource::Decode,
        LoadThresholdHandle::new(Default::default()),
        &distributed.child_token(),
        None,
    )
    .await
    .unwrap();
    let decode_host = Arc::new(
        RoutingHost::builder(decode_client, RouterMode::RoundRobin)
            .load_context(decode_load_context)
            .dispatch(decode_dispatch.clone() as LlmDispatch)
            .build()
            .await
            .unwrap(),
    );

    let (_activation_tx, activation_rx) = oneshot::channel();
    let prefill_router = PrefillRouter::new_with_selection_policy(
        Some(activation_rx),
        Arc::new(TestEndpointProvider::default()),
        RouterMode::RoundRobin,
        false,
        16,
        None,
        SelectionPolicySource::Registry,
        None,
        None,
        SessionAffinityMode::Hard,
        "model".to_string(),
        "test-kv-prefill-rr-decode".to_string(),
        LoadThresholdHandle::new(Default::default()),
        CancellationToken::new(),
        None,
    );
    prefill_router.binding.store(Some(Arc::new(PrefillBinding {
        target_id: WorkerSetTargetId::Legacy(prefill_ep.id()),
        endpoint_id: prefill_ep.id(),
        router: prefill_host,
        prefill_router_mode: RouterMode::KV,
        encoder_result_requires_prefill: false,
    })));
    prefill_router
        .lifecycle
        .store(PrefillLifecycleState::Active as u8, Ordering::Release);

    let stream = prefill_router
        .generate(
            Context::with_id_and_metadata(
                test_request(vec![1, 2, 3]),
                "rr-req-1".to_string(),
                Default::default(),
            ),
            decode_host,
        )
        .await
        .unwrap();

    let prefill_worker = WorkerWithDpRank::new(prefill_worker_id, 0);
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Classify {
            request_id: "rr-req-1".to_string()
        }
    );
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Sent {
            request_id: "rr-req-1".to_string(),
            worker: prefill_worker,
        }
    );

    // Must NOT have prematurely aborted when decode_req was dispatched to RoundRobin decode.
    decode_release.notify_one();
    let outputs: Vec<_> = stream.collect().await;
    assert_eq!(outputs.len(), 1);

    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Responding {
            request_id: "rr-req-1".to_string(),
            worker: prefill_worker,
        }
    );
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Completed {
            request_id: "rr-req-1".to_string(),
            worker: prefill_worker,
            context_tokens: Some(5),
        }
    );
}
