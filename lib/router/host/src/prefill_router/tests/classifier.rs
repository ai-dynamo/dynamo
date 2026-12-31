// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::prefill_router::provider::TestEndpointProvider;
use crate::{KvRouter, LlmDispatch};
use dynamo_frontend_protocols::request_state::migration::MigrationState;
use dynamo_kv_router::plugins::experimental::dispatch_gate::{
    DispatchDecision, DispatchGate, DispatchHead,
};
use dynamo_kv_router::plugins::request_classifier::{
    AbortReason, ClassifyEvent, ClassifyRequest, RequestClassifier, RequestClassifierError,
    RequestInputs, RequestProgress,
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
use dynamo_state_sync::load::{LoadThresholdHandle, RouterLoadSource, RoutingLoadContext};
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
        reason: AbortReason,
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
            ClassifyEvent::Sent {
                request_id, worker, ..
            } => ObservedEvent::Sent { request_id, worker },
            ClassifyEvent::Responding {
                request_id, worker, ..
            } => ObservedEvent::Responding { request_id, worker },
            ClassifyEvent::Completed {
                request_id,
                worker,
                context_tokens,
                ..
            } => ObservedEvent::Completed {
                request_id,
                worker,
                context_tokens,
            },
            ClassifyEvent::Aborted {
                request_id,
                worker,
                reason,
                ..
            } => ObservedEvent::Aborted {
                request_id,
                worker,
                reason,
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
    /// The `policy-class` metadata of each dispatched request's context.
    policy_classes: Mutex<Vec<Option<String>>>,
    responses: Mutex<VecDeque<MockResponseFn>>,
}

impl ScriptedDispatch {
    fn new(responses: Vec<MockResponseFn>) -> Arc<Self> {
        Arc::new(Self {
            calls: AtomicUsize::new(0),
            priorities: Mutex::new(Vec::new()),
            policy_classes: Mutex::new(Vec::new()),
            responses: Mutex::new(responses.into()),
        })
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
        self.policy_classes
            .lock()
            .push(context.metadata().get("policy-class").cloned());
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

fn error_response(error: DynamoError) -> MockResponseFn {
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

fn decode_stream_response(items: Vec<Annotated<LLMEngineOutput>>) -> MockResponseFn {
    Box::new(move |_req, ctx| {
        Ok(ResponseStream::new(
            Box::pin(stream::iter(items.clone())),
            ctx,
        ))
    })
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
    _decode_drts: Vec<DistributedRuntime>,
    _prefill_workers_tx: watch::Sender<HashMap<u64, ModelRuntimeConfig>>,
    _decode_workers_tx: Option<watch::Sender<HashMap<u64, ModelRuntimeConfig>>>,
    prefill_worker_id: u64,
    prefill_router: Arc<PrefillRouter>,
    decode_host: Arc<RoutingHost>,
}

/// How the prefill hop of a [`DisaggFixture`] is wired.
#[derive(Default)]
struct PrefillWiring {
    /// Installed on the prefill binding's `KvRouter`, as an activated binding has it.
    classifier: Option<Box<dyn RequestClassifier>>,
    /// The prefill binding's router mode; `None` is KV. Only a KV-routed binding can have
    /// the classifier.
    prefill_mode: Option<RouterMode>,
    /// The policy file of a KV-routed prefill binding's router.
    policy_file: Option<String>,
}

impl DisaggFixture {
    async fn new(
        namespace: &str,
        decode_mode: RouterMode,
        classifier: Box<dyn RequestClassifier>,
        prefill_dispatch: Arc<ScriptedDispatch>,
        decode_dispatch: Arc<ScriptedDispatch>,
    ) -> Self {
        Self::with_wiring(
            namespace,
            decode_mode,
            PrefillWiring {
                classifier: Some(classifier),
                ..Default::default()
            },
            prefill_dispatch,
            decode_dispatch,
        )
        .await
    }

    async fn with_wiring(
        namespace: &str,
        decode_mode: RouterMode,
        wiring: PrefillWiring,
        prefill_dispatch: Arc<ScriptedDispatch>,
        decode_dispatch: Arc<ScriptedDispatch>,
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
        let prefill_worker_id =
            tokio::time::timeout(Duration::from_secs(5), prefill_client.wait_for_instances())
                .await
                .expect("timed out waiting for the prefill instance")
                .unwrap()[0]
                .id();
        let (prefill_workers_tx, prefill_workers) = watch::channel(HashMap::from([(
            prefill_worker_id,
            ModelRuntimeConfig::default(),
        )]));

        let prefill_config = KvRouterConfig {
            skip_initial_worker_wait: true,
            use_kv_events: false,
            router_track_active_blocks: false,
            router_track_output_blocks: false,
            router_policy_config: wiring.policy_file,
            ..Default::default()
        };
        let prefill_mode = wiring.prefill_mode.unwrap_or(RouterMode::KV);
        let owns_request_classifier = wiring.classifier.is_some();
        let (prefill_host, classifier_runtime) = if prefill_mode == RouterMode::KV {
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
                0,
                None,
                None,
            )
            .await
            .unwrap();
            if let Some(classifier) = wiring.classifier {
                prefill_chooser
                    .install_request_classifier(classifier)
                    .unwrap();
            }
            let classifier_runtime = prefill_chooser.request_classifier_runtime();
            let host = RoutingHost::builder(prefill_client, RouterMode::KV)
                .kv_router(Arc::new(prefill_chooser))
                .dispatch(prefill_dispatch as LlmDispatch)
                .build()
                .await
                .unwrap();
            (Arc::new(host), classifier_runtime)
        } else {
            assert!(!owns_request_classifier);
            let load_context = RoutingLoadContext::start(
                prefill_client.clone(),
                RouterLoadSource::Prefill,
                LoadThresholdHandle::new(Default::default()),
                &distributed.child_token(),
                None,
            )
            .await
            .unwrap();
            let host = RoutingHost::builder(prefill_client, prefill_mode)
                .load_context(load_context)
                .dispatch(prefill_dispatch as LlmDispatch)
                .build()
                .await
                .unwrap();
            (Arc::new(host), None)
        };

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

        let (decode_host, decode_workers_tx) = if decode_mode == RouterMode::KV {
            let (tx, workers) = watch::channel(
                decode_instances
                    .iter()
                    .map(|inst| (inst.id(), ModelRuntimeConfig::default()))
                    .collect(),
            );
            let decode_config = KvRouterConfig {
                skip_initial_worker_wait: true,
                use_kv_events: false,
                router_queue_threshold: Some(0.0),
                disable_queueing: true,
                ..Default::default()
            };
            let decode_chooser = KvRouter::new(
                decode_ep,
                decode_client.clone(),
                workers,
                None,
                16,
                SelectionPolicySource::Registry,
                Some(decode_config),
                None,
                "decode",
                None,
                0,
                None,
                None,
            )
            .await
            .unwrap();
            let host = RoutingHost::builder(decode_client, RouterMode::KV)
                .kv_router(Arc::new(decode_chooser))
                .dispatch(decode_dispatch as LlmDispatch)
                .build()
                .await
                .unwrap();
            (Arc::new(host), Some(tx))
        } else {
            let load_context = RoutingLoadContext::start(
                decode_client.clone(),
                RouterLoadSource::Decode,
                LoadThresholdHandle::new(Default::default()),
                &distributed.child_token(),
                None,
            )
            .await
            .unwrap();
            let host = RoutingHost::builder(decode_client, decode_mode)
                .load_context(load_context)
                .dispatch(decode_dispatch as LlmDispatch)
                .build()
                .await
                .unwrap();
            (Arc::new(host), None)
        };

        let (_activation_tx, activation_rx) = oneshot::channel();
        let prefill_router = PrefillRouter::new_with_selection_policy(
            Some(activation_rx),
            Arc::new(TestEndpointProvider::default()),
            decode_mode,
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
        // An activated binding shares the runtime it installs with its router.
        if let Some(runtime) = classifier_runtime {
            assert!(
                prefill_router
                    .classifier_runtime
                    .set((Arc::new(std::sync::atomic::AtomicU32::new(16)), runtime))
                    .is_ok()
            );
        }
        prefill_router.binding.store(Some(Arc::new(PrefillBinding {
            target_id: WorkerSetTargetId::Legacy(prefill_ep.id()),
            endpoint_id: prefill_ep.id(),
            router: prefill_host,
            prefill_router_mode: prefill_mode,
            encoder_result_requires_prefill: false,
            owns_request_classifier,
        })));
        prefill_router
            .lifecycle
            .store(PrefillLifecycleState::Active as u8, Ordering::Release);

        Self {
            _runtime: runtime,
            _store: store,
            _distributed: distributed,
            _decode_drts: vec![decode1_drt, decode2_drt],
            _prefill_workers_tx: prefill_workers_tx,
            _decode_workers_tx: decode_workers_tx,
            prefill_worker_id,
            prefill_router,
            decode_host,
        }
    }

    /// Gives the prefill router the classifier runtime that an earlier KV binding built and
    /// shared, with a classifier that records to `events`.
    fn share_recording_runtime(
        &self,
        events: mpsc::UnboundedSender<ObservedEvent>,
    ) -> Arc<dynamo_admission::RequestClassifierRuntime> {
        let runtime = dynamo_admission::RequestClassifierRuntime::new(
            Box::new(RecordingClassifier {
                events,
                backend_priority: None,
                reject_with: None,
            }),
            CancellationToken::new(),
        );
        assert!(
            self.prefill_router
                .classifier_runtime
                .set((
                    Arc::new(std::sync::atomic::AtomicU32::new(16)),
                    runtime.clone()
                ))
                .is_ok()
        );
        runtime
    }

    fn run(
        &self,
        request_id: &str,
        req: PreprocessedRequest,
    ) -> impl std::future::Future<Output = Result<ManyOut<Annotated<LLMEngineOutput>>>> + '_ {
        let context = Context::with_id_and_metadata(req, request_id.to_string(), test_metadata());
        self.prefill_router
            .generate(context, self.decode_host.clone())
    }
}

/// The metadata of every request [`DisaggFixture::run`] sends.
fn test_metadata() -> std::collections::BTreeMap<String, String> {
    [("tenant".to_owned(), "acme".to_owned())].into()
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
    use dynamo_kv_router::plugins::request_classifier::{RequestInputs, RequestProgress};

    struct TokenInputRecorder {
        inner: RecordingClassifier,
        progress: Arc<Mutex<Option<RequestProgress>>>,
    }

    #[async_trait]
    impl RequestClassifier for TokenInputRecorder {
        fn required_request_inputs(&self) -> RequestInputs {
            RequestInputs::PROMPT_TOKENS | RequestInputs::OUTPUT_TOKENS
        }

        fn classify(
            &mut self,
            request: ClassifyRequest,
            workers: WorkerCandidates<'_>,
        ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
            assert_eq!(
                request.progress().prompt_tokens(),
                Some(&[1, 2, 3, 4][..]),
                "prompt token IDs must be available before prefill classification"
            );
            *self.progress.lock() = Some(request.progress().clone());
            self.inner.classify(request, workers)
        }

        async fn on_event(&mut self, event: ClassifyEvent) {
            self.inner.on_event(event).await;
        }
    }

    let (tx, mut rx) = mpsc::unbounded_channel();
    let retained_progress = Arc::new(Mutex::new(None));
    let decode_release = Arc::new(Notify::new());
    let prefill_dispatch = ScriptedDispatch::new(vec![prefill_handoff_response()]);
    let decode_dispatch = ScriptedDispatch::new(vec![decode_gated_response(
        decode_release.clone(),
        vec![10, 11, 12],
    )]);

    let fixture = DisaggFixture::new(
        "test-prefill-cls-eof",
        RouterMode::KV,
        Box::new(TokenInputRecorder {
            inner: RecordingClassifier {
                events: tx,
                backend_priority: Some(7),
                reject_with: None,
            },
            progress: Arc::clone(&retained_progress),
        }),
        prefill_dispatch.clone(),
        decode_dispatch.clone(),
    )
    .await;

    let stream = fixture
        .run("req-1", test_request(vec![1, 2, 3, 4]))
        .await
        .unwrap();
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
    // Decode is still running. Events reach the classifier in order, so a probe's events
    // arriving next prove that req-1 has reported nothing since `Sent`.
    let runtime = fixture
        .prefill_router
        .binding()
        .unwrap()
        .router
        .kv_router_if_enabled()
        .unwrap()
        .request_classifier_runtime()
        .unwrap();
    let mut probe = runtime.begin_request("probe").unwrap();
    probe.sent(prefill_worker);
    drop(probe);
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Sent {
            request_id: "probe".to_string(),
            worker: prefill_worker,
        },
        "classifier must not complete before decode finishes"
    );
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Aborted {
            request_id: "probe".to_string(),
            worker: Some(prefill_worker),
            reason: AbortReason::Dropped,
        }
    );

    decode_release.notify_one();
    assert_eq!(stream.collect::<Vec<_>>().await.len(), 1);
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
    let progress = retained_progress
        .lock()
        .clone()
        .expect("classifier must have retained RequestProgress");
    assert_eq!(progress.prompt_tokens(), Some(&[1, 2, 3, 4][..]));
    assert_eq!(progress.output_tokens(), vec![10, 11, 12]);
}

#[tokio::test]
async fn request_stopped_during_decode_aborts_the_lifecycle() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let prefill_dispatch = ScriptedDispatch::new(vec![prefill_handoff_response()]);
    // Decode never produces its output: the stop below is what ends the stream.
    let decode_dispatch = ScriptedDispatch::new(vec![decode_gated_response(
        Arc::new(Notify::new()),
        vec![40],
    )]);
    let fixture = DisaggFixture::new(
        "test-prefill-cls-stop",
        RouterMode::KV,
        Box::new(RecordingClassifier {
            events: tx,
            backend_priority: None,
            reject_with: None,
        }),
        prefill_dispatch,
        decode_dispatch,
    )
    .await;

    let stream = fixture
        .run("req-stop", test_request(vec![1, 2, 3]))
        .await
        .unwrap();
    stream.context().stop_generating();
    assert!(stream.collect::<Vec<_>>().await.is_empty());

    // Decode ends its stream on the stop; that end is not a completion.
    let prefill_worker = WorkerWithDpRank::new(fixture.prefill_worker_id, 0);
    for expected in [
        ObservedEvent::Classify {
            request_id: "req-stop".to_string(),
        },
        ObservedEvent::Sent {
            request_id: "req-stop".to_string(),
            worker: prefill_worker,
        },
        ObservedEvent::Aborted {
            request_id: "req-stop".to_string(),
            worker: Some(prefill_worker),
            reason: AbortReason::Cancelled,
        },
    ] {
        assert_eq!(next_event(&mut rx).await, expected);
    }
}

/// Moves every request to one policy class.
struct ClassOverride(&'static str);

#[async_trait]
impl RequestClassifier for ClassOverride {
    fn classify(
        &mut self,
        mut request: ClassifyRequest,
        _workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        request.set_policy_class(self.0);
        Ok(request)
    }

    async fn on_event(&mut self, _event: ClassifyEvent) {}
}

#[tokio::test]
async fn classifier_policy_class_override_reaches_the_decode_request() {
    let policy_file = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        policy_file.path(),
        r#"
default_policy_class: interactive
policy_classes:
  - name: interactive
    quantum: 1
    queue_policy: fcfs
  - name: batch
    quantum: 1
    queue_policy: fcfs
"#,
    )
    .unwrap();
    let prefill_dispatch = ScriptedDispatch::new(vec![prefill_handoff_response()]);
    let decode_dispatch = ScriptedDispatch::new(vec![decode_immediate_response(vec![90])]);
    let fixture = DisaggFixture::with_wiring(
        "test-prefill-cls-class-override",
        RouterMode::RoundRobin,
        PrefillWiring {
            classifier: Some(Box::new(ClassOverride("batch"))),
            policy_file: Some(policy_file.path().display().to_string()),
            ..Default::default()
        },
        prefill_dispatch.clone(),
        decode_dispatch.clone(),
    )
    .await;

    // The client names no class; decode must see the one the classifier chose on prefill.
    let stream = fixture
        .run("req-class", test_request(vec![1, 2, 3]))
        .await
        .unwrap();
    assert_eq!(stream.collect::<Vec<_>>().await.len(), 1);
    assert_eq!(
        *decode_dispatch.policy_classes.lock(),
        vec![Some("batch".to_string())]
    );
}

#[tokio::test]
async fn prefill_classifier_rejection_prevents_prefill_and_decode_dispatch() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let prefill_dispatch = ScriptedDispatch::new(vec![]);
    let decode_dispatch = ScriptedDispatch::new(vec![]);
    let rejection = DynamoError::builder()
        .error_type(ErrorType::ResourceExhausted)
        .message("shed before prefill")
        .build();

    let fixture = DisaggFixture::new(
        "test-prefill-cls-reject",
        RouterMode::KV,
        Box::new(RecordingClassifier {
            events: tx,
            backend_priority: None,
            reject_with: Some(rejection),
        }),
        prefill_dispatch.clone(),
        decode_dispatch.clone(),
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
            reason: AbortReason::Error,
        }
    );
}

#[tokio::test]
async fn prefill_classifier_terminal_one_token_prefill_completes_lifecycle() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let prefill_dispatch = ScriptedDispatch::new(vec![prefill_terminal_response()]);
    let decode_dispatch = ScriptedDispatch::new(vec![]);

    let fixture = DisaggFixture::new(
        "test-prefill-cls-terminal",
        RouterMode::KV,
        Box::new(RecordingClassifier {
            events: tx,
            backend_priority: None,
            reject_with: None,
        }),
        prefill_dispatch.clone(),
        decode_dispatch.clone(),
    )
    .await;

    let mut request = test_request(vec![1, 2, 3]);
    let tracker = request.ensure_tracker().clone();
    let stream = fixture.run("req-term", request).await.unwrap();
    assert_eq!(stream.collect::<Vec<_>>().await.len(), 1);
    assert!(
        tracker.classifier_progress().is_some(),
        "the frontend records how the reply ended through the tracker, on this path too"
    );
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
async fn terminal_one_token_prefill_that_reports_failure_aborts_lifecycle() {
    for (namespace, finish_reason, reason) in [
        (
            "test-prefill-cls-terminal-error",
            FinishReason::Error("engine failed".to_string()),
            AbortReason::Error,
        ),
        (
            "test-prefill-cls-terminal-cancel",
            FinishReason::Cancelled,
            AbortReason::Cancelled,
        ),
    ] {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let prefill_dispatch = ScriptedDispatch::new(vec![Box::new(move |_req, ctx| {
            let output = Annotated::from_data(LLMEngineOutput {
                token_ids: vec![99],
                finish_reason: Some(finish_reason.clone()),
                ..Default::default()
            });
            Ok(ResponseStream::new(
                Box::pin(stream::once(async move { output })),
                ctx,
            ))
        })]);
        let decode_dispatch = ScriptedDispatch::new(vec![]);
        let fixture = DisaggFixture::new(
            namespace,
            RouterMode::KV,
            Box::new(RecordingClassifier {
                events: tx,
                backend_priority: None,
                reject_with: None,
            }),
            prefill_dispatch.clone(),
            decode_dispatch.clone(),
        )
        .await;

        // The failure frame still reaches the client; decode does not run.
        let stream = fixture
            .run("req-term-fail", test_request(vec![1, 2, 3]))
            .await
            .unwrap();
        assert_eq!(stream.collect::<Vec<_>>().await.len(), 1);
        assert_eq!(decode_dispatch.calls(), 0);

        let prefill_worker = WorkerWithDpRank::new(fixture.prefill_worker_id, 0);
        for expected in [
            ObservedEvent::Classify {
                request_id: "req-term-fail".to_string(),
            },
            ObservedEvent::Sent {
                request_id: "req-term-fail".to_string(),
                worker: prefill_worker,
            },
            ObservedEvent::Responding {
                request_id: "req-term-fail".to_string(),
                worker: prefill_worker,
            },
            ObservedEvent::Aborted {
                request_id: "req-term-fail".to_string(),
                worker: Some(prefill_worker),
                reason,
            },
        ] {
            assert_eq!(next_event(&mut rx).await, expected, "{namespace}");
        }
    }
}

#[tokio::test]
async fn prefill_failure_aborts_classifier_lifecycle_without_migration() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let prefill_err = DynamoError::builder()
        .error_type(ErrorType::Unknown)
        .message("prefill failed")
        .build();
    let prefill_dispatch = ScriptedDispatch::new(vec![error_response(prefill_err)]);
    let decode_dispatch = ScriptedDispatch::new(vec![]);

    let fixture = DisaggFixture::new(
        "test-prefill-cls-fail",
        RouterMode::KV,
        Box::new(RecordingClassifier {
            events: tx,
            backend_priority: None,
            reject_with: None,
        }),
        prefill_dispatch.clone(),
        decode_dispatch.clone(),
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

    let prefill_worker = WorkerWithDpRank::new(fixture.prefill_worker_id, 0);
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Classify {
            request_id: "req-fail".to_string()
        }
    );
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Aborted {
            request_id: "req-fail".to_string(),
            worker: Some(prefill_worker),
            reason: AbortReason::Error,
        }
    );
}

/// Opts in to prompt and output tokens, as Duru does, and keeps the request's progress.
struct TokenInputProbe {
    events: mpsc::UnboundedSender<ObservedEvent>,
    progress: Arc<Mutex<Option<RequestProgress>>>,
}

#[async_trait]
impl RequestClassifier for TokenInputProbe {
    fn required_request_inputs(&self) -> RequestInputs {
        RequestInputs::PROMPT_TOKENS | RequestInputs::OUTPUT_TOKENS | RequestInputs::METADATA
    }

    fn classify(
        &mut self,
        request: ClassifyRequest,
        _workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        assert_eq!(
            request.progress().metadata(),
            &test_metadata(),
            "metadata must be available during classify()"
        );
        *self.progress.lock() = Some(request.progress().clone());
        Ok(request)
    }

    async fn on_event(&mut self, event: ClassifyEvent) {
        if let ClassifyEvent::Completed {
            request_id,
            worker,
            context_tokens,
            ..
        } = event
        {
            let _ = self.events.send(ObservedEvent::Completed {
                request_id,
                worker,
                context_tokens,
            });
        }
    }
}

async fn token_input_fixture(
    namespace: &str,
    decode_dispatch: Arc<ScriptedDispatch>,
    prefill_responses: usize,
) -> (
    DisaggFixture,
    mpsc::UnboundedReceiver<ObservedEvent>,
    Arc<Mutex<Option<RequestProgress>>>,
) {
    let (tx, rx) = mpsc::unbounded_channel();
    let progress = Arc::new(Mutex::new(None));
    let fixture = DisaggFixture::new(
        namespace,
        RouterMode::KV,
        Box::new(TokenInputProbe {
            events: tx,
            progress: Arc::clone(&progress),
        }),
        ScriptedDispatch::new(
            (0..prefill_responses)
                .map(|_| prefill_handoff_response())
                .collect(),
        ),
        decode_dispatch,
    )
    .await;
    (fixture, rx, progress)
}

#[tokio::test]
async fn disaggregated_request_reports_prompt_and_output_tokens() {
    // A classifier that charges work from streamed output must see a disaggregated reply.
    let decode_dispatch = ScriptedDispatch::new(vec![decode_stream_response(vec![
        Annotated::from_data(LLMEngineOutput {
            token_ids: vec![10, 11, 12],
            ..Default::default()
        }),
        Annotated::from_data(LLMEngineOutput {
            token_ids: vec![13, 14],
            finish_reason: Some(FinishReason::Stop),
            ..Default::default()
        }),
    ])]);
    let (fixture, mut rx, progress) =
        token_input_fixture("test-prefill-cls-token-inputs", decode_dispatch, 1).await;

    let stream = fixture
        .run("req-tokens", test_request(vec![1, 2, 3, 4]))
        .await
        .unwrap();
    assert_eq!(stream.collect::<Vec<_>>().await.len(), 2);
    assert!(matches!(
        next_event(&mut rx).await,
        ObservedEvent::Completed { request_id, .. } if request_id == "req-tokens"
    ));
    let progress = progress.lock().clone().expect("the request was classified");
    assert_eq!(progress.prompt_tokens(), Some(&[1, 2, 3, 4][..]));
    assert_eq!(progress.output_tokens(), vec![10, 11, 12, 13, 14]);
    assert_eq!(progress.output_token_count(), 5);
}

#[tokio::test]
async fn disaggregated_retry_reconciles_output_against_the_replayed_prompt() {
    let migratable_err = DynamoError::builder()
        .error_type(ErrorType::Disconnected)
        .message("decode worker disconnected")
        .build();
    let decode_dispatch = ScriptedDispatch::new(vec![
        error_response(migratable_err),
        decode_immediate_response(vec![21]),
    ]);
    let (fixture, mut rx, progress) =
        token_input_fixture("test-prefill-cls-token-retry", decode_dispatch, 2).await;

    let migration_state = MigrationState::default();
    let mut attempt1 = test_request(vec![1, 2, 3]);
    attempt1.migration_state = Some(migration_state.clone());
    assert!(fixture.run("req-token-retry", attempt1).await.is_err());

    // The retry replays the one token the client already has, then decodes one more.
    let mut attempt2 = test_request(vec![1, 2, 3, 20]);
    attempt2.migration_state = Some(migration_state);
    let stream = fixture.run("req-token-retry", attempt2).await.unwrap();
    assert_eq!(stream.collect::<Vec<_>>().await.len(), 1);
    assert!(matches!(
        next_event(&mut rx).await,
        ObservedEvent::Completed { request_id, .. } if request_id == "req-token-retry"
    ));
    let progress = progress.lock().clone().expect("the request was classified");
    assert_eq!(progress.prompt_tokens(), Some(&[1, 2, 3][..]));
    assert_eq!(progress.output_tokens(), vec![20, 21]);
}

#[tokio::test]
async fn decode_failure_migration_retry_reuses_one_prefill_classifier_lifecycle() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let migratable_err = DynamoError::builder()
        .error_type(ErrorType::Disconnected)
        .message("decode worker disconnected")
        .build();
    let prefill_dispatch =
        ScriptedDispatch::new(vec![prefill_handoff_response(), prefill_handoff_response()]);
    let decode_dispatch = ScriptedDispatch::new(vec![
        error_response(migratable_err),
        decode_immediate_response(vec![20, 21]),
    ]);

    let fixture = DisaggFixture::new(
        "test-prefill-cls-retry",
        RouterMode::KV,
        Box::new(RecordingClassifier {
            events: tx,
            backend_priority: None,
            reject_with: None,
        }),
        prefill_dispatch.clone(),
        decode_dispatch.clone(),
    )
    .await;

    let migration_state = MigrationState::default();
    let mut attempt1 = test_request(vec![1, 2, 3]);
    attempt1.migration_state = Some(migration_state.clone());
    assert!(fixture.run("req-retry", attempt1).await.is_err());

    let mut attempt2 = test_request(vec![1, 2, 3]);
    attempt2.migration_state = Some(migration_state);
    let stream = fixture.run("req-retry", attempt2).await.unwrap();
    assert_eq!(stream.collect::<Vec<_>>().await.len(), 1);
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
async fn decode_stream_that_ends_in_failure_aborts_prefill_classifier_lifecycle() {
    // Neither stream carries a typed error item, and neither completed the request.
    let failed_terminal = Annotated::from_data(LLMEngineOutput {
        token_ids: vec![41],
        finish_reason: Some(FinishReason::Error("decode failed".to_string())),
        ..Default::default()
    });
    let mut error_event = Annotated::from_data(LLMEngineOutput::default());
    error_event.event = Some("error".to_string());

    for (namespace, last_item) in [
        ("test-prefill-cls-failed-terminal", failed_terminal),
        ("test-prefill-cls-error-event", error_event),
    ] {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let healthy = Annotated::from_data(LLMEngineOutput {
            token_ids: vec![40],
            ..Default::default()
        });
        let prefill_dispatch = ScriptedDispatch::new(vec![prefill_handoff_response()]);
        let decode_dispatch =
            ScriptedDispatch::new(vec![decode_stream_response(vec![healthy, last_item])]);

        let fixture = DisaggFixture::new(
            namespace,
            RouterMode::KV,
            Box::new(RecordingClassifier {
                events: tx,
                backend_priority: None,
                reject_with: None,
            }),
            prefill_dispatch,
            decode_dispatch,
        )
        .await;

        let stream = fixture
            .run("req-decode-fail", test_request(vec![1, 2, 3]))
            .await
            .unwrap();
        assert_eq!(stream.collect::<Vec<_>>().await.len(), 2, "{namespace}");

        let prefill_worker = WorkerWithDpRank::new(fixture.prefill_worker_id, 0);
        assert_eq!(
            next_event(&mut rx).await,
            ObservedEvent::Classify {
                request_id: "req-decode-fail".to_string()
            }
        );
        assert_eq!(
            next_event(&mut rx).await,
            ObservedEvent::Sent {
                request_id: "req-decode-fail".to_string(),
                worker: prefill_worker,
            }
        );
        assert_eq!(
            next_event(&mut rx).await,
            ObservedEvent::Responding {
                request_id: "req-decode-fail".to_string(),
                worker: prefill_worker,
            }
        );
        assert_eq!(
            next_event(&mut rx).await,
            ObservedEvent::Aborted {
                request_id: "req-decode-fail".to_string(),
                worker: Some(prefill_worker),
                reason: AbortReason::Error,
            },
            "{namespace}"
        );
    }
}

#[tokio::test]
async fn binding_without_the_classifier_starts_no_lifecycle() {
    // An earlier KV binding built the shared runtime; the current binding has no classifier,
    // as a prefill target that is not KV-routed leaves it.
    let (tx, mut rx) = mpsc::unbounded_channel();
    let prefill_dispatch = ScriptedDispatch::new(vec![prefill_handoff_response()]);
    let decode_dispatch = ScriptedDispatch::new(vec![decode_immediate_response(vec![60])]);
    let fixture = DisaggFixture::with_wiring(
        "test-prefill-cls-unowned",
        RouterMode::KV,
        PrefillWiring::default(),
        prefill_dispatch.clone(),
        decode_dispatch.clone(),
    )
    .await;
    let runtime = fixture.share_recording_runtime(tx);

    let stream = fixture
        .run("req-unowned", test_request(vec![1, 2, 3]))
        .await
        .unwrap();
    assert_eq!(stream.collect::<Vec<_>>().await.len(), 1);
    assert_eq!(prefill_dispatch.calls(), 1);
    assert_eq!(decode_dispatch.calls(), 1);

    // Events are delivered in order, so the first one the classifier sees is the probe's:
    // the request above reported nothing.
    let worker = WorkerWithDpRank::new(fixture.prefill_worker_id, 0);
    let mut probe = runtime.begin_request("probe").unwrap();
    probe.sent(worker);
    assert_eq!(
        next_event(&mut rx).await,
        ObservedEvent::Sent {
            request_id: "probe".to_string(),
            worker,
        }
    );
}

/// A lifecycle as a classified attempt leaves it for its retry: sent to `worker`, then parked
/// in the request's migration state.
fn park_sent_lifecycle(
    runtime: &Arc<dynamo_admission::RequestClassifierRuntime>,
    request_id: &str,
    worker: WorkerWithDpRank,
) -> MigrationState {
    let mut lifecycle = Box::new(runtime.begin_request(request_id).unwrap());
    lifecycle.sent(worker);
    lifecycle.prepare_retry();
    let state = MigrationState::default();
    state.store_request_lifecycle(lifecycle);
    state
}

#[tokio::test]
async fn retry_without_a_prefill_target_completes_the_parked_lifecycle() {
    for (namespace, decode_mode) in [
        ("test-prefill-cls-retry-untargeted-kv", RouterMode::KV),
        (
            "test-prefill-cls-retry-untargeted-rr",
            RouterMode::RoundRobin,
        ),
    ] {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let prefill_dispatch = ScriptedDispatch::new(vec![]);
        let decode_dispatch = ScriptedDispatch::new(vec![decode_immediate_response(vec![70, 71])]);
        let fixture = DisaggFixture::with_wiring(
            namespace,
            decode_mode,
            PrefillWiring::default(),
            prefill_dispatch.clone(),
            decode_dispatch.clone(),
        )
        .await;
        let runtime = fixture.share_recording_runtime(tx);
        let prefill_worker = WorkerWithDpRank::new(fixture.prefill_worker_id, 0);
        let state = park_sent_lifecycle(&runtime, "req-untargeted", prefill_worker);
        assert_eq!(
            next_event(&mut rx).await,
            ObservedEvent::Sent {
                request_id: "req-untargeted".to_string(),
                worker: prefill_worker,
            }
        );

        // The prefill target went away between the attempts, so the retry passes through.
        fixture.prefill_router.binding.store(None);
        fixture
            .prefill_router
            .lifecycle
            .store(PrefillLifecycleState::Unavailable as u8, Ordering::Release);
        let mut retry = test_request(vec![1, 2, 3]);
        retry.migration_state = Some(state);
        let stream = fixture.run("req-untargeted", retry).await.unwrap();
        assert_eq!(stream.collect::<Vec<_>>().await.len(), 1);
        assert_eq!(prefill_dispatch.calls(), 0);
        assert_eq!(decode_dispatch.calls(), 1);

        // No decode worker is reported, and the request ends as it did.
        assert_eq!(
            next_event(&mut rx).await,
            ObservedEvent::Completed {
                request_id: "req-untargeted".to_string(),
                worker: prefill_worker,
                context_tokens: Some(5),
            },
            "{decode_mode:?} decode"
        );
    }
}

#[tokio::test]
async fn retry_on_a_binding_without_the_classifier_keeps_the_classified_attempts_worker() {
    // A prefill target that is not KV-routed replaced the one that classified the request.
    for (namespace, prefill_fails) in [
        ("test-prefill-cls-retry-unowned", false),
        ("test-prefill-cls-retry-unowned-fails", true),
    ] {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let prefill_dispatch = ScriptedDispatch::new(vec![if prefill_fails {
            error_response(
                DynamoError::builder()
                    .error_type(ErrorType::InvalidArgument)
                    .message("bad prefill request")
                    .build(),
            )
        } else {
            prefill_handoff_response()
        }]);
        let decode_dispatch = ScriptedDispatch::new(vec![decode_immediate_response(vec![80, 81])]);
        let fixture = DisaggFixture::with_wiring(
            namespace,
            RouterMode::KV,
            PrefillWiring {
                prefill_mode: Some(RouterMode::RoundRobin),
                ..Default::default()
            },
            prefill_dispatch.clone(),
            decode_dispatch.clone(),
        )
        .await;
        let runtime = fixture.share_recording_runtime(tx);
        // A worker of the retired target, not the one this binding dispatches to.
        let classified_worker = WorkerWithDpRank::new(fixture.prefill_worker_id.wrapping_add(1), 0);
        let state = park_sent_lifecycle(&runtime, "req-unowned-retry", classified_worker);
        assert_eq!(
            next_event(&mut rx).await,
            ObservedEvent::Sent {
                request_id: "req-unowned-retry".to_string(),
                worker: classified_worker,
            }
        );

        let mut retry = test_request(vec![1, 2, 3]);
        retry.migration_state = Some(state);
        let result = fixture.run("req-unowned-retry", retry).await;
        assert_eq!(prefill_dispatch.calls(), 1, "{namespace}");

        // The retry reports no worker of its own: the next event is the terminal one.
        let expected = if prefill_fails {
            assert!(result.is_err());
            assert_eq!(decode_dispatch.calls(), 0);
            ObservedEvent::Aborted {
                request_id: "req-unowned-retry".to_string(),
                worker: Some(classified_worker),
                reason: AbortReason::Error,
            }
        } else {
            assert_eq!(result.unwrap().collect::<Vec<_>>().await.len(), 1);
            assert_eq!(decode_dispatch.calls(), 1);
            ObservedEvent::Completed {
                request_id: "req-unowned-retry".to_string(),
                worker: classified_worker,
                context_tokens: Some(5),
            }
        };
        assert_eq!(next_event(&mut rx).await, expected, "{namespace}");
    }
}

#[tokio::test]
async fn a_decode_pool_without_a_kv_router_is_read_from_its_registrations() {
    let (tx, _rx) = mpsc::unbounded_channel();
    let fixture = DisaggFixture::new(
        "test-rr-decode-pool",
        RouterMode::RoundRobin,
        Box::new(RecordingClassifier {
            events: tx,
            backend_priority: None,
            reject_with: None,
        }),
        ScriptedDispatch::new(Vec::new()),
        ScriptedDispatch::new(Vec::new()),
    )
    .await;
    let (workers, configs) = watch::channel(HashMap::from([(
        9,
        ModelRuntimeConfig {
            total_kv_blocks: Some(100),
            ..Default::default()
        },
    )]));
    let router = &fixture.prefill_router;
    let decode_pool = || router.classifier_pools.read(WorkerType::Decode);

    router.attach_decode_pool(&fixture.decode_host, None);
    assert!(decode_pool().is_empty());

    router.attach_decode_pool(&fixture.decode_host, Some(configs));
    let pool = decode_pool();
    assert_eq!(pool.len(), 1);
    assert_eq!(pool[0].info().worker(), WorkerWithDpRank::new(9, 0));
    assert_eq!(pool[0].info().total_kv_blocks(), Some(100));
    assert_eq!(pool[0].block_size(), None);
    workers.send(HashMap::new()).unwrap();
    assert!(decode_pool().is_empty());
}

#[tokio::test]
async fn kv_prefill_classifier_with_round_robin_decode_completes_on_decode_eof() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let decode_release = Arc::new(Notify::new());
    let prefill_dispatch = ScriptedDispatch::new(vec![prefill_handoff_response()]);
    let decode_dispatch = ScriptedDispatch::new(vec![decode_gated_response(
        decode_release.clone(),
        vec![30, 31],
    )]);

    let fixture = DisaggFixture::new(
        "test-kv-prefill-rr-decode",
        RouterMode::RoundRobin,
        Box::new(RecordingClassifier {
            events: tx,
            backend_priority: None,
            reject_with: None,
        }),
        prefill_dispatch,
        decode_dispatch,
    )
    .await;

    let stream = fixture
        .run("rr-req-1", test_request(vec![1, 2, 3]))
        .await
        .unwrap();
    let prefill_worker = WorkerWithDpRank::new(fixture.prefill_worker_id, 0);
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

    decode_release.notify_one();
    assert_eq!(stream.collect::<Vec<_>>().await.len(), 1);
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

/// Forwards every lifecycle event, for the fields and events [`RecordingClassifier`] drops, and
/// gives each request the deadline `due_in` after its ingress, if any.
struct RawEvents {
    events: mpsc::UnboundedSender<ClassifyEvent>,
    due_in: Option<Duration>,
}

#[async_trait]
impl RequestClassifier for RawEvents {
    fn classify(
        &mut self,
        mut request: ClassifyRequest,
        _workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        if let Some(due_in) = self.due_in {
            request.set_due_at(request.ingress_at() + due_in);
        }
        Ok(request)
    }

    async fn on_event(&mut self, event: ClassifyEvent) {
        let _ = self.events.send(event);
    }
}

async fn events_until_terminal(
    events: &mut mpsc::UnboundedReceiver<ClassifyEvent>,
) -> Vec<ClassifyEvent> {
    let mut seen = Vec::new();
    loop {
        let event = tokio::time::timeout(Duration::from_secs(5), events.recv())
            .await
            .expect("timed out waiting for classifier event")
            .expect("classifier event channel closed");
        let terminal = matches!(
            event,
            ClassifyEvent::Completed { .. } | ClassifyEvent::Aborted { .. }
        );
        seen.push(event);
        if terminal {
            return seen;
        }
    }
}

/// A prefill whose engine starts decode at once: its first item is the bootstrap address, and
/// the prefill itself ends when `release` fires.
fn prefill_bootstrap_response(release: Arc<Notify>) -> MockResponseFn {
    Box::new(move |_req, ctx| {
        let release = release.clone();
        let stream = async_stream::stream! {
            yield Annotated::from_data(LLMEngineOutput {
                disaggregated_params: Some(Box::new(serde_json::json!({
                    "bootstrap_host": "prefill", "bootstrap_port": 1, "bootstrap_room": 7,
                }))),
                ..Default::default()
            });
            release.notified().await;
        };
        Ok(ResponseStream::new(Box::pin(stream), ctx))
    })
}

#[tokio::test]
async fn disaggregated_events_carry_both_legs_and_their_times() {
    use dynamo_kv_router::plugins::request_classifier::FinishReason as Finish;

    let handoff: MockResponseFn = Box::new(|_req, ctx| {
        let mut output = LLMEngineOutput {
            token_ids: vec![1],
            disaggregated_params: Some(Box::new(serde_json::json!({"ctx_request_id": 42}))),
            ..LLMEngineOutput::length()
        };
        output.completion_usage = Some(
            serde_json::from_value(serde_json::json!({
                "prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4,
                "prompt_tokens_details": {"cached_tokens": 2},
            }))
            .unwrap(),
        );
        let output = Annotated::from_data(output);
        Ok(ResponseStream::new(
            Box::pin(stream::once(async move { output })),
            ctx,
        ))
    });
    let bootstrap_release = Arc::new(Notify::new());
    bootstrap_release.notify_one();
    // A decode router that picks no rank reports none.
    for (namespace, decode_mode, prefill, cached, prefill_done_first, dp_rank) in [
        (
            "test-events-handoff",
            RouterMode::KV,
            handoff,
            Some(2),
            true,
            Some(0),
        ),
        (
            "test-events-bootstrap",
            RouterMode::RoundRobin,
            prefill_bootstrap_response(bootstrap_release),
            None,
            false,
            None,
        ),
    ] {
        let (events, mut received) = mpsc::unbounded_channel();
        let decode_output = Annotated::from_data(LLMEngineOutput {
            token_ids: vec![40, 41],
            ..LLMEngineOutput::length()
        });
        let fixture = DisaggFixture::new(
            namespace,
            decode_mode,
            Box::new(RawEvents {
                events,
                due_in: None,
            }),
            ScriptedDispatch::new(vec![prefill]),
            ScriptedDispatch::new(vec![decode_stream_response(vec![decode_output])]),
        )
        .await;
        let started = tokio::time::Instant::now();
        let stream = fixture
            .run("req", test_request(vec![1, 2, 3]))
            .await
            .unwrap();
        assert_eq!(stream.collect::<Vec<_>>().await.len(), 1, "{namespace}");

        let seen = events_until_terminal(&mut received).await;
        let prefill_worker = WorkerWithDpRank::new(fixture.prefill_worker_id, 0);
        assert_eq!(seen.len(), 5, "{namespace}: {seen:?}");
        assert!(
            matches!(seen[0], ClassifyEvent::Sent { worker, disaggregated: true, .. }
                if worker == prefill_worker),
            "{namespace}: {seen:?}"
        );
        let (prefill_done, decode_sent) = if prefill_done_first {
            (&seen[1], &seen[2])
        } else {
            (&seen[2], &seen[1])
        };
        assert!(
            matches!(prefill_done, ClassifyEvent::PrefillDone { worker, engine_cached_tokens, .. }
                if *worker == prefill_worker && *engine_cached_tokens == cached),
            "{namespace}: {seen:?}"
        );
        assert!(
            matches!(decode_sent, ClassifyEvent::DecodeSent { worker_id, dp_rank: rank, .. }
                if *worker_id != fixture.prefill_worker_id && *rank == dp_rank),
            "{namespace}: {seen:?}"
        );
        assert!(matches!(seen[3], ClassifyEvent::Responding { .. }));
        assert!(
            matches!(
                seen[4],
                ClassifyEvent::Completed {
                    finish_reason: Some(Finish::Length),
                    ..
                }
            ),
            "{namespace}: {seen:?}"
        );
        assert!(seen[0].at() >= started);
        for event in &seen[1..4] {
            assert!(event.at() >= seen[0].at(), "{namespace}: {seen:?}");
            assert!(event.at() <= seen[4].at(), "{namespace}: {seen:?}");
        }
    }
}

/// The router's refusal at a passed queue deadline is told apart from a client's cancel and
/// from a failure.
#[tokio::test]
async fn a_passed_queue_deadline_aborts_with_its_own_reason() {
    let (events, mut received) = mpsc::unbounded_channel();
    let prefill_dispatch = ScriptedDispatch::new(vec![]);
    let fixture = DisaggFixture::new(
        "test-events-deadline",
        RouterMode::KV,
        Box::new(RawEvents {
            events,
            due_in: Some(Duration::ZERO),
        }),
        prefill_dispatch.clone(),
        ScriptedDispatch::new(vec![]),
    )
    .await;

    assert!(
        fixture
            .run("req-late", test_request(vec![1, 2, 3]))
            .await
            .is_err()
    );
    assert_eq!(prefill_dispatch.calls(), 0);
    let seen = events_until_terminal(&mut received).await;
    assert!(
        matches!(
            seen.as_slice(),
            [ClassifyEvent::Aborted {
                reason: AbortReason::QueueDeadline,
                worker: None,
                error: Some(_),
                ..
            }]
        ),
        "{seen:?}"
    );
}

/// [`RawEvents`] with a gate that never lets a request go.
struct HeldEvents(RawEvents);

#[async_trait]
impl RequestClassifier for HeldEvents {
    fn classify(
        &mut self,
        request: ClassifyRequest,
        workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        self.0.classify(request, workers)
    }

    async fn on_event(&mut self, event: ClassifyEvent) {
        self.0.on_event(event).await;
    }

    fn dispatch_gate(&self) -> Option<Arc<dyn DispatchGate>> {
        struct Closed;
        impl DispatchGate for Closed {
            fn check(&self, _head: &DispatchHead<'_>) -> DispatchDecision {
                DispatchDecision::Hold { until: None }
            }
        }
        Some(Arc::new(Closed))
    }
}

/// A client that leaves while the gate holds its request takes the request out of the queue,
/// and the classifier hears of it at once.
#[tokio::test]
async fn a_client_that_leaves_while_its_request_is_held_aborts_it() {
    let (events, mut received) = mpsc::unbounded_channel();
    let prefill_dispatch = ScriptedDispatch::new(vec![]);
    let decode_dispatch = ScriptedDispatch::new(vec![]);
    let fixture = DisaggFixture::new(
        "test-events-client-left",
        RouterMode::KV,
        Box::new(HeldEvents(RawEvents {
            events,
            due_in: None,
        })),
        prefill_dispatch.clone(),
        decode_dispatch.clone(),
    )
    .await;

    let request = Context::with_id_and_metadata(
        test_request(vec![1, 2, 3]),
        "req-left".to_string(),
        Default::default(),
    );
    let client = request.context();
    let run = fixture
        .prefill_router
        .generate(request, fixture.decode_host.clone());
    tokio::pin!(run);
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut run)
            .await
            .is_err(),
        "the request is held"
    );
    client.stop_generating();
    let result = tokio::time::timeout(Duration::from_secs(5), run)
        .await
        .expect("the held request ends with its client");
    assert!(result.is_err());
    let seen = events_until_terminal(&mut received).await;
    assert!(
        matches!(
            seen.as_slice(),
            [ClassifyEvent::Aborted {
                reason: AbortReason::Cancelled,
                worker: None,
                ..
            }]
        ),
        "{seen:?}"
    );
    assert_eq!((prefill_dispatch.calls(), decode_dispatch.calls()), (0, 0));
}
