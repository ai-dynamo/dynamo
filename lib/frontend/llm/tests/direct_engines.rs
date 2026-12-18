// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frontend integration tests for hosting engines directly in the frontend
//! (`dynamo_backend_common::direct` wired to `ModelManager` and `ModelWatcher`).

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use dynamo_backend_common::direct::{
    DirectDispatch, DirectEngineFactory, DirectEngineOptions, DirectEngineSpec,
    instance_id_for_url, serve_direct_engines_with_shutdown_drain,
};
use dynamo_backend_common::experimental::frames::{
    Frame, FrameEngine, FrameResponse, ModelType, RequestHead, ResponseHead, call,
};
use dynamo_backend_common::plugins::host::{self, EnginePluginRegistryHostExt};
use dynamo_backend_common::plugins::{
    EngineBuild, EngineFactory, EngineHost, EngineParameters, EnginePluginRegistry, EngineTarget,
};
use dynamo_backend_common::{
    BackendError, DynamoError, EngineConfig, EngineKind, ErrorType, GenerateContext, KvEventSource,
    LLMEngine, LLMEngineOutput, LLMEngineOutputExt, LlmRegistration, PreprocessedRequest,
    WorkerConfig, chunk,
};
use dynamo_discovery::types::openai::chat_completions::{
    NvCreateChatCompletionRequest, OpenAIChatCompletionsStreamingEngine,
};
use dynamo_discovery::{ModelManager, ModelManagerError, ModelWatcher};
use dynamo_llm::http::service::service_v2::HttpService;
use dynamo_metrics::request::Metrics;
use dynamo_model_card::endpoint_type::EndpointType;
use dynamo_model_card::router_config::RouterConfig;
use dynamo_runtime::config::environment_names::runtime::DYN_RUNTIME_INHIBITED_DURATION_SECS;
use dynamo_runtime::discovery::DiscoveryQuery;
use dynamo_runtime::distributed::DistributedConfig;
use dynamo_runtime::namespace::NamespaceFilter;
use dynamo_runtime::pipeline::{
    AsyncEngineContextProvider, Context, ManyIn, ManyOut, RequestStream, ResponseStream,
};
use dynamo_runtime::protocols::annotated::Annotated;
use dynamo_runtime::protocols::maybe_error::MaybeError;
use dynamo_runtime::{CancellationToken, DistributedRuntime, Runtime};
use futures::stream::BoxStream;
use futures::{FutureExt, SinkExt, StreamExt};
use tokio::sync::Notify;
use tokio_tungstenite::tungstenite::Message;

#[path = "common/ports.rs"]
mod ports;

const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/sample-models/mock-llama-3.1-8b-instruct"
);
// Dialed on loopback, so the loopback KV publisher one test gives `A` is
// subscribed to as it is reported.
const A: &str = "http://127.0.0.1:30001";
const B: &str = "http://127.0.0.1:30002";
/// How long the hosted engines keep serving after shutdown, unless a test
/// asks for longer.
const SHUTDOWN_DRAIN: Duration = Duration::from_millis(200);
/// Tokens per KV block, as the engines report it.
const BLOCK_SIZE: usize = 16;

fn error(error_type: ErrorType, message: impl Into<String>) -> DynamoError {
    DynamoError::builder()
        .error_type(error_type)
        .message(message)
        .build()
}

/// What the test controls about one listed engine, across incarnations.
#[derive(Default)]
struct EngineState {
    up: AtomicBool,
    served: AtomicUsize,
    lost: Notify,
    /// Signalled by `cleanup`, which ends a held request as cancelled.
    cleaned: Notify,
    /// Signalled by the test to complete a held request.
    released: Notify,
    /// The ZMQ KV-event publisher the engine advertises, if any.
    kv_events: Option<String>,
    cleanups: AtomicUsize,
    /// Calls to `start`. While `start_hangs` is set, a start returns only
    /// once `start_released` is notified.
    starts: AtomicUsize,
    start_hangs: AtomicBool,
    start_released: Notify,
    /// The prompt tokens of the last request served.
    prompt: parking_lot::Mutex<Vec<u32>>,
    /// The most prompt tokens the router took as cached here for a request.
    cached_tokens: AtomicUsize,
}

/// One incarnation of a listed engine: answers every request with one token.
/// `hold_next`, shared by every engine, makes the next request wait until its
/// engine is cleaned up, which ends it as cancelled, or until the test releases
/// it, which completes it; the engine that holds it is posted to `held`.
struct FakeEngine {
    state: Arc<EngineState>,
    hold_next: Arc<AtomicBool>,
    held: Arc<parking_lot::Mutex<Option<Arc<EngineState>>>>,
}

#[async_trait]
impl LLMEngine for FakeEngine {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        self.state.starts.fetch_add(1, Ordering::SeqCst);
        if self.state.start_hangs.load(Ordering::SeqCst) {
            self.state.start_released.notified().await;
        }
        if !self.state.up.load(Ordering::SeqCst) {
            return Err(error(
                ErrorType::Backend(BackendError::CannotConnect),
                "engine is down",
            ));
        }
        Ok(EngineConfig {
            model: MODEL.to_string(),
            served_model_name: Some("direct-test-model".to_string()),
            llm: Some(LlmRegistration {
                kv_cache_block_size: Some(BLOCK_SIZE as u32),
                context_length: Some(4096),
                ..LlmRegistration::default()
            }),
            ..EngineConfig::default()
        })
    }

    async fn generate(
        &self,
        request: PreprocessedRequest,
        _ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
        if self.hold_next.swap(false, Ordering::SeqCst) {
            *self.held.lock() = Some(self.state.clone());
            let state = self.state.clone();
            return Ok(futures::stream::once(async move {
                tokio::select! {
                    _ = state.cleaned.notified() => Ok(LLMEngineOutput::cancelled()),
                    _ = state.released.notified() => {
                        Ok(LLMEngineOutput::stop().with_tokens(vec![1]))
                    }
                }
            })
            .boxed());
        }
        self.state.served.fetch_add(1, Ordering::SeqCst);
        if let Some(cached) = request.tracker.as_ref().and_then(|t| t.cached_tokens()) {
            self.state.cached_tokens.fetch_max(cached, Ordering::SeqCst);
        }
        *self.state.prompt.lock() = request.token_ids.to_vec();
        Ok(futures::stream::iter([Ok(chunk::token(1)), Ok(LLMEngineOutput::stop())]).boxed())
    }

    async fn kv_event_sources(&self) -> Result<Vec<KvEventSource>, DynamoError> {
        Ok(self
            .state
            .kv_events
            .iter()
            .map(|endpoint| KvEventSource::Zmq {
                endpoint: endpoint.clone(),
                topic: String::new(),
                dp_rank: 0,
                image_token_id: None,
                heartbeat_timeout: None,
                idempotent_stores: false,
            })
            .collect())
    }

    async fn engine_lost(&self) -> DynamoError {
        self.state.lost.notified().await;
        error(
            ErrorType::Backend(BackendError::EngineShutdown),
            "engine stopped",
        )
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        self.state.cleanups.fetch_add(1, Ordering::SeqCst);
        self.state.cleaned.notify_one();
        Ok(())
    }
}

/// A frontend serving engines `A` and `B` directly, built the way the HTTP
/// frontend builds a dynamic one.
struct Frontend {
    drt: DistributedRuntime,
    namespace: String,
    states: HashMap<&'static str, Arc<EngineState>>,
    hold_next: Arc<AtomicBool>,
    held: Arc<parking_lot::Mutex<Option<Arc<EngineState>>>>,
    dispatch: Arc<DirectDispatch>,
    chat: OpenAIChatCompletionsStreamingEngine,
    model: String,
}

impl Frontend {
    async fn start(namespace: &str, migration_limit: u32) -> Self {
        Self::start_with(
            namespace,
            migration_limit,
            RouterConfig::default(),
            None,
            true,
            SHUTDOWN_DRAIN,
        )
        .await
    }

    /// `a_kv_events` is the KV-event publisher engine `A` advertises; `B`
    /// advertises none. `a_up` is whether `A` serves at startup; `B` does.
    /// `shutdown_drain` is how long the engines keep serving after shutdown.
    async fn start_with(
        namespace: &str,
        migration_limit: u32,
        router_config: RouterConfig,
        a_kv_events: Option<String>,
        a_up: bool,
        shutdown_drain: Duration,
    ) -> Self {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let states: HashMap<&'static str, Arc<EngineState>> = [A, B]
            .into_iter()
            .map(|url| {
                let state = Arc::new(EngineState {
                    kv_events: (url == A).then(|| a_kv_events.clone()).flatten(),
                    ..EngineState::default()
                });
                state.up.store(url == B || a_up, Ordering::SeqCst);
                (url, state)
            })
            .collect();
        let hold_next = Arc::new(AtomicBool::new(false));
        let held = Arc::new(parking_lot::Mutex::new(None));
        let factory_states = states.clone();
        let factory_hold_next = hold_next.clone();
        let factory_held = held.clone();
        // The engines are a registered plugin, built through the registry the frontend
        // resolves `--direct-backend` from.
        let mut registry = EnginePluginRegistry::default();
        registry
            .register(
                "fake",
                &[EngineHost::Direct],
                Arc::new(move |parameters: &EngineParameters| {
                    parameters.expect_none()?;
                    let states = factory_states.clone();
                    let hold_next = factory_hold_next.clone();
                    let held = factory_held.clone();
                    let factory: EngineFactory = Arc::new(move |target: EngineTarget| {
                        assert_eq!(target.host, EngineHost::Direct);
                        let engine: Arc<dyn LLMEngine> = Arc::new(FakeEngine {
                            state: states[target.url.as_str()].clone(),
                            hold_next: hold_next.clone(),
                            held: held.clone(),
                        });
                        futures::future::ready(Ok(EngineBuild::one(
                            EngineKind::Llm(engine),
                            target.worker,
                        )))
                        .boxed()
                    });
                    Ok(factory)
                }),
            )
            .unwrap();
        let factory = host::direct_engine_factory(
            registry
                .resolve(EngineHost::Direct, "fake", &EngineParameters::empty())
                .unwrap(),
            DirectEngineOptions {
                namespace: namespace.to_string(),
                model_path: None,
            },
        );
        let specs = [A, B]
            .map(|url| DirectEngineSpec {
                url: url.to_string(),
            })
            .to_vec();
        let dispatch =
            serve_direct_engines_with_shutdown_drain(&drt, specs, factory, shutdown_drain)
                .await
                .unwrap();

        let manager = Arc::new(ModelManager::new());
        let watcher = Arc::new(ModelWatcher::new(
            drt.clone(),
            manager.clone(),
            router_config,
            migration_limit,
            None,
            None,
            None,
            Arc::new(Metrics::new()),
        ));
        let filter = NamespaceFilter::Exact(namespace.to_string());
        let models = drt
            .discovery()
            .list_and_watch(filter.model_query(), Some(drt.primary_token()))
            .await
            .unwrap();
        tokio::spawn(watcher.clone().watch(models, filter));
        let model = tokio::time::timeout(Duration::from_secs(30), watcher.wait_for_chat_model())
            .await
            .expect("the hosted engines' model must be served");
        let chat = manager.get_chat_completions_engine(&model).unwrap();
        Self {
            drt,
            namespace: namespace.to_string(),
            states,
            hold_next,
            held,
            dispatch,
            chat,
            model,
        }
    }

    fn served(&self, url: &str) -> usize {
        self.states[url].served.load(Ordering::SeqCst)
    }

    /// One chat request; `true` when it completed without an error.
    async fn chat(&self) -> bool {
        self.chat_with(serde_json::json!([{"role": "user", "content": "hello"}]))
            .await
    }

    async fn chat_with(&self, messages: serde_json::Value) -> bool {
        let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": self.model,
            "messages": messages,
            "max_tokens": 4,
            "stream": true,
        }))
        .unwrap();
        match self.chat.generate(Context::new(request)).await {
            Ok(stream) => {
                let items: Vec<_> = stream.collect().await;
                !items.is_empty() && items.iter().all(|item| item.err().is_none())
            }
            Err(_) => false,
        }
    }

    /// Send requests until `done` holds, tolerating requests that race a
    /// membership change.
    async fn chat_until(&self, done: impl Fn(&Self) -> bool) {
        tokio::time::timeout(Duration::from_secs(30), async {
            while !done(self) {
                self.chat().await;
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await
        .expect("routing did not reach the expected state");
    }

    /// The engine that holds the request `hold_next` asked for.
    async fn holding(&self) -> Arc<EngineState> {
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if let Some(state) = self.held.lock().take() {
                    return state;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("an engine must hold the request")
    }

    async fn listed(&self, url: &str) -> bool {
        let config = WorkerConfig::default();
        let query = DiscoveryQuery::Endpoint {
            namespace: self.namespace.clone(),
            component: config.component,
            endpoint: config.endpoint,
        };
        self.drt
            .discovery()
            .list(query)
            .await
            .unwrap()
            .iter()
            .any(|instance| instance.instance_id() == instance_id_for_url(url))
    }
}

#[tokio::test]
async fn routes_to_hosted_engines_and_follows_their_loss_and_return() {
    let frontend = Frontend::start("direct-membership", 0).await;
    assert_eq!(frontend.model, "direct-test-model");
    assert!(
        frontend
            .drt
            .direct_dispatch::<PreprocessedRequest, Annotated<LLMEngineOutput>>()
            .is_some()
    );

    // Round robin reaches both engines through the in-process final hop.
    frontend
        .chat_until(|f| f.served(A) > 0 && f.served(B) > 0)
        .await;
    assert!(frontend.chat().await);

    // A lost engine leaves discovery and stops receiving requests.
    let a = frontend.states[A].clone();
    a.up.store(false, Ordering::SeqCst);
    a.lost.notify_one();
    tokio::time::timeout(Duration::from_secs(10), async {
        while frontend.listed(A).await {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the lost engine must leave discovery");
    let (a_before, b_before) = (frontend.served(A), frontend.served(B));
    frontend.chat_until(|f| f.served(B) >= b_before + 4).await;
    assert_eq!(frontend.served(A), a_before);

    // Once it serves again it is probed, registered and routed to again.
    a.up.store(true, Ordering::SeqCst);
    frontend.chat_until(|f| f.served(A) > a_before).await;
    assert!(frontend.listed(A).await);

    // Shutdown releases both engines, once they have served through the
    // drain, before the dispatch reports stopped.
    let cleanups = |url: &str| frontend.states[url].cleanups.load(Ordering::SeqCst);
    let (a_cleanups, b_cleanups) = (cleanups(A), cleanups(B));
    frontend.drt.primary_token().cancel();
    tokio::time::timeout(Duration::from_secs(10), frontend.dispatch.stopped())
        .await
        .expect("shutdown must release every engine");
    assert_eq!((cleanups(A), cleanups(B)), (a_cleanups + 1, b_cleanups + 1));
}

#[tokio::test]
async fn shutdown_waits_for_a_reprobe_start_then_releases_the_engine() {
    let frontend = Frontend::start("direct-reprobe-shutdown", 0).await;
    let a = frontend.states[A].clone();
    let starts = a.starts.load(Ordering::SeqCst);
    a.start_hangs.store(true, Ordering::SeqCst);
    a.lost.notify_one();
    tokio::time::timeout(Duration::from_secs(10), async {
        while a.starts.load(Ordering::SeqCst) == starts {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the lost engine must be probed again");

    // The probe's start is never cancelled: shutdown waits for it, and the
    // engine is released only once it returns.
    let cleanups = a.cleanups.load(Ordering::SeqCst);
    frontend.drt.primary_token().cancel();
    assert!(
        tokio::time::timeout(Duration::from_millis(200), frontend.dispatch.stopped())
            .await
            .is_err(),
        "shutdown must not cancel a start still running"
    );
    assert_eq!(a.cleanups.load(Ordering::SeqCst), cleanups);
    a.start_released.notify_one();
    tokio::time::timeout(Duration::from_secs(10), frontend.dispatch.stopped())
        .await
        .expect("shutdown must release the engine once its start returns");
    assert_eq!(a.cleanups.load(Ordering::SeqCst), cleanups + 1);
}

#[tokio::test]
async fn an_engine_down_at_startup_is_probed_until_it_serves() {
    // Startup returns while `A` is down; `B` serves meanwhile.
    let frontend = Frontend::start_with(
        "direct-startup-down",
        0,
        RouterConfig::default(),
        None,
        false,
        SHUTDOWN_DRAIN,
    )
    .await;
    let a = frontend.states[A].clone();
    frontend.chat_until(|f| f.served(B) >= 4).await;
    assert_eq!(frontend.served(A), 0);
    assert!(!frontend.listed(A).await);
    assert!(a.starts.load(Ordering::SeqCst) >= 1);

    // Once `A` serves, the next probe registers it and it is routed to.
    a.up.store(true, Ordering::SeqCst);
    frontend.chat_until(|f| f.served(A) > 0).await;
    assert!(frontend.listed(A).await);
}

#[tokio::test]
async fn a_request_its_lost_engine_cancels_during_cleanup_migrates() {
    let frontend = Frontend::start("direct-cleanup", 3).await;
    frontend
        .chat_until(|f| f.served(A) > 0 && f.served(B) > 0)
        .await;

    // The next request waits on its engine; that engine is then lost, and
    // its cleanup ends the request as cancelled while the client waits.
    frontend.hold_next.store(true, Ordering::SeqCst);
    let before = frontend.served(A) + frontend.served(B);
    let (completed, ()) = tokio::join!(frontend.chat(), async {
        let state = frontend.holding().await;
        state.up.store(false, Ordering::SeqCst);
        state.lost.notify_one();
    });
    assert!(completed, "the request must complete on the other engine");
    assert_eq!(frontend.served(A) + frontend.served(B), before + 1);
}

#[tokio::test]
async fn shutdown_lets_a_request_in_flight_finish_before_releasing_its_engine() {
    // The drain outlasts the test, which waits only for the request.
    let frontend = Frontend::start_with(
        "direct-drain",
        0,
        RouterConfig::default(),
        None,
        true,
        Duration::from_secs(60),
    )
    .await;
    frontend
        .chat_until(|f| f.served(A) > 0 && f.served(B) > 0)
        .await;

    // Shutdown starts while a request is in flight. Its engine is not
    // cleaned up, which would end the request, and the request finishes.
    frontend.hold_next.store(true, Ordering::SeqCst);
    let (completed, ()) = tokio::join!(frontend.chat(), async {
        let state = frontend.holding().await;
        let cleanups = state.cleanups.load(Ordering::SeqCst);
        frontend.drt.primary_token().cancel();
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(
            state.cleanups.load(Ordering::SeqCst),
            cleanups,
            "the engine must keep serving while the frontend drains"
        );
        state.released.notify_one();
    });
    assert!(completed, "a request in flight at shutdown must finish");
}

#[tokio::test]
async fn kv_routing_scores_published_blocks_and_reaches_engines_without_publishers() {
    // `A` publishes its KV events on this socket; `B` advertises none.
    let context = zmq::Context::new();
    let publisher = context.socket(zmq::PUB).unwrap();
    publisher.bind("tcp://127.0.0.1:*").unwrap();
    let kv_events = publisher.get_last_endpoint().unwrap().unwrap();
    let router_config = RouterConfig {
        router_mode: dynamo_runtime::pipeline::RouterMode::KV,
        ..RouterConfig::default()
    };
    let frontend = Frontend::start_with(
        "direct-kv",
        0,
        router_config,
        Some(kv_events),
        true,
        SHUTDOWN_DRAIN,
    )
    .await;
    frontend
        .chat_until(|f| f.served(A) > 0 && f.served(B) > 0)
        .await;

    // The sample tokenizer knows only its special tokens, and message
    // text that spells one is encoded as ordinary text. The chat template
    // writes three of them around each message: eleven messages fill two
    // KV blocks.
    let prompt = serde_json::Value::from(
        (0..11)
            .map(|turn| {
                let role = if turn % 2 == 0 { "user" } else { "assistant" };
                serde_json::json!({"role": role, "content": "hello"})
            })
            .collect::<Vec<_>>(),
    );
    let a = frontend.states[A].clone();
    tokio::time::timeout(Duration::from_secs(30), async {
        while a.prompt.lock().len() < 2 * BLOCK_SIZE {
            frontend.chat_with(prompt.clone()).await;
        }
    })
    .await
    .expect("the prompt must reach `A`");
    let tokens = a.prompt.lock().clone();
    let blocks = tokens.len() / BLOCK_SIZE;

    // `A` reports the prompt's blocks as stored, in vLLM's event format.
    // The router has subscribed to `A`'s publisher, so it indexes them and
    // routes the prompt to `A` with those blocks as its overlap.
    let stored = (
        "BlockStored",
        (0..blocks as u64).collect::<Vec<_>>(),
        Option::<u64>::None,
        tokens[..blocks * BLOCK_SIZE].to_vec(),
        BLOCK_SIZE,
        Option::<u64>::None,
        "GPU",
    );
    let batch = rmp_serde::to_vec(&(0.0_f64, vec![stored], Some(0_i32))).unwrap();
    tokio::time::timeout(Duration::from_secs(30), async {
        while a.cached_tokens.load(Ordering::SeqCst) == 0 {
            // A subscriber misses what is published before it connects;
            // it applies sequence 0 once.
            publisher
                .send_multipart([Vec::new(), 0_u64.to_be_bytes().to_vec(), batch.clone()], 0)
                .unwrap();
            frontend.chat_with(prompt.clone()).await;
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the router must score the blocks `A` published");
    assert_eq!(a.cached_tokens.load(Ordering::SeqCst), blocks * BLOCK_SIZE);
    assert_eq!(frontend.states[B].cached_tokens.load(Ordering::SeqCst), 0);
}

fn policy_head(model: impl Into<String>) -> RequestHead {
    RequestHead::websocket(dynamo_protocols::experimental::openpi::PATH, model)
}

struct EchoFrames(ModelType);

#[async_trait]
impl FrameEngine for EchoFrames {
    fn model_type(&self) -> ModelType {
        self.0
    }

    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        Ok(EngineConfig {
            model: "policy".to_string(),
            ..EngineConfig::default()
        })
    }

    async fn generate(
        &self,
        head: RequestHead,
        frames: ManyIn<Frame>,
    ) -> Result<(ResponseHead, ManyOut<FrameResponse>), DynamoError> {
        let reply = if self.0 == ModelType::Actions {
            assert_eq!(head, policy_head("policy"));
            ResponseHead::switching_protocols()
        } else if head.websocket {
            assert_eq!(head.model, "policy");
            assert!(matches!(
                head.path.as_str(),
                "/v1/realtime" | "/v1/audio/speech/stream"
            ));
            ResponseHead::switching_protocols()
        } else {
            assert_eq!(head.path, "/v1/chat/completions");
            ResponseHead {
                status: 200,
                headers: vec![],
            }
        };
        let context = frames.context();
        let (frames, _) = frames.into_parts();
        let frames = frames.take().expect("a session's frames are taken once");
        Ok((
            reply,
            ResponseStream::new(Box::pin(frames.map(FrameResponse::from_data)), context),
        ))
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        Ok(())
    }
}

struct RefusingPolicy {
    refusal: ErrorType,
    sessions: Arc<AtomicUsize>,
}

#[async_trait]
impl FrameEngine for RefusingPolicy {
    fn model_type(&self) -> ModelType {
        ModelType::Actions
    }

    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        Ok(EngineConfig {
            model: "policy".to_string(),
            ..EngineConfig::default()
        })
    }

    async fn generate(
        &self,
        _head: RequestHead,
        _frames: ManyIn<Frame>,
    ) -> Result<(ResponseHead, ManyOut<FrameResponse>), DynamoError> {
        self.sessions.fetch_add(1, Ordering::SeqCst);
        Err(error(self.refusal, "policy refused the session"))
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        Ok(())
    }
}

/// Watch the direct engines through the same discovery and router path as the frontend.
async fn watch_frame_engines(
    namespace: &str,
    urls: &[&str],
    build: impl Fn(&str) -> Arc<dyn FrameEngine> + Send + Sync + 'static,
) -> (DistributedRuntime, Arc<ModelManager>) {
    let manager = Arc::new(ModelManager::new());
    let router_config = RouterConfig::default();
    let drt = watch_frame_engines_in(manager.clone(), namespace, urls, router_config, build).await;
    (drt, manager)
}

async fn host_frame_engines(
    namespace: &str,
    urls: &[&str],
    build: impl Fn(&str) -> Arc<dyn FrameEngine> + Send + Sync + 'static,
) -> DistributedRuntime {
    let runtime = Runtime::from_current().unwrap();
    let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
        .await
        .unwrap();
    let config = WorkerConfig {
        namespace: namespace.to_string(),
        ..WorkerConfig::default()
    };
    let factory: DirectEngineFactory = Arc::new(move |spec: &DirectEngineSpec| {
        let engine = EngineKind::Frames(build(&spec.url));
        futures::future::ready(Ok(EngineBuild::one(engine, config.clone()))).boxed()
    });
    let specs = urls
        .iter()
        .map(|url| DirectEngineSpec {
            url: url.to_string(),
        })
        .collect();
    serve_direct_engines_with_shutdown_drain(&drt, specs, factory, SHUTDOWN_DRAIN)
        .await
        .unwrap();

    drt
}

/// [`watch_frame_engines`] into a catalog the caller owns, such as an HTTP service's, under
/// the frontend router settings the caller gives.
async fn watch_frame_engines_in(
    manager: Arc<ModelManager>,
    namespace: &str,
    urls: &[&str],
    router_config: RouterConfig,
    build: impl Fn(&str) -> Arc<dyn FrameEngine> + Send + Sync + 'static,
) -> DistributedRuntime {
    let drt = host_frame_engines(namespace, urls, build).await;
    let mut watcher = ModelWatcher::new(
        drt.clone(),
        manager,
        router_config,
        0,
        None,
        None,
        None,
        Arc::new(Metrics::new()),
    );
    watcher.set_supported_frame_types(
        ModelType::Actions | ModelType::Transcriptions | ModelType::Realtime,
    );
    let filter = NamespaceFilter::Exact(namespace.to_string());
    let models = drt
        .discovery()
        .list_and_watch(filter.model_query(), Some(drt.primary_token()))
        .await
        .unwrap();
    tokio::spawn(Arc::new(watcher).watch(models, filter));
    drt
}

/// Open a session with the one policy registered, the way the frontend does, and send
/// it `frames`. `None` until discovery has the policy.
async fn open_policy_session(
    manager: &ModelManager,
    frames: Vec<Frame>,
) -> Option<Result<ManyOut<FrameResponse>, dynamo_runtime::pipeline::Error>> {
    let (model, policy) = match manager.select_frame_engine(None, ModelType::Actions) {
        Ok(policy) => policy,
        Err(ModelManagerError::NoModelRegistered | ModelManagerError::ModelUnavailable(_)) => {
            return None;
        }
        Err(error) => panic!("{error}"),
    };
    let input = Context::new(RequestStream::new(Box::pin(futures::stream::iter(frames))));
    Some(
        call(&policy, policy_head(model), input)
            .await
            .map(|(_, stream)| stream),
    )
}

#[tokio::test]
async fn openai_websockets_discover_one_worker_and_relay_text_and_binary() {
    use dynamo_llm::entrypoint::{EngineConfig, HttpFrontend};
    use dynamo_model_card::local_model::LocalModelBuilder;

    const NS: &str = "direct-websocket";
    let drt = host_frame_engines(NS, &[A], |_| {
        Arc::new(EchoFrames(ModelType::Realtime | ModelType::Audios))
    })
    .await;
    let port = ports::get_random_port().await;
    let model = LocalModelBuilder::default()
        .namespace(Some(NS.into()))
        .http_host(Some("127.0.0.1".into()))
        .http_port(port)
        .build()
        .await
        .unwrap();
    let frontend = tokio::spawn(HttpFrontend::default().run(
        drt.clone(),
        EngineConfig::Dynamic {
            model: Box::new(model),
            chat_engine_factory: None,
            prefill_load_estimator: None,
        },
    ));

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let base = format!("http://127.0.0.1:{port}");
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Ok(response) = client
                .get(format!("{base}/v1/models/policy/ready"))
                .send()
                .await
                && response.status().is_success()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        for path in [
            "/v1/realtime?model=policy",
            "/v1/audio/speech/stream?model=policy",
            "/v1/realtime",
            "/v1/audio/speech/stream",
        ] {
            let url = format!("ws://127.0.0.1:{port}{path}");
            let (mut socket, _) = tokio_tungstenite::connect_async(url).await.unwrap();
            for frame in [
                Message::Text("first".into()),
                Message::Binary(vec![0, 255, 1].into()),
            ] {
                socket.send(frame.clone()).await.unwrap();
                assert_eq!(socket.next().await.unwrap().unwrap(), frame);
            }
            socket.close(None).await.unwrap();
        }
        drt.shutdown();
        frontend.await.unwrap().unwrap();
    })
    .await
    .expect("the relay must discover and serve the frame worker");
}

#[test]
fn http_relay_preserves_routes_and_drops_only_replaced_schemas() {
    use dynamo_llm::http::service::OpenApiRouteKind;
    use dynamo_model_card::frontend_config::FrontendApiConfig;

    let typed = HttpService::builder().build().unwrap();
    let mut config = FrontendApiConfig::default();
    config.enable_openai_relay();
    let relay = HttpService::builder()
        .frontend_api_config(config)
        .build()
        .unwrap();

    assert_eq!(typed.route_docs().len(), relay.route_docs().len());
    assert!(relay.route_docs().iter().any(|doc| {
        doc.method() == axum::http::Method::GET && doc.path() == "/v1/audio/speech/stream"
    }));
    for doc in typed.route_docs() {
        let mounted = relay
            .route_docs()
            .iter()
            .find(|other| other.method() == doc.method() && other.path() == doc.path())
            .unwrap_or_else(|| panic!("missing route {doc}"));
        match doc.openapi_kind() {
            Some(OpenApiRouteKind::ChatCompletions | OpenApiRouteKind::Completions) => {
                assert_eq!(mounted.openapi_kind(), None);
            }
            _ => assert_eq!(mounted, doc),
        }
    }
}

#[tokio::test]
async fn http_relay_discovers_a_multi_endpoint_worker_and_preserves_chat_bytes() {
    use dynamo_llm::entrypoint::{EngineConfig, HttpFrontend};
    use dynamo_model_card::{frontend_config::FrontendApiConfig, local_model::LocalModelBuilder};

    const NS: &str = "direct-relay";
    let drt = host_frame_engines(NS, &[A], |_| {
        Arc::new(EchoFrames(
            ModelType::Chat
                | ModelType::Completions
                | ModelType::Audios
                | ModelType::Realtime
                | ModelType::Transcriptions,
        ))
    })
    .await;
    let port = ports::get_random_port().await;
    let mut config = FrontendApiConfig::default();
    config.enable_openai_relay();
    let model = LocalModelBuilder::default()
        .namespace(Some(NS.into()))
        .http_host(Some("127.0.0.1".into()))
        .http_port(port)
        .frontend_api_config(config)
        .build()
        .await
        .unwrap();
    let frontend = tokio::spawn(HttpFrontend::default().run(
        drt.clone(),
        EngineConfig::Dynamic {
            model: Box::new(model),
            chat_engine_factory: None,
            prefill_load_estimator: None,
        },
    ));

    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let base = format!("http://127.0.0.1:{port}");
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Ok(response) = client
                .get(format!("{base}/v1/models/policy/ready"))
                .send()
                .await
                && response.status().is_success()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let body = r#"{ "model":"policy", "vendor_flag":42 }"#;
        let response = client
            .post(format!("{base}/v1/chat/completions"))
            .header("content-type", "application/json")
            .body(body)
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        assert_eq!(response.text().await.unwrap(), body);
        drt.shutdown();
        frontend.await.unwrap().unwrap();
    })
    .await
    .expect("the relay must discover and serve the frame worker");
}

#[tokio::test]
async fn a_frame_replica_only_serves_its_advertised_model_types() {
    let (drt, manager) = watch_frame_engines("direct-speech", &[A], |_| {
        Arc::new(EchoFrames(ModelType::Transcriptions | ModelType::Realtime))
    })
    .await;
    let model = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Some(model) = manager.get_committed_model("policy")
                && model.is_ready_to_serve()
            {
                break model;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the speech replica must be ready to serve");
    assert_eq!(
        manager.served_model_types(),
        ModelType::Transcriptions | ModelType::Realtime
    );
    assert_eq!(manager.list_realtime_models(), ["policy"]);
    assert!(manager.has_models_of_type(ModelType::Chat | ModelType::Realtime));
    assert!(!manager.has_models_of_type(ModelType::Actions));
    assert!(!model.has_transcriptions_engine());
    assert!(!model.has_realtime_engine());
    assert!(model.has_frame_engine(ModelType::Transcriptions));
    assert!(model.has_frame_engine(ModelType::Realtime));
    assert!(!model.has_frame_engine(ModelType::Actions));
    for name in [Some("policy"), None] {
        let (model, _) = manager
            .select_frame_engine(name, ModelType::Transcriptions)
            .unwrap();
        assert_eq!(model, "policy");
    }
    assert!(matches!(
        manager.select_frame_engine(Some("policy"), ModelType::Chat),
        Err(ModelManagerError::ModelNotFound(_))
    ));
    assert!(matches!(
        manager.select_frame_engine(None, ModelType::Actions),
        Err(ModelManagerError::NoModelRegistered)
    ));
    assert!(model.get_transcriptions_engine().is_err());
    assert!(model.get_realtime_engine().is_err());
    drt.shutdown();
}

#[tokio::test]
async fn an_action_policy_is_served_through_the_router_the_watcher_builds() {
    let (drt, manager) = watch_frame_engines("direct-action-policy", &[A], |_| {
        Arc::new(EchoFrames(ModelType::Actions))
    })
    .await;

    let frames = vec![Frame::binary(vec![0xc1, 0xff]), Frame::text("observation")];
    // The policy's card and its endpoint instance reach the catalog and the router
    // separately, so wait for both.
    let session = tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            match open_policy_session(&manager, frames.clone()).await {
                Some(Ok(session)) => break session,
                // Until the policy's instance reaches the router, it has no worker to pick.
                Some(Err(error)) => assert_eq!(
                    error
                        .downcast_ref::<DynamoError>()
                        .map(DynamoError::error_type),
                    Some(ErrorType::Unavailable),
                    "{error}"
                ),
                None => {}
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the hosted policy must be served");
    let echoed: Vec<Frame> = session
        .map(|response| response.0.data.expect("an echoed frame"))
        .collect()
        .await;
    assert_eq!(echoed, frames);
    drt.shutdown();
}

/// An OpenPI client reaches a hosted policy end to end: the WebSocket route, the router
/// the watcher builds from the policy's card, and the direct dispatch.
#[tokio::test]
async fn an_openpi_client_reaches_a_hosted_policy_through_the_route() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let service = HttpService::builder().port(port).build().unwrap();
    // The frontend enables the route when a policy's card is added.
    service
        .enable_model_endpoint(EndpointType::Actions, true)
        .unwrap();
    let manager = service.state().manager_clone();
    let drt = watch_frame_engines_in(
        manager,
        "direct-openpi-route",
        &[A],
        RouterConfig::default(),
        |_| Arc::new(EchoFrames(ModelType::Actions)),
    )
    .await;
    let shutdown = CancellationToken::new();
    let server = service
        .spawn_with_listener(shutdown.clone(), listener)
        .await;

    let url = format!("ws://127.0.0.1:{port}/v1/realtime/robot/openpi");
    let observation = vec![0x81, 0xa1, b'k', 0x01];
    // Until the service is ready and the router has the policy's card and its instance,
    // the route refuses the upgrade or answers with an error and a Close.
    let echoed = tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            if let Ok((mut socket, _)) = tokio_tungstenite::connect_async(&url).await
                && socket
                    .send(Message::Binary(observation.clone().into()))
                    .await
                    .is_ok()
                && let Some(Ok(Message::Binary(echoed))) = socket.next().await
            {
                break echoed;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the route must reach the hosted policy");
    assert_eq!(echoed.as_ref(), observation);

    shutdown.cancel();
    drt.shutdown();
    let _ = server.await;
}

/// How many of `sessions` further sessions the router sends to a policy that fails to
/// open every session with `refusal`, once it has sent it one. A second policy serves
/// the same model and echoes, so round-robin alternates between the two unless the
/// router passes the refusing one over.
async fn sessions_sent_to_a_refusing_policy(
    namespace: &str,
    refusal: BackendError,
    sessions: usize,
) -> usize {
    let sent = Arc::new(AtomicUsize::new(0));
    let counter = sent.clone();
    let (drt, manager) = watch_frame_engines(namespace, &[A, B], move |url| {
        if url == A {
            Arc::new(RefusingPolicy {
                refusal: ErrorType::Backend(refusal),
                sessions: counter.clone(),
            })
        } else {
            Arc::new(EchoFrames(ModelType::Actions))
        }
    })
    .await;

    // Until the router has sent a session to each policy.
    let mut echoed = false;
    tokio::time::timeout(Duration::from_secs(30), async {
        while sent.load(Ordering::SeqCst) == 0 || !echoed {
            if let Some(Ok(_)) = open_policy_session(&manager, Vec::new()).await {
                echoed = true;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the router must reach both policies");

    let before = sent.load(Ordering::SeqCst);
    for _ in 0..sessions {
        let _ = open_policy_session(&manager, Vec::new()).await;
    }
    drt.shutdown();
    sent.load(Ordering::SeqCst) - before
}

/// How long the router keeps a worker it reports down out of routing comes from
/// `DYN_RUNTIME_INHIBITED_DURATION_SECS`, which a process reads once and which `0` turns
/// off. Run the test `name` again in a process that sets it, so that the test does not
/// depend on what its runner exports. Returns whether this call was that parent.
async fn in_a_process_that_inhibits(name: &str) -> bool {
    const CHILD: &str = "DYNAMO_DIRECT_ENGINES_TEST_CHILD";
    if std::env::var(CHILD).as_deref() == Ok(name) {
        return false;
    }
    let output = tokio::time::timeout(
        Duration::from_secs(60),
        tokio::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture"])
            .env(CHILD, name)
            .env(DYN_RUNTIME_INHIBITED_DURATION_SECS, "60")
            .kill_on_drop(true)
            .output(),
    )
    .await
    .expect("the test's subprocess must finish")
    .unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed"),
        "the subprocess must run the selected test: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    true
}

/// The router's own reaction to what the direct dispatch reports for a session a policy
/// fails to open. A connection timeout is the policy being down: the router sends it no
/// further session while it is inhibited.
#[tokio::test]
async fn the_router_passes_over_a_hosted_policy_that_times_out_opening_a_session() {
    if in_a_process_that_inhibits(
        "the_router_passes_over_a_hosted_policy_that_times_out_opening_a_session",
    )
    .await
    {
        return;
    }
    let sent = sessions_sent_to_a_refusing_policy(
        "direct-action-timeout",
        BackendError::ConnectionTimeout,
        8,
    )
    .await;
    assert_eq!(sent, 0);
}

/// A cancelled session is not the policy being down: the router keeps it in rotation.
#[tokio::test]
async fn the_router_keeps_routing_to_a_hosted_policy_that_cancels_a_session() {
    let sent =
        sessions_sent_to_a_refusing_policy("direct-action-cancelled", BackendError::Cancelled, 8)
            .await;
    assert!(sent > 0, "the policy must stay in rotation");
}

struct NamedEchoPolicy {
    label: &'static str,
}

#[async_trait]
impl FrameEngine for NamedEchoPolicy {
    fn model_type(&self) -> ModelType {
        ModelType::Actions
    }

    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        Ok(EngineConfig {
            model: "policy".to_string(),
            ..EngineConfig::default()
        })
    }

    async fn generate(
        &self,
        _head: RequestHead,
        frames: ManyIn<Frame>,
    ) -> Result<(ResponseHead, ManyOut<FrameResponse>), DynamoError> {
        let context = frames.context();
        let (frames, _) = frames.into_parts();
        let frames = frames.take().expect("a session's frames are taken once");
        let label = self.label;
        let out = futures::stream::once(futures::future::ready(FrameResponse::from_data(
            Frame::text(label),
        )))
        .chain(frames.map(FrameResponse::from_data));
        Ok((
            ResponseHead::switching_protocols(),
            ResponseStream::new(Box::pin(out), context),
        ))
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        Ok(())
    }
}

#[tokio::test]
async fn least_loaded_routes_action_sessions_to_idle_policy_until_active_session_closes() {
    let router_config = RouterConfig {
        router_mode: dynamo_runtime::pipeline::RouterMode::LeastLoaded,
        ..RouterConfig::default()
    };
    let manager = Arc::new(ModelManager::new());
    let drt = watch_frame_engines_in(
        manager.clone(),
        "direct-action-least-loaded",
        &[A, B],
        router_config,
        |url| {
            Arc::new(NamedEchoPolicy {
                label: if url == A { "A" } else { "B" },
            })
        },
    )
    .await;

    let open = |manager: &Arc<ModelManager>| {
        let manager = manager.clone();
        async move {
            let (tx, rx) = tokio::sync::mpsc::channel::<Frame>(4);
            let (model, policy) = manager.select_frame_engine(None, ModelType::Actions).ok()?;
            let input = Context::new(RequestStream::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )));
            match call(&policy, policy_head(model), input).await {
                Ok((_, mut stream)) => {
                    let hello = stream.next().await.unwrap().0.data.unwrap();
                    let label = String::from_utf8(hello.data.to_vec()).unwrap();
                    Some((label, tx, stream))
                }
                Err(_) => None,
            }
        }
    };

    // Wait until the router's own worker view holds both replicas. Two endpoint records do
    // not show that: a replica publishes its endpoint before its card, and the router admits
    // it on the card. With one replica admitted, both sessions below would land on it.
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let routable = manager.worker_inventory().iter().any(|(group, observed)| {
                manager
                    .worker_group_available_ids(group, &observed.endpoint)
                    .len()
                    == 2
            });
            if routable {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the router must admit both direct action policies");

    let (first_label, tx1, mut s1) = tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            if let Some(session) = open(&manager).await {
                break session;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("first session must open");

    // Exchange frames on session 1 so occupancy stays held across the session, not just handshake.
    tx1.send(Frame::text("ping")).await.unwrap();
    let echoed = s1.next().await.unwrap().0.data.unwrap();
    assert_eq!(echoed.data.as_ref(), b"ping");

    // While session 1 is open, session 2 must land on the other replica.
    let (second_label, tx2, s2) = open(&manager).await.expect("second session must open");
    assert_ne!(
        first_label, second_label,
        "least-loaded must place the second session on the idle replica"
    );

    // Dropping session 2 frees `second_label`, so session 3 must pick `second_label` again.
    drop(tx2);
    drop(s2);
    let (third_label, tx3, s3) = open(&manager).await.expect("third session must open");
    assert_eq!(
        third_label, second_label,
        "after session 2 closes, least-loaded must reuse the newly idle replica"
    );

    drop(tx1);
    drop(s1);
    drop(tx3);
    drop(s3);
    drt.shutdown();
}

#[tokio::test]
async fn realtime_mixed_protocols_on_one_endpoint() {
    let (listener, port) = ports::bind_random_port().await;
    let service = HttpService::builder().port(port).build().unwrap();
    service
        .enable_model_endpoint(EndpointType::Realtime, true)
        .unwrap();
    let manager = service.state().manager_clone();
    manager
        .add_realtime_model(
            "typed",
            "0",
            Arc::new(dynamo_discovery::engines::EchoBidirectionalEngine),
        )
        .unwrap();
    let drt = watch_frame_engines_in(
        manager.clone(),
        "mixed-realtime",
        &[A],
        RouterConfig::default(),
        |_| Arc::new(EchoFrames(ModelType::Realtime)),
    )
    .await;
    let shutdown = CancellationToken::new();
    let server = service
        .spawn_with_listener(shutdown.clone(), listener)
        .await;
    tokio::time::timeout(Duration::from_secs(8), async {
        while !service.state().is_ready()
            || manager
                .select_frame_engine(Some("policy"), ModelType::Realtime)
                .is_err()
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let base = format!("ws://127.0.0.1:{port}/v1/realtime");
        let (mut native, _) = tokio_tungstenite::connect_async(format!("{base}?model=policy"))
            .await
            .unwrap();
        for suffix in ["", "?model=typed"] {
            let (mut typed, _) = tokio_tungstenite::connect_async(format!("{base}{suffix}"))
                .await
                .unwrap();
            let hello = typed.next().await.unwrap().unwrap().into_text().unwrap();
            assert!(hello.contains("session.created"));
            typed
                .send(Message::Text(
                    r#"{"type":"session.update","session":{"type":"realtime","model":"typed"}}"#
                        .into(),
                ))
                .await
                .unwrap();
            let reply = typed.next().await.unwrap().unwrap().into_text().unwrap();
            assert!(reply.contains("session.updated"), "{reply}");
            let frame = Message::Binary(vec![0, 255, 1].into());
            native.send(frame.clone()).await.unwrap();
            assert_eq!(native.next().await.unwrap().unwrap(), frame);
            typed.close(None).await.unwrap();
        }
        native.close(None).await.unwrap();
    })
    .await
    .unwrap();
    shutdown.cancel();
    drt.shutdown();
    server.await.unwrap().unwrap();
}
