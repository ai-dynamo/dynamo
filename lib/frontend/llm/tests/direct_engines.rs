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
    DirectDispatch, DirectEngineFactory, DirectEngineSpec, instance_id_for_url,
    serve_direct_engines_with_shutdown_drain,
};
use dynamo_backend_common::experimental::actions::{
    ActionEngine, ActionFrame, ActionResponse, PolicyOperation,
};
use dynamo_backend_common::plugins::EngineBuild;
use dynamo_backend_common::{
    BackendError, DynamoError, EngineConfig, EngineKind, ErrorType, GenerateContext, KvEventSource,
    LLMEngine, LLMEngineOutput, LLMEngineOutputExt, LlmRegistration, PreprocessedRequest,
    WorkerConfig, chunk,
};
use dynamo_discovery::types::openai::chat_completions::{
    NvCreateChatCompletionRequest, OpenAIChatCompletionsStreamingEngine,
};
use dynamo_discovery::{ModelManager, ModelWatcher};
use dynamo_llm::http::service::service_v2::HttpService;
use dynamo_metrics::request::Metrics;
use dynamo_model_card::endpoint_type::EndpointType;
use dynamo_model_card::router_config::RouterConfig;
use dynamo_runtime::config::environment_names::runtime::DYN_RUNTIME_INHIBITED_DURATION_SECS;
use dynamo_runtime::discovery::DiscoveryQuery;
use dynamo_runtime::distributed::DistributedConfig;
use dynamo_runtime::namespace::NamespaceFilter;
use dynamo_runtime::pipeline::{
    AsyncEngineContextProvider, Context, ManyOut, RequestStream, ResponseStream, SingleIn,
};
use dynamo_runtime::protocols::annotated::Annotated;
use dynamo_runtime::protocols::maybe_error::MaybeError;
use dynamo_runtime::{CancellationToken, DistributedRuntime, Runtime};
use futures::stream::BoxStream;
use futures::{FutureExt, SinkExt, StreamExt};
use tokio::sync::Notify;
use tokio_tungstenite::tungstenite::Message;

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
        let config = WorkerConfig {
            namespace: namespace.to_string(),
            ..WorkerConfig::default()
        };
        let factory: DirectEngineFactory = Arc::new(move |spec: &DirectEngineSpec| {
            let engine: Arc<dyn LLMEngine> = Arc::new(FakeEngine {
                state: factory_states[spec.url.as_str()].clone(),
                hold_next: factory_hold_next.clone(),
                held: factory_held.clone(),
            });
            futures::future::ready(Ok(EngineBuild::one(
                EngineKind::Llm(engine),
                config.clone(),
            )))
            .boxed()
        });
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

fn policy_config() -> EngineConfig {
    EngineConfig {
        model: "policy".to_owned(),
        ..EngineConfig::default()
    }
}

fn metadata() -> ActionFrame {
    ActionFrame::binary(vec![0x80])
}

fn policy_reply(frame: ActionFrame, context: Context<()>) -> ManyOut<ActionResponse> {
    ResponseStream::new(
        Box::pin(futures::stream::iter([ActionResponse::from_data(frame)])),
        context.context(),
    )
}

struct EchoPolicy;

#[async_trait]
impl ActionEngine for EchoPolicy {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        Ok(policy_config())
    }

    async fn generate(
        &self,
        input: SingleIn<PolicyOperation>,
    ) -> Result<ManyOut<ActionResponse>, DynamoError> {
        let (op, context) = input.into_parts();
        let frame = match op {
            PolicyOperation::Metadata => metadata(),
            PolicyOperation::Predict(obs) => ActionFrame::binary(obs.observation),
        };
        Ok(policy_reply(frame, context))
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        Ok(())
    }
}

struct RefusingPolicy {
    refusal: ErrorType,
    predictions: Arc<AtomicUsize>,
}

#[async_trait]
impl ActionEngine for RefusingPolicy {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        Ok(policy_config())
    }

    async fn generate(
        &self,
        input: SingleIn<PolicyOperation>,
    ) -> Result<ManyOut<ActionResponse>, DynamoError> {
        let (op, context) = input.into_parts();
        match op {
            PolicyOperation::Metadata => Ok(policy_reply(metadata(), context)),
            PolicyOperation::Predict(_) => {
                self.predictions.fetch_add(1, Ordering::SeqCst);
                Err(error(self.refusal, "policy refused the prediction"))
            }
        }
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        Ok(())
    }
}

/// Host the policy `policy` builds for each of `urls`, and watch them as the frontend
/// does: the watcher builds a policy's router from its card, and the router's final hop
/// is the direct dispatch registered for action frames.
async fn watch_hosted_policies(
    namespace: &str,
    urls: &[&str],
    policy: impl Fn(&str) -> Arc<dyn ActionEngine> + Send + Sync + 'static,
) -> (DistributedRuntime, Arc<ModelManager>) {
    watch_hosted_policies_with_router(namespace, urls, RouterConfig::default(), policy).await
}

async fn watch_hosted_policies_with_router(
    namespace: &str,
    urls: &[&str],
    router_config: RouterConfig,
    policy: impl Fn(&str) -> Arc<dyn ActionEngine> + Send + Sync + 'static,
) -> (DistributedRuntime, Arc<ModelManager>) {
    let manager = Arc::new(ModelManager::new());
    let drt = watch_hosted_policies_in_with_router(
        manager.clone(),
        namespace,
        urls,
        router_config,
        policy,
    )
    .await;
    (drt, manager)
}

/// [`watch_hosted_policies`] into a catalog the caller owns, such as an HTTP service's.
async fn watch_hosted_policies_in(
    manager: Arc<ModelManager>,
    namespace: &str,
    urls: &[&str],
    policy: impl Fn(&str) -> Arc<dyn ActionEngine> + Send + Sync + 'static,
) -> DistributedRuntime {
    watch_hosted_policies_in_with_router(manager, namespace, urls, RouterConfig::default(), policy)
        .await
}

async fn watch_hosted_policies_in_with_router(
    manager: Arc<ModelManager>,
    namespace: &str,
    urls: &[&str],
    router_config: RouterConfig,
    policy: impl Fn(&str) -> Arc<dyn ActionEngine> + Send + Sync + 'static,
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
        let engine = EngineKind::Action(policy(&spec.url));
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

    let watcher = Arc::new(ModelWatcher::new(
        drt.clone(),
        manager,
        router_config,
        0,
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
    drt
}

/// Wait for the card and the worker to reach the frontend, then consume the handshake.
async fn connect_policy(
    manager: &ModelManager,
) -> (
    tokio::sync::mpsc::Sender<ActionFrame>,
    ManyOut<ActionResponse>,
) {
    tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            let (tx, rx) = tokio::sync::mpsc::channel(4);
            let input = Context::new(RequestStream::new(Box::pin(
                tokio_stream::wrappers::ReceiverStream::new(rx),
            )));
            if let Ok(policy) = manager.select_action_engine(None)
                && let Ok(mut replies) = policy.generate(input).await
            {
                assert_eq!(replies.next().await.unwrap().0.data.unwrap(), metadata());
                return (tx, replies);
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the hosted policy must serve its handshake")
}

#[tokio::test]
async fn an_action_policy_is_served_through_the_router_the_watcher_builds() {
    let (drt, manager) =
        watch_hosted_policies("direct-action-policy", &[A], |_| Arc::new(EchoPolicy)).await;
    let (tx, replies) = connect_policy(&manager).await;
    let observations = [
        ActionFrame::binary(vec![0x80]),
        ActionFrame::binary(vec![0x81, 0xa1, b'k', 1]),
    ];
    for frame in &observations {
        tx.send(frame.clone()).await.unwrap();
    }
    drop(tx);
    let echoed: Vec<_> = replies.map(|reply| reply.0.data.unwrap()).collect().await;
    assert_eq!(echoed, observations);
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
    let drt = watch_hosted_policies_in(manager, "direct-openpi-route", &[A], |_| {
        Arc::new(EchoPolicy)
    })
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
                && let Some(Ok(Message::Binary(handshake))) = socket.next().await
                && handshake == metadata().data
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

/// Keep the frontend connection open while the router encounters a failing worker.
async fn predictions_sent_to_a_refusing_policy(
    namespace: &str,
    refusal: BackendError,
    predictions: usize,
) -> usize {
    let sent = Arc::new(AtomicUsize::new(0));
    let counter = sent.clone();
    let (drt, manager) = watch_hosted_policies(namespace, &[A, B], move |url| {
        if url == A {
            Arc::new(RefusingPolicy {
                refusal: ErrorType::Backend(refusal),
                predictions: counter.clone(),
            })
        } else {
            Arc::new(EchoPolicy)
        }
    })
    .await;

    let (tx, mut replies) = connect_policy(&manager).await;
    let observation = ActionFrame::binary(vec![0x81, 0xa1, b'k', 1]);
    let unavailable = ActionFrame::text("policy scheduler: unavailable");
    tokio::time::timeout(Duration::from_secs(30), async {
        let mut saw_error = false;
        let mut saw_echo = false;
        while !saw_error || !saw_echo {
            tx.send(observation.clone()).await.unwrap();
            let reply = replies.next().await.unwrap().0.data.unwrap();
            assert!(reply == observation || reply == unavailable, "{reply:?}");
            saw_error |= reply == unavailable;
            saw_echo |= reply == observation;
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("one replica must reject and the other must serve a prediction");

    let before = sent.load(Ordering::SeqCst);
    for _ in 0..predictions {
        tx.send(observation.clone()).await.unwrap();
        replies.next().await.unwrap().0.data.unwrap();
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

/// After a connection timeout the router inhibits the worker for subsequent predictions.
#[tokio::test]
async fn the_router_passes_over_a_hosted_policy_that_times_out_on_a_prediction() {
    if in_a_process_that_inhibits(
        "the_router_passes_over_a_hosted_policy_that_times_out_on_a_prediction",
    )
    .await
    {
        return;
    }
    let sent = predictions_sent_to_a_refusing_policy(
        "direct-action-timeout",
        BackendError::ConnectionTimeout,
        8,
    )
    .await;
    assert_eq!(sent, 0);
}

/// A worker that cancels one prediction stays in rotation.
#[tokio::test]
async fn the_router_keeps_routing_to_a_hosted_policy_that_cancels_a_prediction() {
    let sent = predictions_sent_to_a_refusing_policy(
        "direct-action-cancelled",
        BackendError::Cancelled,
        8,
    )
    .await;
    assert!(sent > 0, "the policy must stay in rotation");
}

struct AdvisoryEchoPolicy {
    label: &'static str,
    load: Arc<std::sync::atomic::AtomicU64>,
}

#[async_trait]
impl ActionEngine for AdvisoryEchoPolicy {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        Ok(policy_config())
    }

    async fn generate(
        &self,
        input: SingleIn<PolicyOperation>,
    ) -> Result<ManyOut<ActionResponse>, DynamoError> {
        let (op, context) = input.into_parts();
        let frame = match op {
            PolicyOperation::Metadata => metadata(),
            PolicyOperation::Predict(_) => ActionFrame::binary(self.label.as_bytes()),
        };
        Ok(policy_reply(frame, context))
    }

    fn worker_metrics(&self) -> Vec<(&'static str, Arc<std::sync::atomic::AtomicU64>)> {
        vec![("estimated_finish_ms", self.load.clone())]
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        Ok(())
    }
}

#[tokio::test]
async fn action_load_plugin_routes_by_engine_reported_estimated_finish_ms() {
    use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
    use dynamo_router_host::plugins::RouterPluginBuilder;
    use dynamo_runtime::config::environment_names::router::DYN_ENABLE_EXPERIMENTAL_WORKER_METRICS;

    temp_env::async_with_vars(
        [(DYN_ENABLE_EXPERIMENTAL_WORKER_METRICS, Some("1"))],
        async {
            let policy_file = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(
                policy_file.path(),
                r#"
worker_selection:
  aggregated:
    type: dynamo-metric-load
    parameters:
      metric: estimated_finish_ms
"#,
            )
            .unwrap();
            let mut router_config = RouterConfig {
                router_mode: dynamo_runtime::pipeline::RouterMode::LeastLoaded,
                ..RouterConfig::default()
            };
            router_config.kv_router_config.router_policy_config =
                Some(policy_file.path().display().to_string());

            let mut registry = dynamo_router_policies::default_registry();
            dynamo_router_policies::register(&mut registry).unwrap();
            let plugins = registry
                .resolve_plugins(&router_config.kv_router_config)
                .unwrap();

            let err = temp_env::with_var_unset(DYN_ENABLE_EXPERIMENTAL_WORKER_METRICS, || {
                dynamo_router_host::plugins::push_router_options_for_policy::<
                    ActionFrame,
                    ActionResponse,
                >(
                    &RouterPluginBuilder::new(plugins.clone()),
                    dynamo_router_protocol::WorkerType::Aggregated,
                    &router_config.kv_router_config,
                    "policy",
                    "direct-action-advisory-load",
                )
                .err()
                .expect(
                    "WORKER_METRICS policy must require DYN_ENABLE_EXPERIMENTAL_WORKER_METRICS=1",
                )
            });
            assert!(
                err.to_string()
                    .contains("DYN_ENABLE_EXPERIMENTAL_WORKER_METRICS"),
                "unexpected error: {err}"
            );

            let load_a = Arc::new(std::sync::atomic::AtomicU64::new(250));
            let load_b = Arc::new(std::sync::atomic::AtomicU64::new(15));
            let load_a_for_factory = load_a.clone();
            let load_b_for_factory = load_b.clone();

            let runtime = Runtime::from_current().unwrap();
            let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
                .await
                .unwrap();
            let namespace = "direct-action-advisory-load";
            let config = WorkerConfig {
                namespace: namespace.to_string(),
                ..WorkerConfig::default()
            };
            let factory: DirectEngineFactory = Arc::new(move |spec: &DirectEngineSpec| {
                let engine: Arc<dyn ActionEngine> = if spec.url == A {
                    Arc::new(AdvisoryEchoPolicy {
                        label: "A",
                        load: load_a_for_factory.clone(),
                    })
                } else {
                    Arc::new(AdvisoryEchoPolicy {
                        label: "B",
                        load: load_b_for_factory.clone(),
                    })
                };
                futures::future::ready(Ok(EngineBuild::one(
                    EngineKind::Action(engine),
                    config.clone(),
                )))
                .boxed()
            });
            let specs = [A, B]
                .map(|url| DirectEngineSpec {
                    url: url.to_string(),
                })
                .to_vec();
            serve_direct_engines_with_shutdown_drain(&drt, specs, factory, SHUTDOWN_DRAIN)
                .await
                .unwrap();

            let manager = Arc::new(ModelManager::new());
            let watcher = Arc::new(ModelWatcher::new_with_plugins(
                drt.clone(),
                manager.clone(),
                router_config,
                0,
                None,
                None,
                None,
                Arc::new(Metrics::new()),
                RouterPluginBuilder::new(plugins),
            ));
            let filter = NamespaceFilter::Exact(namespace.to_string());
            let models = drt
                .discovery()
                .list_and_watch(filter.model_query(), Some(drt.primary_token()))
                .await
                .unwrap();
            tokio::spawn(watcher.clone().watch(models, filter));

            tokio::time::timeout(Duration::from_secs(30), async {
                loop {
                    if drt
                        .discovery()
                        .list(DiscoveryQuery::Endpoint {
                            namespace: namespace.to_string(),
                            component: "backend".to_string(),
                            endpoint: "generate".to_string(),
                        })
                        .await
                        .unwrap()
                        .len()
                        == 2
                        && manager.select_action_engine(None).is_ok()
                    {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
            })
            .await
            .expect("both action policies must register");

            tokio::time::timeout(Duration::from_secs(5), async {
                let (tx, mut replies) = connect_policy(&manager).await;

                // Both frame formats follow the current estimate on the same connection.
                let tagged = rmp_serde::to_vec(&(
                    "predict/1",
                    "request",
                    "robot",
                    "episode",
                    1u64,
                    Some(100u32),
                    bytes::Bytes::from_static(&[0x80]),
                ))
                .unwrap();
                for (a, b, expected) in [(10, 300, "A"), (250, 15, "B")] {
                    load_a.store(a, Ordering::Relaxed);
                    load_b.store(b, Ordering::Relaxed);
                    for frame in [
                        ActionFrame::binary(vec![0x80]),
                        ActionFrame::binary(tagged.clone()),
                    ] {
                        tx.send(frame).await.unwrap();
                        let reply = replies.next().await.unwrap().0.data.unwrap();
                        assert_eq!(reply.data.as_ref(), expected.as_bytes());
                    }
                }
            })
            .await
            .expect("predictions on the open session must finish");
            drt.shutdown();
        },
    )
    .await;
}

struct BlockingPolicy {
    started: tokio::sync::mpsc::UnboundedSender<&'static str>,
    release: Arc<Notify>,
    label: &'static str,
}

#[async_trait]
impl ActionEngine for BlockingPolicy {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        Ok(policy_config())
    }

    async fn generate(
        &self,
        input: SingleIn<PolicyOperation>,
    ) -> Result<ManyOut<ActionResponse>, DynamoError> {
        let (op, context) = input.into_parts();
        let frame = match op {
            PolicyOperation::Metadata => metadata(),
            PolicyOperation::Predict(obs) => {
                if obs.observation.as_ref() == [0x80] {
                    self.started.send(self.label).unwrap();
                    self.release.notified().await;
                }
                ActionFrame::binary(self.label.as_bytes())
            }
        };
        Ok(policy_reply(frame, context))
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        Ok(())
    }
}

#[tokio::test]
async fn least_loaded_routes_predictions_to_the_idle_worker() {
    let namespace = "direct-action-least-loaded";
    let router_config = RouterConfig {
        router_mode: dynamo_runtime::pipeline::RouterMode::LeastLoaded,
        ..RouterConfig::default()
    };
    let (started, mut running) = tokio::sync::mpsc::unbounded_channel();
    let release = Arc::new(Notify::new());
    let gate = release.clone();
    let (drt, manager) =
        watch_hosted_policies_with_router(namespace, &[A, B], router_config, move |url| {
            Arc::new(BlockingPolicy {
                label: if url == A { "A" } else { "B" },
                started: started.clone(),
                release: gate.clone(),
            })
        })
        .await;

    let (first, mut first_replies) = connect_policy(&manager).await;
    let (second, mut second_replies) = connect_policy(&manager).await;
    tokio::time::timeout(Duration::from_secs(30), async {
        first.send(ActionFrame::binary(vec![0x80])).await.unwrap();
        let held = tokio::spawn(async move { first_replies.next().await.unwrap().0.data.unwrap() });
        let busy = running.recv().await.unwrap();
        let idle = if busy == "A" { "B" } else { "A" };
        // One replica may still be joining discovery. Keep the prediction in flight
        // until both are visible, then verify successive predictions use the idle replica.
        let observation = ActionFrame::binary(vec![0x81, 0xa1, b'k', 1]);
        loop {
            second.send(observation.clone()).await.unwrap();
            let reply = second_replies.next().await.unwrap().0.data.unwrap();
            if reply.data.as_ref() == idle.as_bytes() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        second.send(observation).await.unwrap();
        assert_eq!(
            second_replies
                .next()
                .await
                .unwrap()
                .0
                .data
                .unwrap()
                .data
                .as_ref(),
            idle.as_bytes()
        );
        release.notify_one();
        assert_eq!(held.await.unwrap().data.as_ref(), busy.as_bytes());
    })
    .await
    .expect("the idle replica must serve while the first prediction is running");
    drt.shutdown();
}
