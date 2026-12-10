// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! [`TokenspeedEngine`]: one TokenSpeed engine group behind a Dynamo worker.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use dynamo_backend_common::error::{cannot_connect, engine_shutdown, invalid_argument};
use dynamo_backend_common::{
    AsyncEngineContext, ComponentSnapshot, DisaggregationMode, DynamoError, EngineConfig,
    GenerateContext, KvEventSource, LLMEngine, LLMEngineOutput, LlmRegistration, MetricsBindings,
    MetricsCtx, PreprocessedRequest, SnapshotPublisher, WorkerConfig,
};
use dynamo_runtime::metrics::prometheus_names::labels;
use futures::stream::BoxStream;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use ts_client::{ClientConfig, ClientListener, EngineClient, EngineInfo, LoadBalance, Routing};
use ts_wire::Value;

use crate::convert::{Rendezvous, build_request, convert_chunk, requested_rank, room_for_rank};

type OutputStream = BoxStream<'static, Result<LLMEngineOutput, DynamoError>>;

/// How often each rank's latest load report is published to the router. The
/// engine attaches a report to its outputs and sends one about once a second
/// when idle; reading it is a local lock, not a round trip.
const LOAD_PUBLISH_INTERVAL: Duration = Duration::from_millis(250);

/// What a caller sets to host a TokenSpeed engine group.
#[derive(Clone, Debug)]
pub struct TokenspeedEngineOptions {
    /// The handshake address this process binds and the engine dials: the
    /// engine's `tcp://{--data-parallel-address}:{--data-parallel-rpc-port}`.
    pub handshake_address: String,
    /// The host the request and output sockets bind on. The engine is told
    /// these addresses, so its ranks must be able to reach this host.
    pub socket_host: String,
    /// The engine's `--zmq-engine-index`.
    pub first_engine_index: u16,
    /// Attention-DP ranks to wait for (`--data-parallel-size`).
    pub num_engines: u16,
    /// How long the ranks have to register. Model loading and CUDA-graph
    /// capture happen before an engine dials in.
    pub handshake_timeout: Duration,
    /// Limit for handing one message to an engine's socket.
    pub send_timeout: Duration,
    /// Hugging Face model ID or local path: the frontend's tokenizer source.
    /// `None` uses the name the engine serves the model under.
    pub model_path: Option<String>,
    /// The host an engine's KV event publisher is reached at when it binds a
    /// wildcard address.
    pub kv_events_host: String,
    /// The engine's KV event publisher (`endpoint`, `topic`) when the engine
    /// does not report it at the handshake. The 0.1.1.post20261207 nightly
    /// publishes events but leaves the handshake field empty. One engine only.
    pub kv_events_endpoint: Option<(String, String)>,
    pub worker: WorkerConfig,
}

impl TokenspeedEngineOptions {
    pub fn validate(&self) -> Result<(), DynamoError> {
        if self
            .model_path
            .as_deref()
            .is_some_and(|path| path.trim().is_empty())
        {
            return Err(invalid_argument("model-path must not be empty"));
        }
        if self.num_engines == 0 {
            return Err(invalid_argument("num-engines must be at least 1"));
        }
        Ok(())
    }
}

pub struct TokenspeedEngine {
    client: Arc<EngineClient>,
    engines: Vec<EngineInfo>,
    engine_config: EngineConfig,
    /// The role the engine reported at the handshake.
    mode: DisaggregationMode,
    /// Each rank's bootstrap server, on a prefill engine.
    bootstrap: Vec<Option<(String, u16)>>,
    /// Rotating start for placing requests the router did not pin.
    next_rank: AtomicUsize,
    kv_events_host: String,
    kv_events_endpoint: Option<(String, String)>,
    cancel: CancellationToken,
    load_publisher: Arc<Mutex<Option<JoinHandle<()>>>>,
}

impl TokenspeedEngine {
    /// Bind the frontend sockets, wait for every rank to dial in and
    /// register, and describe the engine from what the ranks reported.
    pub async fn connect(
        options: TokenspeedEngineOptions,
    ) -> Result<(Self, WorkerConfig), DynamoError> {
        options.validate()?;
        let listener = ClientListener::bind(ClientConfig {
            handshake_address: options.handshake_address.clone(),
            input_address: format!("tcp://{}:0", options.socket_host),
            output_address: format!("tcp://{}:0", options.socket_host),
            first_engine_index: options.first_engine_index,
            num_engines: options.num_engines,
            // Every request is pinned to a rank by `select_rank`, in every
            // role, so the client's own placement is never used.
            routing: Routing::Aggregated(LoadBalance::LeastInFlight),
            handshake_timeout: options.handshake_timeout,
            send_timeout: options.send_timeout,
        })
        .await
        .map_err(|error| cannot_connect(format!("binding TokenSpeed sockets: {error}")))?;
        tracing::info!(
            handshake = listener.handshake_address(),
            engines = options.num_engines,
            "Waiting for TokenSpeed engines to dial in"
        );
        let client = listener
            .accept()
            .await
            .map_err(|error| cannot_connect(format!("TokenSpeed handshake: {error}")))?;
        let engines = client.engines();
        let mode = engine_mode(&engines)?;
        let bootstrap = engines.iter().map(bootstrap_address).collect::<Vec<_>>();
        if mode.is_prefill() && bootstrap.iter().any(Option::is_none) {
            return Err(cannot_connect(
                "a TokenSpeed prefill rank reported no bootstrap address",
            ));
        }
        let engine_config = engine_config(&engines, mode, &bootstrap)?;
        for engine in &engines {
            let ready = &engine.ready;
            tracing::info!(
                index = engine.index,
                dp_rank = ready.data_parallel_rank,
                version = %ready.vllm_version.escape_debug(),
                served_model_name = %ready.instance_id.escape_debug(),
                max_model_len = ready.max_model_len,
                prefix_granularity = ready.prefix_granularity,
                kv_cache_size_tokens = ?ready.kv_cache_size_tokens,
                max_num_seqs = ready.max_num_seqs,
                role = %mode,
                bootstrap_host = ?ready.bootstrap_host,
                bootstrap_port = ?ready.bootstrap_port,
                "TokenSpeed engine registered"
            );
        }
        let served = engine_config.model.clone();
        let base = options.worker;
        let worker_config = WorkerConfig {
            model_name: options.model_path.unwrap_or_else(|| served.clone()),
            served_model_name: None,
            component: mode.registration_component(&base.component).to_string(),
            disaggregation_mode: mode,
            metrics_labels: [labels::MODEL, labels::MODEL_NAME]
                .map(|label| (label.to_string(), served.clone()))
                .into(),
            ..base
        };
        let engine = Self {
            client: Arc::new(client),
            engines,
            engine_config,
            mode,
            bootstrap,
            next_rank: AtomicUsize::new(0),
            kv_events_host: options.kv_events_host,
            kv_events_endpoint: options.kv_events_endpoint,
            cancel: CancellationToken::new(),
            load_publisher: Arc::default(),
        };
        Ok((engine, worker_config))
    }

    fn dp_size(&self) -> u32 {
        self.engines.len() as u32
    }

    /// The rank with the fewest of this process's requests in flight,
    /// scanning from a rotating start so ties spread.
    fn least_loaded_rank(&self) -> u32 {
        let in_flight = self.client.in_flight();
        let count = in_flight.len().max(1);
        let start = self.next_rank.fetch_add(1, Ordering::Relaxed) % count;
        (0..count)
            .map(|offset| (start + offset) % count)
            .min_by_key(|rank| in_flight.get(*rank).copied().unwrap_or(0))
            .unwrap_or(0) as u32
    }

    /// Where `request` runs and the rendezvous it carries.
    ///
    /// The router's rank is honored in every role. A prefill request the
    /// router gave no rendezvous gets its rank's bootstrap address and a
    /// fresh room congruent to that rank, since TokenSpeed finds the prefill
    /// rank from the room. One that already carries a room runs on the rank
    /// the room names.
    fn place(
        &self,
        request: &PreprocessedRequest,
    ) -> Result<(u32, Option<Rendezvous>), DynamoError> {
        let dp_size = self.dp_size();
        let pinned = requested_rank(request, self.mode.is_prefill(), dp_size)?;
        match self.mode {
            DisaggregationMode::Prefill => {
                if let Some(rendezvous) = Rendezvous::from_request(request)? {
                    let rank = (rendezvous.room % u64::from(dp_size)) as u32;
                    return Ok((rank, Some(rendezvous)));
                }
                let rank = pinned.unwrap_or_else(|| self.least_loaded_rank());
                let (host, port) = self.bootstrap[rank as usize]
                    .clone()
                    .ok_or_else(|| invalid_argument("prefill rank has no bootstrap address"))?;
                let room = room_for_rank(rank, dp_size, rand::random());
                Ok((rank, Some(Rendezvous { host, port, room })))
            }
            DisaggregationMode::Decode => {
                let rendezvous = Rendezvous::from_request(request)?.ok_or_else(|| {
                    invalid_argument("decode request has neither bootstrap_info nor prefill_result")
                })?;
                let rank = pinned.unwrap_or_else(|| self.least_loaded_rank());
                Ok((rank, Some(rendezvous)))
            }
            _ => Ok((pinned.unwrap_or_else(|| self.least_loaded_rank()), None)),
        }
    }
}

/// The role every rank reported. An aggregated engine reports none, or the
/// string "null".
fn engine_mode(engines: &[EngineInfo]) -> Result<DisaggregationMode, DynamoError> {
    let first = engines
        .first()
        .ok_or_else(|| cannot_connect("TokenSpeed registered no engines"))?;
    match first
        .ready
        .disaggregation_mode
        .as_deref()
        .filter(|role| *role != "null")
    {
        None => Ok(DisaggregationMode::Aggregated),
        Some("prefill") => Ok(DisaggregationMode::Prefill),
        Some("decode") => Ok(DisaggregationMode::Decode),
        Some(role) => Err(invalid_argument(format!(
            "the TokenSpeed engine runs as {role}; Dynamo serves aggregated, prefill and decode engines"
        ))),
    }
}

/// A rank's bootstrap server, as it reported it.
fn bootstrap_address(engine: &EngineInfo) -> Option<(String, u16)> {
    let host = engine
        .ready
        .bootstrap_host
        .clone()
        .filter(|host| !host.trim().is_empty())?;
    let port = u16::try_from(engine.ready.bootstrap_port?).ok()?;
    Some((host, port))
}

/// The registration, from what every rank reported at the handshake.
fn engine_config(
    engines: &[EngineInfo],
    mode: DisaggregationMode,
    bootstrap: &[Option<(String, u16)>],
) -> Result<EngineConfig, DynamoError> {
    let first = engines
        .first()
        .map(|engine| &engine.ready)
        .ok_or_else(|| cannot_connect("TokenSpeed registered no engines"))?;
    let positive = |value: i64| u64::try_from(value).ok().filter(|value| *value > 0);
    let block_size = positive(first.prefix_granularity);
    let cache_tokens = engines
        .iter()
        .filter_map(|engine| engine.ready.kv_cache_size_tokens.and_then(positive))
        .min();
    let dp_size = engines.len() as u32;
    let single_bootstrap = bootstrap
        .first()
        .and_then(Option::as_ref)
        .filter(|_| mode.is_prefill() && dp_size == 1);
    Ok(EngineConfig {
        model: first.instance_id.clone(),
        served_model_name: Some(first.instance_id.clone()),
        llm: Some(LlmRegistration {
            context_length: positive(first.max_model_len).map(|len| len as u32),
            kv_cache_block_size: block_size.map(|size| size as u32),
            total_kv_blocks: cache_tokens
                .zip(block_size)
                .map(|(tokens, block)| tokens / block),
            max_num_seqs: positive(first.max_num_seqs),
            max_num_batched_tokens: positive(first.max_num_batched_tokens),
            data_parallel_size: (dp_size > 1).then_some(dp_size),
            data_parallel_start_rank: (dp_size > 1).then_some(0),
            // With several ranks each has its own bootstrap server, so none
            // is registered: the frontend then takes the address from the
            // prefill worker's first response.
            bootstrap_host: single_bootstrap.map(|(host, _)| host.clone()),
            bootstrap_port: single_bootstrap.map(|(_, port)| *port),
            ..Default::default()
        }),
        ..Default::default()
    })
}

/// A rank's KV event publisher, from the configuration it registered with.
fn kv_event_source(engine: &EngineInfo, host: &str) -> Option<KvEventSource> {
    let config = engine.ready.kv_events_config.as_ref()?;
    let field = |name: &str| {
        config
            .0
            .iter()
            .find(|(key, _)| matches!(key, Value::Str(key) if key == name))
            .map(|(_, value)| value)
    };
    if !matches!(field("enable_kv_cache_events"), Some(Value::Bool(true))) {
        return None;
    }
    if let Some(Value::Str(publisher)) = field("publisher")
        && publisher != "zmq"
    {
        return None;
    }
    let Some(Value::Str(endpoint)) = field("endpoint") else {
        return None;
    };
    // The engine binds wildcard TCP endpoints; the worker's SUB dials them.
    let endpoint = endpoint
        .replacen("tcp://*:", &format!("tcp://{host}:"), 1)
        .replacen("tcp://[::]:", &format!("tcp://{host}:"), 1);
    let topic = match field("topic") {
        Some(Value::Str(topic)) => topic.clone(),
        _ => String::new(),
    };
    Some(KvEventSource::Zmq {
        endpoint,
        topic,
        dp_rank: engine.ready.data_parallel_rank.max(0) as u32,
        image_token_id: None,
        heartbeat_timeout: None,
        idempotent_stores: false,
    })
}

#[async_trait]
impl LLMEngine for TokenspeedEngine {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        Ok(self.engine_config.clone())
    }

    async fn generate(
        &self,
        request: PreprocessedRequest,
        ctx: GenerateContext,
    ) -> Result<OutputStream, DynamoError> {
        let rid = ctx.id().to_string();
        let context_length = self
            .engine_config
            .llm
            .as_ref()
            .and_then(|llm| llm.context_length);
        let built = self.place(&request).and_then(|(rank, rendezvous)| {
            let wire = build_request(&request, &rid, context_length, rank, rendezvous.as_ref())?;
            Ok((wire, rendezvous))
        });
        let (wire, rendezvous) = match built {
            Ok(built) => built,
            Err(error) => return Ok(Box::pin(futures::stream::once(async move { Err(error) }))),
        };
        // A prefill worker publishes the rendezvous first, so decode can
        // join the transfer while prefill runs.
        let mut handoff = rendezvous
            .filter(|_| self.mode.is_prefill())
            .map(|rendezvous| rendezvous.to_json());
        let mut stream = self
            .client
            .generate(wire)
            .await
            .map_err(|error| match error {
                ts_client::Error::Unavailable(reason) => {
                    engine_shutdown(format!("TokenSpeed engines unavailable: {reason}"))
                }
                other => invalid_argument(format!("TokenSpeed refused the request: {other}")),
            })?;

        let client = Arc::clone(&self.client);
        let stopped_ctx = ctx.inner_arc();
        let shutdown = self.cancel.child_token();
        let cancelled = Arc::new(AtomicBool::new(false));
        Ok(Box::pin(async_stream::stream! {
            let mut stopped = Box::pin(stopped_ctx.stopped());
            let mut aborting = false;
            if let Some(handoff) = handoff.take() {
                yield Ok(LLMEngineOutput {
                    disaggregated_params: Some(Box::new(handoff)),
                    ..Default::default()
                });
            }
            loop {
                tokio::select! {
                    biased;
                    // The engine answers an abort with a terminal "abort"
                    // chunk carrying the usage so far, so keep reading.
                    _ = &mut stopped, if !aborting => {
                        aborting = true;
                        cancelled.store(true, Ordering::Relaxed);
                        if let Err(error) = client.abort(&rid).await {
                            tracing::warn!(request_id = %rid, %error, "TokenSpeed abort failed");
                        }
                    }
                    _ = shutdown.cancelled(), if !aborting => {
                        aborting = true;
                        cancelled.store(true, Ordering::Relaxed);
                        let _ = client.abort(&rid).await;
                    }
                    item = stream.next() => match item {
                        Some(Ok(chunk)) => {
                            let converted = convert_chunk(chunk, cancelled.load(Ordering::Relaxed));
                            let terminal = !matches!(&converted, Ok(out) if out.finish_reason.is_none());
                            if matches!(&converted, Ok(out) if out.token_ids.is_empty() && !terminal) {
                                continue;
                            }
                            yield converted;
                            if terminal {
                                break;
                            }
                        }
                        Some(Err(error)) => {
                            yield Err(engine_shutdown(format!("TokenSpeed stream ended: {error}")));
                            break;
                        }
                        None => {
                            yield Err(dynamo_backend_common::error::stream_incomplete(
                                "TokenSpeed stream ended before a terminal chunk",
                            ));
                            break;
                        }
                    },
                }
            }
        }))
    }

    async fn abort(&self, ctx: Arc<dyn AsyncEngineContext>) {
        // generate() watches the same context and sends the abort itself, so
        // the terminal chunk it then reads is reported as a cancellation.
        tracing::debug!(request_id = ctx.id(), "TokenSpeed request abort requested");
    }

    async fn engine_lost(&self) -> DynamoError {
        let reason = self.client.wait_closed().await;
        engine_shutdown(format!("TokenSpeed engines are gone: {reason}"))
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        self.cancel.cancel();
        let publisher = self
            .load_publisher
            .lock()
            .expect("load publisher mutex")
            .take();
        if let Some(publisher) = publisher {
            let _ = publisher.await;
        }
        Ok(())
    }

    async fn kv_event_sources(&self) -> Result<Vec<KvEventSource>, DynamoError> {
        let mut sources: Vec<KvEventSource> = self
            .engines
            .iter()
            .filter_map(|engine| kv_event_source(engine, &self.kv_events_host))
            .collect();
        if sources.is_empty()
            && self.engines.len() == 1
            && let Some((endpoint, topic)) = &self.kv_events_endpoint
        {
            sources.push(KvEventSource::Zmq {
                endpoint: endpoint.clone(),
                topic: topic.clone(),
                dp_rank: 0,
                image_token_id: None,
                heartbeat_timeout: None,
                idempotent_stores: false,
            });
        }
        tracing::info!(
            sources = sources.len(),
            reported = ?self.engines.first().and_then(|e| e.ready.kv_events_config.as_ref()),
            "TokenSpeed KV event sources"
        );
        Ok(sources)
    }

    /// Publish each rank's scheduler load, which the engine reports on its
    /// output socket, to the router.
    async fn setup_metrics(&self, _ctx: MetricsCtx<'_>) -> Result<MetricsBindings, DynamoError> {
        let client = Arc::clone(&self.client);
        let shutdown = self.cancel.clone();
        let slot = Arc::clone(&self.load_publisher);
        Ok(MetricsBindings {
            dp_ranks: (0..self.dp_size()).collect(),
            on_publisher_ready: Some(Box::new(move |publisher| {
                let task = tokio::spawn(publish_loads(client, publisher, shutdown));
                *slot.lock().expect("load publisher mutex") = Some(task);
                Ok(())
            })),
        })
    }
}

async fn publish_loads(
    client: Arc<EngineClient>,
    publisher: Arc<SnapshotPublisher>,
    shutdown: CancellationToken,
) {
    let mut interval = tokio::time::interval(LOAD_PUBLISH_INTERVAL);
    loop {
        tokio::select! {
            biased;
            _ = shutdown.cancelled() => return,
            _ = interval.tick() => {}
        }
        for (rank, load) in client.loads().into_iter().enumerate() {
            let (Ok(used), Ok(total)) = (
                u64::try_from(load.kv_active_pages),
                u64::try_from(load.kv_total_pages),
            ) else {
                continue;
            };
            if total == 0 {
                continue;
            }
            publisher.publish(
                rank as u32,
                ComponentSnapshot {
                    kv_used_blocks: used,
                    kv_total_blocks: total,
                    gpu_cache_usage: used as f32 / total as f32,
                    kv_cache_hit_rate: None,
                    dp_rank: rank as u32,
                },
            );
        }
    }
}
