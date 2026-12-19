// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};

use dynamo_backend_common::{
    AsyncEngineContext, DisaggregationMode, DynamoError, EngineConfig, GenerateContext,
    KvEventSource, LLMEngine, LLMEngineOutput, LLMEngineOutputExt, LlmRegistration,
    MetricsBindings, MetricsCtx, PreprocessedRequest,
    error::{connection_timeout, engine_shutdown, invalid_argument, stream_incomplete},
    transport::{
        GrpcEndpoint, GrpcTransportConfig, protocol_error,
        v14::{GrpcChannelPool, status_to_dynamo, stream_status_to_dynamo},
    },
    usage,
};
use futures::stream::BoxStream;
use openengine::v1 as pb;
use tokio::{sync::watch, task::JoinHandle, time::timeout};
use tokio_util::sync::CancellationToken;
use tonic_v14::{Code, Status, transport::Channel};

pub mod plugin;
mod telemetry;

const PEER: &str = "OpenEngine";
const CLIENT_REVISION: u32 = 1;
const CONTROL_TIMEOUT: Duration = Duration::from_secs(2);

pub trait Extensions: Send + Sync + 'static {
    fn request(
        &self,
        _source: &PreprocessedRequest,
        _wire: &mut pb::GenerateRequest,
    ) -> Result<(), DynamoError> {
        Ok(())
    }
    fn registration(
        &self,
        _server: &pb::ServerInfo,
        _model: &pb::ModelInfo,
        _registration: &mut EngineConfig,
    ) -> Result<(), DynamoError> {
        Ok(())
    }
    fn mode(&self) -> DisaggregationMode {
        DisaggregationMode::Aggregated
    }
}

impl Extensions for () {}

pub struct OpenEngine {
    endpoint: GrpcEndpoint,
    transport: GrpcTransportConfig,
    extensions: Arc<dyn Extensions>,
    connected: OnceLock<Connected>,
    shutdown: CancellationToken,
    lost: CancellationToken,
    tasks: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

struct Connected {
    pool: Arc<GrpcChannelPool>,
    config: EngineConfig,
    kv_ranks: Vec<u32>,
    load_ranks: Vec<u32>,
    max_tokens: Option<u32>,
    readiness: Option<watch::Receiver<bool>>,
    reasoning_parser: Option<String>,
    tool_call_parser: Option<String>,
}

impl OpenEngine {
    pub fn new(endpoint: GrpcEndpoint, transport: GrpcTransportConfig) -> Self {
        Self::with_extensions(endpoint, transport, Arc::new(()))
    }

    pub fn with_extensions(
        endpoint: GrpcEndpoint,
        transport: GrpcTransportConfig,
        extensions: Arc<dyn Extensions>,
    ) -> Self {
        Self {
            endpoint,
            transport,
            extensions,
            connected: OnceLock::new(),
            shutdown: CancellationToken::new(),
            lost: CancellationToken::new(),
            tasks: Arc::default(),
        }
    }

    fn connected(&self) -> Result<&Connected, DynamoError> {
        self.connected
            .get()
            .filter(|_| !self.shutdown.is_cancelled())
            .ok_or_else(|| engine_shutdown("OpenEngine is not running"))
    }

    async fn discover(&self) -> Result<Connected, DynamoError> {
        let pool =
            Arc::new(GrpcChannelPool::connect(PEER, &self.endpoint, self.transport, false).await?);
        let mut control = control(&pool);
        let server = rpc(
            "GetServerInfo",
            control.get_server_info(pb::GetServerInfoRequest {}),
        )
        .await?;
        if server.minimum_client_revision > CLIENT_REVISION {
            return Err(protocol_error(
                PEER,
                "server requires a newer OpenEngine client revision",
            ));
        }
        let expected = match self.extensions.mode() {
            DisaggregationMode::Aggregated => pb::EngineRole::Aggregated,
            DisaggregationMode::Prefill => pb::EngineRole::Prefill,
            DisaggregationMode::Decode => pb::EngineRole::Decode,
            DisaggregationMode::Encode => {
                return Err(invalid_argument(
                    "OpenEngine token plugin does not serve encode workers",
                ));
            }
        };
        if server.engine_role != expected as i32 {
            return Err(invalid_argument(format!(
                "OpenEngine role {} does not match {expected:?}",
                server.engine_role
            )));
        }
        let model = rpc(
            "GetModelInfo",
            control.get_model_info(pb::GetModelInfoRequest {
                model: server.supported_models.first().cloned().unwrap_or_default(),
            }),
        )
        .await?;
        if model.served_model_name.trim().is_empty()
            || model.supports_token_ids_input == Some(false)
        {
            return Err(protocol_error(PEER, "GetModelInfo must name a token model"));
        }
        let context_length = model
            .max_context_length
            .filter(|&v| v > 0)
            .ok_or_else(|| protocol_error(PEER, "GetModelInfo omitted a positive context limit"))?;
        let capacity = server.capacity.unwrap_or_default();
        let parallelism = server.parallelism.unwrap_or_default();
        if parallelism.data_parallel_size.unwrap_or(1) != 1
            || parallelism.data_parallel_start_rank.unwrap_or(0) != 0
            || parallelism.data_parallel_rank.unwrap_or(0) != 0
        {
            return Err(invalid_argument(
                "generic OpenEngine requires a single data-parallel rank at rank zero",
            ));
        }
        let kv_block_size = capacity.kv_block_size.filter(|&v| v > 0);
        let mut config = EngineConfig {
            model: if model.model_id.is_empty() {
                model.served_model_name.clone()
            } else {
                model.model_id.clone()
            },
            served_model_name: Some(model.served_model_name.clone()),
            model_aliases: model.served_model_aliases.clone(),
            llm: Some(LlmRegistration {
                context_length: Some(context_length),
                kv_cache_block_size: kv_block_size,
                total_kv_blocks: kv_block_size.and(capacity.total_kv_blocks.filter(|&v| v > 0)),
                max_num_seqs: capacity.max_running_requests,
                max_num_batched_tokens: capacity.max_batched_tokens,
                max_gpu_lora_count: capacity.max_loras,
                data_parallel_size: Some(1),
                ..Default::default()
            }),
            ..Default::default()
        };
        self.extensions.registration(&server, &model, &mut config)?;
        let (kv_ranks, load_ranks, health) = tokio::try_join!(
            telemetry::kv_ranks(&pool, 1, kv_block_size),
            telemetry::load_ranks(&pool, 1),
            telemetry::health(&pool),
        )?;
        let readiness = if let Some(ready) = health {
            let (tx, rx) = watch::channel(ready);
            telemetry::spawn(
                &self.tasks,
                &self.shutdown,
                telemetry::watch_health(Arc::clone(&pool), tx, self.shutdown.clone()),
            )?;
            Some(rx)
        } else {
            None
        };
        Ok(Connected {
            pool,
            config,
            kv_ranks,
            load_ranks,
            max_tokens: model.max_output_tokens,
            readiness,
            reasoning_parser: parser_name(model.reasoning_parser),
            tool_call_parser: parser_name(model.tool_call_parser),
        })
    }

    async fn prepare(&self) -> Result<(), DynamoError> {
        self.transport.validate()?;
        let state = timeout(self.transport.startup_deadline, self.discover())
            .await
            .map_err(|_| connection_timeout("OpenEngine startup timed out"))??;
        self.connected
            .set(state)
            .map_err(|_| engine_shutdown("OpenEngine already connected"))
    }
}

fn parser_name(value: String) -> Option<String> {
    (!value.trim().is_empty()).then_some(value)
}

impl Drop for OpenEngine {
    fn drop(&mut self) {
        self.shutdown.cancel();
    }
}

fn control(pool: &GrpcChannelPool) -> pb::control_client::ControlClient<Channel> {
    pb::control_client::ControlClient::new(pool.next_channel())
        .max_decoding_message_size(pool.max_message_size())
        .max_encoding_message_size(pool.max_message_size())
}

async fn optional_rpc<T>(
    name: &str,
    call: impl Future<Output = Result<tonic_v14::Response<T>, Status>>,
) -> Result<Option<T>, DynamoError> {
    match timeout(CONTROL_TIMEOUT, call).await {
        Ok(Ok(response)) => Ok(Some(response.into_inner())),
        Ok(Err(status)) if status.code() == Code::Unimplemented => Ok(None),
        Ok(Err(status)) => Err(status_to_dynamo(name, status)),
        Err(_) => Err(connection_timeout(format!("{name} timed out"))),
    }
}

async fn rpc<T>(
    name: &str,
    call: impl Future<Output = Result<tonic_v14::Response<T>, Status>>,
) -> Result<T, DynamoError> {
    optional_rpc(name, call)
        .await?
        .ok_or_else(|| protocol_error(PEER, format!("{name} is required")))
}

#[async_trait::async_trait]
impl LLMEngine for OpenEngine {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        if self.connected.get().is_none() && !self.shutdown.is_cancelled() {
            self.prepare().await?;
        }
        Ok(self.connected()?.config.clone())
    }

    async fn generate(
        &self,
        request: PreprocessedRequest,
        ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
        let state = self.connected()?;
        let mut wire = convert::request(&request, ctx.id(), state)?;
        self.extensions.request(&request, &mut wire)?;
        let pool = Arc::clone(&state.pool);
        let shutdown = self.shutdown.clone();
        let prompt_tokens = request.token_ids.len() as u32;
        Ok(Box::pin(async_stream::try_stream! {
            let mut count = 0u32;
            let stop = async { tokio::select! { _ = ctx.stopped() => {}, _ = ctx.killed() => {}, _ = shutdown.cancelled() => {} } };
            tokio::pin!(stop);
            let mut client = pb::inference_client::InferenceClient::new(pool.next_channel())
                .max_decoding_message_size(pool.max_message_size())
                .max_encoding_message_size(pool.max_message_size());
            let response = tokio::select! {
                biased;
                _ = &mut stop => None,
                result = client.generate(wire) => Some(result),
            };
            if let Some(response) = response {
                let mut remote = response.map_err(|status| status_to_dynamo("Generate", status))?.into_inner();
                loop {
                    let next = tokio::select! {
                        biased;
                        _ = &mut stop => break,
                        next = remote.message() => next,
                    }.map_err(|status| stream_status_to_dynamo("Generate", status))?;
                    let next = next.ok_or_else(|| stream_incomplete("OpenEngine stream ended without finishing"))?;
                    if next.request_id != ctx.id() {
                        Err(protocol_error(PEER, "Generate response has the wrong request ID"))?;
                    }
                    if let Some(chunk) = convert::response(next)? {
                        count = count.saturating_add(chunk.token_ids.len() as u32);
                        let done = chunk.finish_reason.is_some();
                        yield chunk;
                        if done { return; }
                    }
                }
            }
            yield LLMEngineOutput::cancelled().with_usage(usage(prompt_tokens, count));
        }))
    }

    async fn abort(&self, ctx: Arc<dyn AsyncEngineContext>) {
        if let Ok(state) = self.connected() {
            let result = optional_rpc(
                "Abort",
                control(&state.pool).abort(pb::AbortRequest {
                    target: Some(pb::abort_request::Target::RequestId(ctx.id().to_owned())),
                }),
            )
            .await;
            if let Err(error) = result {
                tracing::debug!(%error, request_id = ctx.id(), "OpenEngine Abort failed");
            }
        }
    }

    fn readiness(&self) -> Option<watch::Receiver<bool>> {
        self.connected()
            .ok()
            .and_then(|state| state.readiness.clone())
    }

    async fn engine_lost(&self) -> DynamoError {
        self.lost.cancelled().await;
        engine_shutdown("OpenEngine load snapshots expired")
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        self.shutdown.cancel();
        let tasks = std::mem::take(
            &mut *self
                .tasks
                .lock()
                .map_err(|_| engine_shutdown("OpenEngine task lock poisoned"))?,
        );
        for task in tasks {
            let _ = task.await;
        }
        Ok(())
    }

    async fn setup_metrics(&self, _ctx: MetricsCtx<'_>) -> Result<MetricsBindings, DynamoError> {
        telemetry::metrics(self, self.connected()?)
    }

    async fn kv_event_sources(&self) -> Result<Vec<KvEventSource>, DynamoError> {
        telemetry::kv_sources(self, self.connected()?)
    }
}

mod convert;

#[cfg(test)]
mod tests;
