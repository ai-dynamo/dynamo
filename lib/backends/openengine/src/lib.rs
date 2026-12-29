// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};

use dynamo_backend_common::{
    AsyncEngineContext, DynamoError, EngineConfig, GenerateContext, KvEventSource, LLMEngine,
    LLMEngineOutput, LlmRegistration, MetricsBindings, MetricsCtx, PreprocessedRequest, chunk,
    error::{connection_timeout, engine_shutdown, invalid_argument, stream_incomplete},
    transport::{
        GrpcEndpoint, GrpcTransportConfig, protocol_error,
        v14::{status_to_dynamo, stream_status_to_dynamo},
    },
};
pub use openengine::v1 as proto;
use proto as pb;
use tokio::{
    sync::watch,
    task::JoinHandle,
    time::{sleep, timeout},
};
use tokio_util::sync::CancellationToken;
use tonic_v14::{Code, Status};

pub mod client;
pub mod plugin;
pub mod stream;
pub mod telemetry;
use client::Client;
use stream::{OutputStream, ResponseHandler, StreamPolicy, output_stream};
pub use telemetry::{grpc_kv_source, is_grpc_kv_source};

const PEER: &str = "OpenEngine";
const CLIENT_REVISION: u32 = 1;
const CONTROL_TIMEOUT: Duration = Duration::from_secs(2);

pub struct OpenEngine {
    endpoint: GrpcEndpoint,
    transport: GrpcTransportConfig,
    connected: OnceLock<Connected>,
    shutdown: CancellationToken,
    lost: CancellationToken,
    tasks: Arc<Mutex<Vec<JoinHandle<()>>>>,
}

struct Connected {
    pool: Client,
    last_contact: Arc<telemetry::LastContact>,
    config: EngineConfig,
    kv_ranks: Vec<u32>,
    load_ranks: Vec<u32>,
    max_tokens: Option<u32>,
    readiness: Option<watch::Receiver<bool>>,
    reasoning_parser: Option<String>,
    tool_call_parser: Option<String>,
}

struct ResponseState {
    request_id: String,
    prompt_tokens: u32,
    completion_tokens: u32,
    last_contact: Option<Arc<telemetry::LastContact>>,
}

impl ResponseHandler for ResponseState {
    fn convert(
        &mut self,
        response: pb::GenerateResponse,
    ) -> Result<Option<LLMEngineOutput>, DynamoError> {
        if response.request_id != self.request_id {
            return Err(protocol_error(
                PEER,
                "Generate response has the wrong request ID",
            ));
        }
        let chunk = convert::response(response, self.prompt_tokens)?;
        if let Some(last_contact) = &self.last_contact {
            last_contact.record();
        }
        if let Some(chunk) = &chunk {
            self.completion_tokens = self
                .completion_tokens
                .saturating_add(chunk.token_ids.len() as u32);
        }
        Ok(chunk)
    }

    fn token_counts(&self) -> (u32, u32) {
        (self.prompt_tokens, self.completion_tokens)
    }

    fn incomplete(&self) -> DynamoError {
        stream_incomplete("OpenEngine stream ended without finishing")
    }
}

impl OpenEngine {
    pub fn new(endpoint: GrpcEndpoint, transport: GrpcTransportConfig) -> Self {
        Self {
            endpoint,
            transport,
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

    async fn discover(
        &self,
        model_path: &str,
        served_name: Option<&str>,
    ) -> Result<Connected, DynamoError> {
        let pool = Client::connect(PEER, &self.endpoint, self.transport).await?;
        let server = rpc("GetServerInfo", pool.server_info()).await?;
        let last_contact = Arc::new(telemetry::LastContact::new());
        if server.minimum_client_revision > CLIENT_REVISION {
            return Err(protocol_error(
                PEER,
                "server requires a newer OpenEngine client revision",
            ));
        }
        let expected = pb::EngineRole::Aggregated;
        if server.engine_role != expected as i32 {
            return Err(invalid_argument(format!(
                "OpenEngine role {} does not match {expected:?}",
                server.engine_role
            )));
        }
        let model_name = match (server.supported_models.as_slice(), served_name) {
            ([], _) => String::new(),
            (models, Some(name)) => {
                if !models.iter().any(|model| model == name) {
                    return Err(invalid_argument(format!(
                        "OpenEngine server does not advertise the requested served model {name:?}",
                    )));
                }
                name.to_owned()
            }
            ([only], None) => only.clone(),
            (models, None) => {
                if !models.iter().any(|model| model == model_path) {
                    return Err(invalid_argument(
                        "OpenEngine server advertises multiple models; specify a matching model path or served name",
                    ));
                }
                model_path.to_owned()
            }
        };
        let model = loop {
            match timeout(CONTROL_TIMEOUT, pool.model_info(model_name.clone())).await {
                Ok(Ok(model)) => {
                    last_contact.record();
                    break model;
                }
                Ok(Err(status)) if status.code() == Code::Unavailable => {
                    sleep(self.transport.retry_interval).await;
                }
                Ok(Err(status)) if status.code() == Code::Unimplemented => {
                    return Err(protocol_error(PEER, "GetModelInfo is required"));
                }
                Ok(Err(status)) => return Err(status_to_dynamo("GetModelInfo", status)),
                Err(_) => return Err(connection_timeout("GetModelInfo timed out")),
            }
        };
        if model.served_model_name.trim().is_empty()
            || model.supports_token_ids_input == Some(false)
        {
            return Err(protocol_error(PEER, "GetModelInfo must name a token model"));
        }
        let context_length = convert::positive_context_length(&model)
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
        let registration = convert::capacity_registration(&capacity, true, false);
        let kv_block_size = registration.kv_cache_block_size;
        let config = EngineConfig {
            model: if model.model_id.is_empty() {
                model.served_model_name.clone()
            } else {
                model.model_id.clone()
            },
            served_model_name: Some(model.served_model_name.clone()),
            model_aliases: model.served_model_aliases.clone(),
            llm: Some(LlmRegistration {
                context_length: Some(context_length),
                max_gpu_lora_count: capacity.max_loras,
                data_parallel_size: Some(1),
                ..registration
            }),
            ..Default::default()
        };
        let (kv_ranks, load_ranks, health) = tokio::try_join!(
            async {
                if server.supported_models.len() > 1 {
                    tracing::warn!(
                        "Disabling OpenEngine KV events: the server advertises multiple models and subscriptions cannot filter by model"
                    );
                    Ok(Vec::new())
                } else {
                    telemetry::kv_ranks(&pool, 1, kv_block_size).await
                }
            },
            telemetry::load_ranks(&pool, 1, &last_contact),
            telemetry::health(&pool),
        )?;
        let readiness = if let Some(ready) = health {
            let (tx, rx) = watch::channel(ready);
            telemetry::spawn(
                &self.tasks,
                &self.shutdown,
                telemetry::watch_health(pool.clone(), tx, self.shutdown.clone()),
            )?;
            Some(rx)
        } else {
            telemetry::spawn(
                &self.tasks,
                &self.shutdown,
                telemetry::watch_server_info(
                    pool.clone(),
                    self.shutdown.clone(),
                    self.lost.clone(),
                    last_contact.clone(),
                ),
            )?;
            None
        };
        Ok(Connected {
            pool,
            last_contact,
            config,
            kv_ranks,
            load_ranks,
            max_tokens: model.max_output_tokens,
            readiness,
            reasoning_parser: parser_name(model.reasoning_parser),
            tool_call_parser: parser_name(model.tool_call_parser),
        })
    }

    async fn prepare(
        &self,
        model_path: &str,
        served_name: Option<&str>,
    ) -> Result<(), DynamoError> {
        self.transport.validate()?;
        let state = timeout(
            self.transport.startup_deadline,
            self.discover(model_path, served_name),
        )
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

async fn optional_rpc<T>(
    name: &str,
    call: impl Future<Output = Result<T, Status>>,
) -> Result<Option<T>, DynamoError> {
    match timeout(CONTROL_TIMEOUT, call).await {
        Ok(Ok(response)) => Ok(Some(response)),
        Ok(Err(status)) if status.code() == Code::Unimplemented => Ok(None),
        Ok(Err(status)) => Err(status_to_dynamo(name, status)),
        Err(_) => Err(connection_timeout(format!("{name} timed out"))),
    }
}

async fn rpc<T>(
    name: &str,
    call: impl Future<Output = Result<T, Status>>,
) -> Result<T, DynamoError> {
    optional_rpc(name, call)
        .await?
        .ok_or_else(|| protocol_error(PEER, format!("{name} is required")))
}

#[async_trait::async_trait]
impl LLMEngine for OpenEngine {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        if self.connected.get().is_none() && !self.shutdown.is_cancelled() {
            self.prepare("", None).await?;
        }
        Ok(self.connected()?.config.clone())
    }

    async fn generate(
        &self,
        request: PreprocessedRequest,
        ctx: GenerateContext,
    ) -> Result<OutputStream, DynamoError> {
        let state = self.connected()?;
        let wire = convert::request(&request, ctx.id(), state)?;
        let response_state = ResponseState {
            request_id: wire.request_id.clone(),
            prompt_tokens: request.token_ids.len() as u32,
            completion_tokens: 0,
            last_contact: state
                .readiness
                .is_none()
                .then(|| state.last_contact.clone()),
        };
        let pool = state.pool.clone();
        let shutdown = self.shutdown.clone();
        Ok(Box::pin(async_stream::stream! {
            let mut stop = Box::pin(async move {
                tokio::select! {
                    _ = ctx.stopped() => {},
                    _ = ctx.killed() => {},
                    _ = shutdown.cancelled() => {},
                }
            });
            let response = tokio::select! {
                biased;
                _ = &mut stop => None,
                result = pool.generate(tonic_v14::Request::new(wire)) => Some(result),
            };
            let remote = match response {
                Some(Ok(remote)) => remote,
                Some(Err(status)) => {
                    yield Err(stream_status_to_dynamo("Generate", status));
                    return;
                }
                None => {
                    yield Ok(chunk::cancelled_with_usage(response_state.token_counts()));
                    return;
                }
            };
            let output = output_stream(
                remote,
                response_state,
                stop,
                std::future::pending(),
                StreamPolicy {
                    defer_stop_until_tokens: false,
                    drop_before_cancelled_chunk: true,
                    max_message_size: Some(pool.max_message_size()),
                    status: |status| stream_status_to_dynamo("Generate", status),
                },
            );
            for await chunk in output {
                yield chunk;
            }
        }))
    }

    async fn abort(&self, ctx: Arc<dyn AsyncEngineContext>) {
        if let Ok(state) = self.connected() {
            let result = optional_rpc(
                "Abort",
                state
                    .pool
                    .abort(pb::abort_request::Target::RequestId(ctx.id().to_owned())),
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
        engine_shutdown("OpenEngine liveness check failed")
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

pub mod convert;

#[cfg(test)]
mod tests;
