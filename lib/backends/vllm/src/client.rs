// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use tonic_health_v14 as tonic_health;
use tonic_v14 as tonic;

use std::future::Future;
use std::time::Duration;

use dynamo_backend_common::DynamoError;
use dynamo_backend_common::transport::v14::{GrpcChannelPool, generate_stream};
use dynamo_backend_common::transport::{
    DEFAULT_MAX_GRPC_MESSAGE_SIZE, GrpcEndpoint, GrpcTransportConfig,
};
use tokio::time::{Instant, sleep_until, timeout_at};
use tonic::metadata::MetadataValue;
use tonic::transport::Channel;
use tonic_health::pb::health_check_response::ServingStatus;
use tonic_health::pb::{HealthCheckRequest, health_client::HealthClient};

pub(crate) use dynamo_backend_common::error::{
    engine_shutdown, invalid_argument, stream_incomplete,
};
pub(crate) use dynamo_backend_common::transport::startup_deadline;
pub(crate) use dynamo_backend_common::transport::v14::{status_to_dynamo, stream_status_to_dynamo};

use crate::convert::TokenIdsPrompt;
use crate::proto as pb;

pub(crate) const CONTROL_SERVICE: &str = "vllm.Control";
pub(crate) const INFERENCE_SERVICE: &str = "vllm.Inference";
const DATA_PARALLEL_RANK_METADATA_KEY: &str = "x-data-parallel-rank";

pub(crate) struct VllmClient {
    pool: GrpcChannelPool,
}

impl VllmClient {
    pub(crate) async fn connect(
        endpoint: &GrpcEndpoint,
        transport: GrpcTransportConfig,
        startup_deadline: Instant,
    ) -> Result<Self, DynamoError> {
        // `false`: the engine connects after logging is set up, so retry
        // warnings go to tracing.
        let pool = timeout_at(
            startup_deadline,
            GrpcChannelPool::connect("vLLM", endpoint, transport, false),
        )
        .await
        .map_err(|_| {
            dynamo_backend_common::error::connection_timeout(format!(
                "vLLM gRPC connection pool to {endpoint} exceeded the total startup deadline"
            ))
        })??;
        Ok(Self { pool })
    }

    pub(crate) fn connection_count(&self) -> usize {
        self.pool.len()
    }

    pub(crate) fn health_channel(&self) -> Channel {
        self.pool.next_channel()
    }

    pub(crate) fn control_client(&self) -> pb::control_client::ControlClient<Channel> {
        pb::control_client::ControlClient::new(self.pool.next_channel())
            .max_encoding_message_size(DEFAULT_MAX_GRPC_MESSAGE_SIZE)
            .max_decoding_message_size(DEFAULT_MAX_GRPC_MESSAGE_SIZE)
    }

    pub(crate) async fn wait_for_services(
        &self,
        services: &[&str],
        startup_deadline: Instant,
        retry_interval: Duration,
    ) -> Result<(), DynamoError> {
        for service in services {
            self.wait_for_service(service, startup_deadline, retry_interval)
                .await?;
        }
        Ok(())
    }

    async fn wait_for_service(
        &self,
        service: &str,
        deadline: Instant,
        retry_interval: Duration,
    ) -> Result<(), DynamoError> {
        let started = Instant::now();
        loop {
            let mut client = HealthClient::new(self.pool.next_channel());
            let last_status = match timeout_at(
                deadline,
                client.check(HealthCheckRequest {
                    service: service.to_string(),
                }),
            )
            .await
            {
                Ok(Ok(response)) => {
                    let status = ServingStatus::try_from(response.into_inner().status)
                        .unwrap_or(ServingStatus::Unknown);
                    if status == ServingStatus::Serving {
                        return Ok(());
                    }
                    format!("reported {}", status.as_str_name())
                }
                Ok(Err(status))
                    if matches!(
                        status.code(),
                        tonic::Code::NotFound | tonic::Code::Unimplemented
                    ) =>
                {
                    return Err(protocol_error(format!(
                        "{service} is unavailable through the standard gRPC health API: {status}"
                    )));
                }
                Ok(Err(status)) => format!("health check failed: {status}"),
                Err(_) => "health check exceeded the startup deadline".to_string(),
            };

            let now = Instant::now();
            if now >= deadline {
                return Err(dynamo_backend_common::error::cannot_connect(format!(
                    "{service} did not become SERVING before the total vLLM startup deadline after {:?}: {last_status}",
                    started.elapsed()
                )));
            }
            let retry_at = now.checked_add(retry_interval).unwrap_or(deadline);
            sleep_until(retry_at.min(deadline)).await;
        }
    }

    pub(crate) async fn discover(
        &self,
        startup_deadline: Instant,
    ) -> Result<(pb::ModelInfo, pb::ServerInfo), DynamoError> {
        let mut client = self.control_client();
        let model = timeout_at(
            startup_deadline,
            client.get_model_info(pb::GetModelInfoRequest {}),
        )
        .await
        .map_err(|_| {
            dynamo_backend_common::error::connection_timeout(
                "GetModelInfo exceeded the total vLLM startup deadline",
            )
        })?
        .map(tonic::Response::into_inner)
        .map_err(|status| status_to_dynamo("GetModelInfo", status))?;
        let server = timeout_at(
            startup_deadline,
            client.get_server_info(pb::GetServerInfoRequest {}),
        )
        .await
        .map_err(|_| {
            dynamo_backend_common::error::connection_timeout(
                "GetServerInfo exceeded the total vLLM startup deadline",
            )
        })?
        .map(tonic::Response::into_inner)
        .map_err(|status| status_to_dynamo("GetServerInfo", status))?;
        Ok((model, server))
    }

    pub(crate) async fn generate_stream(
        &self,
        request: pb::GenerateRequest,
        data_parallel_rank: Option<u32>,
    ) -> Result<tonic::Streaming<pb::GenerateResponse>, DynamoError> {
        let mut request = tonic::Request::new(request);
        if let Some(rank) = data_parallel_rank {
            request
                .metadata_mut()
                .insert(DATA_PARALLEL_RANK_METADATA_KEY, MetadataValue::from(rank));
        }
        // `InferenceClient::generate_stream`, with the prompt's token ids written in one pass.
        generate_stream::<TokenIdsPrompt, _>(
            self.pool.next_channel(),
            request,
            "/vllm.Inference/GenerateStream",
        )
        .await
        .map(tonic::Response::into_inner)
        .map_err(|status| stream_status_to_dynamo("GenerateStream", status))
    }

    pub(crate) async fn kv_event_sources(&self) -> Result<Vec<pb::KvEventSource>, DynamoError> {
        let mut client = pb::control_client::ControlClient::new(self.pool.next_channel())
            .max_encoding_message_size(DEFAULT_MAX_GRPC_MESSAGE_SIZE)
            .max_decoding_message_size(DEFAULT_MAX_GRPC_MESSAGE_SIZE);
        client
            .get_kv_event_sources(pb::GetKvEventSourcesRequest {})
            .await
            .map(tonic::Response::into_inner)
            .map(|response| response.sources)
            .map_err(|status| status_to_dynamo("GetKvEventSources", status))
    }

    /// Abort by caller request ID. vLLM's GenerateStream producer does not
    /// watch for a closed client stream, so dropping the stream alone leaves a
    /// queued request in the engine until a slot frees up.
    pub(crate) async fn abort(&self, request_id: String) -> Result<(), DynamoError> {
        let mut client = self.control_client();
        tokio::time::timeout(
            ABORT_RPC_DEADLINE,
            client.abort(pb::AbortRequest {
                request_ids: vec![request_id],
            }),
        )
        .await
        .map_err(|_| {
            dynamo_backend_common::error::connection_timeout(format!(
                "Abort did not respond within {ABORT_RPC_DEADLINE:?}"
            ))
        })?
        .map(|_| ())
        .map_err(|status| status_to_dynamo("Abort", status))
    }

    pub(crate) async fn load_lora(
        &self,
        lora_name: String,
        source_path: String,
    ) -> Result<pb::LoadLoraResponse, LoraRpcError> {
        let mut client = self.control_client();
        lora_rpc(
            "LoadLora",
            client.load_lora(pb::LoadLoraRequest {
                lora_name,
                source_path,
            }),
        )
        .await
    }

    pub(crate) async fn unload_lora(
        &self,
        lora_name: String,
    ) -> Result<pb::UnloadLoraResponse, LoraRpcError> {
        let mut client = self.control_client();
        lora_rpc(
            "UnloadLora",
            client.unload_lora(pb::UnloadLoraRequest { lora_name }),
        )
        .await
    }

    pub(crate) async fn list_loras(&self) -> Result<Vec<pb::LoraAdapter>, LoraRpcError> {
        let mut client = self.control_client();
        lora_rpc("ListLoras", client.list_loras(pb::ListLorasRequest {}))
            .await
            .map(|response| response.adapters)
    }
}

pub(crate) fn protocol_error(message: impl Into<String>) -> DynamoError {
    dynamo_backend_common::transport::protocol_error("vLLM", message)
}

/// Follows vLLM's overall gRPC health (`""`) until vLLM stops serving, and
/// returns why. vLLM changes it only on engine failure or shutdown, never while
/// paused or asleep.
pub(crate) async fn watch_health(channel: Channel, open_timeout: Duration) -> String {
    let request = HealthCheckRequest {
        service: String::new(),
    };
    let mut stream =
        match tokio::time::timeout(open_timeout, HealthClient::new(channel).watch(request)).await {
            Ok(Ok(response)) => response.into_inner(),
            Ok(Err(status)) => return format!("health watch failed: {status}"),
            Err(_) => return format!("health watch did not open in {open_timeout:?}"),
        };
    loop {
        match stream.message().await {
            Ok(Some(response)) => {
                let status =
                    ServingStatus::try_from(response.status).unwrap_or(ServingStatus::Unknown);
                if status != ServingStatus::Serving {
                    return format!("health reported {}", status.as_str_name());
                }
            }
            Ok(None) => return "health stream ended".to_string(),
            Err(status) => return format!("health stream failed: {status}"),
        }
    }
}

// Bound how long a stalled RPC can hold the lifecycle lock.
pub(crate) const LORA_RPC_DEADLINE: Duration = Duration::from_secs(60);

const ABORT_RPC_DEADLINE: Duration = Duration::from_secs(30);

#[derive(Debug, Clone)]
pub(crate) struct LoraRpcError {
    pub(crate) rpc: &'static str,
    pub(crate) code: tonic::Code,
    pub(crate) message: String,
}

impl LoraRpcError {
    // Other errors may follow a committed mutation; reconcile them with ListLoras.
    pub(crate) fn is_definitive(&self) -> bool {
        matches!(
            self.code,
            tonic::Code::InvalidArgument
                | tonic::Code::AlreadyExists
                | tonic::Code::NotFound
                | tonic::Code::FailedPrecondition
        )
    }

    pub(crate) fn into_dynamo(self) -> DynamoError {
        if self.code == tonic::Code::Internal
            && crate::lora::is_incompatible_lora_message(&self.message)
        {
            return DynamoError::builder()
                .class(dynamo_error::ErrorClass::InvalidRequest)
                .message(format!("{}: {} ({:?})", self.rpc, self.message, self.code))
                .public_message(dynamo_runtime::system_status_server::INVALID_LORA_ADAPTER)
                .build();
        }
        status_to_dynamo(self.rpc, tonic::Status::new(self.code, self.message))
    }
}

impl std::fmt::Display for LoraRpcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {} ({:?})", self.rpc, self.message, self.code)
    }
}

async fn lora_rpc<T>(
    rpc: &'static str,
    call: impl Future<Output = Result<tonic::Response<T>, tonic::Status>>,
) -> Result<T, LoraRpcError> {
    match tokio::time::timeout(LORA_RPC_DEADLINE, call).await {
        Ok(Ok(response)) => Ok(response.into_inner()),
        Ok(Err(status)) => Err(LoraRpcError {
            rpc,
            code: status.code(),
            message: status.message().to_string(),
        }),
        Err(_) => Err(LoraRpcError {
            rpc,
            code: tonic::Code::DeadlineExceeded,
            message: format!("{rpc} exceeded the {LORA_RPC_DEADLINE:?} lifecycle deadline"),
        }),
    }
}

#[cfg(test)]
mod lora_rpc_error_tests {
    use dynamo_error::ErrorClass;
    use dynamo_runtime::system_status_server::INVALID_LORA_ADAPTER;

    use super::{LoraRpcError, tonic};

    fn error(code: tonic::Code, message: &str) -> LoraRpcError {
        LoraRpcError {
            rpc: "LoadLora",
            code,
            message: message.to_string(),
        }
    }

    #[test]
    fn incompatible_adapter_from_engine_is_a_client_error() {
        let error = error(
            tonic::Code::Internal,
            "failed to load LoRA adapter `adapterA`: Call to add_lora method failed: \
             While loading LoRA, expected target modules in {'in_proj_qkv'} but received \
             ['linear_attn.in_proj_k']",
        )
        .into_dynamo();

        assert_eq!(error.class(), ErrorClass::InvalidRequest);
        assert_eq!(error.public_message(), Some(INVALID_LORA_ADAPTER));
        assert!(error.message().contains("expected target modules in"));
    }

    #[test]
    fn other_engine_failures_stay_internal() {
        let error = error(
            tonic::Code::Internal,
            "failed to load LoRA adapter `adapterA`: No free lora slots",
        )
        .into_dynamo();

        assert_eq!(error.class(), ErrorClass::Internal);
        assert_eq!(error.public_message(), None);
    }

    #[test]
    fn adapter_messages_only_reclassify_internal_failures() {
        let error = error(
            tonic::Code::InvalidArgument,
            "LoRA rank 64 is greater than max_lora_rank 16.",
        )
        .into_dynamo();

        assert_eq!(error.class(), ErrorClass::InvalidRequest);
        assert_eq!(error.public_message(), None);
    }
}
