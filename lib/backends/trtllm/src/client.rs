// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Thin client for TensorRT-LLM's OpenEngine gRPC services (`openengine.v1`).

use prost_types_v14 as prost_types;
use tonic_health_v14 as tonic_health;
use tonic_v14 as tonic;

use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::Arc;
use std::time::Duration;

use hmac::{Hmac, Mac};
use sha2::Sha256;
use tokio::time::{Instant, sleep_until, timeout_at};

use dynamo_backend_common::error::connection_timeout;
use dynamo_backend_common::transport::v14::{GrpcChannelPool, is_broken_stream};
use dynamo_backend_common::transport::{
    DEFAULT_MAX_GRPC_MESSAGE_SIZE, GrpcEndpoint, GrpcTransportConfig,
};
use dynamo_backend_common::{BackendError, DynamoError, ErrorType, UpstreamError};
use tonic::transport::Channel;
use tonic_health::pb::health_check_response::ServingStatus;
use tonic_health::pb::{HealthCheckRequest, health_client::HealthClient};

pub(crate) use dynamo_backend_common::error::{
    engine_shutdown, invalid_argument, stream_incomplete,
};
pub(crate) use dynamo_backend_common::transport::cancelled;
pub(crate) use dynamo_backend_common::transport::v14::{status_to_dynamo, stream_status_to_dynamo};

use crate::convert::TokenIdsPrompt;
use crate::proto as pb;
use crate::proto::control_client::ControlClient;
use crate::proto::encoder_client::EncoderClient;

/// Deadline for the one-shot `Control.Abort`, so a connected-but-unresponsive
/// server cannot hang cancellation. Startup is bounded by the operator's
/// `--grpc-startup-deadline-secs` instead.
const RPC_TIMEOUT: Duration = Duration::from_secs(30);
const LOAD_RPC_TIMEOUT: Duration = Duration::from_secs(2);
const ENCODER_RELEASE_TIMEOUT: Duration = Duration::from_secs(2);
const ENCODER_RELEASE_RETRY_DELAY: Duration = Duration::from_millis(50);

/// Open a `Generate` stream on `channel`: `InferenceClient::generate`, with the prompt's token
/// ids written in one pass.
pub async fn generate_stream(
    channel: Channel,
    request: tonic::Request<pb::GenerateRequest>,
) -> Result<tonic::Response<tonic::Streaming<pb::GenerateResponse>>, tonic::Status> {
    dynamo_backend_common::transport::v14::generate_stream::<TokenIdsPrompt, _>(
        channel,
        request,
        "/openengine.v1.Inference/Generate",
    )
    .await
}

/// Media modalities confirmed by both OpenEngine capability signals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SupportedMedia {
    pub(crate) image: bool,
    pub(crate) video: bool,
    pub(crate) audio: bool,
}

/// Input forms explicitly advertised by `Control.GetModelInfo`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SupportedInputs {
    pub(crate) text: bool,
    pub(crate) token_ids: bool,
}

impl SupportedMedia {
    pub(crate) fn contains(self, modality: &str) -> bool {
        match modality {
            "image" => self.image,
            "video" => self.video,
            "audio" => self.audio,
            _ => false,
        }
    }
}

/// Startup metadata from `--context-length` and `Control.GetModelInfo`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ModelLimits {
    /// Maximum input + output tokens; backs both the registered context window
    /// and the default `max_tokens`. Absent when neither source supplied one,
    /// which leaves requests that omit `max_tokens` to be rejected.
    pub(crate) context_length: Option<u32>,
    /// Engine window before any operator override; media expansion uses this window.
    pub(crate) engine_context_length: Option<u32>,
    /// Cap on generated tokens, when the engine reports one. A context window
    /// alone can imply a larger budget than the engine will accept.
    pub(crate) max_output_tokens: Option<u32>,
    /// `None` preserves token-ID behavior for older servers that omit both
    /// optional input-capability fields.
    pub(crate) supported_inputs: Option<SupportedInputs>,
    /// Positively advertised media accepted by the sidecar.
    pub(crate) supported_media: Option<SupportedMedia>,
    pub(crate) supports_image_routing: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct ModelInfo {
    pub(crate) limits: ModelLimits,
    pub(crate) served_model_name: String,
    /// A complete advertisement also establishes which media are unsupported.
    pub(crate) has_complete_media_capability: bool,
}

pub(crate) fn has_image_routing_v1(info: &pb::ModelInfo) -> bool {
    info.extra.as_ref().is_some_and(|extra| {
        matches!(
            extra.fields.get("trtllm_image_routing_version").and_then(|value| value.kind.as_ref()),
            Some(prost_types::value::Kind::NumberValue(version)) if *version == 1.0
        )
    })
}

const TARGET_DP_RANK_METADATA_KEY: &str = "openengine-target-dp-rank";

#[derive(Clone)]
pub(crate) struct TrtllmClient {
    pool: Arc<GrpcChannelPool>,
}

impl TrtllmClient {
    pub(crate) async fn connect(
        endpoint: &GrpcEndpoint,
        transport: GrpcTransportConfig,
    ) -> Result<Self, DynamoError> {
        // Both async sidecar bootstrap and deferred LLMEngine::start run after
        // logging initialization. See GrpcChannelPool::connect's bootstrap flag.
        let pool = GrpcChannelPool::connect("TensorRT-LLM", endpoint, transport, false).await?;
        Ok(Self {
            pool: Arc::new(pool),
        })
    }

    pub(crate) fn connection_count(&self) -> usize {
        self.pool.len()
    }

    pub(crate) fn health_channel(&self) -> Channel {
        self.pool.next_channel()
    }

    fn encoder(&self) -> EncoderClient<Channel> {
        EncoderClient::new(self.pool.next_channel())
            // Leave room for the request ID and protobuf envelope, not image payloads.
            .max_decoding_message_size(crate::encoder_handoff::MAX_ENCODER_HANDOFF_BYTES * 2)
            .max_encoding_message_size(DEFAULT_MAX_GRPC_MESSAGE_SIZE)
    }

    fn control(&self) -> ControlClient<Channel> {
        ControlClient::new(self.pool.next_channel())
            .max_decoding_message_size(DEFAULT_MAX_GRPC_MESSAGE_SIZE)
            .max_encoding_message_size(DEFAULT_MAX_GRPC_MESSAGE_SIZE)
    }

    pub(crate) async fn generate(
        &self,
        request: pb::GenerateRequest,
        target_dp_rank: Option<u32>,
        parent_affinity: Option<(&str, &str)>,
    ) -> Result<tonic::Streaming<pb::GenerateResponse>, DynamoError> {
        let mut rpc = tonic::Request::new(request);
        if let Some(rank) = target_dp_rank {
            rpc.metadata_mut().insert(
                TARGET_DP_RANK_METADATA_KEY,
                tonic::metadata::MetadataValue::from(rank),
            );
        }
        if let Some((parent_id, key)) = parent_affinity {
            let conversation_id = rpc
                .get_ref()
                .extra
                .as_ref()
                .and_then(|extra| extra.fields.get("conversation_id"))
                .and_then(|value| value.kind.as_ref())
                .and_then(|kind| match kind {
                    prost_types::value::Kind::StringValue(id) => Some(id.as_str()),
                    _ => None,
                })
                .ok_or_else(|| {
                    invalid_argument("subagent affinity requires a child conversation ID")
                })?;
            let payload = BTreeMap::from([
                ("purpose", "x-trtllm-subagent-affinity-id"),
                ("model", rpc.get_ref().model.as_str()),
                ("request_id", rpc.get_ref().request_id.as_str()),
                ("conversation_id", conversation_id),
                ("subagent_affinity_id", parent_id),
                ("request_type", "context_only"),
            ]);
            let encoded = serde_json::to_vec(&payload)
                .map_err(|error| invalid_argument(format!("invalid affinity payload: {error}")))?;
            let mut mac = Hmac::<Sha256>::new_from_slice(key.as_bytes())
                .map_err(|error| invalid_argument(format!("invalid affinity key: {error}")))?;
            mac.update(&encoded);
            let digest = mac.finalize().into_bytes();
            let mut signature = String::with_capacity(71);
            signature.push_str("sha256=");
            for byte in digest {
                write!(&mut signature, "{byte:02x}").expect("writing to a String cannot fail");
            }
            rpc.metadata_mut().insert(
                "x-trtllm-subagent-affinity-id",
                parent_id
                    .parse()
                    .map_err(|_| invalid_argument("invalid parent affinity ID"))?,
            );
            rpc.metadata_mut().insert(
                "x-trtllm-subagent-affinity-auth",
                signature
                    .parse()
                    .map_err(|_| invalid_argument("invalid affinity signature"))?,
            );
        }
        generate_stream(self.pool.next_channel(), rpc)
            .await
            .map(tonic::Response::into_inner)
            .map_err(|status| stream_status_to_dynamo("Generate", status))
    }

    pub(crate) async fn supports_subagent_affinity(&self) -> Result<bool, DynamoError> {
        let info = tokio::time::timeout(
            RPC_TIMEOUT,
            self.control().get_server_info(pb::GetServerInfoRequest {}),
        )
        .await
        .map_err(|_| connection_timeout("GetServerInfo timed out"))?
        .map_err(|status| status_to_dynamo("GetServerInfo", status))?
        .into_inner();
        Ok(info
            .extra
            .as_ref()
            .and_then(|extra| extra.fields.get("trtllm_supports_subagent_affinity"))
            .and_then(|value| value.kind.as_ref())
            .is_some_and(|kind| matches!(kind, prost_types::value::Kind::BoolValue(true))))
    }

    /// Reads the server's advertised limits, keeping positive values.
    ///
    /// An engine started without `--max_seq_len` leaves `max_context_length`
    /// unset rather than substituting its `max_input_len` default (measured
    /// against TensorRT-LLM main at 8bbaf66bd5), so `None` here means "the
    /// server did not say", and `--context-length` supplies it instead.
    async fn get_model_info(&self, model: &str) -> Result<ModelInfo, tonic::Status> {
        let info = self
            .control()
            .get_model_info(pb::GetModelInfoRequest {
                model: model.to_string(),
            })
            .await?
            .into_inner();
        let supported_inputs =
            if info.supports_text_input.is_none() && info.supports_token_ids_input.is_none() {
                None
            } else {
                Some(SupportedInputs {
                    text: info.supports_text_input == Some(true),
                    token_ids: info.supports_token_ids_input == Some(true),
                })
            };
        use prost_types::value::Kind;
        let advertised = info
            .extra
            .as_ref()
            .and_then(|extra| extra.fields.get("trtllm_supported_modalities"))
            .and_then(|value| value.kind.as_ref());
        let (supported_media, has_complete_media_capability) =
            match (info.supports_multimodal, advertised) {
                (Some(false), _) => (SupportedMedia::default(), true),
                (Some(true), Some(Kind::ListValue(modalities))) => {
                    let mut media = SupportedMedia::default();
                    let mut complete = !modalities.values.is_empty();
                    for value in &modalities.values {
                        let modality = match &value.kind {
                            Some(Kind::StringValue(modality)) => modality.as_str(),
                            _ => "",
                        };
                        match modality {
                            "image" => media.image = true,
                            "video" => media.video = true,
                            "audio" => media.audio = true,
                            _ => complete = false,
                        }
                    }
                    (media, complete)
                }
                _ => (SupportedMedia::default(), false),
            };
        Ok(ModelInfo {
            limits: ModelLimits {
                context_length: info.max_context_length.filter(|len| *len > 0),
                engine_context_length: info.max_context_length.filter(|len| *len > 0),
                max_output_tokens: info.max_output_tokens.filter(|cap| *cap > 0),
                supported_inputs,
                supported_media: Some(supported_media),
                supports_image_routing: supported_media.image && has_image_routing_v1(&info),
            },
            served_model_name: info.served_model_name,
            has_complete_media_capability,
        })
    }

    pub(crate) async fn server_info(&self) -> Result<Option<pb::ServerInfo>, DynamoError> {
        let response = tokio::time::timeout(
            RPC_TIMEOUT,
            self.control().get_server_info(pb::GetServerInfoRequest {}),
        )
        .await
        .map_err(|_| {
            connection_timeout(format!(
                "GetServerInfo did not respond within {RPC_TIMEOUT:?}"
            ))
        })?;
        match response {
            Ok(response) => Ok(Some(response.into_inner())),
            Err(status) if status.code() == tonic::Code::Unimplemented => Ok(None),
            Err(status) => Err(metadata_status_to_dynamo("GetServerInfo", status)),
        }
    }

    pub(crate) async fn kv_event_sources(&self) -> Result<Vec<pb::KvEventSource>, DynamoError> {
        let response = tokio::time::timeout(
            RPC_TIMEOUT,
            self.control()
                .get_kv_event_sources(pb::GetKvEventSourcesRequest {
                    data_parallel_ranks: Vec::new(),
                }),
        )
        .await
        .map_err(|_| {
            connection_timeout(format!(
                "GetKvEventSources did not respond within {RPC_TIMEOUT:?}"
            ))
        })?
        .map(tonic::Response::into_inner);
        match response {
            Ok(response) => Ok(response.sources),
            Err(status) if status.code() == tonic::Code::Unimplemented => Ok(Vec::new()),
            Err(status) => Err(metadata_status_to_dynamo("GetKvEventSources", status)),
        }
    }

    pub(crate) async fn get_load(
        &self,
        include_per_rank: bool,
    ) -> Result<pb::LoadInfo, DynamoError> {
        let response = tokio::time::timeout(
            LOAD_RPC_TIMEOUT,
            self.control()
                .get_load(pb::GetLoadRequest { include_per_rank }),
        )
        .await
        .map_err(|_| {
            connection_timeout(format!(
                "GetLoad did not respond within {LOAD_RPC_TIMEOUT:?}"
            ))
        })?
        .map(tonic::Response::into_inner);
        match response {
            Ok(response) => Ok(response),
            Err(status) if status.code() == tonic::Code::Unimplemented => {
                Ok(pb::LoadInfo::default())
            }
            Err(status) => Err(status_to_dynamo("GetLoad", status)),
        }
    }

    /// Transient RPC failures are retried; unsupported Control, invalid model
    /// identity and other terminal errors fail without registering a worker.
    pub(crate) async fn wait_for_model_info(
        &self,
        model: &str,
        configured_context_length: Option<u32>,
        deadline: Instant,
        retry_interval: Duration,
    ) -> Result<ModelInfo, DynamoError> {
        let mut last = "it never answered".to_string();
        loop {
            match timeout_at(deadline, self.get_model_info(model)).await {
                Ok(Ok(mut info)) => {
                    if info.served_model_name.trim().is_empty() {
                        return Err(protocol_error(
                            "GetModelInfo returned an empty served_model_name; configure the engine's served model name",
                        ));
                    }
                    if let Some(configured) = configured_context_length {
                        if let Some(reported) = info.limits.context_length
                            && reported != configured
                        {
                            tracing::warn!(
                                configured_context_length = configured,
                                engine_context_length = reported,
                                "--context-length disagrees with the engine; using the configured value"
                            );
                        }
                        info.limits.context_length = Some(configured);
                    }
                    if info.limits.context_length.is_none() {
                        return Err(protocol_error(format!(
                            "TensorRT-LLM answered GetModelInfo for {model} with no max_context_length. Start the engine with --max_seq_len, or give the sidecar --context-length."
                        )));
                    }
                    return Ok(info);
                }
                Ok(Err(status)) if is_terminal_discovery_error(&status) => {
                    return Err(status_to_dynamo("GetModelInfo", status));
                }
                Ok(Err(status)) => last = format!("{}: {}", status.code(), status.message()),
                Err(_) => break,
            }
            let next_attempt = Instant::now() + retry_interval;
            if next_attempt >= deadline {
                break;
            }
            tracing::info!(model, reason = %last, "waiting for TensorRT-LLM GetModelInfo");
            sleep_until(next_attempt).await;
        }
        Err(connection_timeout(format!(
            "TensorRT-LLM did not resolve GetModelInfo before the gRPC startup deadline ({last}). Raise --grpc-startup-deadline-secs if the engine is still starting."
        )))
    }

    pub(crate) async fn abort(&self, request_id: String) -> Result<(), DynamoError> {
        self.abort_target(pb::abort_request::Target::RequestId(request_id))
            .await
    }

    pub(crate) async fn encode(
        &self,
        request: pb::EncodeRequest,
    ) -> Result<pb::EncodeResponse, DynamoError> {
        self.encoder()
            .encode(request)
            .await
            .map(tonic::Response::into_inner)
            .map_err(|status| stream_status_to_dynamo("Encode", status))
    }

    pub(crate) async fn release_encoder_handoff(
        &self,
        handoff: pb::EncodedMediaRef,
    ) -> Result<(), DynamoError> {
        let deadline = Instant::now() + ENCODER_RELEASE_TIMEOUT;
        let mut attempt = 0;
        loop {
            let response = timeout_at(
                deadline,
                self.encoder()
                    .release_encoded_media(pb::ReleaseEncodedMediaRequest {
                        encoded_media: Some(handoff.clone()),
                    }),
            )
            .await
            .map_err(|_| connection_timeout("ReleaseEncodedMedia timed out"))?;
            match response {
                Ok(_) => return Ok(()),
                Err(status)
                    if attempt < 2
                        && (matches!(
                            status.code(),
                            tonic::Code::Unavailable | tonic::Code::DeadlineExceeded
                        ) || is_broken_stream(&status)) =>
                {
                    attempt += 1;
                    sleep_until((Instant::now() + ENCODER_RELEASE_RETRY_DELAY).min(deadline)).await;
                }
                Err(status) => return Err(stream_status_to_dynamo("ReleaseEncodedMedia", status)),
            }
        }
    }

    async fn abort_target(&self, target: pb::abort_request::Target) -> Result<(), DynamoError> {
        let response = tokio::time::timeout(
            RPC_TIMEOUT,
            self.control().abort(pb::AbortRequest {
                target: Some(target),
            }),
        )
        .await
        .map_err(|_| connection_timeout(format!("Abort did not respond within {RPC_TIMEOUT:?}")))?
        .map(tonic::Response::into_inner)
        .map_err(|status| status_to_dynamo("Abort", status))?;
        // A request already gone (finished/never seen) is not an error; only an
        // unspecified status is protocol drift.
        match pb::AbortStatus::try_from(response.status) {
            Ok(pb::AbortStatus::Aborted) | Ok(pb::AbortStatus::AlreadyFinished) => Ok(()),
            _ => {
                let mut error = protocol_error(format!(
                    "TensorRT-LLM returned an unexpected abort status: {}",
                    response.message
                ));
                error.upstream_error = Some(Box::new(
                    UpstreamError::new(response.message)
                        .error_type("openengine.v1.AbortResponse")
                        .code(response.status.to_string()),
                ));
                Err(error)
            }
        }
    }
}

// Metadata backpressure is recoverable within the monitor's bounded recovery
// window. Keep this classification local: inference RPC retry policy is separate.
fn metadata_status_to_dynamo(rpc: &str, status: tonic::Status) -> DynamoError {
    if status.code() == tonic::Code::ResourceExhausted {
        let mut upstream = UpstreamError::new(status.message())
            .error_type("grpc.Status")
            .code(format!("{:?}", status.code()));
        if std::error::Error::source(&status).is_some() {
            upstream = upstream.family("transport");
        }
        DynamoError::builder()
            .error_type(ErrorType::WorkerOverloaded)
            .message(format!("{rpc}: {} ({:?})", status.message(), status.code()))
            .upstream_error(upstream)
            .build()
    } else {
        status_to_dynamo(rpc, status)
    }
}

/// These model/configuration/authentication errors cannot recover by waiting.
fn is_terminal_discovery_error(status: &tonic::Status) -> bool {
    matches!(
        status.code(),
        tonic::Code::InvalidArgument
            | tonic::Code::NotFound
            | tonic::Code::Unimplemented
            | tonic::Code::Unauthenticated
            | tonic::Code::PermissionDenied
    )
}

pub(crate) fn protocol_error(message: impl Into<String>) -> DynamoError {
    dynamo_backend_common::transport::protocol_error("TensorRT-LLM", message)
}

/// Follows TensorRT-LLM's `liveness` gRPC health until TensorRT-LLM stops
/// serving, and returns why. Never returns for an engine without `liveness`.
pub(crate) async fn watch_liveness(channel: Channel, open_timeout: Duration) -> String {
    let request = HealthCheckRequest {
        service: "liveness".to_string(),
    };
    let mut stream =
        match tokio::time::timeout(open_timeout, HealthClient::new(channel).watch(request)).await {
            Ok(Ok(response)) => response.into_inner(),
            // Images before NVIDIA/TensorRT-LLM#20437 do not serve `liveness`.
            Ok(Err(status))
                if matches!(
                    status.code(),
                    tonic::Code::NotFound | tonic::Code::Unimplemented
                ) =>
            {
                tracing::warn!(
                    code = ?status.code(),
                    "TensorRT-LLM does not serve gRPC liveness health; not watching it"
                );
                return std::future::pending().await;
            }
            Ok(Err(status)) => return format!("liveness watch failed: {status}"),
            Err(_) => return format!("liveness watch did not open in {open_timeout:?}"),
        };
    loop {
        match stream.message().await {
            Ok(Some(response)) => {
                let status =
                    ServingStatus::try_from(response.status).unwrap_or(ServingStatus::Unknown);
                if status != ServingStatus::Serving {
                    return format!("liveness reported {}", status.as_str_name());
                }
            }
            Ok(None) => return "liveness stream ended".to_string(),
            Err(status) => return format!("liveness stream failed: {status}"),
        }
    }
}

/// A generation failure the engine reported in-band via an `EngineError` event
/// (as opposed to a transport/validation gRPC status).
pub(crate) fn engine_error(message: impl Into<String>) -> DynamoError {
    DynamoError::builder()
        .error_type(ErrorType::Backend(BackendError::Unknown))
        .message(message)
        .build()
}
