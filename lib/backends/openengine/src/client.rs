// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::time::Duration;

use dynamo_backend_common::{
    DynamoError,
    transport::{
        GrpcEndpoint, GrpcTransportConfig,
        v14::{GrpcChannelPool, PromptField, status_to_dynamo},
    },
};
use tonic_v14::{Request, Response, Status, Streaming, transport::Channel};

use crate::proto as pb;

#[derive(Clone)]
pub struct Client(Arc<GrpcChannelPool>);

impl Client {
    pub async fn connect(
        peer: &str,
        endpoint: &GrpcEndpoint,
        transport: GrpcTransportConfig,
    ) -> Result<Self, DynamoError> {
        let pool = GrpcChannelPool::connect(peer, endpoint, transport, false).await?;
        Ok(Self(Arc::new(pool)))
    }

    pub fn channel(&self) -> Channel {
        self.0.next_channel()
    }

    pub fn connection_count(&self) -> usize {
        self.0.len()
    }

    pub fn max_message_size(&self) -> usize {
        self.0.max_message_size()
    }

    pub fn check_request_size(&self, request: &impl prost_v14::Message) -> Result<(), DynamoError> {
        self.0.check_request_size(request)
    }

    pub fn control(&self) -> pb::control_client::ControlClient<Channel> {
        pb::control_client::ControlClient::new(self.channel())
            .max_decoding_message_size(self.max_message_size())
            .max_encoding_message_size(self.max_message_size())
    }

    pub async fn server_info(&self) -> Result<pb::ServerInfo, Status> {
        self.control()
            .get_server_info(pb::GetServerInfoRequest {})
            .await
            .map(Response::into_inner)
    }

    pub async fn model_info(&self, model: String) -> Result<pb::ModelInfo, Status> {
        self.control()
            .get_model_info(pb::GetModelInfoRequest { model })
            .await
            .map(Response::into_inner)
    }

    pub async fn load(&self, include_per_rank: bool) -> Result<pb::LoadInfo, Status> {
        self.control()
            .get_load(pb::GetLoadRequest { include_per_rank })
            .await
            .map(Response::into_inner)
    }

    pub async fn abort(
        &self,
        target: pb::abort_request::Target,
    ) -> Result<pb::AbortResponse, Status> {
        self.control()
            .abort(pb::AbortRequest {
                target: Some(target),
            })
            .await
            .map(Response::into_inner)
    }

    pub async fn abort_checked(
        &self,
        target: pb::abort_request::Target,
        timeout: Duration,
        unexpected_status: impl FnOnce(pb::AbortResponse) -> DynamoError,
    ) -> Result<(), DynamoError> {
        let response = tokio::time::timeout(timeout, self.abort(target))
            .await
            .map_err(|_| {
                dynamo_backend_common::error::connection_timeout(format!(
                    "Abort did not respond within {timeout:?}"
                ))
            })?
            .map_err(|status| status_to_dynamo("Abort", status))?;
        match pb::AbortStatus::try_from(response.status) {
            Ok(pb::AbortStatus::Aborted | pb::AbortStatus::AlreadyFinished) => Ok(()),
            _ => Err(unexpected_status(response)),
        }
    }

    pub async fn kv_event_sources(&self) -> Result<Vec<pb::KvEventSource>, Status> {
        self.control()
            .get_kv_event_sources(pb::GetKvEventSourcesRequest::default())
            .await
            .map(|response| response.into_inner().sources)
    }

    pub async fn health(&self) -> Result<pb::HealthResponse, Status> {
        self.control()
            .health(pb::HealthRequest::default())
            .await
            .map(Response::into_inner)
    }

    pub async fn subscribe_kv_events(
        &self,
        request: pb::SubscribeKvEventsRequest,
    ) -> Result<Streaming<pb::SubscribeKvEventsResponse>, Status> {
        self.control()
            .subscribe_kv_events(request)
            .await
            .map(Response::into_inner)
    }

    pub async fn generate(
        &self,
        request: Request<pb::GenerateRequest>,
    ) -> Result<Streaming<pb::GenerateResponse>, Status> {
        generate_stream(self.channel(), request, self.max_message_size())
            .await
            .map(Response::into_inner)
    }
}

pub async fn generate_stream(
    channel: Channel,
    request: Request<pb::GenerateRequest>,
    max_message_size: usize,
) -> Result<Response<Streaming<pb::GenerateResponse>>, Status> {
    dynamo_backend_common::transport::v14::generate_stream::<TokenIdsPrompt, _>(
        channel,
        request,
        "/openengine.v1.Inference/Generate",
        max_message_size,
    )
    .await
}

#[doc(hidden)]
pub struct TokenIdsPrompt;

impl PromptField for TokenIdsPrompt {
    type Request = pb::GenerateRequest;
    type Id = u32;
    const PATH: &'static [u32] = &[4, 1];

    fn take_ids(request: &mut pb::GenerateRequest) -> Option<Vec<u32>> {
        match request.input.take() {
            Some(pb::generate_request::Input::TokenIds(token_ids)) => Some(token_ids.ids),
            other => {
                request.input = other;
                None
            }
        }
    }
}
