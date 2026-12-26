// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Minimal KServe v2 gRPC mocker for the Triton sidecar tests, meant to grow into a fuller Triton mocker.

use std::sync::Arc;

use async_trait::async_trait;
use dynamo_llm::grpc::service::kserve::inference;
use dynamo_llm::grpc::service::kserve::inference::grpc_inference_service_server::GrpcInferenceService;
use tonic::{Request, Response, Status};

/// Fixed responses the service hands back; grow as more behaviors are mocked.
#[derive(Debug, Default, Clone)]
pub struct TritonMockerConfig {
    pub model_infer_response: inference::ModelInferResponse,
}

/// Tonic service that serves `TritonMockerConfig` over KServe v2 gRPC.
#[derive(Clone)]
pub struct TritonMockerService {
    config: Arc<TritonMockerConfig>,
}

impl TritonMockerService {
    pub fn new(config: TritonMockerConfig) -> Self {
        Self {
            config: Arc::new(config),
        }
    }
}

#[async_trait]
impl GrpcInferenceService for TritonMockerService {
    async fn server_live(
        &self,
        _r: Request<inference::ServerLiveRequest>,
    ) -> Result<Response<inference::ServerLiveResponse>, Status> {
        Ok(Response::new(inference::ServerLiveResponse { live: true }))
    }
    async fn server_ready(
        &self,
        _r: Request<inference::ServerReadyRequest>,
    ) -> Result<Response<inference::ServerReadyResponse>, Status> {
        Ok(Response::new(inference::ServerReadyResponse {
            ready: true,
        }))
    }
    async fn model_ready(
        &self,
        _r: Request<inference::ModelReadyRequest>,
    ) -> Result<Response<inference::ModelReadyResponse>, Status> {
        Ok(Response::new(inference::ModelReadyResponse { ready: true }))
    }
    async fn model_infer(
        &self,
        _r: Request<inference::ModelInferRequest>,
    ) -> Result<Response<inference::ModelInferResponse>, Status> {
        Ok(Response::new(self.config.model_infer_response.clone()))
    }
    async fn model_metadata(
        &self,
        _r: Request<inference::ModelMetadataRequest>,
    ) -> Result<Response<inference::ModelMetadataResponse>, Status> {
        Err(Status::unimplemented("model_metadata"))
    }
    type ModelStreamInferStream =
        futures::stream::BoxStream<'static, Result<inference::ModelStreamInferResponse, Status>>;
    async fn model_stream_infer(
        &self,
        _r: Request<tonic::Streaming<inference::ModelInferRequest>>,
    ) -> Result<Response<Self::ModelStreamInferStream>, Status> {
        Err(Status::unimplemented("model_stream_infer"))
    }
    async fn model_config(
        &self,
        _r: Request<inference::ModelConfigRequest>,
    ) -> Result<Response<inference::ModelConfigResponse>, Status> {
        Err(Status::unimplemented("model_config"))
    }
    async fn repository_index(
        &self,
        _r: Request<inference::RepositoryIndexRequest>,
    ) -> Result<Response<inference::RepositoryIndexResponse>, Status> {
        Err(Status::unimplemented("repository_index"))
    }
}
