// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Mocker-backed implementation of Triton's KServe v2 gRPC API.

use async_trait::async_trait;
use dynamo_llm::grpc::service::kserve::inference;
use dynamo_llm::grpc::service::kserve::inference::grpc_inference_service_server::{
    GrpcInferenceService, GrpcInferenceServiceServer,
};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::{Request, Response, Status};

/// Returns one canned `ModelInfer` response; unused RPCs stay `unimplemented`.
pub struct MockTriton {
    response: inference::ModelInferResponse,
}

impl MockTriton {
    pub fn new(response: inference::ModelInferResponse) -> Self {
        Self { response }
    }
}

#[async_trait]
impl GrpcInferenceService for MockTriton {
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
        Ok(Response::new(self.response.clone()))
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

/// Spawn a mocker on a free local port; drop the returned sender to shut it down.
pub async fn serve_mock(response: inference::ModelInferResponse) -> (String, oneshot::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let (stop_tx, stop_rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(GrpcInferenceServiceServer::new(MockTriton::new(response)))
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async move {
                let _ = stop_rx.await;
            })
            .await
            .unwrap();
    });
    (endpoint, stop_tx)
}
