// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use async_trait::async_trait;
use dynamo_backend_common::error::invalid_argument;
use dynamo_backend_common::transport::{GrpcEndpoint, GrpcTransportConfig, HttpEndpoint};
use dynamo_backend_common::{DynamoError, EngineConfig, GenerateContext, RawEngine, WorkerConfig};
use dynamo_frontend_protocols::tensor::{NvCreateTensorRequest, TENSOR_MODEL_VERSION_METADATA_KEY};
use dynamo_model_card::tensor_model::TensorModelConfig;
use futures::stream::BoxStream;

use crate::client::TritonClient;
use crate::convert::{from_triton_response, to_triton_request};

/// What [`crate::connect`] needs to find and serve Triton's models.
#[derive(Clone, Debug, Default)]
pub struct TritonEngineOptions {
    /// Triton's KServe v2 gRPC endpoint. At least one of `grpc_endpoint` and `http_endpoint` is required.
    /// When both are set, inference requests alternate between the two protocols, and discovery uses gRPC.
    pub grpc_endpoint: Option<GrpcEndpoint>,
    /// Triton's KServe v2 HTTP/REST endpoint.
    pub http_endpoint: Option<HttpEndpoint>,
    /// Connection settings for both protocols, including how long to wait for Triton to become ready.
    pub transport: GrpcTransportConfig,
    /// Models to serve as KServe tensor models.
    ///
    /// With no `model_names`, `classify_models`, or `embeddings_models`, every READY model in Triton's repository index is served as a tensor model.
    /// Naming a classify or embeddings model without `model_names` serves only the named models.
    pub model_names: Vec<String>,
    /// Models to serve on the frontend's OpenAI `/v1/classify` endpoint. Each must declare exactly one TYPE_STRING input with dims [1] or [-1] and exactly one TYPE_FP32 output.
    pub classify_models: Vec<String>,
    /// Models to serve on the frontend's OpenAI `/v1/embeddings` endpoint, with the same input and output requirements as `classify_models`.
    pub embeddings_models: Vec<String>,
    /// The caller's worker settings, shared by every model's worker.
    /// [`crate::connect`] sets each model's `endpoint`, `model_name`, `served_model_name`, `model_input`, `endpoint_types`, and `metrics_labels`, and turns off KV routing, the local indexer, and disaggregation.
    pub worker: WorkerConfig,
}

impl TritonEngineOptions {
    /// Reject settings this engine cannot serve, before contacting Triton.
    pub fn validate(&self) -> Result<(), DynamoError> {
        self.transport.validate()?;
        if self.grpc_endpoint.is_none() && self.http_endpoint.is_none() {
            return Err(no_endpoint());
        }
        if let Some(model) = self
            .classify_models
            .iter()
            .find(|model| self.embeddings_models.contains(model))
        {
            return Err(invalid_argument(format!(
                "Triton model '{model}' is in both `classify_models` and `embeddings_models` (`--classify` and `--embeddings` on the sidecar); serve it through one"
            )));
        }
        Ok(())
    }

    /// Endpoint `model` is served through.
    pub(crate) fn task(&self, model: &str) -> Task {
        if self.classify_models.iter().any(|name| name == model) {
            Task::Classify
        } else if self.embeddings_models.iter().any(|name| name == model) {
            Task::Embeddings
        } else {
            Task::Tensor
        }
    }

    pub(crate) fn text_models(&self) -> impl Iterator<Item = &String> {
        self.classify_models.iter().chain(&self.embeddings_models)
    }
}

pub(crate) fn no_endpoint() -> DynamoError {
    invalid_argument(
        "at least one of `grpc_endpoint` and `http_endpoint` is required (`--grpc` and `--http` on the sidecar)",
    )
}

/// Endpoint a Triton model is served through.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Task {
    Tensor,
    Classify,
    Embeddings,
}

impl Task {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Task::Tensor => "tensor",
            Task::Classify => "classify",
            Task::Embeddings => "embeddings",
        }
    }
}

pub(crate) struct TritonModelEngine {
    model: String,
    client: TritonClient,
    tensor_model_config: TensorModelConfig,
}

impl TritonModelEngine {
    pub(crate) fn new(
        model: String,
        client: TritonClient,
        tensor_model_config: TensorModelConfig,
    ) -> Self {
        Self {
            model,
            client,
            tensor_model_config,
        }
    }
}

#[async_trait]
impl RawEngine for TritonModelEngine {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        if !self.client.model_ready(&self.model).await? {
            return Err(dynamo_backend_common::error::cannot_connect(format!(
                "Triton model '{}' is not ready",
                self.model
            )));
        }
        Ok(EngineConfig {
            model: self.model.clone(),
            served_model_name: Some(self.model.clone()),
            ..Default::default()
        })
    }

    async fn generate(
        &self,
        request: serde_json::Value,
        ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Result<serde_json::Value, DynamoError>>, DynamoError> {
        let request: NvCreateTensorRequest = serde_json::from_value(request).map_err(|error| {
            dynamo_backend_common::error::invalid_argument(format!(
                "invalid Dynamo tensor request: {error}"
            ))
        })?;
        let model_version = ctx
            .metadata()
            .get(TENSOR_MODEL_VERSION_METADATA_KEY)
            .map(String::as_str);
        // Frontends before version negotiation reject unknown tensor response fields.
        let include_model_version = model_version.is_some();
        let request = to_triton_request(request, &self.model, model_version)?;
        let client = self.client.clone();
        let context = ctx.inner_arc();
        Ok(Box::pin(async_stream::stream! {
            let response = tokio::select! {
                _ = context.stopped() => return,
                _ = context.killed() => return,
                response = client.infer(request) => response,
            };
            match response.and_then(|response| from_triton_response(response, include_model_version)) {
                Ok(response) => match serde_json::to_value(response) {
                    Ok(response) => yield Ok(response),
                    Err(error) => yield Err(dynamo_backend_common::transport::protocol_error(
                        "Triton",
                        format!("could not serialize Triton response: {error}")
                    )),
                },
                Err(error) => yield Err(error),
            }
        }))
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        Ok(())
    }

    fn tensor_model_config(&self) -> Option<TensorModelConfig> {
        Some(self.tensor_model_config.clone())
    }
}

#[cfg(test)]
mod tests {
    use dynamo_backend_common::{BackendError, ErrorType, GenerateContext, RawEngine};
    use dynamo_frontend_protocols::tensor::{
        FlattenTensor, NvCreateTensorRequest, NvCreateTensorResponse,
        TENSOR_MODEL_VERSION_METADATA_KEY, Tensor,
    };
    use dynamo_llm::grpc::service::{kserve::inference, tensor::ExtendedNvCreateTensorResponse};
    use dynamo_model_card::tensor_model::{DataType, TensorMetadata};
    use futures::StreamExt;
    use serde_json::json;

    use super::{Task, TritonEngineOptions, TritonModelEngine};
    use crate::client::TritonClient;
    use crate::http::tests::{Reply, infer_reply, triton};

    fn engine(client: TritonClient) -> TritonModelEngine {
        TritonModelEngine::new("model".to_string(), client, Default::default())
    }

    #[test]
    fn assigns_tasks_per_model() {
        let options = TritonEngineOptions {
            classify_models: vec!["classifier".to_string()],
            embeddings_models: vec!["embedder".to_string(), "other_embedder".to_string()],
            ..Default::default()
        };
        assert_eq!(options.task("classifier"), Task::Classify);
        assert_eq!(options.task("other_embedder"), Task::Embeddings);
        assert_eq!(options.task("tensor_model"), Task::Tensor);
        assert_eq!(
            options.text_models().collect::<Vec<_>>(),
            ["classifier", "embedder", "other_embedder"]
        );
    }

    #[test]
    fn validate_requires_an_endpoint_and_one_task_per_model() {
        let mut options = TritonEngineOptions::default();
        let error = options.validate().unwrap_err();
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(
            error
                .to_string()
                .contains("at least one of `grpc_endpoint` and `http_endpoint`"),
            "{error}"
        );

        options.grpc_endpoint = Some(
            dynamo_backend_common::transport::GrpcEndpoint::parse("localhost:8001", "test")
                .unwrap(),
        );
        options.validate().unwrap();

        options.transport.retry_interval = std::time::Duration::ZERO;
        let error = options.validate().unwrap_err().to_string();
        assert!(error.contains("retry_interval"), "{error}");
        options.transport = dynamo_backend_common::transport::GrpcTransportConfig::default();

        options.classify_models = vec!["a".to_string(), "b".to_string()];
        options.embeddings_models = vec!["b".to_string()];
        let error = options.validate().unwrap_err().to_string();
        assert!(
            error.contains("'b' is in both `classify_models` and `embeddings_models`"),
            "{error}"
        );
    }

    fn request(model: &str) -> serde_json::Value {
        serde_json::to_value(NvCreateTensorRequest {
            id: Some("request-1".to_string()),
            model: model.to_string(),
            tensors: vec![Tensor {
                metadata: TensorMetadata {
                    name: "INPUT0".to_string(),
                    data_type: DataType::Int32,
                    shape: vec![1],
                    parameters: Default::default(),
                },
                data: FlattenTensor::Int32(vec![5]),
            }],
            outputs: Vec::new(),
            parameters: Default::default(),
            nvext: None,
        })
        .unwrap()
    }

    fn context() -> GenerateContext {
        GenerateContext::new(dynamo_backend_common::testing::mock_context(), None)
    }

    #[tokio::test]
    async fn start_requires_a_ready_model() {
        let (client, server) = triton(vec![
            Reply::json("400 Bad Request", json!({"error": "unknown model"})),
            Reply::json("200 OK", json!({})),
        ])
        .await;
        let engine = engine(client);
        let error = engine.start(0).await.unwrap_err().to_string();
        assert!(
            error.contains("Triton model 'model' is not ready"),
            "{error}"
        );

        let config = engine.start(0).await.unwrap();
        assert_eq!(config.model, "model");
        assert_eq!(config.served_model_name.as_deref(), Some("model"));
        assert!(engine.tensor_model_config().is_some());
        server.await.unwrap();
    }

    #[tokio::test]
    async fn generate_rejects_invalid_requests_before_calling_triton() {
        // A client without transports panics if a request reaches Triton.
        let engine = engine(TritonClient::for_tests());
        for (request, expected) in [
            (json!({"model": "model"}), "invalid Dynamo tensor request"),
            (request("other"), "request model 'other' does not match"),
        ] {
            let error = match engine.generate(request, context()).await {
                Ok(_) => panic!("accepted an invalid request"),
                Err(error) => error,
            };
            assert_eq!(
                error.error_type(),
                ErrorType::Backend(BackendError::InvalidArgument)
            );
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    #[tokio::test]
    async fn generate_round_trips_through_triton() {
        let (client, server) = triton(vec![
            infer_reply("OUTPUT0", "INT32", &[1], 9_i32.to_le_bytes().to_vec()),
            Reply::json("400 Bad Request", json!({"error": "unexpected shape"})),
        ])
        .await;
        let engine = engine(client);

        let mut stream = engine.generate(request("model"), context()).await.unwrap();
        let response: NvCreateTensorResponse =
            serde_json::from_value(stream.next().await.unwrap().unwrap()).unwrap();
        assert!(stream.next().await.is_none());
        assert_eq!(response.tensors[0].metadata.name, "OUTPUT0");
        assert_eq!(response.tensors[0].data, FlattenTensor::Int32(vec![9]));

        // A Triton failure is yielded on the stream with its mapped error type.
        let mut stream = engine.generate(request("model"), context()).await.unwrap();
        let error = stream.next().await.unwrap().unwrap_err();
        assert!(stream.next().await.is_none());
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
        assert!(error.to_string().contains("unexpected shape"), "{error}");

        let requests = server.await.unwrap();
        assert_eq!(requests[1].0, "POST /triton/v2/models/model/infer HTTP/1.1");
        let header = String::from_utf8_lossy(&requests[1].1);
        assert!(header.contains(r#""id":"request-1""#), "{header}");
        assert!(requests[1].1.ends_with(&5_i32.to_le_bytes()));
    }

    #[tokio::test]
    async fn generates_with_requested_version_and_returns_used_version() {
        let reply = || {
            Reply::json(
                "200 OK",
                json!({
                    "model_name": "model",
                    "model_version": "2",
                    "outputs": [{"name": "OUTPUT0", "datatype": "INT32", "shape": [1], "data": [9]}],
                }),
            )
        };
        let (client, server) = triton(vec![reply(), reply(), reply()]).await;
        let engine = engine(client);
        let mut used_versions = Vec::new();
        for requested_version in ["2", ""] {
            let context = GenerateContext::with_metadata(
                dynamo_backend_common::testing::mock_context(),
                None,
                [(
                    TENSOR_MODEL_VERSION_METADATA_KEY.to_string(),
                    requested_version.to_string(),
                )]
                .into(),
            );
            let mut stream = engine.generate(request("model"), context).await.unwrap();
            let response =
                inference::ModelInferResponse::try_from(ExtendedNvCreateTensorResponse {
                    response: serde_json::from_value(stream.next().await.unwrap().unwrap())
                        .unwrap(),
                    set_raw_output_contents: true,
                })
                .unwrap();
            assert_eq!(response.raw_output_contents, [9_i32.to_le_bytes().to_vec()]);
            assert!(stream.next().await.is_none());
            used_versions.push(response.model_version);
        }

        // An older frontend does not negotiate version-aware tensor responses.
        let mut stream = engine.generate(request("model"), context()).await.unwrap();
        let legacy_response = stream.next().await.unwrap().unwrap();
        assert!(legacy_response.get("model_version").is_none());
        assert!(stream.next().await.is_none());

        let requests = server.await.unwrap();
        assert_eq!(
            requests[1].0,
            "POST /triton/v2/models/model/versions/2/infer HTTP/1.1"
        );
        assert_eq!(requests[2].0, "POST /triton/v2/models/model/infer HTTP/1.1");
        assert_eq!(used_versions, ["2", "2"]);
    }

    #[tokio::test]
    async fn generate_ends_without_a_response_when_stopped() {
        let (client, server) = triton(vec![infer_reply(
            "OUTPUT0",
            "INT32",
            &[1],
            9_i32.to_le_bytes().to_vec(),
        )])
        .await;
        let engine = engine(client);
        let context = dynamo_backend_common::testing::mock_context();
        context.stop_generating();
        let mut stream = engine
            .generate(request("model"), GenerateContext::new(context, None))
            .await
            .unwrap();
        assert!(stream.next().await.is_none());
        server.abort();
    }

    mod grpc_transport {
        use dynamo_backend_common::RawEngine;
        use dynamo_backend_common::transport::GrpcEndpoint;
        use dynamo_frontend_protocols::tensor::{FlattenTensor, NvCreateTensorResponse};
        use dynamo_llm::grpc::service::kserve::inference;
        use dynamo_llm::grpc::service::kserve::inference::grpc_inference_service_server::GrpcInferenceServiceServer;
        use dynamo_triton_mocker::{TritonMockerConfig, TritonMockerService};
        use futures::StreamExt;
        use tokio::net::TcpListener;
        use tokio::sync::oneshot;
        use tokio_stream::wrappers::TcpListenerStream;

        use super::{context, engine, request};
        use crate::client::TritonClient;
        use crate::grpc::GrpcClient;
        use crate::http::tests::transport;

        async fn serve_mock(
            response: inference::ModelInferResponse,
            receive_limit: usize,
        ) -> (String, oneshot::Sender<()>) {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let endpoint = format!("http://{}", listener.local_addr().unwrap());
            let service = TritonMockerService::new(TritonMockerConfig {
                model_infer_response: response,
            });
            let (stop_tx, stop_rx) = oneshot::channel::<()>();
            tokio::spawn(async move {
                tonic::transport::Server::builder()
                    .add_service(
                        GrpcInferenceServiceServer::new(service)
                            .max_decoding_message_size(receive_limit),
                    )
                    .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async move {
                        let _ = stop_rx.await;
                    })
                    .await
                    .unwrap();
            });
            (endpoint, stop_tx)
        }

        async fn grpc_client(
            response: inference::ModelInferResponse,
        ) -> (TritonClient, oneshot::Sender<()>) {
            let (endpoint, stop) = serve_mock(response, 4 * 1024 * 1024).await;
            let endpoint = GrpcEndpoint::parse(&endpoint, "test").unwrap();
            let grpc = GrpcClient::connect(&endpoint, transport()).await.unwrap();
            (TritonClient::from_grpc(grpc), stop)
        }

        #[tokio::test]
        async fn grpc_message_limits_distinguish_requests_from_responses() {
            use dynamo_backend_common::{BackendError, ErrorType};
            let response = inference::ModelInferResponse {
                raw_output_contents: vec![vec![0; 4096]],
                ..Default::default()
            };
            let (endpoint, _stop) = serve_mock(response, 2048).await;
            let endpoint = GrpcEndpoint::parse(&endpoint, "test").unwrap();
            let mut config = transport();
            config.max_message_size_bytes = std::num::NonZeroUsize::new(4096).unwrap();
            let client = GrpcClient::connect(&endpoint, config).await.unwrap();

            // The same tonic diagnostic can describe either direction.
            for (bytes, kind, diagnostic) in [
                (0, BackendError::Unknown, "the limit is: 4096"),
                (2048, BackendError::InvalidArgument, "the limit is: 2048"),
                (
                    4096,
                    BackendError::InvalidArgument,
                    "exceeds the 4096-byte limit",
                ),
            ] {
                let request = inference::ModelInferRequest {
                    raw_input_contents: vec![vec![0; bytes]],
                    ..Default::default()
                };
                let error = client.infer(request).await.unwrap_err();
                assert_eq!(error.error_type(), ErrorType::Backend(kind), "{error}");
                assert!(error.to_string().contains(diagnostic), "{error}");
            }
        }

        /// Catches gRPC-only regressions that the HTTP tests above cannot see.
        #[tokio::test]
        async fn generate_round_trips_through_grpc() {
            let response = inference::ModelInferResponse {
                model_name: "model".to_string(),
                outputs: vec![inference::model_infer_response::InferOutputTensor {
                    name: "OUTPUT0".to_string(),
                    datatype: "INT32".to_string(),
                    shape: vec![1],
                    ..Default::default()
                }],
                raw_output_contents: vec![9_i32.to_le_bytes().to_vec()],
                ..Default::default()
            };
            let (client, _stop) = grpc_client(response).await;
            let engine = engine(client);

            let mut stream = engine.generate(request("model"), context()).await.unwrap();
            let response: NvCreateTensorResponse =
                serde_json::from_value(stream.next().await.unwrap().unwrap()).unwrap();
            assert!(stream.next().await.is_none());
            assert_eq!(response.tensors[0].metadata.name, "OUTPUT0");
            assert_eq!(response.tensors[0].data, FlattenTensor::Int32(vec![9]));
        }
    }
}
