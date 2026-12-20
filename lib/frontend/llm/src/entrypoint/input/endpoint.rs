// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{future::Future, pin::Pin, sync::Arc};

use dynamo_backend_common::{
    admission_gate::AdmissionEngine,
    first_token::{FirstTokenNotifier, FirstTokenSource},
};
use dynamo_discovery::engines::StreamingEngineAdapter;
use dynamo_frontend_protocols::types::{
    Annotated,
    openai::chat_completions::{
        NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
    },
};
use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;
use dynamo_model_card::model_type::{ModelInput, ModelType};
use dynamo_preprocessor::backend::ExecutionContext;
use dynamo_router_protocol::worker_type::WorkerType;

use dynamo_runtime::engine::AsyncEngineStream;
use dynamo_runtime::pipeline::{
    AsyncEngine, AsyncEngineContextProvider, Context, Error, ManyOut, ResponseStream, SingleIn,
    async_trait, network::Ingress,
};
use dynamo_runtime::{DistributedRuntime, protocols::EndpointId};
use futures::StreamExt;

use crate::entrypoint::EngineConfig;

struct FirstTokenExecutionContext {
    inner: ExecutionContext,
    source: FirstTokenSource,
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<PreprocessedRequest>,
        ManyOut<Annotated<dynamo_frontend_protocols::worker::llm_backend::LLMEngineOutput>>,
        Error,
    > for FirstTokenExecutionContext
{
    async fn generate(
        &self,
        input: SingleIn<PreprocessedRequest>,
    ) -> Result<
        ManyOut<Annotated<dynamo_frontend_protocols::worker::llm_backend::LLMEngineOutput>>,
        Error,
    > {
        let request_id = input.id().to_string();
        let dp_rank = input.routing.as_ref().and_then(|routing| routing.dp_rank);
        let notifier =
            FirstTokenNotifier::for_request(None, Some(&self.source), &request_id, dp_rank);
        let output = self.inner.generate(input).await?;
        let context = output.context();
        let mut first_output_seen = false;
        let stream = output.map(move |chunk| {
            if !first_output_seen
                && chunk
                    .data
                    .as_ref()
                    .is_some_and(|data| !data.token_ids.is_empty())
            {
                first_output_seen = true;
                if let Some(notifier) = &notifier {
                    notifier.notify();
                }
            }
            chunk
        });
        Ok(ResponseStream::new(Box::pin(stream), context))
    }
}

pub async fn run(
    distributed_runtime: DistributedRuntime,
    path: String,
    engine_config: EngineConfig,
) -> anyhow::Result<()> {
    let cancel_token = distributed_runtime.primary_token().clone();
    let endpoint_id: EndpointId = path.parse()?;

    let component = distributed_runtime
        .namespace(&endpoint_id.namespace)?
        .component(&endpoint_id.component)?;
    let endpoint = component.endpoint(&endpoint_id.name);

    let rt_fut: Pin<Box<dyn Future<Output = _> + Send + 'static>> = match engine_config {
        EngineConfig::InProcessText { engine, mut model } => {
            let engine = Arc::new(StreamingEngineAdapter::new(engine));
            let ingress_chat = Ingress::<
                Context<NvCreateChatCompletionRequest>,
                Pin<Box<dyn AsyncEngineStream<Annotated<NvCreateChatCompletionStreamResponse>>>>,
            >::for_engine(engine)?;
            // In-process engines are always Aggregated: they own the full
            // serving stack inline and don't depend on a peer worker.
            model
                .attach(
                    &endpoint,
                    ModelType::Chat,
                    ModelInput::Text,
                    None,
                    Some(WorkerType::Aggregated),
                    Vec::new(),
                )
                .await?;
            let fut_chat = endpoint.endpoint_builder().handler(ingress_chat).start();

            Box::pin(fut_chat)
        }
        EngineConfig::InProcessTokens {
            engine,
            mut model,
            is_prefill,
            is_decode,
            admission_gate,
        } => {
            let (model_type, worker_type, needs) = if is_prefill {
                (
                    ModelType::empty(),
                    WorkerType::Prefill,
                    vec![vec![WorkerType::Decode]],
                )
            } else if is_decode {
                (
                    ModelType::Chat | ModelType::Completions,
                    WorkerType::Decode,
                    vec![vec![WorkerType::Prefill]],
                )
            } else {
                (
                    ModelType::Chat | ModelType::Completions,
                    WorkerType::Aggregated,
                    Vec::new(),
                )
            };
            let inner_engine = match FirstTokenSource::for_endpoint(&endpoint, worker_type).await {
                Some(source) => Arc::new(FirstTokenExecutionContext {
                    inner: engine,
                    source,
                }) as ExecutionContext,
                None => engine,
            };

            // The frontend owns tokenization and detokenization. Send raw engine
            // output so distributed token workers exercise that same path. The
            // network path admits each request through this worker's gate
            // first: the config's own, shared with every endpoint serving a
            // clone of it.
            let admission_gate = admission_gate.get_or_create(&component)?;
            let ingress = Ingress::for_engine(AdmissionEngine::new(
                Arc::clone(&admission_gate),
                inner_engine,
            ))?;

            // The disaggregation role is carried by `worker_type`, not
            // `model_type`. Prefill workers register with an empty
            // `model_type` (no OpenAI surface) and `WorkerType::Prefill`; a
            // decode worker keeps its OpenAI surface and registers as
            // `WorkerType::Decode` so the readiness gate can pair it with its
            // prefill peer (mirrors the real vLLM/SGLang/TRT-LLM backends:
            // decode `needs` Prefill and prefill `needs` Decode). A worker
            // that is neither is a standalone `Aggregated` worker with no
            // peer dependency.
            // A decode-first speculative-decoding target needs no prefill peer.
            let needs =
                dynamo_model_card::spec_decode::registered_needs(model.card(), worker_type, needs);
            model
                .attach(
                    &endpoint,
                    model_type,
                    ModelInput::Tokens,
                    None,
                    Some(worker_type),
                    needs,
                )
                .await?;
            admission_gate.record_model_card(model.card());

            let fut = endpoint.endpoint_builder().handler(ingress).start();
            Box::pin(fut)
        }
        EngineConfig::Dynamic { .. } => {
            unreachable!("An endpoint input will never have a Dynamic engine");
        }
    };

    // Capture the actual error from rt_fut when it completes
    // Note: We must return rt_result to propagate the actual error back to the user.
    // If we don't return the specific error, the programmer/user won't know what actually
    // caused the endpoint service to fail, making debugging much more difficult.
    tokio::select! {
        rt_result = rt_fut => {
            tracing::debug!("Endpoint service completed");
            match rt_result {
                Ok(_) => {
                    tracing::warn!("Endpoint service completed unexpectedly for endpoint: {}", path);
                    Err(anyhow::anyhow!("Endpoint service completed unexpectedly for endpoint: {}", path))
                }
                Err(e) => {
                    tracing::error!(%e, "Endpoint service failed for endpoint: {} - Error: {}", path, e);
                    Err(anyhow::anyhow!("Endpoint service failed for endpoint: {} - Error: {}", path, e))
                }
            }
        }
        _ = cancel_token.cancelled() => {
            tracing::debug!("Endpoint service cancelled");
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use dynamo_runtime::pipeline::context::Controller;
    use dynamo_slot_tracker::host::ActiveSequenceEventData;
    use tokio::sync::mpsc::error::TryRecvError;
    use tokio_util::sync::CancellationToken;

    use super::*;
    use dynamo_frontend_protocols::worker::llm_backend::LLMEngineOutput;
    use dynamo_state_sync::sequence::ActiveSequenceEventPublisher;

    struct SyntheticExecutionContext;

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for SyntheticExecutionContext
    {
        async fn generate(
            &self,
            input: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            let outputs = [
                LLMEngineOutput::default(),
                LLMEngineOutput {
                    token_ids: vec![101],
                    ..Default::default()
                },
                LLMEngineOutput {
                    token_ids: vec![102],
                    ..Default::default()
                },
            ]
            .into_iter()
            .map(Annotated::from_data);
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter(outputs)),
                input.context(),
            ))
        }
    }

    #[tokio::test]
    async fn legacy_token_engine_notifies_once_after_empty_output() {
        let (publisher, mut receiver) =
            ActiveSequenceEventPublisher::channel(4, CancellationToken::new());
        let source =
            FirstTokenSource::from_publisher(publisher, 7, WorkerType::Aggregated).unwrap();
        let engine = FirstTokenExecutionContext {
            inner: Arc::new(SyntheticExecutionContext),
            source,
        };
        let request: PreprocessedRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "token_ids": [1],
            "routing": {"dp_rank": 3}
        }))
        .unwrap();
        let input = Context::with_controller(request, Controller::new("request-1".to_string()));

        let mut output = engine.generate(input).await.unwrap();
        while output.next().await.is_some() {}

        let event = receiver.try_recv().unwrap();
        assert_eq!(event.request_id, "request-1");
        assert_eq!(event.worker.worker_id, 7);
        assert_eq!(event.worker.dp_rank, 3);
        assert!(matches!(
            event.data,
            ActiveSequenceEventData::MarkPrefillCompleted
        ));
        assert!(matches!(receiver.try_recv(), Err(TryRecvError::Empty)));
    }
}

#[cfg(test)]
#[cfg(feature = "integration")]
mod integration_tests {
    use super::*;
    use dynamo_runtime::protocols::EndpointId;

    async fn create_test_environment() -> anyhow::Result<(DistributedRuntime, EngineConfig)> {
        // Create a minimal distributed runtime and engine config for testing
        let runtime = dynamo_runtime::Runtime::from_settings()
            .map_err(|e| anyhow::anyhow!("Failed to create runtime: {}", e))?;

        let distributed_runtime = dynamo_runtime::DistributedRuntime::from_settings(runtime)
            .await
            .map_err(|e| anyhow::anyhow!("Failed to create distributed runtime: {}", e))?;

        let engine_config = EngineConfig::InProcessText {
            engine: dynamo_discovery::engines::make_echo_engine(),
            model: Box::new(
                dynamo_model_card::local_model::LocalModelBuilder::default()
                    .model_name(Some("test-model".to_string()))
                    .build()
                    .await
                    .map_err(|e| anyhow::anyhow!("Failed to build LocalModel: {}", e))?,
            ),
        };

        Ok((distributed_runtime, engine_config))
    }

    #[tokio::test]
    #[ignore = "Failing in CI"]
    async fn test_run_function_valid_endpoint() {
        // Test that run() works correctly with valid endpoints

        let (runtime, engine_config) = match create_test_environment().await {
            Ok(env) => env,
            Err(e) => {
                eprintln!("Skipping test: {}", e);
                return;
            }
        };

        // Test with valid endpoint - start the service and then connect to it
        let valid_path = "dyn://valid-endpoint.mocker.generate";
        let valid_endpoint: EndpointId = valid_path.parse().expect("Valid endpoint should parse");

        let runtime_clone = runtime.clone();
        let engine_config_clone = engine_config.clone();
        let valid_path_clone = valid_path.to_string();

        let service_handle =
            tokio::spawn(
                async move { run(runtime_clone, valid_path_clone, engine_config_clone).await },
            );

        tokio::time::sleep(std::time::Duration::from_millis(500)).await;

        let client_result = async {
            let namespace = runtime.namespace(&valid_endpoint.namespace)?;
            let component = namespace.component(&valid_endpoint.component)?;
            let client = component.endpoint(&valid_endpoint.name).client().await?;
            client.wait_for_instances().await?;
            Ok::<_, anyhow::Error>(client)
        }
        .await;

        match client_result {
            Ok(_client) => {
                println!("Valid endpoint: Successfully connected to service");
                service_handle.abort(); // Abort the service since we've verified it works
            }
            Err(e) => {
                println!("Valid endpoint: Failed to connect to service: {}", e);
                service_handle.abort(); // Abort the service since the test failed
                panic!(
                    "Valid endpoint should allow client connections, but failed: {}",
                    e
                );
            }
        }
    }

    #[tokio::test]
    #[ignore = "DistributedRuntime drop issue persists - test logic validates error propagation correctly"]
    async fn test_run_function_invalid_endpoint() {
        // Test that invalid endpoints fail validation during run()
        let invalid_path = "dyn://@@@123.mocker.generate";

        // Create test environment
        let (runtime, engine_config) = create_test_environment()
            .await
            .expect("Failed to create test environment");

        // Call run() directly - it should fail quickly for invalid endpoints
        let result = run(runtime, invalid_path.to_string(), engine_config).await;

        // Should return an error for invalid endpoints
        assert!(
            result.is_err(),
            "run() should fail for invalid endpoint: {:?}",
            result
        );

        // Check that the error message contains validation-related keywords
        let error_msg = result.unwrap_err().to_string().to_lowercase();
        assert!(
            error_msg.contains("invalid")
                || error_msg.contains("namespace")
                || error_msg.contains("validation")
                || error_msg.contains("failed"),
            "Error message should contain validation keywords, got: {}",
            error_msg
        );
    }
}
