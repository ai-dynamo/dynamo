// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_frontend_protocols::openai::{
    audios::{NvAudioSpeechResponse, NvCreateAudioSpeechRequest},
    chat_completions::{
        NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse as ChatChunk,
    },
    completions::{NvCreateCompletionRequest, NvCreateCompletionResponse},
};
use serde_json::{Value, json};

use super::*;

fn speech_request(instance: &Instance, text: &str) -> AddressedRequest<NvCreateAudioSpeechRequest> {
    let input = serde_json::from_value(json!({"input": text})).unwrap();
    AddressedRequest::for_instance(input, instance.clone())
}

struct FakeRaw;

#[async_trait]
impl crate::RawEngine for FakeRaw {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        Ok(EngineConfig {
            model: "speech".into(),
            ..EngineConfig::default()
        })
    }

    async fn generate(
        &self,
        request: Value,
        ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Result<Value, DynamoError>>, DynamoError> {
        if let Some(prompt) = request.get("prompt") {
            assert_eq!(ctx.metadata()[RAW_ENDPOINT_METADATA_KEY], "completion");
            assert_eq!(ctx.metadata()["trace"], "kept");
            assert!(request.get(RAW_ENDPOINT_METADATA_KEY).is_none());
            let response = json!({
                "id": ctx.id(), "created": 1, "object": "text_completion", "model": "speech",
                "choices": [{"index": 0, "text": prompt, "finish_reason": "stop", "logprobs": null}]
            });
            return Ok(futures::stream::iter([Ok(response)]).boxed());
        }
        assert_eq!(ctx.metadata()[RAW_ENDPOINT_METADATA_KEY], "audios");
        if request["input"] == "stall" {
            return std::future::pending().await;
        }
        if request["input"] == "reject" {
            return Err(error(ErrorType::InvalidRequest, "request refused"));
        }
        assert_eq!(request["input"], "speak");
        let chunk = json!({"id": ctx.id(), "model": "speech", "created": 1});
        let mut malformed = chunk.clone();
        malformed["data"] = json!("private-audio-payload");
        Ok(futures::stream::iter([Ok(chunk.clone()), Ok(malformed), Ok(chunk)]).boxed())
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        Ok(())
    }
}

#[tokio::test(start_paused = true)]
async fn cancellation_interrupts_pending_setup() {
    let dispatch = raw::RawDispatch::default();
    let instance = test_instance();
    dispatch
        .engines
        .write()
        .insert(instance.id(), Arc::new(FakeRaw));
    let request = Context::new(
        speech_request(&instance, "stall").with_establish_timeout(Some(Duration::from_secs(5))),
    );
    let ctx = request.context();
    let mut setup = std::pin::pin!(dispatch.generate(request));
    assert!(futures::poll!(&mut setup).is_pending());
    ctx.stop_generating();
    let stream: ManyOut<Annotated<NvAudioSpeechResponse>> =
        tokio::time::timeout(Duration::from_secs(1), setup)
            .await
            .expect("cancelled setup stayed pending")
            .unwrap();
    assert_eq!(stream.count().await, 0);
}

#[tokio::test(start_paused = true)]
async fn serves_typed_requests_until_shutdown() {
    let drt = DistributedRuntime::new(
        Runtime::from_current().unwrap(),
        DistributedConfig::process_local(),
    )
    .await
    .unwrap();
    let host = serve_direct_engines_with_shutdown_drain(
        &drt,
        vec![DirectEngineSpec { url: A.into() }],
        Arc::new(|_| {
            futures::future::ready(Ok(EngineBuild::one(
                EngineKind::Raw(Arc::new(FakeRaw)),
                WorkerConfig {
                    model_input: ModelInput::Text,
                    endpoint_types: "chat,completions,audios".into(),
                    ..WorkerConfig::default()
                },
            )))
            .boxed()
        }),
        Duration::ZERO,
    )
    .await
    .unwrap();
    let card = wait_for_model_card(&drt).await;
    assert_eq!(card.name(), "speech");
    assert_eq!(card.model_input, ModelInput::Text);
    assert_eq!(
        card.model_type,
        ModelType::Chat | ModelType::Completions | ModelType::Audios
    );
    let endpoints = drt
        .discovery()
        .list(DiscoveryQuery::AllEndpoints)
        .await
        .unwrap();
    let [DiscoveryInstance::Endpoint(instance)] = endpoints.as_slice() else {
        panic!("expected one endpoint")
    };
    let chat = drt.direct_dispatch::<NvCreateChatCompletionRequest, Annotated<ChatChunk>>();
    assert!(chat.is_some());
    let completions = drt
        .direct_dispatch::<NvCreateCompletionRequest, Annotated<NvCreateCompletionResponse>>()
        .unwrap();
    let completion = serde_json::from_value(json!({"model": "speech", "prompt": "hello"})).unwrap();
    let mut request = Context::new(AddressedRequest::for_instance(completion, instance.clone()));
    request.insert_metadata(RAW_ENDPOINT_METADATA_KEY, "audios");
    request.insert_metadata("trace", "kept");
    let mut stream = completions.generate(request).await.unwrap();
    let response = stream.next().await.unwrap().data.unwrap();
    assert_eq!(response.inner.choices[0].text, "hello");
    assert!(stream.next().await.is_none());

    let request = |text| Context::new(speech_request(instance, text));
    let dispatch = drt
        .direct_dispatch::<NvCreateAudioSpeechRequest, Annotated<NvAudioSpeechResponse>>()
        .unwrap();
    let input = request("speak");
    let id = input.id().to_owned();
    let mut stream = dispatch.generate(input).await.unwrap();
    assert_eq!(stream.next().await.unwrap().data.unwrap().id, id);
    let err = stream.next().await.unwrap().error.unwrap();
    assert_eq!(
        err.error_type(),
        ErrorType::Backend(BackendError::StreamIncomplete)
    );
    assert!(!err.to_string().contains("private-audio-payload"));
    assert!(stream.next().await.is_none());
    let Err(refusal) = dispatch.generate(request("reject")).await else {
        panic!("expected rejection")
    };
    assert_eq!(reported_type(&refusal), Some(ErrorType::InvalidRequest));

    drt.shutdown();
    tokio::time::timeout(Duration::from_secs(10), host.stopped())
        .await
        .unwrap();
    let Err(withdrawn) = dispatch.generate(request("speak")).await else {
        panic!("engine still served after shutdown")
    };
    assert_eq!(reported_type(&withdrawn), Some(ErrorType::CannotConnect));
}

#[test]
fn rejects_unsupported_raw_configurations() {
    let engine = EngineKind::Raw(Arc::new(FakeRaw));
    let text = WorkerConfig {
        model_input: ModelInput::Text,
        ..WorkerConfig::default()
    };
    validate_direct_engine(&engine, &text).unwrap();
    for config in [
        WorkerConfig::default(),
        WorkerConfig {
            disaggregation_mode: DisaggregationMode::Prefill,
            ..text.clone()
        },
        WorkerConfig {
            route_to_encoder: true,
            ..text.clone()
        },
        WorkerConfig {
            endpoint_types: "chat,images".into(),
            ..text
        },
    ] {
        let rejected = validate_direct_engine(&engine, &config).unwrap_err();
        assert!(is_configuration_error(&rejected), "{rejected}");
    }
}
