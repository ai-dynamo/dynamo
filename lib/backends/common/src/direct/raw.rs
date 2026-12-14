// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bridge the frontend's typed text routers to the raw engine's JSON contract.

use dynamo_frontend_protocols::openai::{
    audios::{NvAudioSpeechResponse, NvCreateAudioSpeechRequest},
    chat_completions::{NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse},
    completions::{NvCreateCompletionRequest, NvCreateCompletionResponse},
};
use dynamo_model_card::endpoint_type::EndpointType;
use serde::{Serialize, de::DeserializeOwned};

use super::*;
use crate::RawEngine;
use crate::adapter::RawEngineAdapter;
use crate::error::{invalid_argument, stream_incomplete};

const SUPPORTED: ModelType = ModelType::Chat
    .union(ModelType::Completions)
    .union(ModelType::Audios);

pub(super) fn validate(config: &WorkerConfig) -> Result<(), DynamoError> {
    if config.disaggregation_mode != DisaggregationMode::Aggregated
        || config.model_input != ModelInput::Text
    {
        return Err(invalid_argument(
            "direct raw engines require aggregated mode and text input",
        ));
    }
    if config.route_to_encoder {
        return Err(invalid_argument(
            "direct raw engines cannot route to an encoder",
        ));
    }
    let endpoints = resolve_model_type(config)?;
    if !SUPPORTED.contains(endpoints) {
        return Err(invalid_argument(format!(
            "unsupported direct raw endpoints: {}",
            endpoints - SUPPORTED
        )));
    }
    Ok(())
}

#[derive(Default)]
pub(super) struct RawDispatch {
    pub(super) engines: parking_lot::RwLock<HashMap<u64, Arc<dyn RawEngine>>>,
}

pub(super) trait RawRequest: Data + Serialize {
    const ENDPOINT: EndpointType;
    type Response: Data + DeserializeOwned;
}

impl RawRequest for NvCreateChatCompletionRequest {
    const ENDPOINT: EndpointType = EndpointType::Chat;
    type Response = NvCreateChatCompletionStreamResponse;
}

impl RawRequest for NvCreateCompletionRequest {
    const ENDPOINT: EndpointType = EndpointType::Completion;
    type Response = NvCreateCompletionResponse;
}

impl RawRequest for NvCreateAudioSpeechRequest {
    const ENDPOINT: EndpointType = EndpointType::Audios;
    type Response = NvAudioSpeechResponse;
}

impl RawDispatch {
    pub(super) fn register(self: &Arc<Self>, drt: &DistributedRuntime) -> Result<(), Error> {
        drt.register_direct_dispatch::<NvCreateChatCompletionRequest, _>(self.clone())?;
        drt.register_direct_dispatch::<NvCreateCompletionRequest, _>(self.clone())?;
        drt.register_direct_dispatch::<NvCreateAudioSpeechRequest, _>(self.clone())
    }
}

#[async_trait]
impl<T: RawRequest> StreamingDispatch<T, Annotated<T::Response>> for RawDispatch {
    async fn generate(
        &self,
        request: SingleIn<AddressedRequest<T>>,
    ) -> Result<ManyOut<Annotated<T::Response>>, Error> {
        let (addressed, mut context) = request.into_parts();
        let timeout = addressed.establish_timeout();
        let (request, _, instance) = addressed.into_parts();
        let (id, engine) = routed_engine(&self.engines, instance)?;
        let ctx = context.context();
        let setup = async move {
            let value = serde_json::to_value(request)
                .map_err(|_| invalid_argument("cannot encode raw request"))?;
            context.insert_metadata(RAW_ENDPOINT_METADATA_KEY, T::ENDPOINT.as_str());
            RawEngineAdapter::new(engine)
                .generate_with(Context::rejoin(value, context), |value| {
                    // Serde errors can include the entire offending payload.
                    serde_json::from_value(value)
                        .map_err(|_| stream_incomplete("invalid raw response"))
                })
                .await
        };
        // The adapter starts its cancellation monitor once the engine returns a stream.
        tokio::select! {
            biased;
            _ = ctx.stopped() => Ok(ResponseStream::new(Box::pin(futures::stream::empty()), ctx)),
            result = establish(id, timeout, ctx.clone(), setup, engine_open_error) => result,
        }
    }

    async fn generate_bidirectional(
        &self,
        _instance: Instance,
        _address: String,
        _input: ManyIn<T>,
    ) -> Result<ManyOut<Annotated<T::Response>>, Error> {
        Err(invalid_argument("this endpoint accepts unary requests only").into())
    }
}
