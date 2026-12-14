// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bridge the frontend's typed text routers to the raw engine's JSON contract.

use dynamo_frontend_protocols::openai::{
    audios::{NvAudioSpeechResponse, NvCreateAudioSpeechRequest},
    chat_completions::{NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse},
    completions::{NvCreateCompletionRequest, NvCreateCompletionResponse},
};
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

impl RawDispatch {
    pub(super) fn register(self: &Arc<Self>, drt: &DistributedRuntime) -> Result<(), Error> {
        drt.register_direct_dispatch::<
            NvCreateChatCompletionRequest,
            Annotated<NvCreateChatCompletionStreamResponse>,
        >(self.clone())?;
        drt.register_direct_dispatch::<
            NvCreateCompletionRequest,
            Annotated<NvCreateCompletionResponse>,
        >(self.clone())?;
        drt.register_direct_dispatch::<
            NvCreateAudioSpeechRequest,
            Annotated<NvAudioSpeechResponse>,
        >(self.clone())
    }

    pub(super) fn engine(&self, instance_id: u64) -> Result<Arc<dyn RawEngine>, DynamoError> {
        self.engines
            .read()
            .get(&instance_id)
            .cloned()
            .ok_or_else(|| {
                error(
                    ErrorType::CannotConnect,
                    format!("engine {instance_id} is not serving"),
                )
            })
    }
}

#[async_trait]
impl<T, U> StreamingDispatch<T, Annotated<U>> for RawDispatch
where
    T: Data + Serialize,
    U: Data + DeserializeOwned,
{
    async fn generate(
        &self,
        request: SingleIn<AddressedRequest<T>>,
    ) -> Result<ManyOut<Annotated<U>>, Error> {
        let (addressed, context) = request.into_parts();
        let timeout = addressed.establish_timeout();
        let (request, _, instance) = addressed.into_parts();
        let id = instance
            .ok_or_else(|| {
                error(
                    ErrorType::CannotConnect,
                    "direct dispatch needs the routed instance",
                )
            })?
            .id();
        let adapter = RawEngineAdapter::new(self.engine(id)?);
        let value = serde_json::to_value(request)
            .map_err(|e| invalid_argument(format!("cannot encode raw request: {e}")))?;
        let ctx = context.context();
        let setup = adapter.generate_with(Context::rejoin(value, context), |value| {
            serde_json::from_value(value)
                .map_err(|e| stream_incomplete(format!("invalid raw response: {e}")))
        });
        establish(id, timeout, ctx, setup, engine_open_error).await
    }

    async fn generate_bidirectional(
        &self,
        _instance: Instance,
        _address: String,
        _input: ManyIn<T>,
    ) -> Result<ManyOut<Annotated<U>>, Error> {
        Err(invalid_argument("this endpoint accepts unary requests only").into())
    }
}
