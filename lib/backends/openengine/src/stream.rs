// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_backend_common::{
    DynamoError, LLMEngineOutput, LLMEngineOutputExt, transport::v14::response_status, usage,
};
use futures::stream::BoxStream;
use tonic_v14::{Status, Streaming};

use crate::proto as pb;

pub type OutputStream = BoxStream<'static, Result<LLMEngineOutput, DynamoError>>;

pub trait ResponseHandler {
    fn convert(
        &mut self,
        response: pb::GenerateResponse,
    ) -> Result<Option<LLMEngineOutput>, DynamoError>;
    fn token_counts(&self) -> (u32, u32);
    fn incomplete(&self) -> DynamoError;
}

pub fn cancelled(state: &impl ResponseHandler) -> LLMEngineOutput {
    let (prompt, completion) = state.token_counts();
    LLMEngineOutput::cancelled().with_usage(usage(prompt, completion))
}

pub struct StreamPolicy {
    pub defer_stop_until_tokens: bool,
    pub drop_before_cancelled_chunk: bool,
    pub max_message_size: Option<usize>,
    pub status: fn(Status) -> DynamoError,
}

pub fn output_stream(
    mut remote: Streaming<pb::GenerateResponse>,
    mut state: impl ResponseHandler + Send + 'static,
    request_stop: impl Future<Output = ()> + Send + 'static,
    shutdown: impl Future<Output = ()> + Send + 'static,
    policy: StreamPolicy,
) -> OutputStream {
    Box::pin(async_stream::stream! {
        tokio::pin!(request_stop, shutdown);
        let mut can_stop = !policy.defer_stop_until_tokens;
        loop {
            let message = tokio::select! {
                biased;
                _ = &mut request_stop, if can_stop => break,
                _ = &mut shutdown => break,
                message = remote.message() => message,
            };
            let chunk = match message {
                Ok(Some(response)) => match state.convert(response) {
                    Ok(Some(chunk)) => chunk,
                    Ok(None) => continue,
                    Err(error) => { yield Err(error); return; }
                },
                Ok(None) => { yield Err(state.incomplete()); return; }
                Err(status) => {
                    let status = match policy.max_message_size {
                        Some(limit) => response_status(status, limit),
                        None => status,
                    };
                    yield Err((policy.status)(status));
                    return;
                }
            };
            can_stop |= !chunk.token_ids.is_empty();
            let terminal = chunk.finish_reason.is_some();
            yield Ok(chunk);
            if terminal {
                return;
            }
        }
        if policy.drop_before_cancelled_chunk {
            drop(remote);
        }
        yield Ok(cancelled(&state));
    })
}
