// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An in-process [`LLMEngine`] whose behavior tests can steer.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::BoxStream;
use tokio::sync::Notify;

use crate::{
    BackendError, DynamoError, EngineConfig, GenerateContext, KvEventSource, LLMEngine,
    LLMEngineOutput, LLMEngineOutputExt, LlmRegistration, PreprocessedRequest, chunk,
    error::backend_error,
};

/// Tokens per KV block the fake engine reports.
pub const FAKE_KV_BLOCK_SIZE: usize = 16;
/// Context length the fake engine reports.
pub const FAKE_CONTEXT_LENGTH: u32 = 4096;
/// Served model name the fake engine reports.
pub const FAKE_SERVED_MODEL_NAME: &str = "direct-test-model";

/// What a [`FakeEngine`] reports and how it behaves across incarnations.
#[derive(Default)]
pub struct FakeEngineState {
    /// Whether `start` succeeds.
    pub up: AtomicBool,
    /// Requests answered with a one-token stream.
    pub served: AtomicUsize,
    /// Resolves when the engine is lost, unless [`Self::flaps`] is set.
    pub lost: Notify,
    /// Signalled by `cleanup`, which ends a held request as cancelled.
    pub cleaned: Notify,
    /// Signalled by the owner to complete a held request.
    pub released: Notify,
    /// The ZMQ KV-event publisher the engine advertises, if any.
    pub kv_events: Option<String>,
    /// Calls to `cleanup`.
    pub cleanups: AtomicUsize,
    /// Calls to `start`.
    pub starts: AtomicUsize,
    /// When each `start` was called.
    pub started_at: parking_lot::Mutex<Vec<tokio::time::Instant>>,
    /// While set, a `start` returns only once [`Self::start_released`] is notified.
    pub start_hangs: AtomicBool,
    /// Releases a `start` blocked by [`Self::start_hangs`].
    pub start_released: Notify,
    /// The prompt tokens of the last request served.
    pub prompt: parking_lot::Mutex<Vec<u32>>,
    /// The most prompt tokens the router took as cached for a request.
    pub cached_tokens: AtomicUsize,
    /// Advertise an in-process KV-event source, which a frontend rejects.
    pub kv_push: AtomicBool,
    /// Report the engine lost as soon as it registers.
    pub flaps: AtomicBool,
    /// Fail every request before its response stream, as an unreachable engine does.
    pub refuses: AtomicBool,
    /// Never open a response stream.
    pub stalls: AtomicBool,
    /// The model identifier `start` registers.
    pub model: String,
}

/// One incarnation of a fake engine: answers every request with one token.
///
/// `hold_next`, shared by every engine built with the same handles, makes the
/// next request wait until its engine is cleaned up, which ends it as
/// cancelled, or until the owner signals `released`, which completes it. The
/// engine that holds it is posted to `held`.
pub struct FakeEngine {
    /// What this and its sibling incarnations report and do.
    pub state: Arc<FakeEngineState>,
    /// Makes the next request wait; see [`FakeEngine`].
    pub hold_next: Arc<AtomicBool>,
    /// Receives the state of the engine that holds a request.
    pub held: Arc<parking_lot::Mutex<Option<Arc<FakeEngineState>>>>,
}

impl FakeEngine {
    /// Build an engine that never holds a request.
    pub fn new(state: Arc<FakeEngineState>) -> Self {
        Self {
            state,
            hold_next: Arc::new(AtomicBool::new(false)),
            held: Arc::new(parking_lot::Mutex::new(None)),
        }
    }
}

#[async_trait]
impl LLMEngine for FakeEngine {
    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        self.state.starts.fetch_add(1, Ordering::SeqCst);
        self.state
            .started_at
            .lock()
            .push(tokio::time::Instant::now());
        if self.state.start_hangs.load(Ordering::SeqCst) {
            self.state.start_released.notified().await;
        }
        if !self.state.up.load(Ordering::SeqCst) {
            return Err(backend_error(BackendError::CannotConnect, "engine is down"));
        }
        Ok(EngineConfig {
            model: self.state.model.clone(),
            served_model_name: Some(FAKE_SERVED_MODEL_NAME.to_string()),
            llm: Some(LlmRegistration {
                kv_cache_block_size: Some(FAKE_KV_BLOCK_SIZE as u32),
                context_length: Some(FAKE_CONTEXT_LENGTH),
                ..LlmRegistration::default()
            }),
            ..EngineConfig::default()
        })
    }

    async fn generate(
        &self,
        request: PreprocessedRequest,
        ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
        if self.state.refuses.load(Ordering::SeqCst) {
            return Err(backend_error(
                BackendError::CannotConnect,
                "engine is unreachable",
            ));
        }
        if self.state.stalls.load(Ordering::SeqCst) {
            std::future::pending::<()>().await;
        }
        if self.hold_next.swap(false, Ordering::SeqCst) {
            *self.held.lock() = Some(self.state.clone());
            let state = self.state.clone();
            return Ok(futures::stream::once(async move {
                tokio::select! {
                    _ = ctx.stopped() => Ok(LLMEngineOutput::cancelled()),
                    _ = state.cleaned.notified() => Ok(LLMEngineOutput::cancelled()),
                    _ = state.released.notified() => {
                        Ok(LLMEngineOutput::stop().with_tokens(vec![1]))
                    }
                }
            })
            .boxed());
        }
        self.state.served.fetch_add(1, Ordering::SeqCst);
        if let Some(cached) = request.tracker.as_ref().and_then(|t| t.cached_tokens()) {
            self.state.cached_tokens.fetch_max(cached, Ordering::SeqCst);
        }
        *self.state.prompt.lock() = request.token_ids.to_vec();
        Ok(futures::stream::iter([Ok(chunk::token(1)), Ok(LLMEngineOutput::stop())]).boxed())
    }

    async fn kv_event_sources(&self) -> Result<Vec<KvEventSource>, DynamoError> {
        if self.state.kv_push.load(Ordering::SeqCst) {
            return Ok(vec![KvEventSource::Push {
                on_ready: Box::new(|_| Ok(())),
                dp_rank: 0,
            }]);
        }
        Ok(self
            .state
            .kv_events
            .iter()
            .map(|endpoint| KvEventSource::Zmq {
                endpoint: endpoint.clone(),
                topic: String::new(),
                dp_rank: 0,
                image_token_id: None,
                heartbeat_timeout: None,
                idempotent_stores: false,
            })
            .collect())
    }

    async fn engine_lost(&self) -> DynamoError {
        if !self.state.flaps.load(Ordering::SeqCst) {
            self.state.lost.notified().await;
        }
        backend_error(BackendError::EngineShutdown, "engine stopped")
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        self.state.cleanups.fetch_add(1, Ordering::SeqCst);
        self.state.cleaned.notify_one();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FinishReason;
    use crate::testing::mock_context;

    #[tokio::test]
    async fn a_held_request_ends_when_its_context_stops() {
        let state = Arc::new(FakeEngineState {
            up: AtomicBool::new(true),
            model: "test-model".to_string(),
            ..FakeEngineState::default()
        });
        let engine = FakeEngine::new(state);
        engine.hold_next.store(true, Ordering::SeqCst);

        let context = mock_context();
        let request = PreprocessedRequest::builder()
            .model("test-model".to_string())
            .token_ids(vec![1])
            .sampling_options(Default::default())
            .output_options(Default::default())
            .stop_conditions(Default::default())
            .build()
            .unwrap();
        let stream = engine
            .generate(request, GenerateContext::new(context.clone(), None))
            .await
            .unwrap();
        context.stop_generating();

        let outputs: Vec<_> = stream.collect().await;
        assert_eq!(outputs.len(), 1);
        assert_eq!(
            outputs[0].as_ref().unwrap().finish_reason,
            Some(FinishReason::Cancelled)
        );
    }
}
