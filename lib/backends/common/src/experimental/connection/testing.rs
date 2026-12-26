// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A fake engine and its plugin, for the tests of a host.
//!
//! [`FakeEngine`] is the handle of the test: it refuses the next `connect`, loses the current
//! connection, changes the readiness and counts what the host did. [`FakeEngine::plugin`] gives
//! the plugin that a host holds. Each connection has one tokens entry that echoes the token IDs
//! of its request, one chunk for each ID, and then a terminal chunk.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use parking_lot::Mutex;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use super::{
    CallContext, Description, EngineConnection, EnginePlugin, EngineTarget, Entry, EntryList,
    EntryServing, HostKind, ItemStream, ReplyStream, Serving, Shapes, TokenDescription, TokenHead,
    TokenInput, Tokens,
};
use crate::engine::{LLMEngineOutput, chunk, usage};
use crate::error::{DynamoError, cannot_connect, engine_shutdown};

/// The handle of a fake engine. Clones share the engine.
#[derive(Clone)]
pub struct FakeEngine {
    state: Arc<State>,
}

struct State {
    model: String,
    refusals: Mutex<VecDeque<DynamoError>>,
    readiness: Mutex<Option<watch::Sender<bool>>>,
    lost: Mutex<CancellationToken>,
    token_delay: Mutex<Duration>,
    connects: AtomicUsize,
    closes: AtomicUsize,
    calls: AtomicUsize,
    aborts: AtomicUsize,
}

impl FakeEngine {
    /// A ready engine that serves `model`.
    pub fn new(model: impl Into<String>) -> Self {
        let (readiness, _) = watch::channel(true);
        Self {
            state: Arc::new(State {
                model: model.into(),
                refusals: Mutex::new(VecDeque::new()),
                readiness: Mutex::new(Some(readiness)),
                lost: Mutex::new(CancellationToken::new()),
                token_delay: Mutex::new(Duration::ZERO),
                connects: AtomicUsize::new(0),
                closes: AtomicUsize::new(0),
                calls: AtomicUsize::new(0),
                aborts: AtomicUsize::new(0),
            }),
        }
    }

    /// The plugin of this engine, for the hosts in `hosts`.
    pub fn plugin(&self, hosts: &[HostKind]) -> FakePlugin {
        FakePlugin {
            hosts: hosts.to_vec(),
            state: self.state.clone(),
        }
    }

    /// The next `connect` fails with `error`. Each call adds one refusal.
    pub fn refuse_next(&self, error: DynamoError) {
        self.state.refusals.lock().push_back(error);
    }

    /// The current connection is lost: its `lost` resolves.
    pub fn lose(&self) {
        self.state.lost.lock().cancel();
    }

    /// Set the readiness of each entry: false is a hold. It does nothing after
    /// [`drop_readiness`](Self::drop_readiness).
    pub fn set_ready(&self, ready: bool) {
        if let Some(readiness) = &*self.state.readiness.lock() {
            readiness.send_replace(ready);
        }
    }

    /// Drop the sender of the readiness, as an engine does when the task that owns it ends. The
    /// last value stays in force. A later connection has no readiness.
    pub fn drop_readiness(&self) {
        self.state.readiness.lock().take();
    }

    /// Wait this long before each chunk out, so that a test can cancel a call that is open.
    pub fn set_token_delay(&self, delay: Duration) {
        *self.state.token_delay.lock() = delay;
    }

    /// The number of `connect` calls, refused ones too.
    pub fn connects(&self) -> usize {
        self.state.connects.load(Ordering::SeqCst)
    }

    /// The number of connections that the host closed.
    pub fn closes(&self) -> usize {
        self.state.closes.load(Ordering::SeqCst)
    }

    /// The number of calls that the engine took.
    pub fn calls(&self) -> usize {
        self.state.calls.load(Ordering::SeqCst)
    }

    /// The number of times that the host ran the abort of a call.
    pub fn aborts(&self) -> usize {
        self.state.aborts.load(Ordering::SeqCst)
    }
}

/// The plugin of a [`FakeEngine`].
pub struct FakePlugin {
    hosts: Vec<HostKind>,
    state: Arc<State>,
}

#[async_trait]
impl EnginePlugin for FakePlugin {
    fn hosts(&self) -> &[HostKind] {
        &self.hosts
    }

    async fn connect(
        &self,
        target: &EngineTarget,
    ) -> Result<Box<dyn EngineConnection>, DynamoError> {
        self.state.connects.fetch_add(1, Ordering::SeqCst);
        if let Some(error) = self.state.refusals.lock().pop_front() {
            return Err(error);
        }
        if target.addresses.is_empty() {
            return Err(cannot_connect("the target has no address"));
        }
        let lost = CancellationToken::new();
        *self.state.lost.lock() = lost.clone();

        let description = Description::new(self.state.model.clone())
            .with_shapes(Shapes::ONE_IN_MANY_OUT)
            .with_tokens(TokenDescription {
                context_length: Some(4096),
                kv_cache_block_size: Some(16),
                ..TokenDescription::default()
            });
        let serving = Arc::new(EchoTokens {
            state: self.state.clone(),
        });
        let mut entry = Entry::new(description, EntryServing::Tokens(serving));
        if let Some(readiness) = &*self.state.readiness.lock() {
            entry = entry.with_readiness(readiness.subscribe());
        }
        Ok(Box::new(FakeConnection {
            entries: EntryList::new(vec![entry]),
            lost,
            closed: AtomicBool::new(false),
            state: self.state.clone(),
        }))
    }
}

struct FakeConnection {
    entries: EntryList,
    lost: CancellationToken,
    closed: AtomicBool,
    state: Arc<State>,
}

#[async_trait]
impl EngineConnection for FakeConnection {
    fn entries(&self) -> Vec<Entry> {
        self.entries.take()
    }

    async fn lost(&self) -> DynamoError {
        self.lost.cancelled().await;
        engine_shutdown("the fake engine was lost")
    }

    async fn close(&self) {
        if !self.closed.swap(true, Ordering::SeqCst) {
            self.state.closes.fetch_add(1, Ordering::SeqCst);
        }
    }
}

struct EchoTokens {
    state: Arc<State>,
}

#[async_trait]
impl Serving<Tokens> for EchoTokens {
    async fn call(
        &self,
        head: TokenHead,
        input: ItemStream<TokenInput>,
        ctx: CallContext,
    ) -> Result<((), ReplyStream<LLMEngineOutput>), DynamoError> {
        let aborts = self.state.clone();
        ctx.on_abort(move || {
            let aborts = aborts.clone();
            async move {
                aborts.aborts.fetch_add(1, Ordering::SeqCst);
            }
        });
        let request = head.into_request(input).await?;
        self.state.calls.fetch_add(1, Ordering::SeqCst);
        let delay = *self.state.token_delay.lock();
        let context = ctx.inner_arc();
        let tokens = request.token_ids.as_ref().clone();
        let prompt = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
        let stream = async_stream::stream! {
            for id in &tokens {
                if !delay.is_zero() {
                    tokio::select! {
                        _ = tokio::time::sleep(delay) => {}
                        _ = context.stopped() => {}
                    }
                }
                if context.is_stopped() {
                    yield Ok(LLMEngineOutput::cancelled());
                    return;
                }
                yield Ok(chunk::token(*id));
            }
            let mut last = LLMEngineOutput::stop();
            last.completion_usage = Some(usage(prompt, prompt));
            yield Ok(last);
        };
        Ok(((), Box::pin(stream)))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use futures::{StreamExt, stream};

    use super::*;
    use crate::engine::{FinishReason, PreprocessedRequest};
    use crate::error::{BackendError, ErrorType};
    use crate::worker::WorkerConfig;
    use dynamo_runtime::pipeline::{AsyncEngineContextProvider, Context};

    fn target() -> EngineTarget {
        EngineTarget::new("fake://engine", HostKind::Direct, WorkerConfig::default())
    }

    fn request(tokens: Vec<u32>) -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("model".to_string())
            .token_ids(tokens)
            .stop_conditions(Default::default())
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap()
    }

    fn tokens_of(entry: &Entry) -> Arc<dyn Serving<Tokens>> {
        match &entry.serving {
            EntryServing::Tokens(serving) => serving.clone(),
            other => panic!("the fake entry has the {} payload", other.payload_name()),
        }
    }

    async fn call(
        serving: &Arc<dyn Serving<Tokens>>,
        tokens: Vec<u32>,
        ctx: CallContext,
    ) -> Vec<LLMEngineOutput> {
        let (head, input) = TokenHead::split(request(tokens));
        let ((), replies) = serving
            .call(head, stream::iter([input]).boxed(), ctx)
            .await
            .unwrap();
        replies.map(|reply| reply.unwrap()).collect().await
    }

    #[tokio::test]
    async fn a_connection_gives_its_entries_one_time() {
        let engine = FakeEngine::new("model");
        let plugin = engine.plugin(&[HostKind::Direct]);
        let connection = plugin.connect(&target()).await.unwrap();
        let entries = connection.entries();
        assert_eq!(entries.len(), 1);
        let description = &entries[0].description;
        assert_eq!(description.model, "model");
        assert_eq!(description.tokens.kv_cache_block_size, Some(16));
        assert_eq!(description.role, None);
        assert_eq!(description.endpoint, None);
        assert_eq!(description.tokens.tokenizer, None);
        assert!(connection.entries().is_empty());
        assert_eq!(engine.connects(), 1);
    }

    #[tokio::test]
    async fn a_refused_connect_is_an_error_and_the_next_one_connects() {
        let engine = FakeEngine::new("model");
        let plugin = engine.plugin(&[HostKind::Direct]);
        engine.refuse_next(cannot_connect("starting"));
        let Err(error) = plugin.connect(&target()).await else {
            panic!("the first connect must fail");
        };
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::CannotConnect)
        );
        assert!(plugin.connect(&target()).await.is_ok());
        assert_eq!(engine.connects(), 2);
    }

    #[tokio::test]
    async fn lost_resolves_after_a_loss_and_close_runs_one_time() {
        let engine = FakeEngine::new("model");
        let connection = engine
            .plugin(&[HostKind::Direct])
            .connect(&target())
            .await
            .unwrap();
        let pending = tokio::time::timeout(Duration::from_millis(20), connection.lost()).await;
        assert!(pending.is_err(), "lost must not resolve before a loss");

        engine.lose();
        let error = connection.lost().await;
        assert_eq!(
            error.error_type(),
            ErrorType::Backend(BackendError::EngineShutdown)
        );
        connection.close().await;
        connection.close().await;
        assert_eq!(engine.closes(), 1);
    }

    #[tokio::test]
    async fn the_entry_follows_the_readiness_of_the_engine() {
        let engine = FakeEngine::new("model");
        let connection = engine
            .plugin(&[HostKind::Direct])
            .connect(&target())
            .await
            .unwrap();
        let mut readiness = connection.entries().remove(0).readiness.unwrap();
        assert!(*readiness.borrow_and_update());
        engine.set_ready(false);
        readiness.changed().await.unwrap();
        assert!(!*readiness.borrow_and_update());
    }

    #[tokio::test]
    async fn a_call_echoes_the_tokens_and_ends_with_a_terminal_chunk() {
        let engine = FakeEngine::new("model");
        let connection = engine
            .plugin(&[HostKind::Direct])
            .connect(&target())
            .await
            .unwrap();
        let serving = tokens_of(&connection.entries()[0]);
        let ctx = CallContext::new(Context::new(()).context(), None, BTreeMap::new());
        let replies = call(&serving, vec![5, 6, 7], ctx).await;
        let ids: Vec<u32> = replies
            .iter()
            .flat_map(|reply| reply.token_ids.clone())
            .collect();
        assert_eq!(ids, vec![5, 6, 7]);
        let last = replies.last().unwrap();
        assert!(matches!(last.finish_reason, Some(FinishReason::Stop)));
        assert_eq!(last.completion_usage.as_ref().unwrap().prompt_tokens, 3);
        assert_eq!(engine.calls(), 1);
    }

    #[tokio::test]
    async fn a_cancelled_call_ends_and_the_host_can_run_its_abort() {
        let engine = FakeEngine::new("model");
        engine.set_token_delay(Duration::from_secs(60));
        let connection = engine
            .plugin(&[HostKind::Direct])
            .connect(&target())
            .await
            .unwrap();
        let serving = tokens_of(&connection.entries()[0]);
        let ctx = CallContext::new(Context::new(()).context(), None, BTreeMap::new());
        let runtime_context = ctx.inner_arc();
        let abort = ctx.abort_slot();
        let (head, input) = TokenHead::split(request(vec![1, 2]));
        let ((), mut replies) = serving
            .call(head, stream::iter([input]).boxed(), ctx)
            .await
            .unwrap();

        runtime_context.stop_generating();
        let reply = replies.next().await.unwrap().unwrap();
        assert!(matches!(reply.finish_reason, Some(FinishReason::Cancelled)));
        assert!(replies.next().await.is_none());

        assert!(abort.is_set());
        abort.run().await;
        assert_eq!(engine.aborts(), 1);
    }
}
