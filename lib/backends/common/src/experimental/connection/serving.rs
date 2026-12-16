// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The one serving trait and the context of a call.

use std::collections::BTreeMap;
use std::future::Future;
use std::ops::Deref;
use std::sync::Arc;

use async_trait::async_trait;
use futures::FutureExt;
use futures::future::BoxFuture;
use futures::stream::BoxStream;
use parking_lot::Mutex;

use super::payload::Payload;
use crate::engine::{AsyncEngineContext, FirstTokenNotifier};
use crate::error::DynamoError;

/// The stream in of a call.
pub type ItemStream<T> = BoxStream<'static, T>;

/// The stream out of a call. An `Err` item ends the stream.
pub type ReplyStream<T> = BoxStream<'static, Result<T, DynamoError>>;

/// The serving object of an entry. A head and a stream go in. A head and a stream come out.
///
/// The payload `P` sets the four types. It does not set the shape of a call: each stream can
/// have one item or many. The entry declares the shapes that it serves in
/// [`Description::shapes`](super::Description::shapes), and `call` refuses none of them.
#[async_trait]
pub trait Serving<P: Payload>: Send + Sync + 'static {
    /// Serve one call. The host makes calls at the same time.
    ///
    /// - An error before the first item says that the engine did not take the call. Give it the
    ///   class of the failure: the router reads it (for example cannot connect, or worker
    ///   overloaded) to pass over the replica or to send the call to a different replica.
    /// - A cancel is in the context: the stream out reads `ctx.is_stopped()` or `ctx.stopped()`
    ///   and ends. For an engine that has a call that stops a request, give that call to
    ///   [`CallContext::on_abort`] before the first await. The host runs it after a cancel, in
    ///   the order that the call needs.
    /// - Do not make an engine-shutdown error for a loss of the connection. The host ends each
    ///   open call with that error when it withdraws the entries.
    /// - The stream out is `'static`: move into it what it needs.
    async fn call(
        &self,
        head: P::Head,
        input: ItemStream<P::In>,
        ctx: CallContext,
    ) -> Result<(P::ReplyHead, ReplyStream<P::Out>), DynamoError>;
}

type AbortFn = Arc<dyn Fn() -> BoxFuture<'static, ()> + Send + Sync + 'static>;

/// Where a plugin puts the abort of one call. The host keeps a copy and runs it after a cancel.
///
/// The host owns the order and the time limit. For a call of an entry with the decode role it
/// waits for the first chunk, so that the KV transfer of the prefill peer does not stay open.
#[derive(Clone, Default)]
pub struct AbortSlot(Arc<Mutex<Option<AbortFn>>>);

impl AbortSlot {
    /// True if the plugin gave an abort for the call.
    pub fn is_set(&self) -> bool {
        self.0.lock().is_some()
    }

    /// Run the abort of the call. It does nothing if the plugin gave none.
    pub async fn run(&self) {
        let abort = self.0.lock().clone();
        if let Some(abort) = abort {
            abort().await;
        }
    }

    fn set(&self, abort: AbortFn) {
        *self.0.lock() = Some(abort);
    }
}

/// The context of one call: the request id and the cancel signal (through `Deref` to
/// [`AsyncEngineContext`]), the trace headers, the signal for the first token, the probe mark
/// and the abort slot.
pub struct CallContext {
    inner: Arc<dyn AsyncEngineContext>,
    first_token: Option<FirstTokenNotifier>,
    metadata: BTreeMap<String, String>,
    abort: AbortSlot,
    is_probe: bool,
}

impl CallContext {
    /// The context of a call that the host starts.
    pub fn new(
        inner: Arc<dyn AsyncEngineContext>,
        first_token: Option<FirstTokenNotifier>,
        metadata: BTreeMap<String, String>,
    ) -> Self {
        Self {
            inner,
            first_token,
            metadata,
            abort: AbortSlot::default(),
            is_probe: false,
        }
    }

    /// Mark the call as a probe of the host: a canary.
    pub fn with_probe(mut self, is_probe: bool) -> Self {
        self.is_probe = is_probe;
        self
    }

    /// True for a canary call of the host.
    pub fn is_probe(&self) -> bool {
        self.is_probe
    }

    /// The runtime context, for a task that lives longer than `call`.
    pub fn inner_arc(&self) -> Arc<dyn AsyncEngineContext> {
        self.inner.clone()
    }

    /// Give the abort of this call: the engine call that stops the request. The host runs it
    /// after a cancel, with a time limit. A second `on_abort` replaces the first.
    pub fn on_abort<F, Fut>(&self, abort: F)
    where
        F: Fn() -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        self.abort.set(Arc::new(move || abort().boxed()));
    }

    /// The abort slot of this call. The host takes a copy before it gives the context to
    /// [`Serving::call`].
    pub fn abort_slot(&self) -> AbortSlot {
        self.abort.clone()
    }

    /// Tell the host that the first token is out. A plugin does not need it: the host calls it
    /// at the first chunk that is not empty. It runs at most one time.
    pub fn notify_first_token(&self) {
        if let Some(notifier) = &self.first_token {
            notifier.notify();
        }
    }

    /// The signal for the first token, for a plugin that sends it on a path of its own.
    pub fn first_token_notifier(&self) -> Option<&FirstTokenNotifier> {
        self.first_token.as_ref()
    }

    /// The metadata of the request, for example the trace headers.
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }
}

impl Deref for CallContext {
    type Target = dyn AsyncEngineContext;

    fn deref(&self) -> &Self::Target {
        &*self.inner
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use dynamo_runtime::pipeline::{AsyncEngineContextProvider, Context};
    use tokio::sync::watch;

    use super::*;

    fn context() -> CallContext {
        CallContext::new(Context::new(()).context(), None, BTreeMap::new())
    }

    fn counting_abort(ctx: &CallContext) -> Arc<AtomicUsize> {
        let runs = Arc::new(AtomicUsize::new(0));
        let counter = runs.clone();
        ctx.on_abort(move || {
            let counter = counter.clone();
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
            }
        });
        runs
    }

    #[tokio::test]
    async fn an_empty_abort_slot_does_nothing() {
        let ctx = context();
        let slot = ctx.abort_slot();
        assert!(!slot.is_set());
        slot.run().await;
    }

    #[tokio::test]
    async fn the_host_runs_the_abort_that_the_plugin_gave() {
        let ctx = context();
        let slot = ctx.abort_slot();
        let runs = counting_abort(&ctx);
        // The context goes to the plugin and the plugin can drop it. The host keeps the slot.
        drop(ctx);
        assert!(slot.is_set());
        slot.run().await;
        assert_eq!(runs.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_second_abort_replaces_the_first() {
        let ctx = context();
        let slot = ctx.abort_slot();
        let first = counting_abort(&ctx);
        let second = counting_abort(&ctx);
        slot.run().await;
        assert_eq!(first.load(Ordering::SeqCst), 0);
        assert_eq!(second.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn a_context_reads_the_cancel_and_the_probe_mark() {
        let ctx = context().with_probe(true);
        assert!(ctx.is_probe());
        assert!(!ctx.is_stopped());
        ctx.stop_generating();
        assert!(ctx.is_stopped());
        assert!(ctx.metadata().is_empty());
        assert!(ctx.first_token_notifier().is_none());
    }

    #[test]
    fn the_first_token_signal_runs_one_time() {
        let (sender, mut receiver) = watch::channel(false);
        let notifier = FirstTokenNotifier::for_request(Some(sender), None, "", None);
        let ctx = CallContext::new(Context::new(()).context(), notifier, BTreeMap::new());
        ctx.notify_first_token();
        assert!(receiver.has_changed().unwrap());
        assert!(*receiver.borrow_and_update());
        ctx.notify_first_token();
        assert!(!receiver.has_changed().unwrap());
    }
}
