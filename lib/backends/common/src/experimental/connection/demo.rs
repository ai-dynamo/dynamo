// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A whole plugin for a small engine, with each payload, each call shape and each optional part
//! of the interface. An engine crate can start from it. The tests at the end drive the plugin as
//! a host does.
//!
//! [`DemoEngine`] stands for the engine, a service of its own. A real plugin speaks the protocol
//! of its engine over the network. The demo engine runs in the process, so that the demo needs
//! nothing else, and [`DemoPlugin`] finds it by its address.
//!
//! A connection lists three entries of one model, each on its own endpoint:
//!
//! | Endpoint | Payload | Shapes | A call |
//! |---|---|---|---|
//! | `generate` | tokens | one in, many out | gives the token IDs back in reverse order, one chunk for each |
//! | `speech` | frames | one in, many out; many in, many out | `POST /v1/audio/speech` gives the body back in parts; `WS /v1/realtime` gives each text message back in upper case |
//! | `embed` | JSON | one in, one out; many in, one out | gives the number of characters of the `text` of each value in |
//!
//! The optional parts:
//!
//! - Readiness: each entry is on hold while the engine sleeps.
//! - LoRA list, on the tokens entry: the adapters of the engine. The update `load_lora` adds one.
//! - Load, on the tokens entry: the KV blocks in use, each time they change, and a metrics text.
//! - Controls, on the tokens entry: `sleep`, `wake`, `reset_cache` and the update `load_lora`. The
//!   controls are for the whole engine, so one entry has them.
//! - Canary: one for each entry, in the payload of the entry.
//! - KV events: none. The demo engine sends no KV events, so KV-aware routing is off. An engine
//!   that sends them gives one [`KvEventSource`](super::KvEventSource) for each rank.
//! - Loss: [`lost`](EngineConnection::lost) resolves when the engine starts again
//!   ([`DemoEngine::restart`]).
//!
//! The types of the interface are `non_exhaustive`. A plugin in another crate makes them with
//! their constructors and builders, and sets the fields of a default value, as this module does.

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use bytes::BytesMut;
use futures::StreamExt;
use parking_lot::Mutex;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use super::{
    CallContext, Canary, ComponentSnapshot, ControlHandler, ControlInfo, ControlKind, Controls,
    Description, EngineConnection, EnginePlugin, EngineTarget, Entry, EntryList, EntryServing,
    Frame, FrameHead, FrameKind, FrameReplyHead, Frames, FramesDescription, HostKind, ItemStream,
    Json, JsonHead, LLMEngineOutput, LoadSource, LoraAdapter, ModelRule, Operation,
    PreprocessedRequest, ReplyStream, Serving, Shapes, TokenDescription, TokenHead, TokenInput,
    Tokens,
};
use crate::engine::{LLMEngineOutputExt, StopConditions, chunk, usage};
use crate::error::{DynamoError, ErrorType, cannot_connect, engine_shutdown, invalid_argument};
use crate::plugins::{EngineParameters, EngineProviderError};

/// The model of the demo engine.
pub const DEMO_MODEL: &str = "demo-model";

/// The size of a KV block of the demo engine, in tokens.
const BLOCK_SIZE: u32 = 16;

/// The number of KV blocks of the demo engine.
const TOTAL_BLOCKS: u64 = 1024;

/// The demo engine. Clones share the engine.
#[derive(Clone)]
pub struct DemoEngine {
    state: Arc<EngineState>,
}

struct EngineState {
    address: String,
    awake: watch::Sender<bool>,
    adapters: watch::Sender<Vec<String>>,
    used_blocks: watch::Sender<u64>,
    /// The current run of the engine. It ends when the engine starts again.
    run: Mutex<CancellationToken>,
    aborted: Mutex<Vec<String>>,
}

impl DemoEngine {
    /// An engine at `address`. It is awake and has no LoRA adapter.
    pub fn new(address: impl Into<String>) -> Self {
        Self {
            state: Arc::new(EngineState {
                address: address.into(),
                awake: watch::Sender::new(true),
                adapters: watch::Sender::new(Vec::new()),
                used_blocks: watch::Sender::new(0),
                run: Mutex::new(CancellationToken::new()),
                aborted: Mutex::new(Vec::new()),
            }),
        }
    }

    pub fn address(&self) -> &str {
        &self.state.address
    }

    /// Start the engine again. Each connection to it is lost. The engine is awake and has no
    /// LoRA adapter.
    pub fn restart(&self) {
        // Reset the state before the new run starts: a `connect` that reads the new run reads
        // the new state too.
        self.state.adapters.send_replace(Vec::new());
        self.state.awake.send_replace(true);
        let previous = std::mem::replace(&mut *self.state.run.lock(), CancellationToken::new());
        previous.cancel();
    }

    pub fn is_awake(&self) -> bool {
        *self.state.awake.borrow()
    }

    /// The request IDs of the calls that the engine stopped after a cancel.
    pub fn aborted(&self) -> Vec<String> {
        self.state.aborted.lock().clone()
    }

    // The API that the plugin uses, and the only part of the engine that it reads. A real engine
    // gives it over the network. A value that the engine changes comes as a watch here; a
    // networked plugin feeds a watch of its own from the engine, with a task that ends with the
    // connection, as `follow_adapters` does.

    fn current_run(&self) -> CancellationToken {
        self.state.run.lock().clone()
    }

    /// True while the engine is awake.
    fn status(&self) -> watch::Receiver<bool> {
        self.state.awake.subscribe()
    }

    fn set_awake(&self, awake: bool) {
        self.state.awake.send_replace(awake);
    }

    /// The names of the loaded LoRA adapters.
    fn adapters(&self) -> watch::Receiver<Vec<String>> {
        self.state.adapters.subscribe()
    }

    fn load_adapter(&self, name: &str) {
        self.state.adapters.send_if_modified(|adapters| {
            let new = !adapters.iter().any(|adapter| adapter == name);
            if new {
                adapters.push(name.to_string());
            }
            new
        });
    }

    /// The number of KV blocks in use.
    fn used_blocks(&self) -> watch::Receiver<u64> {
        self.state.used_blocks.subscribe()
    }

    /// Take the KV blocks of a prompt. The engine frees them when the call drops them.
    fn allocate(&self, prompt_tokens: usize) -> Blocks {
        let count = (prompt_tokens as u64).div_ceil(u64::from(BLOCK_SIZE));
        self.state.used_blocks.send_modify(|used| *used += count);
        Blocks {
            state: self.state.clone(),
            count,
        }
    }

    fn abort(&self, request_id: &str) {
        self.state.aborted.lock().push(request_id.to_string());
    }
}

/// The KV blocks of one call.
struct Blocks {
    state: Arc<EngineState>,
    count: u64,
}

impl Drop for Blocks {
    fn drop(&mut self) {
        self.state
            .used_blocks
            .send_modify(|used| *used = used.saturating_sub(self.count));
    }
}

/// The settings of the operator for the demo engine type.
#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DemoParameters {
    /// The size of each part of a speech reply, in bytes.
    pub part_bytes: usize,
}

impl Default for DemoParameters {
    fn default() -> Self {
        Self { part_bytes: 4096 }
    }
}

impl DemoParameters {
    fn read(parameters: &EngineParameters) -> Result<Self, EngineProviderError> {
        let parameters: Self = parameters.deserialize()?;
        if parameters.part_bytes == 0 {
            return Err(EngineProviderError::new("part_bytes must be above zero"));
        }
        Ok(parameters)
    }
}

/// The plugin of the demo engine type. It reaches the engines of its list by their address.
pub struct DemoPlugin {
    engines: HashMap<String, DemoEngine>,
}

impl DemoPlugin {
    pub fn new(engines: impl IntoIterator<Item = DemoEngine>) -> Self {
        Self {
            engines: engines
                .into_iter()
                .map(|engine| (engine.address().to_string(), engine))
                .collect(),
        }
    }
}

#[async_trait]
impl EnginePlugin for DemoPlugin {
    fn hosts(&self) -> &[HostKind] {
        &[HostKind::Direct, HostKind::Sidecar]
    }

    /// The host calls it when it starts, so that bad settings stop the host before any connect.
    fn validate(&self, parameters: &EngineParameters) -> Result<(), EngineProviderError> {
        DemoParameters::read(parameters).map(drop)
    }

    async fn connect(
        &self,
        target: &EngineTarget,
    ) -> Result<Box<dyn EngineConnection>, DynamoError> {
        // An invalid-argument error of `connect` is a configuration error.
        let parameters = DemoParameters::read(&target.parameters)
            .map_err(|error| invalid_argument(error.to_string()))?;
        // A real plugin dials the address. An error is normal while the engine starts: the host
        // calls `connect` again.
        let engine = self.engines.get(target.url()).cloned().ok_or_else(|| {
            cannot_connect(format!("no demo engine listens at {:?}", target.url()))
        })?;
        // Read the run first: a restart after this point resolves `lost`, so what this
        // connection reads below is never stale without a loss.
        let run = engine.current_run();
        let closed = CancellationToken::new();
        let loras = follow_adapters(&engine, &closed, &run);
        let entries = vec![
            tokens_entry(&engine, &closed, loras)?,
            frames_entry(&engine, &closed, parameters.part_bytes),
            json_entry(&engine, &closed),
        ];
        Ok(Box::new(DemoConnection {
            entries: EntryList::new(entries),
            run,
            closed,
        }))
    }
}

struct DemoConnection {
    entries: EntryList,
    run: CancellationToken,
    closed: CancellationToken,
}

#[async_trait]
impl EngineConnection for DemoConnection {
    fn entries(&self) -> Vec<Entry> {
        self.entries.take()
    }

    async fn lost(&self) -> DynamoError {
        // The run is state, not an event: a restart before this call resolves it at once, and
        // each later call too. Waiting on a token is cancel safe.
        self.run.cancelled().await;
        engine_shutdown("the demo engine started again")
    }

    async fn close(&self) {
        // Close the client: each new call fails. The engine runs on.
        self.closed.cancel();
    }
}

/// The check before a call. An error before the first item says that the engine did not take
/// the call, and its class tells the router what to do.
fn admit(engine: &DemoEngine, closed: &CancellationToken) -> Result<(), DynamoError> {
    if closed.is_cancelled() {
        return Err(cannot_connect(
            "the connection to the demo engine is closed",
        ));
    }
    if !engine.is_awake() {
        // A call that a router placed before the hold can still arrive.
        return Err(DynamoError::builder()
            .error_type(ErrorType::WorkerUnavailable)
            .message("the demo engine sleeps")
            .build());
    }
    Ok(())
}

/// The LoRA list of the entry. The engine owns the list, so each connection follows it, and an
/// update through one connection reaches the list of each. The task ends with the connection, or
/// when the host drops the list.
fn follow_adapters(
    engine: &DemoEngine,
    closed: &CancellationToken,
    run: &CancellationToken,
) -> watch::Receiver<Vec<LoraAdapter>> {
    let mut adapters = engine.adapters();
    let (sender, list) = watch::channel(lora_adapters(&adapters.borrow_and_update()));
    let closed = closed.clone();
    let run = run.clone();
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = closed.cancelled() => return,
                _ = run.cancelled() => return,
                _ = sender.closed() => return,
                changed = adapters.changed() => {
                    if changed.is_err() {
                        return;
                    }
                    sender.send_replace(lora_adapters(&adapters.borrow_and_update()));
                }
            }
        }
    });
    list
}

fn lora_adapters(names: &[String]) -> Vec<LoraAdapter> {
    names
        .iter()
        .map(|name| {
            LoraAdapter::new(name.clone()).with_card(HashMap::from([(
                "base_model".to_string(),
                json!(DEMO_MODEL),
            )]))
        })
        .collect()
}

// The tokens entry.

// A plugin in another crate sets the fields of a default `TokenDescription`: the type is
// `non_exhaustive`, so a struct literal does not compile there.
#[allow(clippy::field_reassign_with_default)]
fn tokens_entry(
    engine: &DemoEngine,
    closed: &CancellationToken,
    loras: watch::Receiver<Vec<LoraAdapter>>,
) -> Result<Entry, DynamoError> {
    let mut tokens = TokenDescription::default();
    tokens.context_length = Some(4096);
    tokens.kv_cache_block_size = Some(BLOCK_SIZE);
    tokens.total_kv_blocks = Some(TOTAL_BLOCKS);
    tokens.max_num_seqs = Some(64);
    let description = Description::new(DEMO_MODEL)
        .with_model_aliases(vec!["demo".to_string()])
        .with_endpoint("generate")
        .with_endpoint_types("chat,completions")
        .with_shapes(Shapes::ONE_IN_MANY_OUT)
        .with_tokens(tokens);
    let controls = Controls::new(Arc::new(DemoControls {
        engine: engine.clone(),
    }))
    .with_controls(vec![
        ControlInfo::new("sleep", ControlKind::HoldBefore),
        ControlInfo::new("wake", ControlKind::ResumeAfter),
        ControlInfo::new("reset_cache", ControlKind::Plain),
    ])
    .with_updates(vec!["load_lora".to_string()]);
    let serving = Arc::new(ReverseTokens {
        engine: engine.clone(),
        closed: closed.clone(),
    });
    Ok(Entry::new(description, EntryServing::Tokens(serving))
        .with_readiness(engine.status())
        .with_loras(loras)
        .with_load(load_source(engine))
        .with_controls(controls)
        .with_canary(Canary::tokens(canary_request()?)))
}

fn canary_request() -> Result<PreprocessedRequest, DynamoError> {
    PreprocessedRequest::builder()
        .model(DEMO_MODEL.to_string())
        .token_ids(vec![1])
        .stop_conditions(StopConditions {
            max_tokens: Some(1),
            ..Default::default()
        })
        .sampling_options(Default::default())
        .output_options(Default::default())
        .build()
        .map_err(|error| invalid_argument(format!("the canary request: {error}")))
}

/// The load of rank 0: one value each time the KV blocks in use change.
fn load_source(engine: &DemoEngine) -> LoadSource {
    let mut used = engine.used_blocks();
    let values = async_stream::stream! {
        loop {
            let used_blocks = *used.borrow_and_update();
            yield ComponentSnapshot {
                kv_used_blocks: used_blocks,
                kv_total_blocks: TOTAL_BLOCKS,
                gpu_cache_usage: used_blocks as f32 / TOTAL_BLOCKS as f32,
                kv_cache_hit_rate: None,
                dp_rank: 0,
            };
            if used.changed().await.is_err() {
                break;
            }
        }
    };
    // The host calls the metrics text at each scrape, so it reads the last value and does not
    // block.
    let metrics = engine.used_blocks();
    LoadSource::new(vec![0], values.boxed()).with_metrics_text(Arc::new(move || {
        format!(
            "# TYPE demo_used_blocks gauge\ndemo_used_blocks {}\n",
            *metrics.borrow()
        )
    }))
}

struct ReverseTokens {
    engine: DemoEngine,
    closed: CancellationToken,
}

#[async_trait]
impl Serving<Tokens> for ReverseTokens {
    async fn call(
        &self,
        head: TokenHead,
        input: ItemStream<TokenInput>,
        ctx: CallContext,
    ) -> Result<((), ReplyStream<LLMEngineOutput>), DynamoError> {
        admit(&self.engine, &self.closed)?;
        // Give the abort before the first await. The host runs it after a cancel, in the order
        // that the role needs.
        let engine = self.engine.clone();
        let request_id = ctx.id().to_string();
        ctx.on_abort(move || {
            let engine = engine.clone();
            let request_id = request_id.clone();
            async move { engine.abort(&request_id) }
        });
        // The entry takes one item in, so the head and the first item are the whole request.
        let request = head.into_request(input).await?;
        if request.token_ids.is_empty() {
            return Err(invalid_argument("a demo request needs one token at least"));
        }
        let blocks = self.engine.allocate(request.token_ids.len());
        let reply: Vec<u32> = request.token_ids.iter().rev().copied().collect();
        let limit = request
            .stop_conditions
            .max_tokens
            .map_or(reply.len(), |max| reply.len().min(max as usize));
        let prompt_tokens = u32::try_from(request.token_ids.len()).unwrap_or(u32::MAX);
        let context = ctx.inner_arc();
        let stream = async_stream::stream! {
            // The stream holds the blocks, so the engine frees them when the call ends.
            let _blocks = blocks;
            let mut sent = 0;
            for id in reply.iter().take(limit).copied() {
                if context.is_stopped() {
                    yield Ok(LLMEngineOutput::cancelled());
                    return;
                }
                sent += 1;
                yield Ok(chunk::token(id));
            }
            // A cancel after the last token ends the call as cancelled too.
            if context.is_stopped() {
                yield Ok(LLMEngineOutput::cancelled());
                return;
            }
            // The stream ends with one terminal chunk.
            let last = if limit < reply.len() {
                LLMEngineOutput::length()
            } else {
                LLMEngineOutput::stop()
            };
            yield Ok(last.with_usage(usage(prompt_tokens, sent)));
        };
        Ok(((), Box::pin(stream)))
    }
}

struct DemoControls {
    engine: DemoEngine,
}

#[async_trait]
impl ControlHandler for DemoControls {
    async fn validate(&self, name: &str, body: &Value) -> Result<(), DynamoError> {
        // Change nothing: the host calls it before it holds the entries, so that a bad request
        // starts no hold.
        if !matches!(name, "sleep" | "wake" | "reset_cache") {
            return Err(invalid_argument(format!(
                "the demo engine has no control {name:?}"
            )));
        }
        if !(body.is_null() || body.as_object().is_some_and(serde_json::Map::is_empty)) {
            return Err(invalid_argument(format!(
                "the control {name:?} takes no body"
            )));
        }
        Ok(())
    }

    async fn apply(&self, name: &str, body: Value) -> Result<Value, DynamoError> {
        self.validate(name, &body).await?;
        // The host holds each entry before `sleep` and ends the hold after `wake`, when the
        // readiness of the engine is true again.
        match name {
            "sleep" => self.engine.set_awake(false),
            "wake" => self.engine.set_awake(true),
            _ => {}
        }
        Ok(json!({ "control": name, "awake": self.engine.is_awake() }))
    }

    async fn update(&self, name: &str, body: Value) -> Result<Value, DynamoError> {
        if name != "load_lora" {
            return Err(invalid_argument(format!(
                "the demo engine has no update {name:?}"
            )));
        }
        let adapter = body
            .get("name")
            .and_then(Value::as_str)
            .filter(|adapter| !adapter.is_empty())
            .ok_or_else(|| invalid_argument("load_lora needs a name"))?;
        // The LoRA list of each connection follows the engine.
        self.engine.load_adapter(adapter);
        Ok(json!({ "loaded": adapter }))
    }
}

// The frames entry.

fn speech() -> Operation {
    Operation::new("POST", "/v1/audio/speech")
}

/// A WebSocket operation finds the model in the query or a header, not in the body.
fn realtime() -> Operation {
    Operation::new("WS", "/v1/realtime").with_model_rule(ModelRule::Query("model".to_string()))
}

fn frames_entry(engine: &DemoEngine, closed: &CancellationToken, part_bytes: usize) -> Entry {
    let description = Description::new(DEMO_MODEL)
        .with_endpoint("speech")
        .with_shapes(Shapes::ONE_IN_MANY_OUT.union(Shapes::MANY_IN_MANY_OUT))
        .with_frames(
            FramesDescription::default()
                .with_operations(vec![speech(), realtime()])
                .with_forwarded_headers(vec!["x-request-id".to_string()]),
        );
    let canary = Canary::Frames {
        head: FrameHead::new(&speech(), "/v1/audio/speech").with_model(DEMO_MODEL),
        input: vec![Frame::binary("ping"), Frame::close(Some(0), None)],
    };
    let serving = Arc::new(DemoFrames {
        engine: engine.clone(),
        closed: closed.clone(),
        part_bytes,
    });
    Entry::new(description, EntryServing::Frames(serving))
        .with_readiness(engine.status())
        .with_canary(canary)
}

struct DemoFrames {
    engine: DemoEngine,
    closed: CancellationToken,
    part_bytes: usize,
}

#[async_trait]
impl Serving<Frames> for DemoFrames {
    async fn call(
        &self,
        head: FrameHead,
        input: ItemStream<Frame>,
        ctx: CallContext,
    ) -> Result<(FrameReplyHead, ReplyStream<Frame>), DynamoError> {
        admit(&self.engine, &self.closed)?;
        if head
            .model
            .as_deref()
            .is_some_and(|model| model != DEMO_MODEL)
        {
            return Ok(reply_without_body(404));
        }
        // The head names the declared operation that the call matched. Select the handler by
        // it, and do not match the path again.
        if head.operation == speech().route() {
            Ok(speech_reply(input, self.part_bytes, ctx).await)
        } else if head.operation == realtime().route() {
            Ok(realtime_session(input, ctx))
        } else {
            Err(invalid_argument(format!(
                "the demo engine has no operation {}",
                head.operation
            )))
        }
    }
}

fn reply_without_body(status: u16) -> (FrameReplyHead, ReplyStream<Frame>) {
    let close = futures::stream::once(async { Ok(Frame::close(Some(0), None)) });
    (FrameReplyHead::new(status), close.boxed())
}

/// One in, many out. The frames of one direction of an HTTP exchange are the body, in order, and
/// a close frame ends it. The frame borders have no meaning.
async fn speech_reply(
    mut input: ItemStream<Frame>,
    part_bytes: usize,
    ctx: CallContext,
) -> (FrameReplyHead, ReplyStream<Frame>) {
    let mut body = BytesMut::new();
    while let Some(frame) = input.next().await {
        if frame.kind == FrameKind::Close {
            break;
        }
        body.extend_from_slice(&frame.data);
    }
    let body = body.freeze();
    let context = ctx.inner_arc();
    let stream = async_stream::stream! {
        for start in (0..body.len()).step_by(part_bytes) {
            // After a cancel the call ends. The host tells the client.
            if context.is_stopped() {
                return;
            }
            yield Ok(Frame::binary(body.slice(start..body.len().min(start + part_bytes))));
        }
        yield Ok(Frame::close(Some(0), None));
    };
    let mut head = FrameReplyHead::new(200);
    head.headers.push((
        "content-type".to_string(),
        "application/octet-stream".to_string(),
    ));
    (head, Box::pin(stream))
}

/// Many in, many out at the same time: each message in gets its answer at once.
fn realtime_session(
    mut input: ItemStream<Frame>,
    ctx: CallContext,
) -> (FrameReplyHead, ReplyStream<Frame>) {
    let context = ctx.inner_arc();
    let stream = async_stream::stream! {
        loop {
            let frame = tokio::select! {
                _ = context.stopped() => return,
                frame = input.next() => frame,
            };
            let Some(frame) = frame else {
                // The client ended its direction with no close frame.
                yield Ok(Frame::close(Some(1000), None));
                return;
            };
            match frame.kind {
                FrameKind::Text => {
                    let text = String::from_utf8_lossy(&frame.data).to_uppercase();
                    yield Ok(Frame::text(text));
                }
                FrameKind::Binary => yield Ok(frame),
                FrameKind::Close => {
                    yield Ok(Frame::close(frame.code, frame.reason));
                    return;
                }
            }
        }
    };
    (FrameReplyHead::new(101), Box::pin(stream))
}

// The JSON entry.

fn json_entry(engine: &DemoEngine, closed: &CancellationToken) -> Entry {
    let description = Description::new(DEMO_MODEL)
        .with_endpoint("embed")
        .with_shapes(Shapes::ONE_IN_ONE_OUT.union(Shapes::MANY_IN_ONE_OUT));
    let canary = Canary::Json {
        head: JsonHead::new(DEMO_MODEL),
        input: vec![json!({ "text": "ping" })],
    };
    let serving = Arc::new(CountCharacters {
        engine: engine.clone(),
        closed: closed.clone(),
    });
    Entry::new(description, EntryServing::Json(serving))
        .with_readiness(engine.status())
        .with_canary(canary)
}

struct CountCharacters {
    engine: DemoEngine,
    closed: CancellationToken,
}

#[async_trait]
impl Serving<Json> for CountCharacters {
    /// One value in or many, and one value out: the call reads each value before it replies.
    async fn call(
        &self,
        head: JsonHead,
        mut input: ItemStream<Value>,
        _ctx: CallContext,
    ) -> Result<((), ReplyStream<Value>), DynamoError> {
        admit(&self.engine, &self.closed)?;
        let mut values = 0;
        let mut characters = 0;
        while let Some(value) = input.next().await {
            let text = value
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid_argument("each value needs a text"))?;
            values += 1;
            characters += text.chars().count();
        }
        if values == 0 {
            return Err(invalid_argument("a call needs one value at least"));
        }
        let reply = json!({ "model": head.model, "values": values, "characters": characters });
        Ok(((), futures::stream::once(async { Ok(reply) }).boxed()))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::time::Duration;

    use dynamo_runtime::pipeline::{AsyncEngineContextProvider, Context};
    use futures::stream;

    use super::*;
    use crate::engine::FinishReason;
    use crate::error::BackendError;
    use crate::worker::WorkerConfig;

    const ADDRESS: &str = "demo://engine-0";

    fn target(address: &str) -> EngineTarget {
        EngineTarget::new(address, HostKind::Sidecar, WorkerConfig::default())
    }

    fn context() -> CallContext {
        CallContext::new(Context::new(()).context(), None, BTreeMap::new())
    }

    fn error_type(error: &DynamoError) -> ErrorType {
        error.error_type()
    }

    /// A connection to `engine`, and its entries by endpoint name.
    async fn connect(engine: &DemoEngine) -> (Box<dyn EngineConnection>, HashMap<String, Entry>) {
        let plugin = DemoPlugin::new([engine.clone()]);
        let connection = plugin.connect(&target(ADDRESS)).await.expect("connect");
        let entries = connection
            .entries()
            .into_iter()
            .map(|entry| (entry.description.endpoint.clone().unwrap(), entry))
            .collect();
        (connection, entries)
    }

    fn tokens(entry: &Entry) -> Arc<dyn Serving<Tokens>> {
        match &entry.serving {
            EntryServing::Tokens(serving) => serving.clone(),
            other => panic!("a tokens entry, not {}", other.payload_name()),
        }
    }

    fn frames(entry: &Entry) -> Arc<dyn Serving<Frames>> {
        match &entry.serving {
            EntryServing::Frames(serving) => serving.clone(),
            other => panic!("a frames entry, not {}", other.payload_name()),
        }
    }

    fn json_serving(entry: &Entry) -> Arc<dyn Serving<Json>> {
        match &entry.serving {
            EntryServing::Json(serving) => serving.clone(),
            other => panic!("a JSON entry, not {}", other.payload_name()),
        }
    }

    fn request(token_ids: Vec<u32>, max_tokens: Option<u32>) -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model(DEMO_MODEL.to_string())
            .token_ids(token_ids)
            .stop_conditions(StopConditions {
                max_tokens,
                ..Default::default()
            })
            .sampling_options(Default::default())
            .output_options(Default::default())
            .build()
            .unwrap()
    }

    /// A token call with one item in, as the hosts send it.
    async fn token_call(
        entry: &Entry,
        request: PreprocessedRequest,
        ctx: CallContext,
    ) -> Result<Vec<LLMEngineOutput>, DynamoError> {
        let (head, item) = TokenHead::split(request);
        let ((), reply) = tokens(entry)
            .call(head, stream::iter([item]).boxed(), ctx)
            .await?;
        Ok(reply.map(|chunk| chunk.unwrap()).collect().await)
    }

    async fn frame_call(
        entry: &Entry,
        head: FrameHead,
        input: Vec<Frame>,
    ) -> (FrameReplyHead, Vec<Frame>) {
        let (reply_head, reply) = frames(entry)
            .call(head, stream::iter(input).boxed(), context())
            .await
            .unwrap();
        (
            reply_head,
            reply.map(|frame| frame.unwrap()).collect().await,
        )
    }

    #[test]
    fn the_host_checks_the_parameters_when_it_starts() {
        let plugin = DemoPlugin::new([]);
        assert!(plugin.validate(&EngineParameters::empty()).is_ok());
        let good = EngineParameters::from_json(r#"{"part_bytes": 2}"#).unwrap();
        assert!(plugin.validate(&good).is_ok());
        for bad in [r#"{"part_bytes": 0}"#, r#"{"voice": "alto"}"#] {
            let parameters = EngineParameters::from_json(bad).unwrap();
            assert!(plugin.validate(&parameters).is_err(), "{bad}");
        }
    }

    #[tokio::test]
    async fn connect_reaches_the_engine_at_the_address_and_lists_three_entries() {
        let engine = DemoEngine::new(ADDRESS);
        let plugin = DemoPlugin::new([engine.clone()]);

        let error = plugin
            .connect(&target("demo://nowhere"))
            .await
            .err()
            .expect("no engine there");
        assert_eq!(
            error_type(&error),
            ErrorType::Backend(BackendError::CannotConnect)
        );
        let bad = target(ADDRESS)
            .with_parameters(EngineParameters::from_json(r#"{"part_bytes": 0}"#).unwrap());
        let error = plugin.connect(&bad).await.err().expect("bad parameters");
        assert_eq!(
            error_type(&error),
            ErrorType::Backend(BackendError::InvalidArgument)
        );

        let connection = plugin.connect(&target(ADDRESS)).await.unwrap();
        let entries = connection.entries();
        let listed: Vec<_> = entries
            .iter()
            .map(|entry| {
                (
                    entry.description.endpoint.clone().unwrap(),
                    entry.payload_name(),
                    entry.description.shapes.to_string(),
                )
            })
            .collect();
        assert_eq!(
            listed,
            [
                (
                    "generate".to_string(),
                    "tokens",
                    "one-in/many-out".to_string()
                ),
                (
                    "speech".to_string(),
                    "frames",
                    "one-in/many-out, many-in/many-out".to_string()
                ),
                (
                    "embed".to_string(),
                    "json",
                    "one-in/one-out, many-in/one-out".to_string()
                ),
            ]
        );
        assert!(
            entries
                .iter()
                .all(|entry| entry.description.model == DEMO_MODEL)
        );
        assert!(connection.entries().is_empty(), "the entries come one time");
    }

    #[tokio::test]
    async fn a_token_call_gives_the_tokens_back_in_reverse_order() {
        let engine = DemoEngine::new(ADDRESS);
        let (_connection, entries) = connect(&engine).await;
        let generate = &entries["generate"];

        let chunks = token_call(generate, request(vec![1, 2, 3], None), context())
            .await
            .unwrap();
        let ids: Vec<u32> = chunks
            .iter()
            .flat_map(|chunk| chunk.token_ids.clone())
            .collect();
        assert_eq!(ids, [3, 2, 1]);
        let last = chunks.last().unwrap();
        assert_eq!(last.finish_reason, Some(FinishReason::Stop));
        assert_eq!(last.completion_usage.as_ref().unwrap().completion_tokens, 3);

        let chunks = token_call(generate, request(vec![1, 2, 3], Some(2)), context())
            .await
            .unwrap();
        let ids: Vec<u32> = chunks
            .iter()
            .flat_map(|chunk| chunk.token_ids.clone())
            .collect();
        assert_eq!(ids, [3, 2]);
        assert_eq!(
            chunks.last().unwrap().finish_reason,
            Some(FinishReason::Length)
        );
    }

    #[tokio::test]
    async fn a_cancelled_token_call_ends_and_the_host_runs_its_abort() {
        let engine = DemoEngine::new(ADDRESS);
        let (_connection, entries) = connect(&engine).await;
        let ctx = context();
        let request_id = ctx.id().to_string();
        let slot = ctx.abort_slot();
        let canceller = ctx.inner_arc();

        let (head, item) = TokenHead::split(request(vec![1, 2, 3], None));
        let ((), mut reply) = tokens(&entries["generate"])
            .call(head, stream::iter([item]).boxed(), ctx)
            .await
            .unwrap();
        canceller.stop_generating();
        let first = reply.next().await.unwrap().unwrap();
        assert_eq!(first.finish_reason, Some(FinishReason::Cancelled));
        assert!(
            reply.next().await.is_none(),
            "no item after the terminal chunk"
        );

        assert!(slot.is_set());
        slot.run().await;
        assert_eq!(engine.aborted(), [request_id]);

        // A cancel after the last token ends the call as cancelled too.
        let ctx = context();
        let canceller = ctx.inner_arc();
        let (head, item) = TokenHead::split(request(vec![7], None));
        let ((), mut reply) = tokens(&entries["generate"])
            .call(head, stream::iter([item]).boxed(), ctx)
            .await
            .unwrap();
        assert_eq!(reply.next().await.unwrap().unwrap().token_ids, [7]);
        canceller.stop_generating();
        let last = reply.next().await.unwrap().unwrap();
        assert_eq!(last.finish_reason, Some(FinishReason::Cancelled));
        assert!(reply.next().await.is_none());
    }

    #[tokio::test]
    async fn a_speech_call_gives_the_body_back_in_parts() {
        let engine = DemoEngine::new(ADDRESS);
        let plugin = DemoPlugin::new([engine.clone()]);
        let speech_target = target(ADDRESS)
            .with_parameters(EngineParameters::from_json(r#"{"part_bytes": 2}"#).unwrap());
        let connection = plugin.connect(&speech_target).await.unwrap();
        let entries = connection.entries();
        let speech_entry = &entries[1];

        let head = FrameHead::new(&speech(), "/v1/audio/speech").with_model(DEMO_MODEL);
        let body = vec![
            Frame::binary("hel"),
            Frame::binary("lo"),
            Frame::close(Some(0), None),
        ];
        let (reply_head, reply) = frame_call(speech_entry, head, body).await;
        assert_eq!(reply_head.status, 200);
        assert_eq!(
            reply,
            [
                Frame::binary("he"),
                Frame::binary("ll"),
                Frame::binary("o"),
                Frame::close(Some(0), None),
            ]
        );

        let other_model = FrameHead::new(&speech(), "/v1/audio/speech").with_model("other");
        let (reply_head, reply) = frame_call(speech_entry, other_model, Vec::new()).await;
        assert_eq!(reply_head.status, 404);
        assert_eq!(reply, [Frame::close(Some(0), None)]);
    }

    #[tokio::test]
    async fn a_realtime_session_answers_each_message() {
        let engine = DemoEngine::new(ADDRESS);
        let (_connection, entries) = connect(&engine).await;
        let speech_entry = frames(&entries["speech"]);
        let head = || {
            FrameHead::new(&realtime(), "/v1/realtime")
                .with_query("model=demo-model")
                .with_model(DEMO_MODEL)
        };

        // The client sends each message after the answer to the one before, and its direction
        // stays open.
        let (client, input) = futures::channel::mpsc::unbounded();
        let (reply_head, mut reply) = speech_entry
            .call(head(), input.boxed(), context())
            .await
            .unwrap();
        assert_eq!(reply_head.status, 101);
        for (message, answer) in [
            (Frame::text("hi"), Frame::text("HI")),
            (Frame::binary(vec![1u8, 2]), Frame::binary(vec![1u8, 2])),
            (Frame::text("there"), Frame::text("THERE")),
            (
                Frame::close(Some(1000), Some("bye".to_string())),
                Frame::close(Some(1000), Some("bye".to_string())),
            ),
        ] {
            client.unbounded_send(message).unwrap();
            let next = tokio::time::timeout(Duration::from_secs(5), reply.next())
                .await
                .expect("an answer while the client waits");
            assert_eq!(next.unwrap().unwrap(), answer);
        }
        assert!(reply.next().await.is_none(), "the close ends the session");

        // A client that ends its direction with no close frame gets a normal close.
        let (client, input) = futures::channel::mpsc::unbounded::<Frame>();
        drop(client);
        let (_, mut reply) = speech_entry
            .call(head(), input.boxed(), context())
            .await
            .unwrap();
        assert_eq!(
            reply.next().await.unwrap().unwrap(),
            Frame::close(Some(1000), None)
        );
    }

    #[tokio::test]
    async fn a_json_call_takes_one_value_or_many() {
        let engine = DemoEngine::new(ADDRESS);
        let (_connection, entries) = connect(&engine).await;
        let embed = json_serving(&entries["embed"]);

        for (input, values, characters) in [
            (vec![json!({ "text": "hello" })], 1, 5),
            (
                vec![json!({ "text": "ab" }), json!({ "text": "cde" })],
                2,
                5,
            ),
        ] {
            let ((), reply) = embed
                .call(
                    JsonHead::new(DEMO_MODEL),
                    stream::iter(input).boxed(),
                    context(),
                )
                .await
                .unwrap();
            let reply: Vec<Value> = reply.map(|value| value.unwrap()).collect().await;
            assert_eq!(
                reply,
                [json!({ "model": DEMO_MODEL, "values": values, "characters": characters })]
            );
        }

        let error = embed
            .call(
                JsonHead::new(DEMO_MODEL),
                stream::iter([json!({ "size": 3 })]).boxed(),
                context(),
            )
            .await
            .err()
            .expect("a value with no text");
        assert_eq!(
            error_type(&error),
            ErrorType::Backend(BackendError::InvalidArgument)
        );
    }

    #[tokio::test]
    async fn each_entry_serves_its_own_canary() {
        let engine = DemoEngine::new(ADDRESS);
        let (_connection, entries) = connect(&engine).await;
        for entry in entries.values() {
            let canary = entry.canary.clone().expect("each entry has a canary");
            assert_eq!(canary.payload_name(), entry.payload_name());
            let probe = context().with_probe(true);
            match canary {
                Canary::Tokens { head, input } => {
                    let ((), reply) = tokens(entry)
                        .call(head, stream::iter([input]).boxed(), probe)
                        .await
                        .unwrap();
                    let chunks: Vec<_> = reply.collect().await;
                    assert!(
                        chunks
                            .last()
                            .unwrap()
                            .as_ref()
                            .unwrap()
                            .finish_reason
                            .is_some()
                    );
                }
                Canary::Frames { head, input } => {
                    let (reply_head, reply) = frames(entry)
                        .call(head, stream::iter(input).boxed(), probe)
                        .await
                        .unwrap();
                    assert_eq!(reply_head.status, 200);
                    let reply: Vec<_> = reply.collect().await;
                    assert_eq!(
                        reply.last().unwrap().as_ref().unwrap().kind,
                        FrameKind::Close
                    );
                }
                Canary::Json { head, input } => {
                    let ((), reply) = json_serving(entry)
                        .call(head, stream::iter(input).boxed(), probe)
                        .await
                        .unwrap();
                    assert_eq!(reply.collect::<Vec<_>>().await.len(), 1);
                }
            }
        }
    }

    #[tokio::test]
    async fn sleep_puts_each_entry_on_hold_and_wake_ends_the_hold() {
        let engine = DemoEngine::new(ADDRESS);
        let (_connection, entries) = connect(&engine).await;
        let generate = &entries["generate"];
        let controls = generate
            .controls
            .clone()
            .expect("the tokens entry has the controls");
        let kinds: Vec<_> = controls
            .controls
            .iter()
            .map(|control| (control.name.as_str(), control.kind))
            .collect();
        assert_eq!(
            kinds,
            [
                ("sleep", ControlKind::HoldBefore),
                ("wake", ControlKind::ResumeAfter),
                ("reset_cache", ControlKind::Plain),
            ]
        );
        let with_controls = entries.values().filter(|entry| entry.controls.is_some());
        assert_eq!(
            with_controls.count(),
            1,
            "one entry has the controls of the engine"
        );

        // `validate` changes nothing.
        assert!(
            controls
                .handler
                .validate("dance", &Value::Null)
                .await
                .is_err()
        );
        assert!(
            controls
                .handler
                .validate("sleep", &json!({ "level": 2 }))
                .await
                .is_err()
        );
        controls
            .handler
            .validate("sleep", &Value::Null)
            .await
            .unwrap();
        assert!(engine.is_awake());

        controls.handler.apply("sleep", Value::Null).await.unwrap();
        for entry in entries.values() {
            assert!(
                !*entry.readiness.as_ref().unwrap().borrow(),
                "each entry holds"
            );
        }
        let error = token_call(generate, request(vec![1], None), context())
            .await
            .expect_err("a call on hold");
        assert_eq!(error_type(&error), ErrorType::WorkerUnavailable);

        controls.handler.apply("wake", Value::Null).await.unwrap();
        assert!(*generate.readiness.as_ref().unwrap().borrow());
        assert!(
            token_call(generate, request(vec![1], None), context())
                .await
                .is_ok()
        );
    }

    #[tokio::test]
    async fn a_lora_update_changes_the_list_of_each_connection() {
        let engine = DemoEngine::new(ADDRESS);
        let (_first, first_entries) = connect(&engine).await;
        let (_second, second_entries) = connect(&engine).await;
        let mut lists: Vec<_> = [&first_entries, &second_entries]
            .into_iter()
            .map(|entries| {
                entries["generate"]
                    .loras
                    .clone()
                    .expect("the tokens entry has a LoRA list")
            })
            .collect();
        for list in &mut lists {
            assert!(list.borrow_and_update().is_empty());
        }
        let controls = first_entries["generate"].controls.clone().unwrap();

        controls
            .handler
            .update("load_lora", json!({ "name": "pirate" }))
            .await
            .unwrap();
        // The update goes through the first connection. The engine owns the list, so the list
        // of each connection changes.
        for list in &mut lists {
            tokio::time::timeout(Duration::from_secs(5), list.changed())
                .await
                .expect("the list changes")
                .unwrap();
            let names: Vec<_> = list
                .borrow_and_update()
                .iter()
                .map(|adapter| adapter.name.clone())
                .collect();
            assert_eq!(names, ["pirate"]);
        }

        for (name, body) in [("load_lora", json!({})), ("unload_all", json!({}))] {
            let error = controls.handler.update(name, body).await.unwrap_err();
            assert_eq!(
                error_type(&error),
                ErrorType::Backend(BackendError::InvalidArgument)
            );
        }
    }

    #[tokio::test]
    async fn the_load_follows_the_blocks_in_use() {
        let engine = DemoEngine::new(ADDRESS);
        let (_connection, mut entries) = connect(&engine).await;
        let mut generate = entries.remove("generate").unwrap();
        let mut load = generate
            .load
            .take()
            .expect("the tokens entry has a load source");
        assert_eq!(load.dp_ranks, [0]);
        assert_eq!(load.values.next().await.unwrap().kv_used_blocks, 0);

        // 20 tokens take two blocks of 16, until the call ends.
        let (head, item) = TokenHead::split(request((0..20).collect(), None));
        let ((), reply) = tokens(&generate)
            .call(head, stream::iter([item]).boxed(), context())
            .await
            .unwrap();
        assert_eq!(load.values.next().await.unwrap().kv_used_blocks, 2);
        let metrics_text = load.metrics_text.as_ref().unwrap();
        assert!(metrics_text().contains("demo_used_blocks 2"));
        drop(reply);
        assert_eq!(load.values.next().await.unwrap().kv_used_blocks, 0);
    }

    #[tokio::test]
    async fn a_restart_of_the_engine_resolves_lost() {
        let engine = DemoEngine::new(ADDRESS);
        let (connection, entries) = connect(&engine).await;
        entries["generate"]
            .controls
            .as_ref()
            .unwrap()
            .handler
            .update("load_lora", json!({ "name": "pirate" }))
            .await
            .unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(20), connection.lost())
                .await
                .is_err(),
            "no loss yet"
        );

        engine.restart();
        let error = connection.lost().await;
        assert_eq!(
            error_type(&error),
            ErrorType::Backend(BackendError::EngineShutdown)
        );
        // The loss is state: a later call resolves at once.
        let again = connection.lost().await;
        assert_eq!(error_type(&again), error_type(&error));

        // The host connects again and reads the engine as it is now.
        let (_connection, entries) = connect(&engine).await;
        assert!(
            entries["generate"]
                .loras
                .as_ref()
                .unwrap()
                .borrow()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn close_ends_the_client_and_not_the_engine() {
        let engine = DemoEngine::new(ADDRESS);
        let (connection, entries) = connect(&engine).await;
        connection.close().await;
        connection.close().await;
        let error = token_call(&entries["generate"], request(vec![1], None), context())
            .await
            .expect_err("a call after close");
        assert_eq!(
            error_type(&error),
            ErrorType::Backend(BackendError::CannotConnect)
        );

        let (_connection, entries) = connect(&engine).await;
        assert!(
            token_call(&entries["generate"], request(vec![1], None), context())
                .await
                .is_ok()
        );
    }
}
