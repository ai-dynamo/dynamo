// SPDX-FileCopyrightText: Copyright (c) 2025-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Speculative next-turn prefill for reasoning models.
//!
//! After an assistant turn completes, we know what the next turn's prompt prefix
//! will look like: the full conversation history (with thinking content stripped by
//! the Jinja template for non-last assistant turns). We render it, tokenize it,
//! and send a `max_tokens=1` request through the pipeline to warm the KV cache.

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use anyhow::Result;
use dynamo_protocols::types::{
    ChatCompletionMessageContent, ChatCompletionRequestAssistantMessage,
    ChatCompletionRequestAssistantMessageContent, ChatCompletionRequestMessage,
};
use futures::Stream;
use futures::stream::StreamExt;
use minijinja::value::Value;
use parking_lot::Mutex;
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

use dynamo_runtime::engine::{AsyncEngine, AsyncEngineContext, AsyncEngineContextProvider};
use dynamo_runtime::pipeline::{Context as PipelineContext, Error, ManyOut, SingleIn};
use dynamo_runtime::protocols::annotated::Annotated;

use dynamo_frontend_protocols::openai::chat_completions::{
    NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
};
use dynamo_frontend_protocols::worker::llm_backend::{BackendOutput, PreprocessedRequest};
use dynamo_frontend_protocols::worker::{OutputOptions, SamplingOptions, StopConditions};
use dynamo_renderer::{OAIChatLikeRequest, OAIPromptFormatter};
use dynamo_tokenizers::traits::Tokenizer;

/// Maximum asynchronous warmup lifetime after the client turn completes.
/// Started synchronous preprocessing may outlive this deadline.
const PREFILL_TASK_TIMEOUT: Duration = Duration::from_secs(60);

/// Maximum downstream cleanup time after a warmup is stopped.
const PREFILL_WIND_DOWN_GRACE: Duration = Duration::from_secs(5);

/// Speculation must not fill the blocking pool when preprocessing stalls.
/// Share admission across models and replacement WorkerSets, without a wait queue.
const MAX_BLOCKING_PREFILLS: usize = 4;
static BLOCKING_PREFILL_ADMISSION: LazyLock<Arc<Semaphore>> =
    LazyLock::new(|| Arc::new(Semaphore::new(MAX_BLOCKING_PREFILLS)));

/// Makes the downstream context reachable from timeout and cancellation paths.
type PrefillContextSlot = Mutex<Option<Arc<dyn AsyncEngineContext>>>;

/// Owns a preprocessor's warmups, including tasks waiting for a client turn.
/// Dropping the preprocessor cancels warmups and bounds downstream cleanup.
/// Started blocking work remains tracked and holds admission until it returns;
/// synchronous formatter/tokenizer calls cannot be forcibly cancelled.
pub(super) struct PrefillTasks {
    cancel: CancellationToken,
    tracker: TaskTracker,
    preprocessing_admission: Arc<Semaphore>,
}

impl PrefillTasks {
    pub(super) fn new(parent: Option<&CancellationToken>) -> Self {
        Self {
            cancel: parent
                .map(CancellationToken::child_token)
                .unwrap_or_default(),
            tracker: TaskTracker::new(),
            preprocessing_admission: BLOCKING_PREFILL_ADMISSION.clone(),
        }
    }

    fn preprocessing(
        &self,
        formatter: Arc<dyn OAIPromptFormatter>,
        tokenizer: Arc<dyn Tokenizer>,
    ) -> PrefillPreprocessing {
        PrefillPreprocessing {
            formatter,
            tokenizer,
            admission: self.preprocessing_admission.clone(),
            tracker: self.tracker.clone(),
        }
    }
}

struct PrefillPreprocessing {
    formatter: Arc<dyn OAIPromptFormatter>,
    tokenizer: Arc<dyn Tokenizer>,
    admission: Arc<Semaphore>,
    tracker: TaskTracker,
}

impl Drop for PrefillTasks {
    fn drop(&mut self) {
        self.cancel.cancel();
        self.tracker.close();
    }
}

/// Completed conversation and rendering settings for speculative next-turn prefill.
/// Requests a history-only prompt with `add_generation_prompt = false`.
#[derive(Default)]
struct SpeculativePrefillRequest {
    messages: Vec<ChatCompletionRequestMessage>,
    tools: Option<Value>,
    raw_tools: Option<Value>,
    template_tools: Option<Value>,
    tool_choice: Option<Value>,
    response_format: Option<Value>,
    chat_template_args: Option<HashMap<String, serde_json::Value>>,
}

impl SpeculativePrefillRequest {
    #[cfg(test)]
    fn new(messages: Vec<ChatCompletionRequestMessage>) -> Self {
        Self {
            messages,
            ..Default::default()
        }
    }

    fn from_request(request: &NvCreateChatCompletionRequest) -> Self {
        Self {
            messages: request.inner.messages.clone(),
            tools: request.tools(),
            raw_tools: request.raw_tools(),
            template_tools: request.template_tools(),
            tool_choice: request.tool_choice(),
            response_format: request.response_format(),
            chat_template_args: request.chat_template_args.clone(),
        }
    }
}

impl OAIChatLikeRequest for SpeculativePrefillRequest {
    fn model(&self) -> String {
        "speculative_prefill".to_string()
    }

    fn messages(&self) -> Value {
        let json = serde_json::to_value(&self.messages).unwrap();
        Value::from_serialize(&json)
    }

    fn typed_messages(&self) -> Option<&[ChatCompletionRequestMessage]> {
        Some(&self.messages)
    }

    fn tools(&self) -> Option<Value> {
        self.tools.clone()
    }

    fn raw_tools(&self) -> Option<Value> {
        self.raw_tools.clone()
    }

    fn template_tools(&self) -> Option<Value> {
        self.template_tools.clone()
    }

    fn tool_choice(&self) -> Option<Value> {
        self.tool_choice.clone()
    }

    fn response_format(&self) -> Option<Value> {
        self.response_format.clone()
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, serde_json::Value>> {
        self.chat_template_args.as_ref()
    }

    fn should_add_generation_prompt(&self) -> bool {
        false
    }
}

/// Whether the request gets a next-turn warmup, which renders its messages again after the
/// response.
pub(super) fn enabled(request: &NvCreateChatCompletionRequest, runtime_lora: bool) -> bool {
    request
        .nvext
        .as_ref()
        .and_then(|ext| ext.agent_hints.as_ref())
        .and_then(|hints| hints.speculative_prefill)
        .unwrap_or(false)
        && !runtime_lora
        && !super::has_custom_content(request)
}

/// Optionally wraps a chat completion response stream to enable speculative
/// next-turn prefill. When `nvext.speculative_prefill` is set, the returned
/// stream accumulates the assistant response text and, on completion, spawns
/// a background task that renders the next-turn prefix and fires a
/// `max_tokens=1` request through the pipeline to warm the KV cache.
///
/// Timeout or cancellation prevents late dispatch and bounds downstream cleanup.
/// Blocking preprocessing retains its admission slot and tracking until it returns.
/// If preprocessing admission is full, the optional warmup is skipped.
///
/// When the flag is not set, returns the stream unmodified with zero overhead.
#[allow(clippy::too_many_arguments)]
pub(super) fn maybe_wrap_stream(
    stream: Pin<Box<dyn Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send>>,
    request: &NvCreateChatCompletionRequest,
    request_id: &str,
    next: &Arc<
        dyn AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>,
    >,
    formatter: &Arc<dyn OAIPromptFormatter>,
    tokenizer: &Arc<dyn Tokenizer>,
    tasks: &PrefillTasks,
    runtime_lora: bool,
) -> Pin<Box<dyn Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send>> {
    if !enabled(request, runtime_lora) {
        return stream;
    }

    let (tx, rx) = tokio::sync::oneshot::channel::<String>();

    let next = next.clone();
    let preprocessing = tasks.preprocessing(formatter.clone(), tokenizer.clone());
    let prefill_request = SpeculativePrefillRequest::from_request(request);
    let cancel = tasks.cancel.clone();
    let request_id = request_id.to_string();
    let model = request.inner.model.clone();
    tasks.tracker.spawn(async move {
        // The warmup timeout begins after the client turn completes.
        let response_text = tokio::select! {
            biased;

            // Biased selects must check cancellation before ready work.
            () = cancel.cancelled() => {
                tracing::debug!(
                    request_id = %request_id,
                    model = %model,
                    "Speculative prefill cancelled by runtime shutdown before dispatch"
                );
                return;
            }

            received = rx => {
                match received {
                    Ok(response_text) => response_text,
                    Err(_) => return,
                }
            }
        };

        let context_slot = PrefillContextSlot::new(None);
        let warmup_cancel = cancel.child_token();
        // Keep the warmup alive for bounded cleanup after cancellation or timeout.
        let mut warmup = std::pin::pin!(prefill_task(
            next,
            preprocessing,
            prefill_request,
            response_text,
            &context_slot,
            &warmup_cancel,
        ));

        let wind_down = tokio::select! {
            biased;

            () = cancel.cancelled() => {
                tracing::debug!(
                    request_id = %request_id,
                    model = %model,
                    "Speculative prefill cancelled by runtime shutdown"
                );
                true
            }

            outcome = tokio::time::timeout(PREFILL_TASK_TIMEOUT, &mut warmup) => {
                match outcome {
                    Ok(Ok(())) => false,
                    Ok(Err(e)) => {
                        tracing::warn!(
                            request_id = %request_id,
                            model = %model,
                            error = %e,
                            "Speculative prefill failed"
                        );
                        false
                    }
                    Err(_) => {
                        tracing::warn!(
                            request_id = %request_id,
                            model = %model,
                            timeout_secs = PREFILL_TASK_TIMEOUT.as_secs(),
                            "Speculative prefill exceeded its lifetime bound; abandoning warmup"
                        );
                        true
                    }
                }
            }
        };

        if wind_down {
            warmup_cancel.cancel();
            // Never poll an unstarted warmup during shutdown.
            let dispatched = context_slot.lock().is_some();

            if !dispatched {
                tracing::debug!(
                    request_id = %request_id,
                    model = %model,
                    "Speculative prefill dropped before dispatch; nothing to wind down"
                );
                return;
            }

            stop_downstream(&context_slot);
            if tokio::time::timeout(PREFILL_WIND_DOWN_GRACE, &mut warmup)
                .await
                .is_err()
            {
                tracing::debug!(
                    request_id = %request_id,
                    model = %model,
                    grace_secs = PREFILL_WIND_DOWN_GRACE.as_secs(),
                    "Speculative prefill downstream did not wind down; dropping the stream"
                );
            }
        }
    });

    let mut accumulated_text = String::new();
    let mut prefill_tx = Some(tx);
    Box::pin(stream.map(move |item| {
        if let Some(ref resp) = item.data {
            for choice in &resp.inner.choices {
                if let Some(ChatCompletionMessageContent::Text(ref text)) = choice.delta.content {
                    accumulated_text.push_str(text);
                }
                // Send accumulated text once we see finish_reason (works
                // regardless of whether usage reporting is enabled).
                if choice.finish_reason.is_some()
                    && let Some(tx) = prefill_tx.take()
                {
                    let _ = tx.send(accumulated_text.clone());
                }
            }
        }

        item
    }))
}

/// Signals downstream; the caller must keep polling for cleanup to run.
fn stop_downstream(slot: &PrefillContextSlot) {
    if let Some(context) = slot.lock().take() {
        context.stop_generating();
    }
}

/// Tracked task that renders the next-turn prefix and sends it
/// through the pipeline as a `max_tokens=1` request to warm the KV cache.
async fn prefill_task(
    next: Arc<
        dyn AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>,
    >,
    preprocessing: PrefillPreprocessing,
    mut prefill_request: SpeculativePrefillRequest,
    response_text: String,
    context_slot: &PrefillContextSlot,
    cancel: &CancellationToken,
) -> Result<()> {
    if cancel.is_cancelled() {
        return Ok(());
    }
    let PrefillPreprocessing {
        formatter,
        tokenizer,
        admission,
        tracker,
    } = preprocessing;
    let Ok(permit) = admission.try_acquire_owned() else {
        tracing::debug!("Skipping speculative prefill: preprocessing admission is full");
        return Ok(());
    };
    let assistant_msg =
        ChatCompletionRequestMessage::Assistant(ChatCompletionRequestAssistantMessage {
            content: Some(ChatCompletionRequestAssistantMessageContent::Text(
                response_text,
            )),
            ..Default::default()
        });

    prefill_request.messages.push(assistant_msg);
    let preprocessing_cancel = cancel.clone();
    // The tracker token and permit belong to the closure, not its JoinHandle.
    // Cancelling the async warmup cannot free admission while this work continues.
    let token_ids = tracker
        .spawn_blocking(move || -> Result<Option<Vec<u32>>> {
            let _permit = permit;
            if preprocessing_cancel.is_cancelled() {
                return Ok(None);
            }
            let rendered = formatter.render_prompt(&prefill_request)?;
            if preprocessing_cancel.is_cancelled() {
                return Ok(None);
            }
            // Encode like the foreground request: segmented prompts keep
            // template-written control tokens apart from literal request text.
            let encoding = match rendered.encode_segments() {
                Some(segments) => tokenizer.encode_segments(&segments)?,
                None => tokenizer.encode(rendered.as_str())?,
            };
            Ok(Some(encoding.token_ids().to_vec()))
        })
        .await??;
    let Some(token_ids) = token_ids else {
        return Ok(());
    };

    let num_tokens = token_ids.len();
    let preprocessed = PreprocessedRequest::builder()
        .model("speculative_prefill".to_string())
        .token_ids(token_ids)
        .stop_conditions(StopConditions {
            max_tokens: Some(1),
            ..Default::default()
        })
        .sampling_options(SamplingOptions::default())
        .output_options(OutputOptions::default())
        .eos_token_ids(vec![])
        .annotations(vec![])
        .build()?;

    let context = PipelineContext::with_id_and_metadata(
        preprocessed,
        uuid::Uuid::new_v4().to_string(),
        Default::default(),
    );
    // The outer select cannot preempt a poll already in progress. Recheck after
    // preprocessing, immediately before publishing the context and dispatching.
    if cancel.is_cancelled() {
        return Ok(());
    }
    tracing::info!(num_tokens, "Speculative prefill: sending next-turn prefix");
    // Publish before generate, which can block while waiting for a worker.
    *context_slot.lock() = Some(context.context());

    // Draining lets the KV router finish RequestGuard cleanup.
    if let Ok(mut stream) = next.generate(context).await {
        // Stops during draining target the response stream.
        *context_slot.lock() = Some(stream.context());
        while stream.next().await.is_some() {}
    }

    Ok(())
}

#[cfg(test)]
mod tests;
