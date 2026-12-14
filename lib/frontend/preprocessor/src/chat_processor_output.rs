// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Building the response for a chat processor that parses the engine's output itself.
//!
//! Such a processor detokenizes and runs its own tool-call and reasoning parsers, so it hands
//! Dynamo message deltas instead of text. The rest of a response chunk (its id, usage, finish
//! reason, metrics and `nvext`) is built here, by the code Dynamo's own preprocessor uses.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use dynamo_protocols::types::{
    ChatChoiceLogprobs, ChatCompletionStreamResponseDelta, CompletionUsage,
    FinishReason as ChoiceFinishReason, StopReason,
};
use dynamo_runtime::pipeline::AsyncEngineContext;
use dynamo_runtime::protocols::annotated::Annotated;
use futures::{Stream, StreamExt};
use serde::Deserialize;

use super::request_envelope::RequestScope;
use super::{MultimodalCounts, OpenAIPreprocessor};
use dynamo_frontend_protocols::TokenIdType;
use dynamo_frontend_protocols::openai::chat_completions::{
    DeltaGenerator, NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
};
use dynamo_frontend_protocols::worker::FinishReason;
use dynamo_frontend_protocols::worker::llm_backend::BackendOutput;
use dynamo_frontend_protocols::worker::timing::RoutingData;

type Chunk = NvCreateChatCompletionStreamResponse;

/// One step of a chat processor's output: what it parsed from the engine tokens it consumed.
#[derive(Debug, Clone, Deserialize)]
pub struct ParsedOutput {
    /// The choice this step belongs to.
    index: Option<u32>,
    /// The content, reasoning, refusal and tool calls parsed in this step. Its `role` is
    /// ignored: Dynamo sets the role on the choice's first chunk.
    delta: Option<ChatCompletionStreamResponseDelta>,
    /// Log probabilities of the tokens behind `delta`, with the processor's token text.
    logprobs: Option<ChatChoiceLogprobs>,
    /// The generated tokens this step accounts for. A token is reported once, and not at all
    /// when it follows a stop the processor matched.
    #[serde(default)]
    token_ids: Vec<TokenIdType>,
    /// Why the choice ended: the engine's reason, or `stop` for a stop the processor matched.
    finish_reason: Option<FinishReason>,
    /// The stop string or token that ended the choice.
    stop_reason: Option<StopReason>,
    /// The engine's usage report, as it sent it.
    completion_usage: Option<CompletionUsage>,
    /// The engine's `engine_data`, as it sent it.
    engine_data: Option<Box<serde_json::Value>>,
    /// Routing attribution of the engine frame whose tokens this step accounts for.
    routing_data: Option<Box<RoutingData>>,
    /// Reasoning tokens this choice has generated so far, when the processor's parser counts
    /// them. Used where the engine reports none. The step that ends the choice is enough.
    reasoning_tokens: Option<u32>,
    /// The ids to return as `nvext.completion_token_ids` with this step, when they are not
    /// `token_ids`: a processor that withholds text may release its ids with a later step.
    completion_token_ids: Option<Vec<TokenIdType>>,
}

/// What a chat processor yields.
#[derive(Debug, Clone)]
pub enum ChatProcessorItem {
    /// A finished response chunk, sent on as it is.
    Chunk(Box<Chunk>),
    /// A parsed step, for Dynamo to build the chunk from.
    Parsed(Box<ParsedOutput>),
}

/// The parts of a parsed step that the chunk built from its [`BackendOutput`] does not carry.
struct MessageParts {
    delta: Option<ChatCompletionStreamResponseDelta>,
    logprobs: Option<ChatChoiceLogprobs>,
    reasoning_tokens: Option<u32>,
    completion_token_ids: Option<Vec<TokenIdType>>,
    is_cancelled: bool,
}

impl ParsedOutput {
    fn split(self) -> (BackendOutput, MessageParts) {
        let is_cancelled = matches!(self.finish_reason, Some(FinishReason::Cancelled));
        let output = BackendOutput {
            token_ids: self.token_ids,
            tokens: Vec::new(),
            text: None,
            cum_log_probs: None,
            log_probs: None,
            top_logprobs: None,
            finish_reason: self.finish_reason,
            stop_reason: self.stop_reason,
            index: self.index,
            completion_usage: self.completion_usage,
            disaggregated_params: None,
            encoder_result: None,
            worker_trace_link: None,
            engine_data: self.engine_data,
            routing_data: self.routing_data,
            jailed_text: None,
        };
        let parts = MessageParts {
            delta: self.delta,
            logprobs: self.logprobs,
            reasoning_tokens: self.reasoning_tokens,
            completion_token_ids: self.completion_token_ids,
            is_cancelled,
        };
        (output, parts)
    }
}

/// Puts each step's message parts on the chunk built for it.
#[derive(Default)]
struct MessageWriter {
    tool_call_choices: HashSet<u32>,
    reasoning_tokens: HashMap<u32, u32>,
}

impl MessageWriter {
    fn write(&mut self, chunk: &mut Chunk, parts: Option<MessageParts>) {
        if let Some(parts) = parts
            && let Some(choice) = chunk.inner.choices.first_mut()
        {
            if let Some(delta) = parts.delta {
                choice.delta.content = delta.content;
                choice.delta.reasoning_content = delta.reasoning_content;
                choice.delta.refusal = delta.refusal;
                if delta
                    .tool_calls
                    .as_ref()
                    .is_some_and(|calls| !calls.is_empty())
                {
                    self.tool_call_choices.insert(choice.index);
                    choice.delta.tool_calls = delta.tool_calls;
                }
            }
            choice.logprobs = parts.logprobs;
            // A choice that called tools and then stopped ended because of the calls. A
            // cancelled choice did not, though it is reported as stopped.
            if !parts.is_cancelled
                && choice.finish_reason == Some(ChoiceFinishReason::Stop)
                && self.tool_call_choices.contains(&choice.index)
            {
                choice.finish_reason = Some(ChoiceFinishReason::ToolCalls);
            }
            if let Some(reasoning_tokens) = parts.reasoning_tokens {
                self.reasoning_tokens.insert(choice.index, reasoning_tokens);
            }
            if let Some(released) = parts.completion_token_ids {
                release_completion_token_ids(&mut chunk.nvext, released);
            }
        }

        // A processor that counts reasoning tokens reports zero for a reply without any.
        if !self.reasoning_tokens.is_empty()
            && let Some(usage) = chunk.inner.usage.as_mut()
        {
            let details = usage.completion_tokens_details.get_or_insert_default();
            if details.reasoning_tokens.unwrap_or(0) == 0 {
                details.reasoning_tokens = Some(self.reasoning_tokens.values().sum());
            }
        }
    }
}

/// Return `released` as the chunk's `completion_token_ids`, where the client asked for them.
fn release_completion_token_ids(nvext: &mut Option<serde_json::Value>, released: Vec<TokenIdType>) {
    let Some(fields) = nvext.as_mut().and_then(|nvext| nvext.as_object_mut()) else {
        return;
    };
    if !fields.contains_key("completion_token_ids") {
        return;
    }
    if released.is_empty() {
        fields.remove("completion_token_ids");
        if fields.is_empty() {
            *nvext = None;
        }
    } else {
        fields.insert("completion_token_ids".to_string(), released.into());
    }
}

/// What the response to one chat request is built from, when a chat processor serves it.
pub struct ChatResponseStage {
    generator: DeltaGenerator,
    /// Length of the prompt the processor routed. Zero until it has.
    prompt_tokens: Arc<AtomicU32>,
    mm_counts: MultimodalCounts,
}

impl ChatResponseStage {
    /// Start the response to `request`. The request `scope` routes with shares this
    /// response's tracker, so the worker and timing the router records reach the response.
    pub fn new(
        request: &NvCreateChatCompletionRequest,
        request_id: String,
        scope: &mut RequestScope,
    ) -> Self {
        let generator = request.response_generator_for_client_request(request_id);
        scope.share_tracker(generator.tracker());
        Self {
            generator,
            prompt_tokens: scope.prompt_tokens(),
            mm_counts: MultimodalCounts::from_messages(&request.inner.messages),
        }
    }

    /// The response chunks for what a chat processor yields: its finished chunks as they are,
    /// or a chunk built for each parsed step. The first item with data picks which, and an
    /// item of the other kind after it is an error.
    pub fn stream<S>(
        self,
        items: S,
        context: Arc<dyn AsyncEngineContext>,
    ) -> impl Stream<Item = Annotated<Chunk>> + Send
    where
        S: Stream<Item = Annotated<ChatProcessorItem>> + Send + Unpin + 'static,
    {
        async_stream::stream! {
            let mut items = items;
            let mut sent_chunk = false;
            while let Some(item) = items.next().await {
                let is_parsed = matches!(item.data, Some(ChatProcessorItem::Parsed(_)));
                if is_parsed && !sent_chunk {
                    let steps = futures::stream::once(std::future::ready(item)).chain(items);
                    let chunks = self.build(steps, context);
                    futures::pin_mut!(chunks);
                    while let Some(chunk) = chunks.next().await {
                        yield chunk;
                    }
                    return;
                }
                sent_chunk |= item.data.is_some();
                yield item.map_data(|data| match data {
                    ChatProcessorItem::Chunk(chunk) => Ok(*chunk),
                    ChatProcessorItem::Parsed(_) => Err(
                        "chat processor yielded a parsed step after a finished chunk".to_string(),
                    ),
                });
                if is_parsed {
                    context.stop_generating();
                    return;
                }
            }
        }
    }

    fn build<S>(
        mut self,
        steps: S,
        context: Arc<dyn AsyncEngineContext>,
    ) -> impl Stream<Item = Annotated<Chunk>> + Send
    where
        S: Stream<Item = Annotated<ChatProcessorItem>> + Send + 'static,
    {
        // The processor has routed its request by the time it yields a step.
        let prompt_tokens = self.prompt_tokens.load(Ordering::Relaxed);
        if prompt_tokens > 0 {
            self.generator.update_isl(prompt_tokens);
        }

        // The transform builds a step's chunk in the poll that reads the step, so the slot
        // holds the parts of the one step whose chunk is being built. Its only other chunks,
        // the usage trailer, come after the steps end and find it empty.
        let pending = Arc::new(Mutex::new(None::<MessageParts>));
        // Set by a finished chunk among the steps. The response ends at the error built for it.
        let mismatched = Arc::new(AtomicBool::new(false));
        let outputs = {
            let pending = pending.clone();
            let mismatched = mismatched.clone();
            let context = context.clone();
            steps.map(move |step| {
                let mut parts = None;
                let output = step.map_data(|data| match data {
                    ChatProcessorItem::Parsed(parsed) => {
                        let (output, message) = parsed.split();
                        parts = Some(message);
                        Ok(output)
                    }
                    ChatProcessorItem::Chunk(_) => {
                        mismatched.store(true, Ordering::Relaxed);
                        context.stop_generating();
                        Err(
                            "chat processor yielded a finished chunk after a parsed step"
                                .to_string(),
                        )
                    }
                });
                if output.is_error() {
                    context.stop_generating();
                }
                *pending.lock().unwrap() = parts;
                output
            })
        };
        // A step that fails the response is its last: the transform reads its input again
        // after the error, and the processor may never yield.
        let outputs = async_stream::stream! {
            futures::pin_mut!(outputs);
            while let Some(output) = outputs.next().await {
                let failed = output.is_error() || matches!(
                    output.data.as_ref().and_then(|data| data.finish_reason.as_ref()),
                    Some(FinishReason::Error(_))
                );
                yield output;
                if failed {
                    return;
                }
            }
        };

        let chunks = OpenAIPreprocessor::transform_postprocessor_stream(
            outputs,
            Box::new(self.generator),
            context,
            false,
            false,
            None,
            self.mm_counts,
        );
        async_stream::stream! {
            futures::pin_mut!(chunks);
            let mut writer = MessageWriter::default();
            while let Some(mut chunk) = chunks.next().await {
                let ended = mismatched.load(Ordering::Relaxed);
                let parts = pending.lock().unwrap().take();
                if let Some(data) = chunk.data.as_mut() {
                    writer.write(data, parts);
                }
                yield chunk;
                // Polling again would wait on a processor that may never yield.
                if ended {
                    return;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request_envelope::RequestEnvelope;
    use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;
    use dynamo_frontend_protocols::worker::{OutputOptions, SamplingOptions, StopConditions};
    use dynamo_model_card::model_card::ModelDeploymentCard;
    use dynamo_runtime::pipeline::{AsyncEngineContextProvider, Context};
    use dynamo_runtime::protocols::maybe_error::MaybeError;
    use std::time::Duration;

    fn step(value: serde_json::Value) -> Annotated<ChatProcessorItem> {
        Annotated::from_data(ChatProcessorItem::Parsed(Box::new(
            serde_json::from_value(value).unwrap(),
        )))
    }

    /// The chunks of the response, which must not have an error.
    async fn respond(
        request: serde_json::Value,
        items: Vec<Annotated<ChatProcessorItem>>,
    ) -> Vec<serde_json::Value> {
        let mut out = Vec::new();
        for chunk in respond_annotated(request, futures::stream::iter(items))
            .await
            .0
        {
            assert!(chunk.error.is_none(), "{:?}", chunk.error);
            if let Some(data) = chunk.data {
                out.push(serde_json::to_value(&data).unwrap());
            }
        }
        out
    }

    async fn respond_annotated(
        request: serde_json::Value,
        items: impl Stream<Item = Annotated<ChatProcessorItem>> + Send + Unpin + 'static,
    ) -> (Vec<Annotated<Chunk>>, Arc<dyn AsyncEngineContext>) {
        let mut body = request;
        body["model"] = "m".into();
        body["messages"] = serde_json::json!([{"role": "user", "content": "hi"}]);
        let request: Context<NvCreateChatCompletionRequest> =
            Context::new(serde_json::from_value(body).unwrap());
        let envelope = RequestEnvelope::from_card(&ModelDeploymentCard::with_name_only("m"));
        let mut scope = envelope.begin_chat(&request);
        let stage = ChatResponseStage::new(&request, "req-1".to_string(), &mut scope);

        // The processor routes a three-token prompt before it yields anything.
        let mut routed = PreprocessedRequest::builder()
            .model("m".to_string())
            .token_ids(vec![1, 2, 3])
            .stop_conditions(StopConditions::default())
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .build()
            .unwrap();
        scope.complete_request(&mut routed);
        scope.record_prompt(&routed.token_ids);

        let chunks = stage.stream(items, request.context()).collect().await;
        (chunks, request.context())
    }

    /// Parsed steps become chunks with the envelope Dynamo's preprocessor builds: one id,
    /// the role once, tool calls ending the choice, and a trailing usage chunk.
    #[tokio::test]
    async fn parsed_steps_get_the_shared_envelope() {
        let chunks = respond(
            serde_json::json!({"stream": true, "stream_options": {"include_usage": true}}),
            vec![
                step(serde_json::json!({
                    "delta": {"reasoning_content": "think"},
                    "token_ids": [10, 11],
                    "reasoning_tokens": 2,
                })),
                // Tokens held back by the processor's parser still count.
                step(serde_json::json!({"token_ids": [12]})),
                step(serde_json::json!({
                    "delta": {"tool_calls": [{
                        "index": 0,
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "search", "arguments": "{}"},
                    }]},
                    "token_ids": [13],
                    "finish_reason": "stop",
                })),
            ],
        )
        .await;

        assert_eq!(chunks.len(), 4);
        assert!(chunks.iter().all(|chunk| chunk["id"] == "chatcmpl-req-1"));
        let first = &chunks[0]["choices"][0]["delta"];
        assert_eq!(first["role"], "assistant");
        assert_eq!(first["reasoning_content"], "think");
        assert!(chunks[1]["choices"][0]["delta"].get("role").is_none());
        let last = &chunks[2]["choices"][0];
        assert_eq!(last["delta"]["tool_calls"][0]["function"]["name"], "search");
        assert_eq!(last["finish_reason"], "tool_calls");

        let usage = &chunks[3]["usage"];
        assert_eq!(chunks[3]["choices"], serde_json::json!([]));
        assert_eq!(usage["prompt_tokens"], 3);
        assert_eq!(usage["completion_tokens"], 4);
        assert_eq!(usage["completion_tokens_details"]["reasoning_tokens"], 2);
    }

    #[tokio::test]
    async fn parsed_steps_preserve_per_choice_routing_and_metrics() {
        let choices: [serde_json::Value; 2] = std::array::from_fn(|index| {
            serde_json::json!({
                "index": index,
                "worker_id": {
                    "prefill_worker_id": 10 + index,
                    "prefill_dp_rank": index,
                    "decode_worker_id": 20 + index,
                    "decode_dp_rank": index,
                },
                "prefill_worker_type": "prefill",
                "decode_worker_type": "decode",
            })
        });
        let items = [
            (1, vec![101], None, None),
            (0, vec![102, 103], Some("visible"), Some("length")),
            (1, vec![], Some("buffered"), Some("length")),
        ]
        .map(|(index, token_ids, content, finish_reason)| {
            step(serde_json::json!({
                "index": index,
                "token_ids": token_ids,
                "delta": content.map(|text| serde_json::json!({"content": text})),
                "finish_reason": finish_reason,
                "routing_data": {"choice": choices[index]},
            }))
        });
        let (chunks, _) = respond_annotated(
            serde_json::json!({
                "n": 2,
                "stream": true,
                "stream_options": {"include_usage": true},
                "nvext": {"extra_fields": ["worker_id"]},
            }),
            futures::stream::iter(items),
        )
        .await;

        assert_eq!(chunks.len(), 4);
        assert!(chunks.iter().all(|chunk| chunk.error.is_none()));
        for (chunk, (index, chunk_tokens, output_tokens)) in
            chunks.iter().zip([(1, 1, 1), (0, 2, 3), (1, 0, 3)])
        {
            let data = chunk.data.as_ref().unwrap();
            let metrics = data.llm_metrics.as_ref().unwrap();
            assert_eq!(metrics.choice_index, Some(index as u32));
            let fields = serde_json::to_value(metrics).unwrap();
            assert!(fields.get("choice").is_none());
            for field in [
                "prefill_worker_id",
                "prefill_dp_rank",
                "decode_worker_id",
                "decode_dp_rank",
            ] {
                assert_eq!(fields[field], choices[index]["worker_id"][field]);
            }
            for field in ["prefill_worker_type", "decode_worker_type"] {
                assert_eq!(fields[field], choices[index][field]);
            }
            assert_eq!(metrics.input_tokens, 3);
            assert_eq!(metrics.chunk_tokens, chunk_tokens);
            assert_eq!(metrics.output_tokens, output_tokens);
            assert_eq!(data.inner.choices[0].index, index as u32);
            assert_eq!(
                data.nvext.as_ref().unwrap()["worker_id"],
                choices[index]["worker_id"]
            );
        }
        let usage = chunks[3]
            .data
            .as_ref()
            .unwrap()
            .inner
            .usage
            .as_ref()
            .unwrap();
        assert_eq!(usage.prompt_tokens, 3);
        assert_eq!(usage.completion_tokens, 3);
        assert_eq!(usage.total_tokens, 6);
    }

    /// A choice cancelled after a partial tool call reports `stop`, not `tool_calls`.
    #[tokio::test]
    async fn cancelled_choice_does_not_report_tool_calls() {
        let chunks = respond(
            serde_json::json!({"stream": true}),
            vec![
                step(serde_json::json!({
                    "delta": {"tool_calls": [{
                        "index": 0,
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "search", "arguments": "{\"q\""},
                    }]},
                    "token_ids": [13],
                })),
                step(serde_json::json!({"token_ids": [14], "finish_reason": "cancelled"})),
            ],
        )
        .await;

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[1]["choices"][0]["finish_reason"], "stop");
    }

    /// Tokens the processor's parser holds back (a partial tool call) still report continuous
    /// usage, so a stream cut off while they are held has counted them.
    #[tokio::test]
    async fn held_tokens_report_continuous_usage() {
        let chunks = respond(
            serde_json::json!({
                "stream": true,
                "stream_options": {"include_usage": true, "continuous_usage_stats": true},
            }),
            vec![
                step(serde_json::json!({"token_ids": [10, 11]})),
                step(serde_json::json!({"delta": {"content": "x"}, "token_ids": [12]})),
            ],
        )
        .await;

        let usage: Vec<_> = chunks
            .iter()
            .map(|chunk| chunk["usage"]["completion_tokens"].clone())
            .collect();
        assert_eq!(usage[..2], [serde_json::json!(2), serde_json::json!(3)]);
        assert_eq!(chunks[0]["usage"]["prompt_tokens"], 3);
    }

    /// A processor that withholds text releases the ids with the text, and the media parts of
    /// the request are counted for the response's metrics.
    #[tokio::test]
    async fn released_ids_and_media_counts() {
        let chunks = respond(
            serde_json::json!({
                "stream": true,
                "nvext": {"extra_fields": ["completion_token_ids"]},
            }),
            vec![
                step(serde_json::json!({"token_ids": [10], "completion_token_ids": []})),
                step(serde_json::json!({
                    "delta": {"content": "hi"},
                    "token_ids": [11],
                    "completion_token_ids": [10, 11],
                    "finish_reason": "stop",
                })),
            ],
        )
        .await;
        assert!(chunks[0].get("nvext").is_none());
        assert_eq!(
            chunks[1]["nvext"]["completion_token_ids"],
            serde_json::json!([10, 11])
        );

        let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "compare"},
                {"type": "image_url", "image_url": {"url": "http://x/a.png"}},
                {"type": "image_url", "image_url": {"url": "http://x/b.png"}},
                {"type": "video_url", "video_url": {"url": "http://x/c.mp4"}},
                {"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}},
            ]}],
        }))
        .unwrap();
        let counts = MultimodalCounts::from_messages(&request.inner.messages);
        assert_eq!((counts.image, counts.video, counts.audio), (2, 1, 1));
    }

    fn finished_chunk() -> Annotated<ChatProcessorItem> {
        let chunk: Chunk = serde_json::from_value(serde_json::json!({
            "id": "from-processor",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "m",
            "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}],
        }))
        .unwrap();
        Annotated::from_data(ChatProcessorItem::Chunk(Box::new(chunk)))
    }

    /// A processor that builds its own chunks is passed through untouched.
    #[tokio::test]
    async fn finished_chunks_pass_through() {
        let chunks = respond(serde_json::json!({"stream": true}), vec![finished_chunk()]).await;

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0]["id"], "from-processor");
    }

    /// The first item with data picks the stream's kind. An item of the other kind is an
    /// error, so one response never carries two ids. The response ends at the error even
    /// when the processor then stays pending.
    #[tokio::test(start_paused = true)]
    async fn a_stream_keeps_its_first_kind() {
        let parsed = || step(serde_json::json!({"delta": {"content": "x"}, "token_ids": [10]}));
        let then_pending = |items: Vec<Annotated<ChatProcessorItem>>| {
            futures::stream::iter(items).chain(futures::stream::pending())
        };
        let timeout = Duration::from_secs(5);

        let (chunks, context) = tokio::time::timeout(
            timeout,
            respond_annotated(
                serde_json::json!({"stream": true}),
                then_pending(vec![finished_chunk(), parsed()]),
            ),
        )
        .await
        .expect("the response ends at the error");
        assert_eq!(chunks.len(), 2, "the response ends at the error");
        assert_eq!(chunks[0].data.as_ref().unwrap().inner.id, "from-processor");
        assert!(chunks[1].data.is_none() && chunks[1].error.is_some());
        assert!(context.is_stopped());

        let (chunks, context) = tokio::time::timeout(
            timeout,
            respond_annotated(
                serde_json::json!({"stream": true}),
                then_pending(vec![parsed(), finished_chunk()]),
            ),
        )
        .await
        .expect("the response ends at the error");
        assert_eq!(chunks.len(), 2, "the response ends at the error");
        assert_eq!(chunks[0].data.as_ref().unwrap().inner.id, "chatcmpl-req-1");
        assert!(chunks[1].data.is_none() && chunks[1].error.is_some());
        assert!(context.is_stopped());
    }

    /// An error finish reason or envelope ends the parsed response even when the processor
    /// then stays pending.
    #[tokio::test(start_paused = true)]
    async fn a_failed_step_ends_the_response() {
        let errors = [
            step(serde_json::json!({"token_ids": [11], "finish_reason": {"error": "boom"}})),
            Annotated {
                data: None,
                id: None,
                event: Some("error".to_string()),
                comment: Some(vec!["boom".to_string()]),
                error: None,
            },
        ];
        for error in errors {
            let items = futures::stream::iter(vec![
                step(serde_json::json!({"delta": {"content": "x"}, "token_ids": [10]})),
                error,
            ])
            .chain(futures::stream::pending());

            let (chunks, context) = tokio::time::timeout(
                Duration::from_secs(5),
                respond_annotated(serde_json::json!({"stream": true}), items),
            )
            .await
            .expect("the response ends at the error");
            assert_eq!(chunks[0].data.as_ref().unwrap().inner.id, "chatcmpl-req-1");
            assert!(chunks[1].data.is_none());
            assert!(chunks[1].err().unwrap().message().contains("boom"));
            assert!(chunks[2..].iter().all(|chunk| !chunk.is_error()));
            assert!(context.is_stopped());
        }
    }
}
