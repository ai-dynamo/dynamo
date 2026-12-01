// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::hint::black_box;

use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use dynamo_frontend_protocols::anthropic::stream_converter::AnthropicStreamConverter;
use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionStreamResponse;
use dynamo_protocols::types::{
    ChatChoiceStream, ChatCompletionMessageContent, ChatCompletionStreamResponseDelta,
    CreateChatCompletionStreamResponse,
};

const STREAM_CHUNKS: usize = 256;
const TOKENS: &[&str] = &[" the", " quick", " brown", " fox", "\n", " \"jumps\"", ","];

fn text_chunk(text: &str) -> NvCreateChatCompletionStreamResponse {
    #[allow(deprecated)]
    NvCreateChatCompletionStreamResponse {
        message_boundary: None,
        inner: CreateChatCompletionStreamResponse {
            id: "chat-bench".into(),
            choices: vec![ChatChoiceStream {
                index: 0,
                delta: ChatCompletionStreamResponseDelta {
                    content: Some(ChatCompletionMessageContent::Text(text.into())),
                    function_call: None,
                    tool_calls: None,
                    role: None,
                    refusal: None,
                    reasoning_content: None,
                },
                finish_reason: None,
                logprobs: None,
            }],
            created: 0,
            model: "bench".into(),
            service_tier: None,
            system_fingerprint: None,
            object: "chat.completion.chunk".into(),
            usage: None,
        },
        nvext: None,
        prompt_logprobs: None,
        llm_metrics: None,
        tool_call_completion: Vec::new(),
        model_eos: Vec::new(),
    }
}

fn bench_text_deltas(c: &mut Criterion) {
    let chunks: Vec<_> = (0..STREAM_CHUNKS)
        .map(|i| text_chunk(TOKENS[i % TOKENS.len()]))
        .collect();

    let mut group = c.benchmark_group("anthropic_stream_deltas");
    group.throughput(Throughput::Elements(STREAM_CHUNKS as u64));
    group.bench_function("text_chunks", |b| {
        b.iter_batched(
            || {
                let mut converter = AnthropicStreamConverter::new("bench".into(), 1024);
                let mut events = converter.emit_start_events();
                events.reserve(STREAM_CHUNKS + 1);
                (converter, events)
            },
            |(mut converter, mut events)| {
                for chunk in &chunks {
                    converter.append_chunk_events(black_box(chunk), &mut events);
                }
                black_box(events)
            },
            BatchSize::SmallInput,
        );
    });
    group.finish();
}

criterion_group!(benches, bench_text_deltas);
criterion_main!(benches);
