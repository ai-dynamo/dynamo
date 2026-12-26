// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use dynamo_frontend_protocols::openai::ParsingOptions;
use dynamo_frontend_protocols::openai::chat_completions::aggregator::ChatCompletionAggregator;
use dynamo_frontend_protocols::openai::chat_completions::{
    NvCreateChatCompletionRequest, NvCreateChatCompletionResponse,
    NvCreateChatCompletionStreamResponse,
};
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_preprocessor::OpenAIPreprocessor;
use dynamo_protocols::types::{
    ChatCompletionMessageContent, ChatCompletionNamedToolChoice, ChatCompletionTool,
    ChatCompletionToolChoiceOption, ChatCompletionToolType, FinishReason, FunctionName,
};
use dynamo_runtime::config::environment_names::llm as env_llm;
use dynamo_runtime::protocols::annotated::Annotated;
use futures::{FutureExt, StreamExt, channel::mpsc, stream};
use serde_json::Value;

#[path = "../../../transports/src/test_utils.rs"]
mod test_utils;

const REQUEST_JSON: &str = r#"{"messages":[{"role":"user","content":"What is the capital of Tuvalu?"}],"model":"Qwen/Qwen3-0.6B","max_completion_tokens":3000,"stream":true,"stream_options":{"include_usage":true,"continuous_usage_stats":false},"temperature":1.0,"top_p":1.0}"#;

const FORCE_REASONING_PARSERS: &[&str] = &[
    "deepseek_r1",
    "deepseek_v3",
    "deepseek_v3_1",
    "deepseek_v3_2",
    "step3",
    "kimi_k25",
    "mistral",
    "minimax_append_think",
    "nemotron_nano",
    "nemotron3",
    "nemotron_v3",
];

const REASONING_BEFORE_GUIDED_JSON_PARSERS: &[(&str, &str)] = &[
    ("deepseek_r1", "</think>"),
    ("deepseek_v3", "</think>"),
    ("deepseek_v3_1", "</think>"),
    ("deepseek_v3_2", "</think>"),
    ("step3", "</think>"),
    ("kimi_k25", "</think>"),
    ("mistral", "[/THINK]"),
    ("nemotron_nano", "</think>"),
    ("nemotron3", "</think>"),
    ("nemotron_v3", "</think>"),
];

fn build_preprocessor(
    reasoning_parser: Option<&str>,
    tool_call_parser: Option<&str>,
) -> Arc<OpenAIPreprocessor> {
    build_preprocessor_with_native_reasoning_gate(reasoning_parser, tool_call_parser, None)
}

fn build_preprocessor_with_native_reasoning_gate(
    reasoning_parser: Option<&str>,
    tool_call_parser: Option<&str>,
    native_reasoning_gate: Option<bool>,
) -> Arc<OpenAIPreprocessor> {
    let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct");
    let mut mdc = ModelDeploymentCard::load_from_disk(model_path, None).unwrap();
    mdc.runtime_config.reasoning_parser = reasoning_parser.map(ToString::to_string);
    mdc.runtime_config.tool_call_parser = tool_call_parser.map(ToString::to_string);
    if let Some(enabled) = native_reasoning_gate {
        mdc.runtime_config
            .set_engine_specific(
                dynamo_model_card::local_model::runtime_config::TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY,
                enabled,
            )
            .unwrap();
    }
    OpenAIPreprocessor::new(mdc).unwrap()
}

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../llm/tests/data/replays")
        .join(name)
}

fn parse_fixture(
    jsonl_path: &Path,
) -> (
    NvCreateChatCompletionRequest,
    Vec<Value>,
    Vec<NvCreateChatCompletionStreamResponse>,
) {
    let content = fs::read_to_string(jsonl_path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", jsonl_path.display()));

    let mut expected_stream_json = Vec::new();
    let mut input_chunks = Vec::new();

    for line in content.lines().filter(|l| !l.is_empty()) {
        let value: Value = serde_json::from_str(line).unwrap();
        let chunk: NvCreateChatCompletionStreamResponse =
            serde_json::from_value(value.clone()).unwrap();
        // Round-trip through the typed struct so expected JSON matches current serialization
        // (upstream async-openai skips None fields that the old fork serialized as null).
        let normalized = serde_json::to_value(&chunk).unwrap();
        expected_stream_json.push(normalized);
        input_chunks.push(chunk);
    }

    let request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    assert!(
        !input_chunks.is_empty(),
        "missing stream chunks in fixture {}",
        jsonl_path.display()
    );

    (request, expected_stream_json, input_chunks)
}

fn get_text(content: &ChatCompletionMessageContent) -> &str {
    match content {
        ChatCompletionMessageContent::Text(text) => text.as_str(),
        ChatCompletionMessageContent::Parts(_) => "",
    }
}

// Parser conformance cannot configure Dynamo's reasoning-only deployment route.
// Replay the recorded Hermes stream through the serving and unary boundaries.
#[tokio::test]
async fn reasoning_only_qwen3_preserves_recorded_hermes_content() {
    const CHILD: &str = "DYNAMO_REASONING_ONLY_QWEN3_CHILD";
    let Ok(selection) = std::env::var(CHILD) else {
        for selection in ["unset", "auto", "deprecated_false", "1", "2"] {
            let mut command = test_utils::isolated_command(
                "reasoning_only_qwen3_preserves_recorded_hermes_content",
            );
            command.env(CHILD, selection);
            match selection {
                "unset" => {}
                "deprecated_false" => {
                    command.env(env_llm::DYN_ENABLE_EXPERIMENTAL_PARSERS_V2, "false");
                }
                value => {
                    command.env(env_llm::DYN_PARSER_VERSION, value);
                }
            }
            test_utils::assert_isolated_success(&command.output().unwrap());
        }
        return;
    };
    let fixture: Value = serde_json::from_str(include_str!(
        "../../llm/tests/data/vllm/qwen3-0.6B/chat_completion_stream_8f33c28b-tool.json"
    ))
    .unwrap();
    let recorded: Vec<_> = fixture["input_stream"]
        .as_array()
        .unwrap()
        .iter()
        .map(|chunk| {
            let choices = chunk["data"]["choices"].as_array().unwrap();
            assert_eq!(choices.len(), 1);
            kimi_native_chunk(
                choices[0]["delta"]["content"].as_str().unwrap_or_default(),
                choices[0]["finish_reason"].as_str(),
            )
        })
        .collect();
    let raw: String = recorded
        .iter()
        .filter_map(|chunk| chunk.data.as_ref())
        .flat_map(|response| &response.inner.choices)
        .filter_map(|choice| choice.delta.content.as_ref())
        .map(get_text)
        .collect();
    let literal_content = raw.split_once("</think>").unwrap().1;
    assert!(literal_content.contains("<tool_call>"));
    let expected_reasoning = fixture["expected_output"]["reasoning_content"]
        .as_str()
        .unwrap();
    let preprocessor = build_preprocessor(Some("qwen3"), None);
    for request_mode in ["tools_auto", "tools_none", "no_tools"] {
        let mut request = streaming_tool_request(ChatCompletionToolChoiceOption::Auto);
        match request_mode {
            "tools_none" => request.inner.tool_choice = Some(ChatCompletionToolChoiceOption::None),
            "no_tools" => {
                request.inner.tools = None;
                request.inner.tool_choice = None;
            }
            _ => {}
        }
        // Cover the capture's original cadence and every valid UTF-8 split.
        let schedules = std::iter::once(recorded.clone()).chain(
            raw.char_indices()
                .map(|(offset, _)| offset)
                .chain(std::iter::once(raw.len()))
                .map(|split| {
                    vec![
                        kimi_native_chunk(&raw[..split], None),
                        kimi_native_chunk(&raw[split..], Some("stop")),
                    ]
                }),
        );
        for (schedule, chunks) in schedules.enumerate() {
            // Preserve V1's chunk-sensitive reasoning ownership without using
            // the selector under test to compute its own expected output.
            let legacy = OpenAIPreprocessor::parse_reasoning_content_from_stream(
                stream::iter(chunks.clone()),
                "qwen3".into(),
                false,
            )
            .collect::<Vec<_>>()
            .await;
            let legacy = demux_by_choice(&legacy).remove(&0).unwrap();
            if schedule == 0 {
                assert_eq!(legacy.content, literal_content);
                assert_eq!(legacy.reasoning, expected_reasoning);
            }
            let output = preprocessor
                .postprocessor_parsing_stream(stream::iter(chunks), &request, false, false)
                .unwrap()
                .collect::<Vec<_>>()
                .await;
            let streamed = demux_by_choice(&output).remove(&0).unwrap();
            let expected_content = if selection == "2" {
                fixture["expected_output"]["normal_content"]
                    .as_str()
                    .unwrap()
            } else {
                &legacy.content
            };
            let expected_reasoning = if selection == "2" {
                expected_reasoning
            } else {
                &legacy.reasoning
            };
            assert_eq!(
                streamed.content, expected_content,
                "{selection}/{request_mode}"
            );
            assert_eq!(streamed.reasoning, expected_reasoning);
            assert!(streamed.tool_calls.is_empty());
            let batch = NvCreateChatCompletionResponse::from_annotated_stream(
                stream::iter(output),
                ParsingOptions::new(None, Some("qwen3".into())),
            )
            .await
            .unwrap();
            let choice = &batch.inner.choices[0];
            assert_eq!(
                choice
                    .message
                    .content
                    .as_ref()
                    .map(get_text)
                    .unwrap_or_default(),
                expected_content
            );
            assert_eq!(
                choice
                    .message
                    .reasoning_content
                    .as_deref()
                    .unwrap_or_default(),
                expected_reasoning
            );
            assert!(
                choice
                    .message
                    .tool_calls
                    .as_deref()
                    .unwrap_or_default()
                    .is_empty()
            );
            assert_eq!(choice.finish_reason, Some(FinishReason::Stop));
        }
    }
}

/// Accumulates streamed tool call deltas into complete tool calls for assertion.
#[derive(Default, Clone, Debug)]
struct MergedToolCall {
    id: Option<String>,
    r#type: Option<String>,
    name: Option<String>,
    arguments: String,
}

impl MergedToolCall {
    fn merge_from(
        &mut self,
        tool_call: &dynamo_protocols::types::ChatCompletionMessageToolCallChunk,
    ) {
        if self.id.is_none() {
            self.id = tool_call.id.clone();
        }
        if self.r#type.is_none() {
            self.r#type = tool_call.r#type.as_ref().map(|t| {
                serde_json::to_string(t)
                    .unwrap()
                    .trim_matches('"')
                    .to_string()
            });
        }
        if let Some(function) = &tool_call.function {
            if self.name.is_none() {
                self.name = function.name.clone();
            }
            if let Some(arguments) = &function.arguments {
                self.arguments.push_str(arguments);
            }
        }
    }
}

#[tokio::test]
async fn postprocessor_parsing_stream_replays_unit_test_fixture() {
    let preprocessor = build_preprocessor(None, None);
    let (request, expected_stream_json, input_chunks) =
        parse_fixture(&fixture_path("stream_interval_1.jsonl"));

    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");

    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    assert_eq!(output_chunks.len(), expected_stream_json.len());

    for (idx, (output, expected)) in output_chunks
        .iter()
        .zip(expected_stream_json.iter())
        .enumerate()
    {
        let output_data = output
            .data
            .as_ref()
            .expect("output stream chunk should include data");
        let output_json = serde_json::to_value(output_data).unwrap();
        assert_eq!(output_json, *expected, "chunk {idx} did not match fixture");
    }
}

#[tokio::test]
async fn postprocessor_parsing_stream_replays_interval_20_fixture() {
    let preprocessor = build_preprocessor(Some("qwen3"), Some("hermes"));
    let (mut request, _expected_stream_json, input_chunks) =
        parse_fixture(&fixture_path("stream_interval_20.jsonl"));

    // Mirror tests/frontend/test_prepost.py::request_for_sampling
    let tools: Vec<dynamo_protocols::types::ChatCompletionTool> =
        serde_json::from_value(serde_json::json!([
            {
                "type": "function",
                "function": {
                    "name": "search_gutenberg_books",
                    "description": "Search for books in the Project Gutenberg library",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "search_terms": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "List of search terms to find books"
                            }
                        },
                        "required": ["search_terms"]
                    }
                }
            }
        ]))
        .unwrap();
    request.inner.tools = Some(tools);
    request.inner.tool_choice = Some(ChatCompletionToolChoiceOption::Auto);

    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");

    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    let mut reasoning = String::new();
    let mut all_content = String::new();
    let mut finish_reasons = Vec::new();
    let mut merged_tool_calls: BTreeMap<u32, MergedToolCall> = BTreeMap::new();

    for output in &output_chunks {
        let Some(output_data) = output.data.as_ref() else {
            continue;
        };

        for choice in &output_data.inner.choices {
            if let Some(reasoning_content) = &choice.delta.reasoning_content {
                reasoning.push_str(reasoning_content);
            }

            if let Some(content) = &choice.delta.content {
                all_content.push_str(get_text(content));
            }

            if let Some(reason) = choice.finish_reason {
                finish_reasons.push(reason);
            }

            if let Some(tool_calls) = &choice.delta.tool_calls {
                for tool_call in tool_calls {
                    merged_tool_calls
                        .entry(tool_call.index)
                        .or_default()
                        .merge_from(tool_call);
                }
            }
        }
    }

    let tool_calls: Vec<MergedToolCall> = merged_tool_calls.values().cloned().collect();

    // Port of tests/frontend/test_prepost.py::test_stream_interval_20
    assert!(
        reasoning.contains("the user is asking for the titles of some James Joyce books"),
        "reasoning did not contain expected phrase: {reasoning}"
    );
    assert!(
        reasoning.contains("the user's request.\n"),
        "reasoning did not contain expected ending: {reasoning}"
    );

    assert_eq!(
        tool_calls.len(),
        1,
        "Expected 1 tool call but got {}. Tool-call markup was likely emitted as plain content instead.",
        tool_calls.len()
    );
    let tc = &tool_calls[0];
    assert_eq!(tc.name.as_deref(), Some("search_gutenberg_books"));
    let arguments_json: Value = serde_json::from_str(&tc.arguments).unwrap();
    assert_eq!(
        arguments_json,
        serde_json::json!({
            "search_terms": ["James Joyce", "Project Gutenberg"]
        })
    );
    assert!(
        tc.id
            .as_ref()
            .is_some_and(|id| id.starts_with("call-") || id.starts_with("chatcmpl-tool-")),
        "tool call id did not match expected prefix: {:?}",
        tc.id
    );
    assert_eq!(tc.r#type.as_deref(), Some("function"));

    assert!(
        !all_content.contains("<tool_call>"),
        "Raw <tool_call> markup leaked into content: {all_content:?}"
    );
    assert!(!all_content.contains("</tool_call>"));

    if !finish_reasons.is_empty() {
        assert!(
            finish_reasons.contains(&FinishReason::Stop)
                || finish_reasons.contains(&FinishReason::ToolCalls),
            "expected terminal finish reason (stop/tool_calls), got: {:?}",
            finish_reasons
        );
    }
}

/// Construct a minimal stream chunk carrying `content` as a text delta.
fn mock_content_chunk(content: &str) -> NvCreateChatCompletionStreamResponse {
    use dynamo_protocols::types::{
        ChatChoiceStream, ChatCompletionStreamResponseDelta, CreateChatCompletionStreamResponse,
        Role,
    };
    #[allow(deprecated)]
    let choice = ChatChoiceStream {
        token_ids: None,
        index: 0,
        delta: ChatCompletionStreamResponseDelta {
            role: Some(Role::Assistant),
            content: Some(ChatCompletionMessageContent::Text(content.to_string())),
            tool_calls: None,
            function_call: None,
            refusal: None,
            reasoning_content: None,
        },
        finish_reason: None,
        logprobs: None,
    };
    NvCreateChatCompletionStreamResponse {
        message_boundary: None,
        inner: CreateChatCompletionStreamResponse {
            id: "test-id".to_string(),
            choices: vec![choice],
            created: 0,
            model: "test-model".to_string(),
            system_fingerprint: None,
            object: "chat.completion.chunk".to_string(),
            usage: None,
            service_tier: None,
        },
        nvext: None,
        prompt_logprobs: None,
        llm_metrics: None,
        tool_call_completion: Vec::new(),
        model_eos: Vec::new(),
        token_parsed_choices: Default::default(),
    }
}

/// Construct a stream chunk carrying one text delta per choice.
fn mock_multi_choice_content_chunk(
    choices: &[(u32, &str)],
) -> NvCreateChatCompletionStreamResponse {
    use dynamo_protocols::types::{
        ChatChoiceStream, ChatCompletionStreamResponseDelta, CreateChatCompletionStreamResponse,
        Role,
    };

    #[allow(deprecated)]
    let choices = choices
        .iter()
        .map(|(index, content)| ChatChoiceStream {
            token_ids: None,
            index: *index,
            delta: ChatCompletionStreamResponseDelta {
                role: Some(Role::Assistant),
                content: Some(ChatCompletionMessageContent::Text((*content).to_string())),
                tool_calls: None,
                function_call: None,
                refusal: None,
                reasoning_content: None,
            },
            finish_reason: None,
            logprobs: None,
        })
        .collect();

    NvCreateChatCompletionStreamResponse {
        message_boundary: None,
        inner: CreateChatCompletionStreamResponse {
            id: "test-id".to_string(),
            choices,
            created: 0,
            model: "test-model".to_string(),
            system_fingerprint: None,
            object: "chat.completion.chunk".to_string(),
            usage: None,
            service_tier: None,
        },
        nvext: None,
        prompt_logprobs: None,
        llm_metrics: None,
        tool_call_completion: Vec::new(),
        model_eos: Vec::new(),
        token_parsed_choices: Default::default(),
    }
}

/// Construct a chunk that carries only `reasoning_content` (no text delta).
/// Mirrors what upstream `parse_reasoning_content_from_stream` emits while the
/// model is still inside `<think>...</think>`; exercises the jail's
/// `Immediate` mode initialization when the first chunk for a choice has
/// `delta.content=None`.
fn mock_reasoning_only_chunk(reasoning: &str) -> NvCreateChatCompletionStreamResponse {
    use dynamo_protocols::types::{
        ChatChoiceStream, ChatCompletionStreamResponseDelta, CreateChatCompletionStreamResponse,
        Role,
    };
    #[allow(deprecated)]
    let choice = ChatChoiceStream {
        token_ids: None,
        index: 0,
        delta: ChatCompletionStreamResponseDelta {
            role: Some(Role::Assistant),
            content: None,
            tool_calls: None,
            function_call: None,
            refusal: None,
            reasoning_content: Some(reasoning.to_string()),
        },
        finish_reason: None,
        logprobs: None,
    };
    NvCreateChatCompletionStreamResponse {
        message_boundary: None,
        inner: CreateChatCompletionStreamResponse {
            id: "test-id".to_string(),
            choices: vec![choice],
            created: 0,
            model: "test-model".to_string(),
            system_fingerprint: None,
            object: "chat.completion.chunk".to_string(),
            usage: None,
            service_tier: None,
        },
        nvext: None,
        prompt_logprobs: None,
        llm_metrics: None,
        tool_call_completion: Vec::new(),
        model_eos: Vec::new(),
        token_parsed_choices: Default::default(),
    }
}

/// Construct a terminal `finish_reason=Stop` chunk with no content.
fn mock_final_chunk() -> NvCreateChatCompletionStreamResponse {
    use dynamo_protocols::types::{
        ChatChoiceStream, ChatCompletionStreamResponseDelta, CreateChatCompletionStreamResponse,
    };
    #[allow(deprecated)]
    let choice = ChatChoiceStream {
        token_ids: None,
        index: 0,
        delta: ChatCompletionStreamResponseDelta {
            role: None,
            content: None,
            tool_calls: None,
            function_call: None,
            refusal: None,
            reasoning_content: None,
        },
        finish_reason: Some(FinishReason::Stop),
        logprobs: None,
    };
    NvCreateChatCompletionStreamResponse {
        message_boundary: None,
        inner: CreateChatCompletionStreamResponse {
            id: "test-id".to_string(),
            choices: vec![choice],
            created: 0,
            model: "test-model".to_string(),
            system_fingerprint: None,
            object: "chat.completion.chunk".to_string(),
            usage: None,
            service_tier: None,
        },
        nvext: None,
        prompt_logprobs: None,
        llm_metrics: None,
        tool_call_completion: Vec::new(),
        model_eos: Vec::new(),
        token_parsed_choices: Default::default(),
    }
}

/// Trailing usage-only chunk: `choices: []` plus a usage payload, matching what
/// `transform_postprocessor_stream` appends when usage reporting is on (always
/// for non-streaming). It carries no delta slot, so it must never be picked as
/// the EOF-flush envelope.
fn mock_usage_only_chunk() -> NvCreateChatCompletionStreamResponse {
    use dynamo_protocols::types::{CompletionUsage, CreateChatCompletionStreamResponse};
    NvCreateChatCompletionStreamResponse {
        message_boundary: None,
        inner: CreateChatCompletionStreamResponse {
            id: "test-id".to_string(),
            choices: vec![],
            created: 0,
            model: "test-model".to_string(),
            system_fingerprint: None,
            object: "chat.completion.chunk".to_string(),
            usage: Some(CompletionUsage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
                prompt_tokens_details: None,
                completion_tokens_details: None,
            }),
            service_tier: None,
        },
        nvext: None,
        prompt_logprobs: None,
        llm_metrics: None,
        tool_call_completion: Vec::new(),
        model_eos: Vec::new(),
        token_parsed_choices: Default::default(),
    }
}

/// Terminal `finish_reason=Stop` chunk carrying one finish per listed choice
/// index — the multi-choice analog of `mock_final_chunk`, so an `n > 1` stream
/// flushes every choice's jail state.
fn mock_multi_choice_final_chunk(indices: &[u32]) -> NvCreateChatCompletionStreamResponse {
    use dynamo_protocols::types::{
        ChatChoiceStream, ChatCompletionStreamResponseDelta, CreateChatCompletionStreamResponse,
    };
    #[allow(deprecated)]
    let choices = indices
        .iter()
        .map(|index| ChatChoiceStream {
            token_ids: None,
            index: *index,
            delta: ChatCompletionStreamResponseDelta {
                role: None,
                content: None,
                tool_calls: None,
                function_call: None,
                refusal: None,
                reasoning_content: None,
            },
            finish_reason: Some(FinishReason::Stop),
            logprobs: None,
        })
        .collect();
    NvCreateChatCompletionStreamResponse {
        message_boundary: None,
        inner: CreateChatCompletionStreamResponse {
            id: "test-id".to_string(),
            choices,
            created: 0,
            model: "test-model".to_string(),
            system_fingerprint: None,
            object: "chat.completion.chunk".to_string(),
            usage: None,
            service_tier: None,
        },
        nvext: None,
        prompt_logprobs: None,
        llm_metrics: None,
        tool_call_completion: Vec::new(),
        model_eos: Vec::new(),
        token_parsed_choices: Default::default(),
    }
}

#[tokio::test]
async fn postprocessor_parsing_stream_normalizes_repeated_tool_metadata_across_mixed_deltas_and_detour()
 {
    use dynamo_protocols::types::{
        ChatCompletionMessageToolCallChunk, FunctionCallStream, FunctionType,
    };

    let preprocessor = build_preprocessor(Some("deepseek_v41"), Some("deepseek_v41"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Auto);
    let mixed_delta = |content: Option<&str>, arguments: &str| {
        let mut chunk = mock_content_chunk(content.unwrap_or_default());
        let choice = &mut chunk.inner.choices[0];
        choice.delta.content = content.map(|text| ChatCompletionMessageContent::Text(text.into()));
        choice.delta.tool_calls = Some(vec![ChatCompletionMessageToolCallChunk {
            custom: None,
            index: 0,
            id: Some("call-same".to_string()),
            r#type: Some(FunctionType::Function),
            function: Some(FunctionCallStream {
                name: Some("get_weather".to_string()),
                arguments: Some(arguments.to_string()),
            }),
        }]);
        chunk
    };

    let mut terminal_mixed_delta = mixed_delta(Some("raw text after detour"), "\"}");
    terminal_mixed_delta.inner.choices[0].finish_reason = Some(FinishReason::Stop);
    let input_chunks = vec![
        mixed_delta(Some("first raw text"), "{\"city\": "),
        mixed_delta(Some("second raw text"), "\"Pa"),
        mixed_delta(None, "ris"),
        terminal_mixed_delta,
    ];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    let choices: Vec<_> = output_chunks
        .iter()
        .filter_map(|chunk| chunk.data.as_ref())
        .flat_map(|data| data.inner.choices.iter())
        .collect();
    let calls: Vec<_> = choices
        .iter()
        .filter_map(|choice| choice.delta.tool_calls.as_ref())
        .flatten()
        .collect();
    assert_eq!(calls.len(), 4, "each upstream tool-call delta must survive");
    assert!(calls.iter().all(|call| call.index == 0));
    assert_eq!(calls[0].id.as_deref(), Some("call-same"));
    assert_eq!(calls[0].r#type, Some(FunctionType::Function));
    assert!(calls[1..].iter().all(|call| call.id.is_none()));
    assert!(calls[1..].iter().all(|call| call.r#type.is_none()));
    let arguments: String = calls
        .iter()
        .filter_map(|call| call.function.as_ref()?.arguments.as_deref())
        .collect();
    assert_eq!(arguments, "{\"city\": \"Paris\"}");

    let content: String = choices
        .iter()
        .filter_map(|choice| choice.delta.content.as_ref())
        .map(get_text)
        .collect();
    assert_eq!(
        content,
        "first raw textsecond raw textraw text after detour"
    );
    let finish_reasons: Vec<_> = choices
        .iter()
        .filter_map(|choice| choice.finish_reason)
        .collect();
    assert_eq!(finish_reasons, vec![FinishReason::ToolCalls]);
}

/// Regression for DeepSeek V4 tool-continuation turns.
///
/// The V4 formatter seeds `<think>` into the prompt after a merged tool result,
/// so the completion starts inside a reasoning block and does not emit an
/// opening `<think>`. `postprocessor_parsing_stream` must preserve the
/// prompt-injected reasoning signal even when the original request's last
/// message is `role=tool`.
#[tokio::test]
async fn postprocessor_parsing_stream_deepseek_v4_tool_continuation_keeps_injected_reasoning() {
    let preprocessor = build_preprocessor(Some("deepseek_v4"), None);
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "messages": [
            {"role": "user", "content": "Create and run a hello-world script."},
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "run_python",
                        "arguments": "{\"path\":\"/tmp/hello.py\"}"
                    }
                }]
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "Hello, world!"
            }
        ],
        "model": "deepseek-ai/DeepSeek-V4-Pro",
        "stream": true
    }))
    .unwrap();

    let input_chunks = vec![
        mock_content_chunk("The script ran successfully."),
        mock_content_chunk("</think>"),
        mock_content_chunk("Done. Output: `Hello, world!`"),
        mock_final_chunk(),
    ];

    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");

    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    let mut reasoning = String::new();
    let mut content = String::new();
    for output in &output_chunks {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        for choice in &data.inner.choices {
            if let Some(r) = &choice.delta.reasoning_content {
                reasoning.push_str(r);
            }
            if let Some(c) = &choice.delta.content {
                content.push_str(get_text(c));
            }
        }
    }

    assert_eq!(reasoning, "The script ran successfully.");
    assert_eq!(content, "Done. Output: `Hello, world!`");
    assert!(
        !content.contains("</think>"),
        "literal closing tag leaked into content: {content:?}"
    );
}

fn kimi_tool_continuation_request(
    model: &str,
    thinking: Option<bool>,
) -> NvCreateChatCompletionRequest {
    let mut request = serde_json::json!({
        "messages": [
            {"role": "user", "content": "What is the weather in London?"},
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"location\":\"London\"}"
                    }
                }]
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "{\"temperature\":15,\"unit\":\"celsius\",\"condition\":\"cloudy\"}"
            }
        ],
        "model": model,
        "stream": true
    });
    if let Some(thinking) = thinking {
        request["chat_template_kwargs"] = serde_json::json!({"thinking": thinking});
    }
    serde_json::from_value(request).unwrap()
}

async fn run_kimi_tool_continuation(
    request: NvCreateChatCompletionRequest,
    input_chunks: Vec<NvCreateChatCompletionStreamResponse>,
) -> DrainOutput {
    let preprocessor = build_preprocessor(Some("kimi_k25"), None);
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    drain_stream(output_stream).await
}

/// K2.6 explicit thinking can emit implicit reasoning and a split close marker.
#[tokio::test]
async fn postprocessor_parsing_stream_kimi_k25_tool_continuation_with_thinking_parses_reasoning() {
    let request = kimi_tool_continuation_request("moonshotai/Kimi-K2.6", Some(true));
    let output = run_kimi_tool_continuation(
        request,
        vec![
            mock_content_chunk("The tool returned 15°C and cloudy."),
            mock_content_chunk("</thi"),
            mock_content_chunk("nk>The current weather in London is 15°C and cloudy."),
            mock_final_chunk(),
        ],
    )
    .await;

    assert_eq!(output.reasoning, "The tool returned 15°C and cloudy.");
    assert_eq!(
        output.content,
        "The current weather in London is 15°C and cloudy."
    );
    assert!(
        !output.content.contains("</think>"),
        "literal closing tag leaked into content: {:?}",
        output.content
    );
}

/// Kimi K2.6 enables thinking by default. An omitted `thinking` argument must
/// therefore parse post-tool reasoning exactly like an explicit `true`.
#[tokio::test]
async fn postprocessor_parsing_stream_kimi_k26_omitted_thinking_parses_reasoning() {
    let request = kimi_tool_continuation_request("moonshotai/Kimi-K2.6", None);

    let output = run_kimi_tool_continuation(
        request,
        vec![
            mock_content_chunk("The tool returned 15°C and cloudy."),
            mock_content_chunk("</thi"),
            mock_content_chunk("nk>The current weather in London is 15°C and cloudy."),
            mock_final_chunk(),
        ],
    )
    .await;

    assert_eq!(
        (output.reasoning.as_str(), output.content.as_str()),
        (
            "The tool returned 15°C and cloudy.",
            "The current weather in London is 15°C and cloudy."
        )
    );
}

/// vLLM parity: `chat_template_kwargs={"enable_thinking": false}` disables
/// Nemotron v3 reasoning extraction. Plain backend text should remain normal
/// content and must not be reclassified as `reasoning_content`.
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_enable_thinking_false_returns_content() {
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({
            "enable_thinking": false
        }))
        .unwrap(),
    );

    let input_chunks = vec![mock_content_chunk("This is plain content")];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");

    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    let mut reasoning = String::new();
    let mut content = String::new();
    for output in &output_chunks {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        for choice in &data.inner.choices {
            if let Some(r) = &choice.delta.reasoning_content {
                reasoning.push_str(r);
            }
            if let Some(c) = &choice.delta.content {
                content.push_str(get_text(c));
            }
        }
    }

    assert_eq!(reasoning, "");
    assert_eq!(content, "This is plain content");
}

/// Streaming Nemotron `force_nonempty_content=true`, reasoning-only turn: the
/// parser stays ON (it is no longer disabled for streaming), so an unterminated
/// `<think>...` with no answer parses entirely as reasoning. Under
/// `force_nonempty_content` those deltas are held back rather than streamed as
/// `reasoning_content`, because until the parser leaves the reasoning block it
/// is not yet known whether an answer follows. Here none does, so at
/// end-of-stream the held text is emitted as `content` — the template's
/// non-empty-content promise is honored on the streaming path too.
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_force_nonempty_reasoning_only_becomes_content() {
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({
            "force_nonempty_content": true
        }))
        .unwrap(),
    );

    let input_chunks = vec![
        mock_content_chunk("<thi"),
        mock_content_chunk("nk>This is plain content"),
    ];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");

    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    let mut reasoning = String::new();
    let mut content = String::new();
    for output in &output_chunks {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        for choice in &data.inner.choices {
            if let Some(r) = &choice.delta.reasoning_content {
                reasoning.push_str(r);
            }
            if let Some(c) = &choice.delta.content {
                content.push_str(get_text(c));
            }
        }
    }

    assert_eq!(
        content, "This is plain content",
        "with no answer to follow, the held reasoning is emitted as content"
    );
    assert_eq!(
        reasoning, "",
        "nothing is reported as reasoning_content when it had to become content"
    );
}

/// Streaming Nemotron `force_nonempty_content=true`, reasoning+answer turn: the
/// headline fix (Case 1). With the parser on, `<think>reason</think>answer`
/// streams `reason` as `reasoning_content` and `answer` as `content` — no
/// reasoning text or raw `</think>` leaks into content. On `main` (and before
/// this change) the parser was disabled for streaming and only the leading
/// `<think>` was stripped, so `content` was `"reason</think>answer"`.
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_force_nonempty_stream_reasoning_and_answer_split()
{
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({ "force_nonempty_content": true })).unwrap(),
    );

    let input_chunks = vec![
        mock_content_chunk("<think>Let me greet them.</think>Hello!"),
        mock_final_chunk(),
    ];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");

    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    let mut reasoning = String::new();
    let mut content = String::new();
    for output in &output_chunks {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        for choice in &data.inner.choices {
            if let Some(r) = &choice.delta.reasoning_content {
                reasoning.push_str(r);
            }
            if let Some(c) = &choice.delta.content {
                content.push_str(get_text(c));
            }
        }
    }

    assert_eq!(
        reasoning, "Let me greet them.",
        "reasoning must stream as reasoning_content, not leak into content"
    );
    assert_eq!(
        content, "Hello!",
        "answer must be the content, with no reasoning or </think> leaked in"
    );
}

/// Streaming Nemotron `force_nonempty_content=true` with plain output and no
/// `<think>` at all. Nemotron aliases are force-reasoning parsers, so keeping
/// the parser on raises the question of whether leading text with no start
/// token gets swallowed as `reasoning_content`. It does not: the answer streams
/// through as `content` and `reasoning_content` stays empty. This pins the
/// dynamo-parsers behavior the fix depends on, so a parser-side change that
/// started treating bare leading text as reasoning fails here instead of
/// silently emptying `content` for every plain Nemotron turn.
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_force_nonempty_stream_plain_content_stays_content()
 {
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({ "force_nonempty_content": true })).unwrap(),
    );

    let input_chunks = vec![
        mock_content_chunk("Hello"),
        mock_content_chunk("!"),
        mock_final_chunk(),
    ];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");

    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    let mut reasoning = String::new();
    let mut content = String::new();
    for output in &output_chunks {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        for choice in &data.inner.choices {
            if let Some(r) = &choice.delta.reasoning_content {
                reasoning.push_str(r);
            }
            if let Some(c) = &choice.delta.content {
                content.push_str(get_text(c));
            }
        }
    }

    assert_eq!(
        content, "Hello!",
        "plain output with no <think> must stay content"
    );
    assert_eq!(
        reasoning, "",
        "no <think> means nothing may be reported as reasoning_content"
    );
}

/// Non-streaming parity for the Nemotron `force_nonempty_content` flag,
/// reasoning-only case. Reasoning parsing stays ON for non-streaming, so a
/// `<think>` with no answer parses entirely into `reasoning_content`, leaving
/// `content` empty; the aggregator then surfaces reasoning as `content` when
/// content is empty, gated by `ParsingOptions::move_reasoning_to_content_when_empty`.
/// The chat handler sets that flag for `force_nonempty_content` via
/// `OpenAIPreprocessor::wants_reasoning_as_content_when_empty`; this test mirrors
/// it and asserts non-empty, `<think>`-stripped `content`.
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_force_nonempty_aggregated_strips_start_token() {
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({
            "force_nonempty_content": true
        }))
        .unwrap(),
    );

    // Leading `<think>` arrives split across chunks (same input as the streaming
    // test), then a terminal stop chunk closes the choice.
    let input_chunks = vec![
        mock_content_chunk("<thi"),
        mock_content_chunk("nk>This is plain content"),
        mock_final_chunk(),
    ];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));

    // Step 1: the shared postprocessor stream (reasoning gate + `<think>` strip).
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");

    // Step 2: the non-streaming fold, identical to the `stream=false` HTTP path.
    // Options mirror what the chat handler sets for `force_nonempty_content`.
    let response = NvCreateChatCompletionResponse::from_annotated_stream(
        output_stream,
        ParsingOptions::default().with_move_reasoning_to_content_when_empty(true),
    )
    .await
    .expect("aggregation should succeed");

    let choice = &response.inner.choices[0];
    assert_eq!(
        choice.message.content.as_ref().map(get_text),
        Some("This is plain content"),
        "reasoning-only turn must surface reasoning as non-empty content"
    );
    assert_eq!(
        choice.message.reasoning_content, None,
        "reasoning_content must stay empty when force_nonempty_content=true"
    );
}

/// Non-streaming parity, EOF-flush case: when the stream ends after only a
/// partial `<think>` prefix (`<thi`), those bytes must not be dropped. Reasoning
/// parsing stays on, so `parse_reasoning_content_from_stream` flushes the
/// unterminated buffer at EOF and the aggregator move (mirroring the chat handler
/// for `force_nonempty_content`) surfaces it as non-empty `content`.
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_force_nonempty_aggregated_flushes_partial_prefix()
{
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({
            "force_nonempty_content": true
        }))
        .unwrap(),
    );

    let input_chunks = vec![mock_content_chunk("<thi"), mock_final_chunk()];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));

    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");

    // Options mirror what the chat handler sets for `force_nonempty_content`.
    let response = NvCreateChatCompletionResponse::from_annotated_stream(
        output_stream,
        ParsingOptions::default().with_move_reasoning_to_content_when_empty(true),
    )
    .await
    .expect("aggregation should succeed");

    let choice = &response.inner.choices[0];
    assert_eq!(
        choice.message.content.as_ref().map(get_text),
        Some("<thi"),
        "a partial <think> prefix is valid content and must survive aggregation"
    );
    assert_eq!(choice.message.reasoning_content, None);
}

/// Regression for the leak this PR fixes: a non-streaming Nemotron turn that
/// emits real reasoning AND a real answer must split them, not dump reasoning
/// (and a raw `</think>`) into `content`. On `main` this returned
/// `content = "Let me greet them.</think>Hello!"`, `reasoning_content = None`.
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_force_nonempty_reasoning_and_answer_split() {
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);
    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({ "force_nonempty_content": true })).unwrap(),
    );
    let input_chunks = vec![
        mock_content_chunk("<think>Let me greet them.</think>Hello!"),
        mock_final_chunk(),
    ];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let response = NvCreateChatCompletionResponse::from_annotated_stream(
        output_stream,
        ParsingOptions::default().with_move_reasoning_to_content_when_empty(true),
    )
    .await
    .expect("aggregation should succeed");
    let choice = &response.inner.choices[0];
    assert_eq!(
        choice.message.content.as_ref().map(get_text),
        Some("Hello!"),
        "answer must be the content, with no leaked reasoning or </think>"
    );
    assert_eq!(
        choice.message.reasoning_content.as_deref(),
        Some("Let me greet them."),
        "reasoning must be preserved in reasoning_content, not moved into content"
    );
}

/// Same reasoning+answer input WITHOUT `force_nonempty_content`: non-streaming
/// reasoning parsing is unchanged, so the split is identical. Confirms the flag
/// is a no-op when content is already present.
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_reasoning_and_answer_split_no_flag() {
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);
    let request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    let input_chunks = vec![
        mock_content_chunk("<think>Let me greet them.</think>Hello!"),
        mock_final_chunk(),
    ];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let response = NvCreateChatCompletionResponse::from_annotated_stream(
        output_stream,
        ParsingOptions::default(),
    )
    .await
    .expect("aggregation should succeed");
    let choice = &response.inner.choices[0];
    assert_eq!(
        choice.message.content.as_ref().map(get_text),
        Some("Hello!")
    );
    assert_eq!(
        choice.message.reasoning_content.as_deref(),
        Some("Let me greet them.")
    );
}

/// Regression: if the stream ends after a partial `<think>` prefix, those bytes
/// must be flushed (not dropped) before the terminal chunk is emitted. With the
/// parser on for streaming, the parser reports the unterminated buffer as
/// reasoning at `finish_reasoning_stream`, so `<thi` surfaces as
/// `reasoning_content` and `content` stays empty (streaming does no move — the
/// non-streaming aggregated path moves the same bytes into content).
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_force_nonempty_flushes_partial_prefix_on_finish()
{
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({
            "force_nonempty_content": true
        }))
        .unwrap(),
    );

    let input_chunks = vec![mock_content_chunk("<thi"), mock_final_chunk()];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");

    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut finish_reasons = Vec::new();
    for output in &output_chunks {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        for choice in &data.inner.choices {
            if let Some(r) = &choice.delta.reasoning_content {
                reasoning.push_str(r);
            }
            if let Some(c) = &choice.delta.content {
                content.push_str(get_text(c));
            }
            if let Some(fr) = choice.finish_reason {
                finish_reasons.push(fr);
            }
        }
    }

    assert_eq!(content, "<thi", "partial prefix must survive as content");
    assert_eq!(reasoning, "");
    assert!(finish_reasons.contains(&FinishReason::Stop));
}

/// Regression: the EOF path has no terminal delta to carry the buffered bytes,
/// so the postprocessor must emit one final chunk itself. With the parser on,
/// the unterminated `<thi` flushes as `reasoning_content` (streaming does no
/// move); the point of the test is that the bytes are not silently dropped.
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_force_nonempty_flushes_partial_prefix_on_eof() {
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({
            "force_nonempty_content": true
        }))
        .unwrap(),
    );

    let input_chunks = vec![mock_content_chunk("<thi")];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");

    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    let mut reasoning = String::new();
    let mut content = String::new();
    for output in &output_chunks {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        for choice in &data.inner.choices {
            if let Some(r) = &choice.delta.reasoning_content {
                reasoning.push_str(r);
            }
            if let Some(c) = &choice.delta.content {
                content.push_str(get_text(c));
            }
        }
    }

    assert_eq!(content, "<thi", "partial prefix must survive as content");
    assert_eq!(reasoning, "");
}

/// Regression: the EOF flush must survive the trailing usage-only chunk.
///
/// In production `transform_postprocessor_stream` appends a final usage chunk
/// with `choices: []` (always on for non-streaming, opt-in for streaming). If
/// the flush reuses that chunk as its envelope, the per-choice loop iterates an
/// empty vec and the buffered bytes are dropped — exactly the truncated-`<think>`
/// loss the flush exists to prevent. Only content-bearing chunks are retained as
/// the envelope, so `<thi` still surfaces here.
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_force_nonempty_flushes_partial_prefix_after_usage_chunk()
 {
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({
            "force_nonempty_content": true
        }))
        .unwrap(),
    );

    let input_chunks = vec![mock_content_chunk("<thi"), mock_usage_only_chunk()];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");

    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    let mut content = String::new();
    let mut usage_chunks = 0;
    let mut content_index = None;
    let mut usage_index = None;
    for (index, output) in output_chunks.iter().enumerate() {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        if data.inner.usage.is_some() {
            usage_chunks += 1;
            usage_index = Some(index);
        }
        for choice in &data.inner.choices {
            if let Some(c) = &choice.delta.content {
                content.push_str(get_text(c));
                content_index = Some(index);
            }
        }
    }

    assert_eq!(
        content, "<thi",
        "partial prefix must survive the trailing usage-only chunk"
    );
    assert_eq!(
        usage_chunks, 1,
        "the flush chunk must not duplicate the usage payload"
    );
    assert!(
        content_index.expect("recovered content chunk") < usage_index.expect("usage chunk"),
        "recovered content must precede the trailing usage-only chunk"
    );
}

/// Each choice's parser flushes its own buffered bytes at EOF. With `n > 1` the
/// last content-bearing chunk need not carry every choice, so the flush rebuilds
/// the choice list from the indices that actually have buffered text rather than
/// reusing whichever choices happened to be in that envelope.
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_force_nonempty_flushes_partial_prefix_per_choice()
{
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({
            "force_nonempty_content": true
        }))
        .unwrap(),
    );

    let input_chunks = vec![
        mock_multi_choice_content_chunk(&[(0, "<th"), (1, "<thi")]),
        // Only choice 0 is present in the last content-bearing chunk; choice 1's
        // buffered "<thi" must still be flushed.
        mock_multi_choice_content_chunk(&[(0, "i")]),
    ];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");

    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    let mut content_by_index: HashMap<u32, String> = HashMap::new();
    for output in &output_chunks {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        for choice in &data.inner.choices {
            if let Some(c) = &choice.delta.content {
                content_by_index
                    .entry(choice.index)
                    .or_default()
                    .push_str(get_text(c));
            }
            assert!(
                choice.delta.reasoning_content.is_none(),
                "no answer followed, so nothing may be reported as reasoning_content"
            );
        }
    }

    assert_eq!(content_by_index.get(&0).map(String::as_str), Some("<thi"));
    assert_eq!(content_by_index.get(&1).map(String::as_str), Some("<thi"));
}

/// Dynamo already represents streamed responses as `choices: Vec<_>`, so this
/// test is not adding new `n > 1` behavior. It verifies that the disabled-reasoning
/// strip path (`enable_thinking=false`, which is where the leading-`<think>` strip
/// still runs) does not use one shared strip buffer for all choices. Both choices
/// receive a split `<think>` prefix (`"<thi"` then `"nk>..."`). If the helper keeps
/// only one global buffer/decided flag, choice 0 can consume the prefix state and
/// choice 1 can leak `<think>` or lose text. The expected behavior is that each
/// `choice.index` strips its own leading prefix independently and returns only
/// normal content. (`force_nonempty_content` no longer takes this path — it keeps
/// the reasoning parser on — so this exercises the strip path via `enable_thinking`.)
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_disabled_reasoning_tracks_prefix_per_choice() {
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({
            "enable_thinking": false
        }))
        .unwrap(),
    );

    let input_chunks = vec![
        mock_multi_choice_content_chunk(&[(0, "<thi"), (1, "<thi")]),
        mock_multi_choice_content_chunk(&[(0, "nk>First"), (1, "nk>Second")]),
    ];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");

    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    let mut content_by_choice = BTreeMap::new();
    for output in &output_chunks {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        for choice in &data.inner.choices {
            if let Some(c) = &choice.delta.content {
                content_by_choice
                    .entry(choice.index)
                    .or_insert_with(String::new)
                    .push_str(get_text(c));
            }
            assert!(
                choice.delta.reasoning_content.is_none(),
                "reasoning_content must stay empty when reasoning is disabled"
            );
        }
    }

    assert_eq!(content_by_choice.get(&0).map(String::as_str), Some("First"));
    assert_eq!(
        content_by_choice.get(&1).map(String::as_str),
        Some("Second")
    );
}

#[tokio::test]
async fn postprocessor_parsing_stream_disabled_reasoning_orders_eof_flush_by_choice() {
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);
    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args =
        Some(serde_json::from_value(serde_json::json!({"enable_thinking": false})).unwrap());

    let input_stream = stream::iter(vec![Annotated::from_data(mock_multi_choice_content_chunk(
        &[(2, "<thi"), (0, "<thi"), (1, "<thi")],
    ))]);
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let output_chunks: Vec<_> = output_stream.collect().await;

    let indices: Vec<_> = output_chunks
        .iter()
        .filter_map(|output| output.data.as_ref())
        .flat_map(|data| &data.inner.choices)
        .filter(|choice| {
            choice
                .delta
                .content
                .as_ref()
                .is_some_and(|content| get_text(content) == "<thi")
        })
        .map(|choice| choice.index)
        .collect();
    assert_eq!(indices, vec![0, 1, 2]);
}

/// The disabled-reasoning strip path ends its stream by cloning the last chunk
/// as an envelope for whatever is still buffered. That clone drops `usage` and
/// `llm_metrics` so the previous chunk's tokens are not counted twice, but it
/// keeps `nvext` — so a per-chunk extension such as `completion_token_ids` is
/// emitted a second time. Non-streaming aggregation append-merges that field,
/// turning `[42]` into `[42, 42]`.
///
/// Unlike the reasoning-stream flush, this path is not gated on
/// `force_nonempty_content`: it runs for any `enable_thinking=false` request
/// against a force-reasoning parser.
#[tokio::test]
async fn postprocessor_parsing_stream_strip_path_eof_flush_drops_nvext() {
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({
            "enable_thinking": false
        }))
        .unwrap(),
    );

    // `<thi` alone is an undecided `<think>` prefix, so the strip helper is
    // still holding it when the stream ends — that is what triggers the
    // end-of-stream flush and its cloned envelope.
    let mut chunk = mock_multi_choice_content_chunk(&[(0, "<thi")]);
    chunk.nvext = Some(serde_json::json!({ "completion_token_ids": [42] }));

    let input_stream = stream::iter(vec![Annotated::from_data(chunk)]);
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");

    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    let carrying_nvext = output_chunks
        .iter()
        .filter(|o| o.data.as_ref().is_some_and(|d| d.nvext.is_some()))
        .count();

    assert_eq!(
        carrying_nvext, 1,
        "nvext must be emitted once; the synthetic end-of-stream chunk must not repeat it"
    );
}

#[tokio::test]
async fn postprocessor_parsing_stream_strip_path_flushes_partial_prefix_after_usage_chunk() {
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);
    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args =
        Some(serde_json::from_value(serde_json::json!({"enable_thinking": false})).unwrap());

    let input_stream = stream::iter(
        vec![mock_content_chunk("<thi"), mock_usage_only_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let output_chunks: Vec<_> = output_stream.collect().await;

    let mut content_index = None;
    let mut usage_index = None;
    let content = output_chunks
        .iter()
        .enumerate()
        .inspect(|(index, output)| {
            if output
                .data
                .as_ref()
                .is_some_and(|data| data.inner.usage.is_some())
            {
                usage_index = Some(*index);
            }
        })
        .filter_map(|(index, output)| output.data.as_ref().map(|data| (index, data)))
        .flat_map(|(index, data)| data.inner.choices.iter().map(move |choice| (index, choice)))
        .filter_map(|(index, choice)| {
            choice.delta.content.as_ref().inspect(|_| {
                content_index = Some(index);
            })
        })
        .map(get_text)
        .collect::<String>();
    assert_eq!(content, "<thi");
    assert!(
        content_index.expect("recovered content chunk") < usage_index.expect("usage chunk"),
        "recovered content must precede the trailing usage-only chunk"
    );
}

/// Same envelope defect on the `force_nonempty_content` flush. This path is the
/// one the flag added, so a repeated `nvext` here is a regression introduced by
/// the feature rather than a pre-existing leak.
#[tokio::test]
async fn postprocessor_parsing_stream_force_nonempty_eof_flush_drops_nvext() {
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({
            "force_nonempty_content": true
        }))
        .unwrap(),
    );

    let mut chunk = mock_content_chunk("reasoning with no answer");
    chunk.nvext = Some(serde_json::json!({ "completion_token_ids": [42] }));

    let input_stream = stream::iter(vec![Annotated::from_data(chunk)]);
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");

    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    let carrying_nvext = output_chunks
        .iter()
        .filter(|o| o.data.as_ref().is_some_and(|d| d.nvext.is_some()))
        .count();

    assert_eq!(
        carrying_nvext, 1,
        "the recovered-bytes chunk must not repeat the envelope's nvext"
    );
}

/// A backend error is terminal. The deferred-reasoning buffer must be dropped,
/// not flushed as ordinary `content` after the error — otherwise a consumer that
/// keeps reading past the error (`/v1/responses` and `/v1/messages` both do,
/// via `saw_error = true; continue;`) shows the user text as if it were the
/// answer, immediately before reporting that the request failed.
#[tokio::test]
async fn postprocessor_parsing_stream_force_nonempty_no_content_after_backend_error() {
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({
            "force_nonempty_content": true
        }))
        .unwrap(),
    );

    // Deferred reasoning arrives, then the backend fails before any answer.
    let input_stream = stream::iter(vec![
        Annotated::from_data(mock_content_chunk("partial reasoning")),
        Annotated::from_error("backend exploded"),
    ]);
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");

    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    let error_position = output_chunks
        .iter()
        .position(|o| o.is_error())
        .expect("the backend error must still reach the client");

    let content_after_error: String = output_chunks
        .iter()
        .skip(error_position + 1)
        .filter_map(|o| o.data.as_ref())
        .flat_map(|d| d.inner.choices.iter())
        .filter_map(|c| c.delta.content.as_ref())
        .map(get_text)
        .collect();

    assert!(
        content_after_error.is_empty(),
        "no content may be synthesized after a terminal error, got {content_after_error:?}"
    );
}

/// Regression: MiniMax + tool_choice=required + SGLang guided decoding.
///
/// The reasoning parser (minimax_append_think) synthesizes a `<think>` opener
/// on the first chunk, so without guardrails the constrained JSON tool-call
/// payload would be classified entirely as `reasoning_content` because the
/// constrained output never emits `</think>`. tool_choice=required/named
/// must therefore bypass the reasoning parser, letting the jail extract the
/// bare JSON array into structured tool_calls.
#[tokio::test]
async fn postprocessor_parsing_stream_minimax_required_bypasses_reasoning() {
    let preprocessor = build_preprocessor(Some("minimax_append_think"), Some("minimax_m2"));

    // Baseline request with tools, then force tool_choice=required.
    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    let tools: Vec<dynamo_protocols::types::ChatCompletionTool> =
        serde_json::from_value(serde_json::json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a location.",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"]
                }
            }
        }]))
        .unwrap();
    request.inner.tools = Some(tools);
    request.inner.tool_choice = Some(ChatCompletionToolChoiceOption::Required);

    // Simulate SGLang guided-decoding output: bare JSON array, no markers.
    let bare_json = r#"[{"name": "get_weather", "parameters": {"location": "San Francisco"}}]"#;
    let input_chunks = vec![mock_content_chunk(bare_json), mock_final_chunk()];

    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");

    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut merged_tool_calls: BTreeMap<u32, MergedToolCall> = BTreeMap::new();
    let mut finish_reasons = Vec::new();

    for output in &output_chunks {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        for choice in &data.inner.choices {
            if let Some(r) = &choice.delta.reasoning_content {
                reasoning.push_str(r);
            }
            if let Some(c) = &choice.delta.content {
                content.push_str(get_text(c));
            }
            if let Some(tcs) = &choice.delta.tool_calls {
                for tc in tcs {
                    merged_tool_calls
                        .entry(tc.index)
                        .or_default()
                        .merge_from(tc);
                }
            }
            if let Some(fr) = choice.finish_reason {
                finish_reasons.push(fr);
            }
        }
    }

    // The bare-JSON tool call must end up in tool_calls — not in reasoning_content.
    assert!(
        reasoning.is_empty(),
        "reasoning_content must be empty when tool_choice=required forces bare JSON, got: {reasoning:?}"
    );
    assert!(
        !content.contains("get_weather"),
        "tool call JSON must not leak into content, got: {content:?}"
    );

    let tool_calls: Vec<MergedToolCall> = merged_tool_calls.values().cloned().collect();
    assert_eq!(tool_calls.len(), 1, "expected one tool call");
    assert_eq!(tool_calls[0].name.as_deref(), Some("get_weather"));
    let args: Value = serde_json::from_str(&tool_calls[0].arguments).unwrap();
    assert_eq!(args, serde_json::json!({"location": "San Francisco"}));

    // tool_choice=required: finish_reason must be rewritten to ToolCalls.
    assert!(
        finish_reasons.contains(&FinishReason::ToolCalls),
        "expected ToolCalls finish_reason, got: {finish_reasons:?}"
    );
}

/// Regression: Nemotron Nano/Super + the smoke-test required tool-call case.
///
/// Mirrors dynamo-deploy smoke_test.py::case_completions_tool_call_required:
/// "What is the weather in San Francisco?" with `tool_choice="required"` and
/// the `get_weather` tool. The backend emits a bare guided-decoding JSON
/// payload; the JSON must be consumed by the tool jail, not surfaced as
/// content or `reasoning_content`. Two parser families:
///   * `nemotron_nano` is force-reasoning, so the preprocessor skips reasoning
///     parsing entirely under `tool_choice=required`. `prompt_injected_reasoning`
///     is moot.
///   * `nemotron_deci` is non-force-reasoning (alias for the basic_parser shape
///     also used by `glm45`).
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_required_smoke_case() {
    for (case, parser, prompt_injected_reasoning) in [
        ("nano", "nemotron_nano", true),
        ("super/deci", "nemotron_deci", false),
    ] {
        let preprocessor = build_preprocessor(Some(parser), Some(parser));

        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(serde_json::json!({
                "model": "nvidia/nvidia/nemotron-3-super-120b-long-ctx",
                "messages": [
                    {"role": "user", "content": "What is the weather in San Francisco?"}
                ],
                "stream": true,
                "temperature": 0.0
            }))
            .unwrap();
        let tools: Vec<dynamo_protocols::types::ChatCompletionTool> =
            serde_json::from_value(serde_json::json!([{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a location.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "City name"
                            }
                        },
                        "required": ["location"]
                    }
                }
            }]))
            .unwrap();
        request.inner.tools = Some(tools);
        request.inner.tool_choice = Some(ChatCompletionToolChoiceOption::Required);

        let bare_json = r#"[{"name":"get_weather","parameters":{"location":"San Francisco"}}]"#;
        let input_chunks = vec![mock_content_chunk(bare_json), mock_final_chunk()];

        let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
        let output_stream = preprocessor
            .postprocessor_parsing_stream(input_stream, &request, prompt_injected_reasoning, false)
            .expect("postprocessor_parsing_stream should build");

        let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
            output_stream.collect().await;

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut merged_tool_calls: BTreeMap<u32, MergedToolCall> = BTreeMap::new();
        let mut finish_reasons = Vec::new();

        for output in &output_chunks {
            let Some(data) = output.data.as_ref() else {
                continue;
            };
            for choice in &data.inner.choices {
                if let Some(r) = &choice.delta.reasoning_content {
                    reasoning.push_str(r);
                }
                if let Some(c) = &choice.delta.content {
                    content.push_str(get_text(c));
                }
                if let Some(tcs) = &choice.delta.tool_calls {
                    for tc in tcs {
                        merged_tool_calls
                            .entry(tc.index)
                            .or_default()
                            .merge_from(tc);
                    }
                }
                if let Some(fr) = choice.finish_reason {
                    finish_reasons.push(fr);
                }
            }
        }

        assert!(
            reasoning.is_empty(),
            "{case}: reasoning_content must be empty when tool_choice=required forces bare JSON, got: {reasoning:?}"
        );
        assert!(
            !content.contains("get_weather"),
            "{case}: tool-call JSON must not leak into content, got: {content:?}"
        );
        assert!(
            !content.contains("<tool_call>"),
            "{case}: raw <tool_call> XML must not leak into content, got: {content:?}"
        );

        let tool_calls: Vec<MergedToolCall> = merged_tool_calls.values().cloned().collect();
        assert_eq!(tool_calls.len(), 1, "{case}: expected one tool call");
        assert_eq!(
            tool_calls[0].name.as_deref(),
            Some("get_weather"),
            "{case}: wrong tool name"
        );
        let args: Value = serde_json::from_str(&tool_calls[0].arguments).unwrap();
        assert_eq!(
            args,
            serde_json::json!({"location": "San Francisco"}),
            "{case}: wrong arguments"
        );
        assert!(
            finish_reasons.contains(&FinishReason::ToolCalls),
            "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
        );
    }
}

/// Regression: MiniMax + tool_choice=named + SGLang guided decoding.
/// Same constraint as the required variant, but OpenAI spec says named
/// keeps finish_reason=Stop.
#[tokio::test]
async fn postprocessor_parsing_stream_minimax_named_bypasses_reasoning() {
    let preprocessor = build_preprocessor(Some("minimax_append_think"), Some("minimax_m2"));

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    let tools: Vec<dynamo_protocols::types::ChatCompletionTool> =
        serde_json::from_value(serde_json::json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a location.",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"]
                }
            }
        }]))
        .unwrap();
    request.inner.tools = Some(tools);
    request.inner.tool_choice = Some(ChatCompletionToolChoiceOption::Named(
        "get_weather".to_string().into(),
    ));

    let bare_json = r#"[{"name": "get_weather", "parameters": {"location": "Tokyo"}}]"#;
    let input_chunks = vec![mock_content_chunk(bare_json), mock_final_chunk()];

    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");

    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    let mut reasoning = String::new();
    let mut merged_tool_calls: BTreeMap<u32, MergedToolCall> = BTreeMap::new();
    let mut finish_reasons = Vec::new();

    for output in &output_chunks {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        for choice in &data.inner.choices {
            if let Some(r) = &choice.delta.reasoning_content {
                reasoning.push_str(r);
            }
            if let Some(tcs) = &choice.delta.tool_calls {
                for tc in tcs {
                    merged_tool_calls
                        .entry(tc.index)
                        .or_default()
                        .merge_from(tc);
                }
            }
            if let Some(fr) = choice.finish_reason {
                finish_reasons.push(fr);
            }
        }
    }

    assert!(
        reasoning.is_empty(),
        "reasoning_content must be empty for tool_choice=named, got: {reasoning:?}"
    );

    let tool_calls: Vec<MergedToolCall> = merged_tool_calls.values().cloned().collect();
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(tool_calls[0].name.as_deref(), Some("get_weather"));

    // OpenAI spec: emitting tool_calls always rewrites finish_reason to ToolCalls,
    // regardless of whether tool_choice was auto, required, or named.
    assert!(
        finish_reasons.contains(&FinishReason::ToolCalls),
        "named tool_choice with emitted tool_calls should finish as ToolCalls, got: {finish_reasons:?}"
    );
}

/// Regression: MiniMax + tool_choice=named + the SingleObject guided-decoding
/// schema (bare parameters, no `{name, parameters}` wrapper). Exercises the
/// `parse_tool_choice_json` fallback — if the reasoning parser weren't gated
/// off, the `<think>` prefix it unconditionally prepends would make the bare
/// JSON unparseable by that fallback, and the tool call would leak as content.
#[tokio::test]
async fn postprocessor_parsing_stream_minimax_named_bare_parameters() {
    let preprocessor = build_preprocessor(Some("minimax_append_think"), Some("minimax_m2"));

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    let tools: Vec<dynamo_protocols::types::ChatCompletionTool> =
        serde_json::from_value(serde_json::json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a location.",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"]
                }
            }
        }]))
        .unwrap();
    request.inner.tools = Some(tools);
    request.inner.tool_choice = Some(ChatCompletionToolChoiceOption::Named(
        "get_weather".to_string().into(),
    ));

    // SingleObject schema: just the parameters, no wrapper.
    let bare_params = r#"{"location": "Paris", "unit": "celsius"}"#;
    let input_chunks = vec![mock_content_chunk(bare_params), mock_final_chunk()];

    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");

    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut merged_tool_calls: BTreeMap<u32, MergedToolCall> = BTreeMap::new();

    for output in &output_chunks {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        for choice in &data.inner.choices {
            if let Some(r) = &choice.delta.reasoning_content {
                reasoning.push_str(r);
            }
            if let Some(c) = &choice.delta.content {
                content.push_str(get_text(c));
            }
            if let Some(tcs) = &choice.delta.tool_calls {
                for tc in tcs {
                    merged_tool_calls
                        .entry(tc.index)
                        .or_default()
                        .merge_from(tc);
                }
            }
        }
    }

    assert!(
        reasoning.is_empty(),
        "reasoning_content must be empty (parser must be gated off), got: {reasoning:?}"
    );
    assert!(
        !content.contains("<think>"),
        "no <think> prefix should reach the client, got: {content:?}"
    );

    let tool_calls: Vec<MergedToolCall> = merged_tool_calls.values().cloned().collect();
    assert_eq!(tool_calls.len(), 1, "expected one tool call");
    assert_eq!(tool_calls[0].name.as_deref(), Some("get_weather"));
    let args: Value = serde_json::from_str(&tool_calls[0].arguments).unwrap();
    assert_eq!(
        args,
        serde_json::json!({"location": "Paris", "unit": "celsius"})
    );
}

// Guided tool-choice × reasoning-parser family × prompt injection × backend
// output shape. Each row asserts: tool_calls extracted correctly, no JSON
// or <think> leakage into content, reasoning_content holds only reasoning.

/// Single `get_weather(location)` tool shared by every matrix row.
fn single_weather_tool() -> Vec<ChatCompletionTool> {
    serde_json::from_value(serde_json::json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name"}
                },
                "required": ["location"]
            }
        }
    }]))
    .unwrap()
}

/// Streaming chat completion request preconfigured with the matrix tool.
fn streaming_tool_request(
    tool_choice: ChatCompletionToolChoiceOption,
) -> NvCreateChatCompletionRequest {
    let mut request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "What's the weather in San Francisco?"}],
        "stream": true,
        "temperature": 0.0
    }))
    .unwrap();
    request.inner.tools = Some(single_weather_tool());
    request.inner.tool_choice = Some(tool_choice);
    request
}

/// Streaming chat completion request with OpenAI structured output.
fn streaming_json_schema_request(enable_thinking: bool) -> NvCreateChatCompletionRequest {
    serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "Return a country and its capital."}],
        "stream": true,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "capital",
                "schema": {
                    "type": "object",
                    "properties": {
                        "country": {"type": "string"},
                        "capital": {"type": "string"}
                    },
                    "required": ["country", "capital"],
                    "additionalProperties": false
                }
            }
        }
    }))
    .unwrap()
}

/// Streaming chat completion request with OpenAI JSON object response format.
fn streaming_json_object_request(enable_thinking: bool) -> NvCreateChatCompletionRequest {
    serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "Return a JSON object."}],
        "stream": true,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "response_format": {
            "type": "json_object"
        }
    }))
    .unwrap()
}

fn enable_opt_in_reasoning(request: &mut NvCreateChatCompletionRequest, reasoning_parser: &str) {
    if matches!(reasoning_parser, "deepseek_v3" | "deepseek_v3_1") {
        request.chat_template_args =
            Some(serde_json::from_value(serde_json::json!({"thinking": true})).unwrap());
    } else if reasoning_parser == "mistral" {
        request.chat_template_args =
            Some(serde_json::from_value(serde_json::json!({"reasoning_effort": "high"})).unwrap());
    }
}

struct DrainOutput {
    reasoning: String,
    content: String,
    tool_calls: Vec<MergedToolCall>,
    finish_reasons: Vec<FinishReason>,
}

async fn drain_stream(
    output_stream: impl futures::Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>>,
) -> DrainOutput {
    let output_chunks: Vec<_> = Box::pin(output_stream).collect().await;
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut merged: BTreeMap<u32, MergedToolCall> = BTreeMap::new();
    let mut finish_reasons = Vec::new();

    for output in &output_chunks {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        for choice in &data.inner.choices {
            if let Some(r) = &choice.delta.reasoning_content {
                reasoning.push_str(r);
            }
            if let Some(c) = &choice.delta.content {
                content.push_str(get_text(c));
            }
            if let Some(tcs) = &choice.delta.tool_calls {
                for tc in tcs {
                    merged.entry(tc.index).or_default().merge_from(tc);
                }
            }
            if let Some(fr) = choice.finish_reason {
                finish_reasons.push(fr);
            }
        }
    }
    DrainOutput {
        reasoning,
        content,
        tool_calls: merged.values().cloned().collect(),
        finish_reasons,
    }
}

/// One choice's accumulated stream output, keyed by `choice.index` in
/// `demux_by_choice`. Tool calls stay keyed by tool index so fragments merge.
#[derive(Default)]
struct PerChoice {
    reasoning: String,
    content: String,
    tool_calls: BTreeMap<u32, MergedToolCall>,
}

/// Demux collected output chunks by `choice.index`, merging each choice's
/// reasoning/content/tool-call deltas in arrival order.
fn demux_by_choice(
    output_chunks: &[Annotated<NvCreateChatCompletionStreamResponse>],
) -> BTreeMap<u32, PerChoice> {
    let mut by_choice: BTreeMap<u32, PerChoice> = BTreeMap::new();
    for output in output_chunks {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        for choice in &data.inner.choices {
            let entry = by_choice.entry(choice.index).or_default();
            if let Some(r) = &choice.delta.reasoning_content {
                entry.reasoning.push_str(r);
            }
            if let Some(c) = &choice.delta.content {
                entry.content.push_str(get_text(c));
            }
            if let Some(tcs) = &choice.delta.tool_calls {
                for tc in tcs {
                    entry.tool_calls.entry(tc.index).or_default().merge_from(tc);
                }
            }
        }
    }
    by_choice
}

/// Assert the standard "tool call extracted, nothing leaks" success shape
/// shared by every matrix row that expects a successful extraction.
fn assert_clean_tool_call(
    case: &str,
    content: &str,
    tool_calls: &[MergedToolCall],
    expected_location: &str,
) {
    assert!(
        !content.contains("get_weather"),
        "{case}: tool-call JSON must not leak into content, got: {content:?}"
    );
    assert!(
        !content.contains("<think>") && !content.contains("</think>"),
        "{case}: think markers must not leak into content, got: {content:?}"
    );
    assert_eq!(tool_calls.len(), 1, "{case}: expected one tool call");
    assert_eq!(
        tool_calls[0].name.as_deref(),
        Some("get_weather"),
        "{case}: wrong tool name"
    );
    let args: Value = serde_json::from_str(&tool_calls[0].arguments)
        .unwrap_or_else(|e| panic!("{case}: arguments not valid JSON: {e}"));
    assert_eq!(
        args,
        serde_json::json!({"location": expected_location}),
        "{case}: wrong arguments"
    );
}

/// Force-reasoning parser + required + bare JSON, both prompt_injected values.
/// The reasoning stage must bypass bare JSON so the jail can extract the tool call.
#[tokio::test]
async fn tool_choice_matrix_force_reasoning_required_bare_json() {
    let bare_json = r#"[{"name":"get_weather","parameters":{"location":"San Francisco"}}]"#;

    for &reasoning_parser in FORCE_REASONING_PARSERS {
        for (case, prompt_injected) in [
            (
                "1a: force-reasoning + required + prompt_injected=false",
                false,
            ),
            (
                "1b: force-reasoning + required + prompt_injected=true",
                true,
            ),
        ] {
            let case = format!("{case} + {reasoning_parser}");
            let preprocessor = build_preprocessor(Some(reasoning_parser), Some("nemotron_nano"));
            let mut request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
            enable_opt_in_reasoning(&mut request, reasoning_parser);
            let input_stream = stream::iter(
                vec![
                    mock_content_chunk(" \n"),
                    mock_content_chunk("["),
                    mock_content_chunk(&bare_json[1..]),
                    mock_final_chunk(),
                ]
                .into_iter()
                .map(Annotated::from_data),
            );
            let output_stream = preprocessor
                .postprocessor_parsing_stream(input_stream, &request, prompt_injected, false)
                .expect("postprocessor_parsing_stream should build");
            let DrainOutput {
                reasoning,
                content,
                tool_calls,
                finish_reasons,
            } = drain_stream(output_stream).await;

            assert!(
                reasoning.is_empty(),
                "{case}: guided JSON must not become reasoning_content, got: {reasoning:?}"
            );
            assert_clean_tool_call(&case, &content, &tool_calls, "San Francisco");
            assert!(
                finish_reasons.contains(&FinishReason::ToolCalls),
                "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
            );
        }
    }
}

/// Force-reasoning parser + named + bare parameters; same bare-JSON contract
/// as Required, but the jail supplies the selected function name.
#[tokio::test]
async fn tool_choice_matrix_force_reasoning_named_bare_json() {
    let bare_params = r#"{"location":"San Francisco"}"#;

    for &reasoning_parser in FORCE_REASONING_PARSERS {
        let preprocessor = build_preprocessor(Some(reasoning_parser), Some("nemotron_nano"));
        let request = streaming_tool_request(ChatCompletionToolChoiceOption::Named(
            ChatCompletionNamedToolChoice {
                r#type: ChatCompletionToolType::Function,
                function: FunctionName {
                    name: "get_weather".to_string(),
                },
            },
        ));

        let input_stream = stream::iter(
            vec![mock_content_chunk(bare_params), mock_final_chunk()]
                .into_iter()
                .map(Annotated::from_data),
        );
        let output_stream = preprocessor
            .postprocessor_parsing_stream(input_stream, &request, true, false)
            .expect("postprocessor_parsing_stream should build");
        let DrainOutput {
            reasoning,
            content,
            tool_calls,
            ..
        } = drain_stream(output_stream).await;

        let case = format!("2: force-reasoning + named + bare params + {reasoning_parser}");
        assert!(
            reasoning.is_empty(),
            "{case}: reasoning_content must be empty, got: {reasoning:?}"
        );
        assert_clean_tool_call(&case, &content, &tool_calls, "San Francisco");
    }
}

/// Regression (GH-11997): with `n > 1`, each choice must decide bare-JSON vs.
/// reasoning-first INDEPENDENTLY. Choice 0 streams bare guided JSON (bypass →
/// tool call), choice 1 streams `reasoning</think>{json}` in the SAME chunks.
/// The pre-fix stream made ONE global bypass decision from whichever choice
/// emitted content first (choice 0's `[`) and applied it to every choice, so
/// choice 1's reasoning + `</think>` leaked into `content` and its
/// `reasoning_content` was lost. Per-choice state keeps the two isolated, and
/// the different locations (SF vs. Boston) confirm no cross-contamination.
#[tokio::test]
async fn postprocessor_parsing_stream_multi_choice_isolates_guided_bypass_decision() {
    let preprocessor = build_preprocessor(Some("deepseek_r1"), Some("nemotron_nano"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);

    // choice 0: bare guided JSON. choice 1: reasoning, then `</think>`, then JSON.
    let json0 = r#"[{"name":"get_weather","parameters":{"location":"San Francisco"}}]"#;
    let json1 = r#"[{"name":"get_weather","parameters":{"location":"Boston"}}]"#;

    let input_chunks = vec![
        // First content chunk: choice 0 leads with `[` (decides bypass), choice 1
        // leads with reasoning text (must decide NOT to bypass).
        mock_multi_choice_content_chunk(&[(0, "["), (1, "Let me check.")]),
        mock_multi_choice_content_chunk(&[(0, &json0[1..]), (1, "</think>")]),
        mock_multi_choice_content_chunk(&[(1, json1)]),
        mock_multi_choice_final_chunk(&[0, 1]),
    ];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    let by_choice = demux_by_choice(&output_chunks);

    let c0 = by_choice.get(&0).expect("choice 0 produced output");
    assert!(
        c0.reasoning.is_empty(),
        "choice 0 (bare JSON) must not produce reasoning_content, got: {:?}",
        c0.reasoning
    );
    let c0_calls: Vec<MergedToolCall> = c0.tool_calls.values().cloned().collect();
    assert_clean_tool_call(
        "choice 0 bare JSON",
        &c0.content,
        &c0_calls,
        "San Francisco",
    );

    let c1 = by_choice.get(&1).expect("choice 1 produced output");
    assert_eq!(
        c1.reasoning, "Let me check.",
        "choice 1 reasoning must be separated, not bypassed by choice 0's decision"
    );
    let c1_calls: Vec<MergedToolCall> = c1.tool_calls.values().cloned().collect();
    assert_clean_tool_call("choice 1 reasoning-first", &c1.content, &c1_calls, "Boston");
}

// ---------------------------------------------------------------------------
// GH-11997 step 3: n>1 synthetic-interleave lane (per-choice state isolation).
//
// Invariant: `demux(parse(interleave(A@0, B@1, ...)))[i] == parse(shape_i)`.
// Each choice's demuxed output must equal what that same single-choice shape
// produces on its own (n=1). No n>1 fixture is authored — the golden is each
// shape's own solo run, computed at test time. Single-choice fixtures are
// mathematically blind to this bug class: with one choice, per-response and
// per-choice state are identical, so only interleaving two divergent shapes in
// one stream reveals a stage that keyed state per response instead of per
// `choice.index`.
//
// Sibling lanes over the frontend-crates v1 jail and v2 stream corpus live in
// ai-dynamo/frontend-crates (`parsers/v1/tests/jail_interleave.rs`,
// `conformance/tests/parity_toolcalling_stream_interleave.rs`); the schedule
// core below is the dynamo-side copy of that lane's origin module.
mod interleave {
    //! Deterministic multi-choice interleave schedules. No RNG: every failure
    //! reproduces byte-exactly. A "shape" is one choice's ordered delta texts.
    //! `interleave` merges k shapes into one ordered list of chunks, each chunk
    //! a `(choice.index, delta)` list, ready for `mock_multi_choice_content_chunk`.

    #[derive(Clone, Copy, Debug)]
    pub enum Schedule {
        /// One delta from each choice per round, in index order: 0,1,0,1,...
        RoundRobin,
        /// Choice `i` starts `i * offset` rounds late (choice 0 streams alone
        /// first), then the rest interleave by global round.
        FirstByteOffset(usize),
        /// Split choice 0's delta in half around the other choices' deltas of
        /// the same round — stresses a marker split across a choice boundary.
        BoundarySplit,
    }

    /// Every schedule the lane exercises — shared by the lossless roundtrip
    /// test and the isolation assertion so the two cannot drift apart.
    pub const ALL_SCHEDULES: [Schedule; 4] = [
        Schedule::RoundRobin,
        Schedule::FirstByteOffset(1),
        Schedule::FirstByteOffset(2),
        Schedule::BoundarySplit,
    ];

    /// Split `s` near the middle on a UTF-8 char boundary. Returns `("", s)`
    /// when the string is too short to split (single char / empty).
    fn split_mid(s: &str) -> (&str, &str) {
        if s.len() < 2 {
            return ("", s);
        }
        let mut mid = s.len() / 2;
        while mid < s.len() && !s.is_char_boundary(mid) {
            mid += 1;
        }
        if mid == s.len() {
            return ("", s);
        }
        s.split_at(mid)
    }

    pub fn interleave(shapes: &[Vec<&str>], schedule: Schedule) -> Vec<Vec<(u32, String)>> {
        let max_len = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut chunks: Vec<Vec<(u32, String)>> = Vec::new();
        match schedule {
            // RoundRobin is FirstByteOffset(0): every choice starts at round 0.
            Schedule::RoundRobin | Schedule::FirstByteOffset(_) => {
                let offset = match schedule {
                    Schedule::FirstByteOffset(o) => o,
                    _ => 0,
                };
                // Emit (round, index, delta) events, then order by (round, index)
                // so each choice's stream starts `index * offset` rounds late.
                let mut events: Vec<(usize, u32, String)> = Vec::new();
                for (i, shape) in shapes.iter().enumerate() {
                    for (j, delta) in shape.iter().enumerate() {
                        events.push((i * offset + j, i as u32, (*delta).to_string()));
                    }
                }
                events.sort_by_key(|(round, idx, _)| (*round, *idx));
                chunks = events
                    .into_iter()
                    .map(|(_, idx, d)| vec![(idx, d)])
                    .collect();
            }
            Schedule::BoundarySplit => {
                for t in 0..max_len {
                    // Choice 0's delta halves bracket the other choices' deltas
                    // of the same round (no halves when choice 0 is exhausted).
                    let halves = shapes.first().and_then(|s| s.get(t)).map(|d| split_mid(d));
                    if let Some((h1, _)) = halves
                        && !h1.is_empty()
                    {
                        chunks.push(vec![(0, h1.to_string())]);
                    }
                    for (i, shape) in shapes.iter().enumerate().skip(1) {
                        if let Some(delta) = shape.get(t) {
                            chunks.push(vec![(i as u32, (*delta).to_string())]);
                        }
                    }
                    if let Some((_, h2)) = halves {
                        chunks.push(vec![(0, h2.to_string())]);
                    }
                }
            }
        }
        chunks
    }

    /// Rewrite the generator's positional `0..k` indices onto arbitrary
    /// `indices`, so a lane can present non-contiguous and unsorted
    /// `choice.index` values. State keyed by vector position, or code assuming
    /// sorted contiguous indices, survives the plain lanes but not this one.
    pub fn remap(chunks: &[Vec<(u32, String)>], indices: &[u32]) -> Vec<Vec<(u32, String)>> {
        chunks
            .iter()
            .map(|chunk| {
                chunk
                    .iter()
                    .map(|(i, d)| (indices[*i as usize], d.clone()))
                    .collect()
            })
            .collect()
    }

    /// Merge each run of adjacent chunks carrying disjoint indices into one
    /// chunk, so a single response carries several choices' deltas — the packed
    /// shape real engines emit. Per-choice delta order is preserved because a
    /// chunk is never merged with one that repeats an index it already holds.
    pub fn pack(chunks: &[Vec<(u32, String)>]) -> Vec<Vec<(u32, String)>> {
        let mut out: Vec<Vec<(u32, String)>> = Vec::new();
        for chunk in chunks {
            let disjoint = out
                .last()
                .is_some_and(|last| chunk.iter().all(|(i, _)| last.iter().all(|(j, _)| j != i)));
            if disjoint {
                out.last_mut()
                    .expect("checked non-empty")
                    .extend(chunk.iter().cloned());
            } else {
                out.push(chunk.clone());
            }
        }
        out
    }

    /// De-interleave: concatenate every delta per `choice.index` in arrival
    /// order. The lossless invariant is on concatenated content per choice.
    pub fn deinterleave(chunks: &[Vec<(u32, String)>]) -> std::collections::BTreeMap<u32, String> {
        let mut map: std::collections::BTreeMap<u32, String> = std::collections::BTreeMap::new();
        for chunk in chunks {
            for (idx, delta) in chunk {
                map.entry(*idx).or_default().push_str(delta);
            }
        }
        map
    }
}

/// Every schedule must be lossless: de-interleaving its output by
/// `choice.index` recovers each shape's concatenated content byte-exactly.
#[test]
fn interleave_schedules_are_lossless() {
    use interleave::{ALL_SCHEDULES, deinterleave, interleave, pack, remap};
    let shapes = vec![
        vec!["Let me ch", "eck.", "</think>", "answer0"],
        vec!["Short", " reasoning</think>", "answer1"],
        vec!["one-shot choice2"],
    ];
    let expected: BTreeMap<u32, String> = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| (i as u32, s.concat()))
        .collect();
    for schedule in ALL_SCHEDULES {
        let recovered = deinterleave(&interleave(&shapes, schedule));
        assert_eq!(
            recovered, expected,
            "schedule {schedule:?} lost or reordered per-choice content"
        );
    }

    // remap + pack must be lossless too. A `pack` that swallowed a delta would
    // otherwise weaken the isolation lanes built on top of it.
    let indices = [u32::MAX, 7, 2];
    let expected_mapped: BTreeMap<u32, String> = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| (indices[i], s.concat()))
        .collect();
    for schedule in ALL_SCHEDULES {
        let chunks = pack(&remap(&interleave(&shapes, schedule), &indices));
        assert_eq!(
            deinterleave(&chunks),
            expected_mapped,
            "schedule {schedule:?} lost content under remap+pack"
        );
        assert!(
            chunks.iter().any(|c| c.len() > 1),
            "schedule {schedule:?}: pack produced no multi-choice chunk, so the \
             packed lane would not differ from the unpacked one"
        );
    }
}

/// Comparable projection of one choice's demuxed output: reasoning, content,
/// and assembled tool calls (name + arguments per tool index). This lane
/// intentionally does not assert finish reasons.
#[derive(Default, PartialEq, Eq, Debug)]
struct ChoiceOutput {
    reasoning: String,
    content: String,
    tool_calls: Vec<(Option<String>, String)>,
}

/// Drive `postprocessor_parsing_stream` over pre-built content chunks (one
/// `(index, delta)` list per chunk) plus a terminal finish for every index,
/// then demux the output by `choice.index` into a `ChoiceOutput` per choice.
async fn run_interleaved(
    preprocessor: &Arc<OpenAIPreprocessor>,
    request: &NvCreateChatCompletionRequest,
    chunks: &[Vec<(u32, String)>],
) -> BTreeMap<u32, ChoiceOutput> {
    let mut indices: Vec<u32> = chunks
        .iter()
        .flat_map(|c| c.iter().map(|(i, _)| *i))
        .collect();
    indices.sort_unstable();
    indices.dedup();

    let mut input: Vec<NvCreateChatCompletionStreamResponse> = chunks
        .iter()
        .map(|chunk| {
            let refs: Vec<(u32, &str)> = chunk.iter().map(|(i, s)| (*i, s.as_str())).collect();
            mock_multi_choice_content_chunk(&refs)
        })
        .collect();
    input.push(mock_multi_choice_final_chunk(&indices));

    let input_stream = stream::iter(input.into_iter().map(Annotated::from_data));
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;

    demux_by_choice(&output_chunks)
        .into_iter()
        .map(|(idx, acc)| {
            (
                idx,
                ChoiceOutput {
                    reasoning: acc.reasoning,
                    content: acc.content,
                    tool_calls: acc
                        .tool_calls
                        .into_values()
                        .map(|tc| (tc.name, tc.arguments))
                        .collect(),
                },
            )
        })
        .collect()
}

/// Run one shape solo (single choice at index 0) and return its `ChoiceOutput`.
async fn solo_output(
    preprocessor: &Arc<OpenAIPreprocessor>,
    request: &NvCreateChatCompletionRequest,
    shape: &[&str],
) -> ChoiceOutput {
    let chunks = interleave::interleave(&[shape.to_vec()], interleave::Schedule::RoundRobin);
    let mut out = run_interleaved(preprocessor, request, &chunks).await;
    out.remove(&0).unwrap_or_default()
}

/// Core invariant assertion: for `shapes` interleaved under `schedule`, each
/// choice's demuxed output equals that shape's solo (n=1) output.
async fn assert_interleave_isolated(
    label: &str,
    preprocessor: &Arc<OpenAIPreprocessor>,
    request: &NvCreateChatCompletionRequest,
    shapes: &[Vec<&str>],
) {
    let indices: Vec<u32> = (0..shapes.len() as u32).collect();
    assert_interleave_isolated_mapped(label, preprocessor, request, shapes, &indices, false).await;
}

/// Same invariant with an explicit `choice.index` per shape and optional
/// chunk packing. `assert_interleave_isolated` is the contiguous, one-choice-
/// per-chunk case; both route through here so the two cannot drift apart.
async fn assert_interleave_isolated_mapped(
    label: &str,
    preprocessor: &Arc<OpenAIPreprocessor>,
    request: &NvCreateChatCompletionRequest,
    shapes: &[Vec<&str>],
    indices: &[u32],
    pack_chunks: bool,
) {
    let mut goldens: Vec<ChoiceOutput> = Vec::new();
    for shape in shapes {
        goldens.push(solo_output(preprocessor, request, shape).await);
    }
    // Sanity: the shapes must actually diverge, or the lane proves nothing.
    if shapes.len() >= 2 {
        assert!(
            goldens.iter().any(|g| *g != goldens[0]),
            "{label}: shapes do not diverge; interleave lane would prove nothing"
        );
    }
    for schedule in interleave::ALL_SCHEDULES {
        let mut chunks = interleave::remap(&interleave::interleave(shapes, schedule), indices);
        if pack_chunks {
            chunks = interleave::pack(&chunks);
        }
        let demuxed = run_interleaved(preprocessor, request, &chunks).await;
        for (i, golden) in goldens.iter().enumerate() {
            let idx = indices[i];
            let got = demuxed.get(&idx).unwrap_or_else(|| {
                panic!("{label} [{schedule:?}]: choice index {idx} produced no output")
            });
            assert_eq!(
                got, golden,
                "{label} [{schedule:?}]: choice index {idx} demuxed output != its solo (n=1) output \
                 — cross-choice state leak"
            );
        }
    }
}

/// Guided-JSON bypass + tool-jail stage: a choice that leads with bare guided
/// JSON must not freeze the bypass decision for a reasoning-first choice.
/// Generalizes `..._isolates_guided_bypass_decision` across schedules/pairs.
#[tokio::test]
async fn postprocessor_parsing_stream_interleave_isolates_tool_bypass_stage() {
    let preprocessor = build_preprocessor(Some("deepseek_r1"), Some("nemotron_nano"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);

    let json_sf = r#"[{"name":"get_weather","parameters":{"location":"San Francisco"}}]"#;
    let json_boston = r#"[{"name":"get_weather","parameters":{"location":"Boston"}}]"#;
    let json_paris = r#"[{"name":"get_weather","parameters":{"location":"Paris"}}]"#;
    let json_denver = r#"[{"name":"get_weather","parameters":{"location":"Denver"}}]"#;

    let bare_json = vec!["[", &json_sf[1..]];
    let reasoning_first = vec!["Let me check.", "</think>", json_boston];
    let reasoning_first2 = vec!["Thinking hard.", "</think>", json_paris];
    // reasoning text and the `</think>` close marker split across deltas.
    let tag_split = vec!["Let me ch", "eck.", "</th", "ink>", json_denver];
    // Whitespace-only leading deltas leave this choice's bypass decision on the
    // undecided (`None`) arm until its first non-whitespace delta. The pre-fix
    // code read the decision from whichever choice spoke first anywhere in the
    // chunk, so an undecided choice was exactly where a foreign verdict landed.
    let ws_then_bare_json = vec!["  ", "[", &json_paris[1..]];
    let ws_then_reasoning = vec![" ", "\t", "Let me check.", "</think>", json_denver];

    // k=2 pairs: the known killer, two reasoning choices, and a split-marker pair.
    assert_interleave_isolated(
        "bare-JSON x reasoning-first",
        &preprocessor,
        &request,
        &[bare_json.clone(), reasoning_first.clone()],
    )
    .await;
    assert_interleave_isolated(
        "reasoning x reasoning (distinct)",
        &preprocessor,
        &request,
        &[reasoning_first.clone(), reasoning_first2.clone()],
    )
    .await;
    assert_interleave_isolated(
        "bare-JSON x split-marker reasoning",
        &preprocessor,
        &request,
        &[bare_json.clone(), tag_split.clone()],
    )
    .await;
    // Whitespace-lead shapes exercise the undecided (`None`) bypass arm, which
    // the schedules above never reach because every shape's first delta already
    // decides.
    assert_interleave_isolated(
        "whitespace-lead bare-JSON x reasoning-first",
        &preprocessor,
        &request,
        &[ws_then_bare_json.clone(), reasoning_first2.clone()],
    )
    .await;
    assert_interleave_isolated(
        "whitespace-lead reasoning x whitespace-lead bare-JSON",
        &preprocessor,
        &request,
        &[ws_then_reasoning, ws_then_bare_json],
    )
    .await;
    // k=3: prove the per-choice state map generalizes past two choices.
    assert_interleave_isolated(
        "k=3 bare-JSON x reasoning x reasoning",
        &preprocessor,
        &request,
        &[bare_json, reasoning_first, reasoning_first2],
    )
    .await;
}

/// Non-contiguous, unsorted `choice.index` values packed several-per-chunk.
/// Every other lane emits contiguous `0..k`, one choice per chunk, so state
/// keyed by vector position — or code assuming sorted, contiguous, one-per-
/// chunk indices — passes those and fails only here.
#[tokio::test]
async fn postprocessor_parsing_stream_interleave_isolates_noncontiguous_packed_indices() {
    let preprocessor = build_preprocessor(Some("deepseek_r1"), Some("nemotron_nano"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);

    let json_sf = r#"[{"name":"get_weather","parameters":{"location":"San Francisco"}}]"#;
    let json_boston = r#"[{"name":"get_weather","parameters":{"location":"Boston"}}]"#;

    let ws_lead = vec!["  ", "Delayed.", "</think>", json_boston];
    let bare_json = vec!["[", &json_sf[1..]];
    let reasoning_first = vec!["Let me check.", "</think>", json_boston];

    // `u32::MAX` exercises the key's full range; running both descending and
    // ascending proves nothing depends on the indices' relative order.
    for indices in [vec![u32::MAX, 7, 2], vec![2, 7, u32::MAX]] {
        assert_interleave_isolated_mapped(
            &format!("non-contiguous {indices:?}, packed chunks"),
            &preprocessor,
            &request,
            &[ws_lead.clone(), bare_json.clone(), reasoning_first.clone()],
            &indices,
            true,
        )
        .await;
    }
}

/// Pure reasoning-split / `<think>`-strip stage (no tools): each choice's
/// `reasoning_content` vs `content` split must be decided per `choice.index`.
#[tokio::test]
async fn postprocessor_parsing_stream_interleave_isolates_reasoning_split_stage() {
    let preprocessor = build_preprocessor(Some("deepseek_r1"), None);
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "Explain your answer."}],
        "stream": true,
        "temperature": 0.0
    }))
    .unwrap();

    // deepseek_r1 is force-reasoning: output starts inside reasoning, `</think>`
    // closes it. Divergent shapes stress per-choice reasoning state.
    let reason_then_answer_a = vec!["I should compute.", "</think>", "The result is 42."];
    let reason_then_answer_b = vec!["A different path.", "</think>", "The result is 7."];
    let reason_only = vec!["Still thinking, never closes."];
    // `</think>` split across deltas stresses per-choice strip buffering.
    let tag_split = vec!["Split rea", "soning.", "</th", "ink>", "Final answer."];
    // Whitespace-only lead: nothing for the parser to act on until delta 2.
    let ws_then_reason = vec!["  ", "Delayed start.", "</think>", "Answer C."];
    // Malformed: a second `</think>` after reasoning already closed. It must be
    // treated as ordinary content, and only for the choice that emitted it.
    let double_close = vec!["Reason.", "</think>", "Answer.", "</think>", " tail."];

    assert_interleave_isolated(
        "reason+answer A x B",
        &preprocessor,
        &request,
        &[reason_then_answer_a.clone(), reason_then_answer_b.clone()],
    )
    .await;
    assert_interleave_isolated(
        "reason+answer x reason-only",
        &preprocessor,
        &request,
        &[reason_then_answer_a.clone(), reason_only.clone()],
    )
    .await;
    assert_interleave_isolated(
        "reason+answer x split-marker",
        &preprocessor,
        &request,
        &[reason_then_answer_a.clone(), tag_split],
    )
    .await;
    // Whitespace-lead and malformed-marker shapes: the reasoning state machine
    // must stay per-choice on the paths the schedules above do not enumerate.
    assert_interleave_isolated(
        "whitespace-lead reasoning x reason+answer",
        &preprocessor,
        &request,
        &[ws_then_reason, reason_then_answer_b.clone()],
    )
    .await;
    assert_interleave_isolated(
        "double-close marker x reason+answer",
        &preprocessor,
        &request,
        &[double_close, reason_then_answer_a.clone()],
    )
    .await;
    // k=3 across the reasoning stage.
    assert_interleave_isolated(
        "k=3 reasoning split",
        &preprocessor,
        &request,
        &[reason_then_answer_a, reason_then_answer_b, reason_only],
    )
    .await;
}

/// Per-request thinking disablement must retain the old required-tool behavior
/// after Nemotron v3 opts into guided-output shape detection.
#[tokio::test]
async fn tool_choice_nemotron_v3_required_thinking_disabled_keeps_bare_json() {
    let bare_json = r#"[{"name":"get_weather","parameters":{"location":"San Francisco"}}]"#;
    let preprocessor = build_preprocessor(Some("nemotron_v3"), Some("nemotron_nano"));
    let mut request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    request.chat_template_args =
        Some(serde_json::from_value(serde_json::json!({"enable_thinking": false})).unwrap());
    let input_stream = stream::iter(
        vec![mock_content_chunk(bare_json), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        ..
    } = drain_stream(output_stream).await;

    let case = "Nemotron v3 required + thinking disabled + bare JSON";
    assert!(
        reasoning.is_empty(),
        "{case}: reasoning_content must be empty, got: {reasoning:?}"
    );
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
}

/// DeepSeek V3 aliases use a force parser, but disabling thinking must leave
/// required-tool JSON available to the tool jail.
#[tokio::test]
async fn tool_choice_deepseek_v3_required_thinking_disabled_keeps_bare_json() {
    let bare_json = r#"[{"name":"get_weather","parameters":{"location":"San Francisco"}}]"#;

    for reasoning_parser in ["deepseek_v3", "deepseek_v3_1", "deepseek_v3_2"] {
        let preprocessor = build_preprocessor(Some(reasoning_parser), Some("nemotron_nano"));
        let mut request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
        request.chat_template_args =
            Some(serde_json::from_value(serde_json::json!({"thinking": false})).unwrap());
        let input_stream = stream::iter(
            vec![mock_content_chunk(bare_json), mock_final_chunk()]
                .into_iter()
                .map(Annotated::from_data),
        );
        let output_stream = preprocessor
            .postprocessor_parsing_stream(input_stream, &request, false, false)
            .expect("postprocessor_parsing_stream should build");
        let DrainOutput {
            reasoning,
            content,
            tool_calls,
            finish_reasons,
        } = drain_stream(output_stream).await;

        let case = format!("{reasoning_parser} required + thinking disabled + bare JSON");
        assert!(
            reasoning.is_empty(),
            "{case}: reasoning_content must be empty, got: {reasoning:?}"
        );
        assert_clean_tool_call(&case, &content, &tool_calls, "San Francisco");
        assert!(
            finish_reasons.contains(&FinishReason::ToolCalls),
            "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
        );
    }
}

/// Required guided JSON must follow each force parser's close marker,
/// including markers split across stream chunks.
#[tokio::test]
async fn tool_choice_force_reasoning_required_keeps_reasoning_before_guided_json() {
    for &(reasoning_parser, close_marker) in REASONING_BEFORE_GUIDED_JSON_PARSERS {
        for prompt_injected in [false, true] {
            let preprocessor = build_preprocessor(Some(reasoning_parser), Some("nemotron_nano"));
            let mut request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
            enable_opt_in_reasoning(&mut request, reasoning_parser);
            let split_at = close_marker.len() - 2;
            let (close_prefix, close_suffix) = close_marker.split_at(split_at);
            let close_and_json = format!(
                r#"{close_suffix}[{{"name":"get_weather","parameters":{{"location":"San Francisco"}}}}]"#
            );
            let input_stream = stream::iter(
                vec![
                    mock_content_chunk("Let me "),
                    mock_content_chunk("check."),
                    mock_content_chunk(close_prefix),
                    mock_content_chunk(&close_and_json),
                    mock_final_chunk(),
                ]
                .into_iter()
                .map(Annotated::from_data),
            );
            let output_stream = preprocessor
                .postprocessor_parsing_stream(input_stream, &request, prompt_injected, false)
                .expect("postprocessor_parsing_stream should build");
            let DrainOutput {
                reasoning,
                content,
                tool_calls,
                finish_reasons,
            } = drain_stream(output_stream).await;

            let case = format!(
                "{reasoning_parser} required + reasoning boundary + prompt_injected={prompt_injected}"
            );
            assert_eq!(
                reasoning, "Let me check.",
                "{case}: reasoning_content must preserve the pre-boundary text"
            );
            assert_clean_tool_call(&case, &content, &tool_calls, "San Francisco");
            assert!(
                finish_reasons.contains(&FinishReason::ToolCalls),
                "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
            );
        }
    }
}

/// Mistral's bracket-prefixed opener must not be mistaken for a bare JSON array,
/// even when the opener is split across stream chunks.
#[tokio::test]
async fn tool_choice_mistral_required_recognizes_split_reasoning_start() {
    let preprocessor = build_preprocessor(Some("mistral"), Some("nemotron_nano"));
    let mut request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    enable_opt_in_reasoning(&mut request, "mistral");
    let input_stream = stream::iter(
        vec![
            mock_content_chunk(" \n"),
            mock_content_chunk("["),
            mock_content_chunk("TH"),
            mock_content_chunk("INK]Let me check.[/TH"),
            mock_content_chunk(
                r#"INK][{"name":"get_weather","parameters":{"location":"San Francisco"}}]"#,
            ),
            mock_final_chunk(),
        ]
        .into_iter()
        .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        finish_reasons,
    } = drain_stream(output_stream).await;

    let case = "Mistral required + whitespace + split [THINK] opener + guided JSON";
    assert_eq!(reasoning, "Let me check.", "{case}: wrong reasoning");
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
    assert!(
        finish_reasons.contains(&FinishReason::ToolCalls),
        "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
    );
}

/// Named guided decoding emits only the selected function's parameter object.
/// Reasoning before that object must be separated without preventing the named
/// immediate jail from constructing the tool call.
#[tokio::test]
async fn tool_choice_force_reasoning_named_keeps_reasoning_before_guided_params() {
    for &(reasoning_parser, close_marker) in REASONING_BEFORE_GUIDED_JSON_PARSERS {
        let preprocessor = build_preprocessor(Some(reasoning_parser), Some("nemotron_nano"));
        let mut request = streaming_tool_request(ChatCompletionToolChoiceOption::Named(
            "get_weather".to_string().into(),
        ));
        enable_opt_in_reasoning(&mut request, reasoning_parser);
        let input_stream = stream::iter(
            vec![
                mock_content_chunk("Let me check."),
                mock_content_chunk(close_marker),
                mock_content_chunk(r#"{"location":"San Francisco"}"#),
                mock_final_chunk(),
            ]
            .into_iter()
            .map(Annotated::from_data),
        );
        let output_stream = preprocessor
            .postprocessor_parsing_stream(input_stream, &request, true, false)
            .expect("postprocessor_parsing_stream should build");
        let DrainOutput {
            reasoning,
            content,
            tool_calls,
            finish_reasons,
        } = drain_stream(output_stream).await;

        let case = format!("{reasoning_parser} named + reasoning boundary + guided params");
        assert_eq!(
            reasoning, "Let me check.",
            "{case}: reasoning_content must preserve the pre-boundary text"
        );
        assert_clean_tool_call(&case, &content, &tool_calls, "San Francisco");
        assert!(
            finish_reasons.contains(&FinishReason::ToolCalls),
            "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
        );
    }
}

/// Non-force parser + required + no prompt injection + bare JSON: parser
/// runs in non-reasoning mode and passes JSON through.
#[tokio::test]
async fn tool_choice_matrix_non_force_required_no_injection_bare_json() {
    let bare_json = r#"[{"name":"get_weather","parameters":{"location":"San Francisco"}}]"#;
    let preprocessor = build_preprocessor(Some("qwen3"), Some("hermes"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    let input_stream = stream::iter(
        vec![mock_content_chunk(bare_json), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        ..
    } = drain_stream(output_stream).await;

    let case = "3: non-force + required + prompt_injected=false + bare JSON";
    assert!(
        reasoning.is_empty(),
        "{case}: parser must not produce reasoning when no <think> seen, got: {reasoning:?}"
    );
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
}

/// Non-force parser + required + reasoning</think>JSON (the Qwen3.x production
/// shape; verified end-to-end against Qwen3.6-35B-A3B-FP8). Parser strips
/// reasoning, jail gets JSON.
#[tokio::test]
async fn tool_choice_matrix_non_force_required_prompt_injected_with_close_marker() {
    let stream_text = r#"Let me check.</think>[{"name":"get_weather","parameters":{"location":"San Francisco"}}]"#;
    let preprocessor = build_preprocessor(Some("qwen3"), Some("hermes"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    let input_stream = stream::iter(
        vec![mock_content_chunk(stream_text), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        ..
    } = drain_stream(output_stream).await;

    let case = "4: non-force + required + prompt_injected=true + reasoning</think>JSON";
    assert_eq!(
        reasoning.trim(),
        "Let me check.",
        "{case}: reasoning_content should hold only the pre-</think> text, got: {reasoning:?}"
    );
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
}

/// CASE 5 — non-force parser + required + `prompt_injected_reasoning=true`
/// + bare JSON (no `</think>`). Documents the **backend contract** rather
/// than asserting recovery: when `--dyn-reasoning-parser X` is set, vLLM's
/// auto-forward in `components/src/dynamo/vllm/main.py:506-507` instantiates
/// a reasoner whose `should_fill_bitmask` gate (vLLM
/// `v1/structured_output/__init__.py:301`) keeps the xgrammar bitmask off
/// until `</think>` appears in the output. Consequently any "bare guided
/// JSON" emitted before `</think>` was never grammar-constrained — it's a
/// backend-bug shape, not a normal production output.
///
/// This test pins the current behavior so future regressions are loud: if
/// we later add an EOF fallback to `BasicReasoningParser` to flush
/// accumulated reasoning as content, this assertion needs to flip.
#[tokio::test]
async fn tool_choice_matrix_non_force_required_prompt_injected_bare_json_contract() {
    let bare_json = r#"[{"name":"get_weather","parameters":{"location":"San Francisco"}}]"#;
    let preprocessor = build_preprocessor(Some("qwen3"), Some("hermes"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    let input_stream = stream::iter(
        vec![mock_content_chunk(bare_json), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        ..
    } = drain_stream(output_stream).await;

    let case = "5 (contract): non-force + required + prompt_injected=true + bare JSON";
    assert!(
        tool_calls.is_empty(),
        "{case}: contract case currently extracts no tool_calls (backend bug shape), got: {tool_calls:?}"
    );
    assert!(
        content.is_empty(),
        "{case}: content must remain empty (no leak), got: {content:?}"
    );
    assert!(
        reasoning.contains("get_weather"),
        "{case}: parser pins the JSON in reasoning_content under the broken contract, got: {reasoning:?}"
    );
}

// This public adapter owns response_format and prompt-injection policy; the upstream
// parser corpus cannot express those Dynamo request fields.
#[tokio::test]
async fn response_format_explicit_reasoning_without_prompt_prefill() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::response_format_explicit_reasoning_without_prompt_prefill"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }
    for (family, opener, closer, response_open, response_close) in [
        ("qwen3", "<think>", "</think>", "", ""),
        ("deepseek_v4", "<think>", "</think>", "", ""),
        ("deepseek_v41", "<think>", "</think>", "", ""),
        ("glm47", "<think>", "</think>", "", ""),
        ("kimi_k2", "<think>", "</think>", "", ""),
        ("gemma4", "<|channel>thought\n", "<channel|>", "", ""),
        (
            "kimi_k3",
            "<|open|>think<|sep|>",
            "<|close|>think<|sep|>",
            "<|open|>response<|sep|>",
            "<|close|>response<|sep|>",
        ),
        (
            "muse_glimmer",
            "<|start|>assistant to=self<|message|>",
            "<|eom|>",
            "<|start|>assistant to=user<|message|>",
            "<|eot|>",
        ),
    ] {
        for (reasoning, tools) in [
            (Some(family), None),
            (None, Some(family)),
            (Some(family), Some(family)),
        ] {
            let preprocessor = build_preprocessor(reasoning, tools);
            for request in [
                streaming_json_object_request(true),
                streaming_json_schema_request(true),
            ] {
                let json = r#"{"answer":42}"#;
                let native =
                    format!("{opener}private{closer}{response_open}{json}{response_close}");
                let literal =
                    serde_json::json!({"note": format!("{opener}literal{closer}")}).to_string();
                for (raw, expected_reasoning, expected_content) in [
                    (native.as_str(), "private", json),
                    (literal.as_str(), "", literal.as_str()),
                ] {
                    // TODO: Extend this split matrix to literal native tool-call openers.
                    for split in 0..=raw.len() + 1 {
                        if split <= raw.len() && !raw.is_char_boundary(split) {
                            continue;
                        }
                        let mut chunks = if split > raw.len() {
                            raw.chars()
                                .map(|c| mock_content_chunk(&c.to_string()))
                                .collect::<Vec<_>>()
                        } else {
                            vec![
                                mock_content_chunk(&raw[..split]),
                                mock_content_chunk(&raw[split..]),
                            ]
                        };
                        chunks.push(mock_final_chunk());
                        let input = stream::iter(chunks.into_iter().map(Annotated::from_data));
                        let output = drain_stream(
                            preprocessor
                                .postprocessor_parsing_stream(input, &request, false, false)
                                .unwrap(),
                        )
                        .await;
                        assert_eq!(
                            output.reasoning, expected_reasoning,
                            "{family} split {split}: {raw}"
                        );
                        assert_eq!(
                            output.content, expected_content,
                            "{family} split {split}: {raw}"
                        );
                        assert!(output.tool_calls.is_empty());
                        assert_eq!(output.finish_reasons, vec![FinishReason::Stop]);
                    }
                }
            }
        }
    }
}

// TODO: Cover literal native tool-call opener text in Muse structured responses.
#[tokio::test]
async fn response_format_muse_quoted_channel_stays_literal() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::response_format_muse_quoted_channel_stays_literal"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }
    let preprocessor = build_preprocessor(Some("muse_glimmer"), None);
    let request = streaming_json_object_request(true);
    let raw = r#"{"note":"<|start|>assistant to=self<|message|>literal<|eom|>"}"#;
    let input = stream::iter(
        [mock_content_chunk(raw), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output = drain_stream(
        preprocessor
            .postprocessor_parsing_stream(input, &request, false, false)
            .unwrap(),
    )
    .await;
    assert_eq!(output.content, raw);
    assert!(output.reasoning.is_empty());
}

/// `enable_thinking=true` still preserves genuine reasoning followed by a
/// response_format JSON payload in their respective OpenAI fields.
#[tokio::test]
async fn response_format_qwen3_prompt_injected_reasoning_then_json_preserves_channels() {
    let json = r#"{"country":"France","capital":"Paris"}"#;
    let stream_text = format!("France is a country in Europe.</think>{json}");
    let preprocessor = build_preprocessor(Some("qwen3"), None);
    let request = streaming_json_schema_request(true);
    let input_stream = stream::iter(
        vec![mock_content_chunk(&stream_text), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning, content, ..
    } = drain_stream(output_stream).await;

    assert_eq!(reasoning.trim(), "France is a country in Europe.");
    assert_eq!(content, json);
}

#[tokio::test]
async fn response_format_qwen3_json_reasoning_then_close_preserves_channels_at_every_split() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::response_format_qwen3_json_reasoning_then_close_preserves_channels_at_every_split"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }
    let raw = r#"{"plan":"check"}</think>{"answer":42}"#;
    for split in 0..=raw.len() {
        let preprocessor = build_preprocessor(Some("qwen3"), None);
        let request = streaming_json_schema_request(true);
        let input_stream = stream::iter(
            vec![
                mock_content_chunk(&raw[..split]),
                mock_content_chunk(&raw[split..]),
                mock_final_chunk(),
            ]
            .into_iter()
            .map(Annotated::from_data),
        );
        let output_stream = preprocessor
            .postprocessor_parsing_stream(input_stream, &request, true, false)
            .expect("postprocessor_parsing_stream should build");
        let DrainOutput {
            reasoning, content, ..
        } = drain_stream(output_stream).await;

        assert_eq!(reasoning, r#"{"plan":"check"}"#, "split {split}");
        assert_eq!(content, r#"{"answer":42}"#, "split {split}");
    }
}

/// If SGLang emits response_format JSON immediately after a prompt-injected
/// Qwen `<think>`, Dynamo must recover the structured answer as assistant
/// content instead of classifying the JSON as reasoning.
#[tokio::test]
async fn response_format_qwen3_prompt_injected_bare_json_stays_content() {
    let json = r#"{"country":"France","capital":"Paris"}"#;
    let preprocessor = build_preprocessor(Some("qwen3"), None);
    let request = streaming_json_schema_request(true);
    let input_stream = stream::iter(
        vec![mock_content_chunk(json), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning, content, ..
    } = drain_stream(output_stream).await;

    assert!(
        reasoning.is_empty(),
        "response_format JSON must not be reasoning_content, got: {reasoning:?}"
    );
    assert_eq!(content, json);
}

#[tokio::test]
async fn response_format_qwen3_prompt_injected_truncated_json_stays_visible() {
    let json_prefix = "{\"country\":";
    let preprocessor = build_preprocessor(Some("qwen3"), None);
    let request = streaming_json_schema_request(true);
    let input_stream = stream::iter(
        vec![mock_content_chunk(json_prefix), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning, content, ..
    } = drain_stream(output_stream).await;

    assert!(
        reasoning.is_empty(),
        "truncated structured JSON must stay visible"
    );
    assert_eq!(content, json_prefix);
}

#[tokio::test]
async fn response_format_qwen3_prompt_injected_json_streams_before_terminal() {
    let first_json_chunk = "{\"country\":";
    let preprocessor = build_preprocessor(Some("qwen3"), None);
    let request = streaming_json_schema_request(false);
    let input_stream = stream::iter(
        vec![
            mock_content_chunk(first_json_chunk),
            mock_content_chunk("\"France\"}"),
            mock_final_chunk(),
        ]
        .into_iter()
        .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let first_output = output_stream.take(1).collect::<Vec<_>>().await;
    let first_content: String = first_output
        .iter()
        .filter_map(|response| response.data.as_ref())
        .flat_map(|response| response.inner.choices.iter())
        .filter_map(|choice| choice.delta.content.as_ref())
        .map(get_text)
        .collect();

    assert_eq!(first_content, first_json_chunk);
}

// TODO: Cover literal native tool-call opener text in streaming prose.
#[tokio::test]
async fn postprocessor_parsing_stream_keeps_quoted_think_markers_as_content() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::postprocessor_parsing_stream_keeps_quoted_think_markers_as_content"
        ),
        // Pins the parser's quote-aware compatibility policy (not the default).
        &[
            (env_llm::DYN_PARSER_VERSION, "2"),
            ("DYNAMO_PARSERS_DISABLE_QUOTE_AWARE_PARSING", "0"),
        ],
    ) {
        return;
    }
    let literal = r#"The literal "</think>" closes reasoning."#;
    for family in ["qwen3", "deepseek_v4", "deepseek_v41", "glm47", "kimi_k2"] {
        for split in 0..=literal.len() {
            let preprocessor = build_preprocessor(Some(family), None);
            let request: NvCreateChatCompletionRequest =
                serde_json::from_value(serde_json::json!({
                    "model": family,
                    "messages": [{"role": "user", "content": "Explain the marker."}],
                    "stream": true
                }))
                .unwrap();
            let input_stream = stream::iter(
                vec![
                    mock_content_chunk(&literal[..split]),
                    mock_content_chunk(&literal[split..]),
                    mock_final_chunk(),
                ]
                .into_iter()
                .map(Annotated::from_data),
            );
            let output_stream = preprocessor
                .postprocessor_parsing_stream(input_stream, &request, false, false)
                .expect("postprocessor_parsing_stream should build");
            let DrainOutput {
                reasoning, content, ..
            } = drain_stream(output_stream).await;

            assert!(
                reasoning.is_empty(),
                "{family} split {split}: {reasoning:?}"
            );
            assert_eq!(content, literal, "{family} split {split}");
        }
    }
}

/// With thinking disabled, response_format JSON is ordinary assistant content.
#[tokio::test]
async fn response_format_qwen3_no_thinking_json_stays_content() {
    let json = r#"{"country":"France","capital":"Paris"}"#;
    let preprocessor = build_preprocessor(Some("qwen3"), None);
    let request = streaming_json_schema_request(false);
    let input_stream = stream::iter(
        vec![mock_content_chunk(json), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning, content, ..
    } = drain_stream(output_stream).await;

    assert!(reasoning.is_empty());
    assert_eq!(content, json);
}

/// Gemma4 structured output without visible reasoning markers should remain
/// assistant content even when the reasoning parser is configured.
#[tokio::test]
async fn response_format_gemma4_bare_json_stays_content() {
    let json = r#"{"country":"France","capital":"Paris"}"#;
    let preprocessor = build_preprocessor(Some("gemma4"), None);
    let request = streaming_json_schema_request(true);
    let input_stream = stream::iter(
        vec![mock_content_chunk(json), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning, content, ..
    } = drain_stream(output_stream).await;

    assert!(
        reasoning.is_empty(),
        "response_format JSON must not be reasoning_content, got: {reasoning:?}"
    );
    assert_eq!(content, json);
}

#[tokio::test]
async fn all_unified_families_honor_normalized_request_controls_for_all_selector_shapes() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::all_unified_families_honor_normalized_request_controls_for_all_selector_shapes"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }
    for (family, raw) in [
        ("deepseek_v4", "<think>private</think>answer"),
        ("deepseek_v41", "<think>private</think>answer"),
        ("qwen3", "<think>private</think>answer"),
        ("glm47", "<think>private</think>answer"),
        ("kimi_k2", "<think>private</think>answer"),
        ("gemma4", "<|channel>thought\nprivate<channel|>answer"),
        (
            "kimi_k3",
            "<|open|>think<|sep|>private<|close|>think<|sep|><|open|>response<|sep|>answer<|close|>response<|sep|>",
        ),
        (
            "muse_glimmer",
            "<|start|>assistant to=self<|message|>private<|eom|><|start|>assistant to=user<|message|>answer<|eot|>",
        ),
    ] {
        for (reasoning, tool) in [
            (Some(family), None),
            (None, Some(family)),
            (Some(family), Some(family)),
        ] {
            let preprocessor = build_preprocessor(reasoning, tool);
            for thinking in [None, Some(false), Some(true)] {
                let mut request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({"model":"dummy", "messages":[{"role":"user","content":"answer"}], "stream":true})).unwrap();
                request.thinking = thinking.map(|value| serde_json::json!(value));
                request.normalize_reasoning_template_args().unwrap();
                for split in 0..=raw.len() {
                    let input = stream::iter(
                        vec![
                            mock_content_chunk(&raw[..split]),
                            mock_content_chunk(&raw[split..]),
                            mock_final_chunk(),
                        ]
                        .into_iter()
                        .map(Annotated::from_data),
                    );
                    let output = preprocessor
                        .postprocessor_parsing_stream(input, &request, false, false)
                        .unwrap();
                    let out = drain_stream(output).await;
                    let disabled = match family {
                        // Kept on with the Gemma 4 tool-call parser.
                        "gemma4" => thinking != Some(true) && tool.is_none(),
                        "glm47" => false,
                        _ => thinking == Some(false),
                    };
                    assert_eq!(
                        out.reasoning,
                        if disabled { "" } else { "private" },
                        "{family} {reasoning:?} {tool:?} {thinking:?} split{split}"
                    );
                    assert_eq!(
                        out.content,
                        if disabled && family == "gemma4" {
                            raw
                        } else if disabled {
                            "privateanswer"
                        } else {
                            "answer"
                        },
                        "{family} {reasoning:?} {tool:?} {thinking:?} split{split}"
                    );
                }
            }
        }
    }
}

#[tokio::test]
async fn immediate_structured_json_streams_before_finish_across_unified_parsers() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::immediate_structured_json_streams_before_finish_across_unified_parsers"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }

    let prefix = r#"{"answer":"#;
    let suffix = r#""Paris </think>"}"#;
    let request = streaming_json_object_request(true);
    let mut buffered = Vec::new();
    for (reasoning, tool) in [
        ("qwen3", "qwen3_coder"),
        ("kimi_k25", "kimi_k2"),
        ("nemotron_v3", "qwen3_coder"),
    ] {
        let preprocessor =
            build_preprocessor_with_native_reasoning_gate(Some(reasoning), Some(tool), Some(false));
        let (tx, rx) = mpsc::unbounded();
        let output = preprocessor
            .postprocessor_parsing_stream(rx, &request, true, false)
            .unwrap();
        tokio::pin!(output);

        // The channel has only this fragment while we poll the response.
        tx.unbounded_send(Annotated::from_data(mock_content_chunk(prefix)))
            .unwrap();
        let first = output.next().now_or_never().flatten();
        let early = drain_stream(stream::iter(first.clone())).await;
        if early.content != prefix {
            buffered.push(reasoning);
            continue;
        }
        assert!(early.reasoning.is_empty());
        assert!(early.finish_reasons.is_empty());

        tx.unbounded_send(Annotated::from_data(mock_content_chunk(suffix)))
            .unwrap();
        tx.unbounded_send(Annotated::from_data(mock_final_chunk()))
            .unwrap();
        drop(tx);
        let chunks = output.collect::<Vec<_>>().await;
        let rest = drain_stream(stream::iter(chunks.clone())).await;
        assert_eq!(rest.content, suffix, "{reasoning}");
        assert!(rest.reasoning.is_empty(), "{reasoning}");
        assert_eq!(rest.finish_reasons, vec![FinishReason::Stop], "{reasoning}");

        let mut options = ParsingOptions::new(Some(tool.into()), Some(reasoning.into()));
        options.structured_response = true;
        options.json_answer = true;
        let batch = NvCreateChatCompletionResponse::from_annotated_stream(
            stream::iter(first.into_iter().chain(chunks)),
            options,
        )
        .await
        .unwrap();
        let choice = &batch.inner.choices[0];
        assert_eq!(
            choice.message.content.as_ref().map(get_text),
            Some(format!("{prefix}{suffix}").as_str()),
            "{reasoning}"
        );
        assert!(
            choice
                .message
                .reasoning_content
                .as_deref()
                .unwrap_or_default()
                .is_empty()
        );
        assert_eq!(choice.finish_reason, Some(FinishReason::Stop));
    }
    assert!(
        buffered.is_empty(),
        "JSON held before finish for {buffered:?}"
    );
}

#[tokio::test]
async fn structured_response_keeps_native_tool_parsing_when_tools_are_allowed() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::structured_response_keeps_native_tool_parsing_when_tools_are_allowed"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }

    let preprocessor = build_preprocessor_with_native_reasoning_gate(
        Some("kimi_k25"),
        Some("kimi_k2"),
        Some(false),
    );
    let native_tool_call = concat!(
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0",
        "<|tool_call_argument_begin|>{\"location\":\"Paris\"}",
        "<|tool_call_end|><|tool_calls_section_end|>",
    );
    for tool_choice in [
        ChatCompletionToolChoiceOption::Auto,
        ChatCompletionToolChoiceOption::Required,
    ] {
        let mut request = streaming_tool_request(tool_choice);
        request.inner.response_format = streaming_json_object_request(false).inner.response_format;
        let input = stream::iter(
            [mock_content_chunk(native_tool_call), mock_final_chunk()].map(Annotated::from_data),
        );
        let output = preprocessor
            .postprocessor_parsing_stream(input, &request, false, false)
            .unwrap();
        let result = drain_stream(output).await;
        assert!(result.content.is_empty());
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name.as_deref(), Some("get_weather"));
        assert_eq!(result.finish_reasons, vec![FinishReason::ToolCalls]);
    }
}

/// A correct final aggregate can hide buffering; require progress while the
/// producer withholds later fragments and the finish chunk.
#[tokio::test]
async fn glm_immediate_json_streams_before_finish() {
    if test_utils::run_isolated(
        concat!(module_path!(), "::glm_immediate_json_streams_before_finish"),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }

    let json = r#"{"country":"France","capital":"París </think> <think>"}"#;
    for (reasoning, tool) in [
        (Some("glm45"), None),
        (None, Some("glm47")),
        (Some("glm45"), Some("glm47")),
    ] {
        let preprocessor =
            build_preprocessor_with_native_reasoning_gate(reasoning, tool, Some(false));
        for mut request in [
            streaming_json_object_request(false),
            streaming_json_schema_request(false),
        ] {
            for control in ["enable_thinking", "thinking"] {
                request.chat_template_args = Some(HashMap::from([(
                    control.to_string(),
                    serde_json::json!(false),
                )]));
                request.normalize_reasoning_template_args().unwrap();
                let (tx, rx) = mpsc::unbounded();
                let output = preprocessor
                    .postprocessor_parsing_stream(rx, &request, true, false)
                    .unwrap();
                tokio::pin!(output);
                let mut chunks = Vec::new();
                let mut content = String::new();
                let mut expected = String::new();
                for fragment in [
                    r#"{"country":"#,
                    r#""France","capital":"Parí"#,
                    "s </th",
                    "ink> <thi",
                    "nk>\"}",
                ] {
                    tx.unbounded_send(Annotated::from_data(mock_content_chunk(fragment)))
                        .unwrap();
                    expected.push_str(fragment);
                    tokio::time::timeout(std::time::Duration::from_secs(1), async {
                        while content != expected {
                            let chunk = output.next().await.expect("input remains open");
                            if let Some(data) = &chunk.data {
                                for choice in &data.inner.choices {
                                    assert!(choice.finish_reason.is_none());
                                    assert!(
                                        choice
                                            .delta
                                            .reasoning_content
                                            .as_deref()
                                            .is_none_or(str::is_empty)
                                    );
                                    if let Some(text) = &choice.delta.content {
                                        content.push_str(get_text(text));
                                        assert!(expected.starts_with(&content));
                                    }
                                }
                            }
                            chunks.push(chunk);
                        }
                    })
                    .await
                    .unwrap_or_else(|_| {
                        panic!(
                            "{reasoning:?} {tool:?} {control}: JSON held until more input or finish; expected={expected:?}, received={content:?}"
                        )
                    });
                    assert_eq!(content, expected);
                }
                assert_eq!(content, json);

                tx.unbounded_send(Annotated::from_data(mock_final_chunk()))
                    .unwrap();
                drop(tx);
                chunks.extend(
                    tokio::time::timeout(
                        std::time::Duration::from_secs(1),
                        output.collect::<Vec<_>>(),
                    )
                    .await
                    .expect("postprocessor must finish after EOF"),
                );
                let mut options =
                    ParsingOptions::new(tool.map(str::to_owned), reasoning.map(str::to_owned));
                options.structured_response = true;
                options.json_answer = true;
                let batch = NvCreateChatCompletionResponse::from_annotated_stream(
                    stream::iter(chunks.clone()),
                    options,
                )
                .await
                .unwrap();
                let choice = &batch.inner.choices[0];
                assert_eq!(
                    choice
                        .message
                        .content
                        .as_ref()
                        .map(get_text)
                        .unwrap_or_default(),
                    json
                );
                assert!(
                    choice
                        .message
                        .reasoning_content
                        .as_deref()
                        .unwrap_or_default()
                        .is_empty()
                );
                assert_eq!(choice.finish_reason, Some(FinishReason::Stop));
                let out = drain_stream(stream::iter(chunks)).await;
                assert_eq!(out.content, json);
                assert!(out.reasoning.is_empty());
                assert_eq!(out.finish_reasons, vec![FinishReason::Stop]);
            }
        }
    }
}

/// JSON syntax does not prove an answer when the native gate delays grammar
/// activation; JSON-shaped thought must remain in the reasoning channel.
#[tokio::test]
async fn glm_deferred_json_preserves_json_shaped_reasoning() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::glm_deferred_json_preserves_json_shaped_reasoning"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }

    let preprocessor =
        build_preprocessor_with_native_reasoning_gate(Some("glm45"), Some("glm47"), Some(true));
    let request = streaming_json_object_request(false);
    let reasoning = r#"{"plan":"check"}"#;
    let answer = r#"{"answer":"hello"}"#;
    let raw = format!("{reasoning}</think>{answer}");
    for split in 0..=raw.len() {
        let input = stream::iter(
            [
                mock_content_chunk(&raw[..split]),
                mock_content_chunk(&raw[split..]),
                mock_final_chunk(),
            ]
            .into_iter()
            .map(Annotated::from_data),
        );
        let output = preprocessor
            .postprocessor_parsing_stream(input, &request, true, false)
            .unwrap();
        let out = drain_stream(output).await;
        assert_eq!(out.reasoning, reasoning, "split {split}");
        assert_eq!(out.content, answer, "split {split}");
        assert_eq!(out.finish_reasons, vec![FinishReason::Stop]);
    }
}

/// An immediate JSON grammar must not bypass a required or named tool envelope
/// when the request also contains a response format.
#[tokio::test]
async fn glm_immediate_json_keeps_forced_tool_framing() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::glm_immediate_json_keeps_forced_tool_framing"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }

    let preprocessor =
        build_preprocessor_with_native_reasoning_gate(Some("glm45"), Some("glm47"), Some(false));
    for (choice, raw) in [
        (
            ChatCompletionToolChoiceOption::Named(ChatCompletionNamedToolChoice {
                r#type: ChatCompletionToolType::Function,
                function: FunctionName {
                    name: "get_weather".into(),
                },
            }),
            r#"{"location":"San Francisco"}"#,
        ),
        (
            ChatCompletionToolChoiceOption::Required,
            r#"{"name":"get_weather","parameters":{"location":"San Francisco"}}"#,
        ),
    ] {
        let mut request = streaming_tool_request(choice);
        request.inner.response_format = streaming_json_object_request(false).inner.response_format;
        request.chat_template_args = Some(HashMap::from([(
            "enable_thinking".into(),
            serde_json::json!(false),
        )]));
        request.normalize_reasoning_template_args().unwrap();
        for split in 0..=raw.len() {
            let input = stream::iter(
                [
                    mock_content_chunk(&raw[..split]),
                    mock_content_chunk(&raw[split..]),
                    mock_final_chunk(),
                ]
                .into_iter()
                .map(Annotated::from_data),
            );
            let output = preprocessor
                .postprocessor_parsing_stream(input, &request, true, false)
                .unwrap();
            let out = drain_stream(output).await;
            let case = format!("forced GLM tool with response_format, split {split}");
            assert!(out.reasoning.is_empty(), "{case}");
            assert!(out.content.is_empty(), "{case}: {}", out.content);
            assert_clean_tool_call(&case, &out.content, &out.tool_calls, "San Francisco");
            assert_eq!(out.finish_reasons, vec![FinishReason::ToolCalls], "{case}");
        }
    }
}

#[tokio::test]
async fn glm_thinking_off_preserves_generated_reasoning() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::glm_thinking_off_preserves_generated_reasoning"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }

    for (reasoning, tool) in [
        (Some("glm45"), None),
        (None, Some("glm47")),
        (Some("glm45"), Some("glm47")),
    ] {
        let preprocessor = build_preprocessor(reasoning, tool);
        for controls in [
            serde_json::json!({"enable_thinking": false}),
            serde_json::json!({"thinking": false}),
        ] {
            let mut request: NvCreateChatCompletionRequest =
                serde_json::from_value(serde_json::json!({
                    "model": "glm-model",
                    "messages": [{"role": "user", "content": "answer"}],
                    "chat_template_kwargs": controls,
                    "stream": true
                }))
                .unwrap();
            request.normalize_reasoning_template_args().unwrap();

            for (raw, prefilled, expected_reasoning, expected_content) in [
                ("<think>private</think>answer", false, "private", "answer"),
                ("private</think>answer", true, "private", "answer"),
                ("answer", false, "", "answer"),
                (
                    "private</think>{\"answer\":\"hello\"}",
                    true,
                    "private",
                    r#"{"answer":"hello"}"#,
                ),
                (
                    "<think>private</think>{\"answer\":\"hello\"}",
                    false,
                    "private",
                    r#"{"answer":"hello"}"#,
                ),
                (r#"{"answer":"hello"}"#, false, "", r#"{"answer":"hello"}"#),
            ] {
                let mut request = request.clone();
                if expected_content.starts_with('{') {
                    request.inner.response_format = Some(
                        serde_json::from_value(serde_json::json!({"type": "json_object"})).unwrap(),
                    );
                }
                for split in 0..=raw.len() {
                    let input = stream::iter(
                        vec![
                            mock_content_chunk(&raw[..split]),
                            mock_content_chunk(&raw[split..]),
                            mock_final_chunk(),
                        ]
                        .into_iter()
                        .map(Annotated::from_data),
                    );
                    let chunks: Vec<_> = preprocessor
                        .postprocessor_parsing_stream(input, &request, prefilled, false)
                        .unwrap()
                        .collect()
                        .await;
                    let out = drain_stream(stream::iter(chunks.clone())).await;
                    assert_eq!(
                        out.reasoning, expected_reasoning,
                        "{reasoning:?} {tool:?} {controls} {prefilled} split{split}"
                    );
                    assert_eq!(out.content, expected_content);
                    assert!(out.tool_calls.is_empty());
                    assert_eq!(out.finish_reasons, vec![FinishReason::Stop]);

                    let batch = NvCreateChatCompletionResponse::from_annotated_stream(
                        stream::iter(chunks),
                        ParsingOptions::new(tool.map(str::to_owned), reasoning.map(str::to_owned)),
                    )
                    .await
                    .unwrap();
                    let choice = &batch.inner.choices[0];
                    assert_eq!(
                        choice
                            .message
                            .reasoning_content
                            .as_deref()
                            .unwrap_or_default(),
                        expected_reasoning
                    );
                    assert_eq!(
                        choice
                            .message
                            .content
                            .as_ref()
                            .map(get_text)
                            .unwrap_or_default(),
                        expected_content
                    );
                    assert_eq!(choice.finish_reason, Some(FinishReason::Stop));
                }
            }
        }
    }
}

#[tokio::test]
async fn glm_thinking_off_preserves_reasoning_and_tool_calls() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::glm_thinking_off_preserves_reasoning_and_tool_calls"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }

    let preprocessor = build_preprocessor(Some("glm45"), Some("glm47"));
    let mut request = streaming_tool_request(ChatCompletionToolChoiceOption::Auto);
    request.chat_template_args =
        Some(serde_json::from_value(serde_json::json!({"enable_thinking": false})).unwrap());
    request.normalize_reasoning_template_args().unwrap();
    let raw = "private</think>answer<tool_call>get_weather\
<arg_key>location</arg_key><arg_value>San Francisco</arg_value></tool_call>";

    for split in 0..=raw.len() {
        let input = stream::iter(
            vec![
                mock_content_chunk(&raw[..split]),
                mock_content_chunk(&raw[split..]),
                mock_final_chunk(),
            ]
            .into_iter()
            .map(Annotated::from_data),
        );
        let chunks: Vec<_> = preprocessor
            .postprocessor_parsing_stream(input, &request, true, false)
            .unwrap()
            .collect()
            .await;
        let out = drain_stream(stream::iter(chunks.clone())).await;
        let case = format!("GLM thinking off + tool call, split {split}");
        assert_eq!(out.reasoning, "private", "{case}");
        assert_eq!(out.content, "answer", "{case}");
        assert_clean_tool_call(&case, &out.content, &out.tool_calls, "San Francisco");
        assert_eq!(out.finish_reasons, vec![FinishReason::ToolCalls], "{case}");

        let batch = NvCreateChatCompletionResponse::from_annotated_stream(
            stream::iter(chunks),
            ParsingOptions::new(Some("glm47".into()), Some("glm45".into())),
        )
        .await
        .unwrap();
        let choice = &batch.inner.choices[0];
        assert_eq!(
            choice.message.reasoning_content.as_deref(),
            Some("private"),
            "{case}"
        );
        assert_eq!(
            choice.message.content.as_ref().map(get_text),
            Some("answer"),
            "{case}"
        );
        let calls = choice.message.tool_calls.as_ref().unwrap();
        assert_eq!(calls.len(), 1, "{case}");
        assert_eq!(calls[0].function.name, "get_weather", "{case}");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].function.arguments).unwrap(),
            serde_json::json!({"location": "San Francisco"}),
            "{case}"
        );
        assert_eq!(
            choice.finish_reason,
            Some(FinishReason::ToolCalls),
            "{case}"
        );
    }
}

/// Gemma 4 with thinking off. With only the reasoning selector, the parser stays gated
/// off and channel markers are literal content. With the Gemma 4 tool-call parser, the
/// empty thought channel the model writes itself on the turn after a tool response
/// leaves `content` and a tool call after it still parses:
/// - unified route: reasoning parsing stays on;
/// - legacy split route: only a leading empty channel is stripped, because its reasoning
///   parser runs before the tool-call jail and would eat markers inside tool arguments.
///
/// Channel markers inside a tool argument stay intact on both routes.
async fn assert_gemma4_without_enable_thinking() {
    #[derive(Debug)]
    enum Mode {
        /// Reasoning parsing off, output unchanged.
        Literal,
        /// Legacy route with the Gemma 4 tool-call parser: leading empty channel stripped.
        StripEmptyChannel,
        /// Unified route with the Gemma 4 tool-call parser: reasoning parsed.
        Parse,
    }
    const EMPTY_CHANNEL: &str = "<|channel>thought\n<channel|>";
    let weather = "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>";
    let empty_then_call = format!("{EMPTY_CHANNEL}{weather}");
    let marker_arg = "before<|channel>thought\nsecret<channel|>after";
    let marker_call =
        format!("<|tool_call>call:write_file{{content:<|\"|>{marker_arg}<|\"|>}}<tool_call|>");
    let end_marker_arg = "before<channel|>after";
    let end_marker_call =
        format!("<|tool_call>call:write_file{{content:<|\"|>{end_marker_arg}<|\"|>}}<tool_call|>");
    let weather_args = serde_json::json!({"city": "Paris"});
    let marker_args = serde_json::json!({"content": marker_arg});
    let end_marker_args = serde_json::json!({"content": end_marker_arg});
    /// Raw output, reasoning and content when parsed, expected tool call.
    type Case<'a> = (&'a str, &'a str, &'a str, Option<(&'a str, &'a Value)>);
    let cases: [Case; 6] = [
        (
            marker_call.as_str(),
            "",
            "",
            Some(("write_file", &marker_args)),
        ),
        (
            end_marker_call.as_str(),
            "",
            "",
            Some(("write_file", &end_marker_args)),
        ),
        ("final answer", "", "final answer", None),
        (
            "<|channel>thought\n<channel|>final answer",
            "",
            "final answer",
            None,
        ),
        (
            "<|channel>thought\nprivate<channel|>final answer",
            "private",
            "final answer",
            None,
        ),
        (
            empty_then_call.as_str(),
            "",
            "",
            Some(("get_weather", &weather_args)),
        ),
    ];
    for (reasoning_selector, tool_selector) in [
        (Some("gemma4"), None),
        (None, Some("gemma4")),
        (Some("gemma4"), Some("gemma4")),
        (None, Some("gemma-4")),
    ] {
        let preprocessor = build_preprocessor(reasoning_selector, tool_selector);
        let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "dummy-gemma4-model",
            "messages": [{"role": "user", "content": "answer plainly"}],
            "stream": true,
            "tools": [
                {"type": "function", "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {
                        "city": {"type": "string"}
                    }, "required": ["city"]}
                }},
                {"type": "function", "function": {
                    "name": "write_file",
                    "parameters": {"type": "object", "properties": {
                        "content": {"type": "string"}
                    }, "required": ["content"]}
                }}
            ]
        }))
        .unwrap();
        // The legacy split route (DYN_PARSER_VERSION=1) runs no reasoning parser for a
        // tool-only selector; the unified route owns both channels.
        let legacy = std::env::var(env_llm::DYN_PARSER_VERSION).as_deref() == Ok("1");
        let mode = match (legacy, reasoning_selector, tool_selector) {
            (_, _, None) => Mode::Literal,
            (false, _, Some(_)) => Mode::Parse,
            (true, Some(_), Some(_)) => Mode::StripEmptyChannel,
            (true, None, Some(_)) => Mode::Literal,
        };
        for (text, parsed_reasoning, parsed_content, expected_call) in cases {
            if expected_call.is_some() && tool_selector.is_none() {
                continue;
            }
            for split in 0..=text.len() {
                if !text.is_char_boundary(split) {
                    continue;
                }
                let input_stream = stream::iter(
                    vec![
                        mock_content_chunk(&text[..split]),
                        mock_content_chunk(&text[split..]),
                        mock_final_chunk(),
                    ]
                    .into_iter()
                    .map(Annotated::from_data),
                );
                let output_stream = preprocessor
                    .postprocessor_parsing_stream(input_stream, &request, false, false)
                    .expect("postprocessor_parsing_stream should build");
                let DrainOutput {
                    reasoning,
                    content,
                    tool_calls,
                    ..
                } = drain_stream(output_stream).await;
                let label = format!(
                    "{text:?} {reasoning_selector:?} {tool_selector:?} {mode:?} split{split}"
                );
                if let Some((name, args)) = expected_call {
                    assert_eq!(tool_calls.len(), 1, "{label}: {tool_calls:?}");
                    assert_eq!(tool_calls[0].name.as_deref(), Some(name), "{label}");
                    assert_eq!(
                        &serde_json::from_str::<Value>(&tool_calls[0].arguments).unwrap(),
                        args,
                        "{label}"
                    );
                    assert!(reasoning.is_empty(), "{label}: {reasoning:?}");
                    if !matches!(mode, Mode::Literal) {
                        assert_eq!(content, "", "{label}");
                    }
                    continue;
                }
                assert!(tool_calls.is_empty(), "{label}: {tool_calls:?}");
                let (want_reasoning, want_content) = match mode {
                    Mode::Literal => ("", text),
                    Mode::StripEmptyChannel => {
                        ("", text.strip_prefix(EMPTY_CHANNEL).unwrap_or(text))
                    }
                    Mode::Parse => (parsed_reasoning, parsed_content),
                };
                assert_eq!(reasoning, want_reasoning, "{label}");
                assert_eq!(content, want_content, "{label}");
            }
        }
    }
}

#[tokio::test]
async fn gemma4_without_enable_thinking_parses_only_with_gemma4_tool_parser() {
    assert_gemma4_without_enable_thinking().await;
}

#[tokio::test]
async fn gemma4_without_enable_thinking_parses_only_with_gemma4_tool_parser_parser_v1() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::gemma4_without_enable_thinking_parses_only_with_gemma4_tool_parser_parser_v1"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "1")],
    ) {
        return;
    }
    assert_gemma4_without_enable_thinking().await;
}

#[tokio::test]
async fn gemma4_without_enable_thinking_parses_only_with_gemma4_tool_parser_parser_v2() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::gemma4_without_enable_thinking_parses_only_with_gemma4_tool_parser_parser_v2"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }
    assert_gemma4_without_enable_thinking().await;
}

/// MiniMax append-think is a force-reasoning parser that is not yet proven to
/// preserve native reasoning before guided JSON. Structured bare JSON should
/// therefore use the legacy guided-output bypass and remain assistant content.
#[tokio::test]
async fn response_format_minimax_append_think_bare_json_stays_content() {
    let json = r#"{"country":"France","capital":"Paris"}"#;
    let preprocessor = build_preprocessor(Some("minimax_append_think"), Some("minimax_m2"));
    let request = streaming_json_schema_request(true);
    let input_stream = stream::iter(
        vec![mock_content_chunk(json), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning, content, ..
    } = drain_stream(output_stream).await;

    assert!(
        reasoning.is_empty(),
        "response_format JSON must not be reasoning_content, got: {reasoning:?}"
    );
    assert_eq!(content, json);
}

/// GPT-OSS/Harmony guided structured output may be emitted as bare JSON from
/// token 0. The reasoning parser should preserve that JSON as assistant
/// content instead of dropping it while waiting for Harmony channel markers.
#[tokio::test]
async fn response_format_gpt_oss_bare_json_stays_content() {
    let json = r#"{"country":"France","capital":"Paris"}"#;
    let preprocessor = build_preprocessor(Some("gpt_oss"), None);
    let request = streaming_json_schema_request(true);
    let input_stream = stream::iter(
        vec![mock_content_chunk(json), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning, content, ..
    } = drain_stream(output_stream).await;

    assert!(
        reasoning.is_empty(),
        "response_format JSON must not be reasoning_content, got: {reasoning:?}"
    );
    assert_eq!(content, json);
}

/// `json_object` response_format is also translated to guided JSON. It should
/// follow the same GPT-OSS structured-output bypass as `json_schema`.
#[tokio::test]
async fn response_format_gpt_oss_json_object_bare_json_stays_content() {
    let json = r#"{"country":"France","capital":"Paris"}"#;
    let preprocessor = build_preprocessor(Some("gpt_oss"), None);
    let request = streaming_json_object_request(true);
    let input_stream = stream::iter(
        vec![mock_content_chunk(json), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning, content, ..
    } = drain_stream(output_stream).await;

    assert!(
        reasoning.is_empty(),
        "response_format JSON must not be reasoning_content, got: {reasoning:?}"
    );
    assert_eq!(content, json);
}

/// If GPT-OSS emits native Harmony reasoning before the structured payload,
/// shape detection must fall back to the parser path and preserve channels.
#[tokio::test]
async fn response_format_gpt_oss_reasoning_then_json_preserves_channels() {
    let json = r#"{"country":"France","capital":"Paris"}"#;
    let stream_text = format!(
        "<|channel|>analysis<|message|>Need answer as JSON.<|end|><|start|>assistant<|channel|>final<|message|>{json}"
    );
    let preprocessor = build_preprocessor(Some("gpt_oss"), None);
    let request = streaming_json_schema_request(true);
    let input_stream = stream::iter(
        vec![mock_content_chunk(&stream_text), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning, content, ..
    } = drain_stream(output_stream).await;

    assert_eq!(reasoning, "Need answer as JSON.");
    assert_eq!(content, json);
}

/// DeepSeek V4 + required + `prompt_injected_reasoning=true` + bare JSON.
///
/// This is the production failure shape from DeepSeek V4 Pro: the V4 formatter
/// seeds `<think>`, but vLLM guided decoding emits the constrained JSON payload
/// without a closing `</think>`. The postprocessor must let the immediate jail
/// parse that JSON instead of classifying it as reasoning_content.
#[tokio::test]
async fn tool_choice_deepseek_v4_required_prompt_injected_bare_json_recovers() {
    let bare_json = r#"[{"name":"get_weather","parameters":{"location":"San Francisco"}}]"#;
    let preprocessor = build_preprocessor(Some("deepseek_v4"), Some("deepseek_v4"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    let input_stream = stream::iter(
        vec![mock_content_chunk(bare_json), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        finish_reasons,
    } = drain_stream(output_stream).await;

    let case = "DeepSeek V4 required + prompt_injected=true + bare JSON";
    assert!(
        reasoning.is_empty(),
        "{case}: guided JSON must not be classified as reasoning_content, got: {reasoning:?}"
    );
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
    assert!(
        finish_reasons.contains(&FinishReason::ToolCalls),
        "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
    );
}

/// MiniMax M3 + required + `prompt_injected_reasoning=true` + bare JSON.
///
/// MiniMax M3 chat templates seed `<mm:think>` rather than `<think>`. When
/// guided decoding emits the constrained tool-call JSON from token 0, that JSON
/// must bypass reasoning parsing so the immediate jail can extract tool_calls.
#[tokio::test]
async fn tool_choice_minimax_m3_required_prompt_injected_bare_json_recovers() {
    let bare_json = r#"[{"name":"get_weather","parameters":{"location":"San Francisco"}}]"#;
    let preprocessor = build_preprocessor(Some("minimax_m3"), Some("minimax_m3"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    let input_stream = stream::iter(
        vec![mock_content_chunk(bare_json), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        finish_reasons,
    } = drain_stream(output_stream).await;

    let case = "MiniMax M3 required + prompt_injected=true + bare JSON";
    assert!(
        reasoning.is_empty(),
        "{case}: guided JSON must not be classified as reasoning_content, got: {reasoning:?}"
    );
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
    assert!(
        finish_reasons.contains(&FinishReason::ToolCalls),
        "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
    );
}

#[tokio::test]
async fn tool_choice_minimax_m2_required_keeps_reasoning_before_tool_xml() {
    let preprocessor = build_preprocessor(Some("minimax_m2"), Some("minimax_m2"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    let tool_call = "<minimax:tool_call>\
<invoke name=\"get_weather\"><parameter name=\"location\">San Francisco</parameter></invoke>\
</minimax:tool_call>";
    let input_stream = stream::iter(
        vec![
            mock_content_chunk("I should call weather."),
            mock_content_chunk("</think>"),
            mock_content_chunk(tool_call),
            mock_final_chunk(),
        ]
        .into_iter()
        .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        finish_reasons,
    } = drain_stream(output_stream).await;

    let case = "MiniMax M2 required + reasoning boundary + XML tool call";
    assert_eq!(reasoning, "I should call weather.");
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
    assert!(finish_reasons.contains(&FinishReason::ToolCalls));
}

#[tokio::test]
async fn tool_choice_minimax_m2_required_bare_json_bypasses_reasoning() {
    let bare_json = r#"[{"name":"get_weather","parameters":{"location":"San Francisco"}}]"#;
    let preprocessor = build_preprocessor(Some("minimax_m2"), Some("minimax_m2"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    let input_stream = stream::iter(
        vec![mock_content_chunk(bare_json), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        finish_reasons,
    } = drain_stream(output_stream).await;

    let case = "MiniMax M2 required + bare guided JSON";
    assert!(reasoning.is_empty());
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
    assert!(finish_reasons.contains(&FinishReason::ToolCalls));
}

#[tokio::test]
async fn tool_choice_minimax_m2_required_thinking_disabled_keeps_tool_xml() {
    let preprocessor = build_preprocessor(Some("minimax_m2"), Some("minimax_m2"));
    let mut request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    request.chat_template_args =
        Some(serde_json::from_value(serde_json::json!({"thinking": false})).unwrap());
    let tool_call = "<minimax:tool_call>\
<invoke name=\"get_weather\"><parameter name=\"location\">San Francisco</parameter></invoke>\
</minimax:tool_call>";
    let input_stream = stream::iter(
        vec![mock_content_chunk(tool_call), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        finish_reasons,
    } = drain_stream(output_stream).await;

    let case = "MiniMax M2 required + thinking=false + XML tool call";
    assert!(reasoning.is_empty());
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
    assert!(finish_reasons.contains(&FinishReason::ToolCalls));
}

#[tokio::test]
async fn minimax_m2_disabled_named_json_returns_tool_call() {
    let preprocessor = build_preprocessor(Some("minimax_m2"), Some("minimax_m2"));
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "MiniMaxAI/MiniMax-M2.7",
        "messages": [{"role": "user", "content": "Use the calculator tool for 937 * 18 + 42."}],
        "stream": true,
        "chat_template_kwargs": {"thinking": false},
        "tool_choice": {"type": "function", "function": {"name": "calculate"}},
        "tools": [{"type": "function", "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression.",
            "parameters": {"type": "object", "properties": {
                "expression": {"type": "string"}
            }, "required": ["expression"]}
        }}]
    }))
    .unwrap();

    for fragmented in [false, true] {
        let pieces = if fragmented {
            vec!["{\n  \"expression\":", " \"937 * 18 + 42\"\n}"]
        } else {
            vec!["{\n  \"expression\": \"937 * 18 + 42\"\n}"]
        };
        let chunks = pieces
            .into_iter()
            .map(mock_content_chunk)
            .chain(std::iter::once(mock_final_chunk()))
            .map(Annotated::from_data);
        let output_stream = preprocessor
            .postprocessor_parsing_stream(stream::iter(chunks), &request, false, false)
            .unwrap()
            .inspect(|item| assert!(item.error.is_none(), "{item:?}"));
        let DrainOutput {
            reasoning,
            content,
            tool_calls,
            finish_reasons,
        } = drain_stream(output_stream).await;

        assert!(
            content.is_empty(),
            "fragmented={fragmented}: content leaked: {content}"
        );
        assert!(
            reasoning.is_empty(),
            "fragmented={fragmented}: reasoning leaked: {reasoning}"
        );
        assert_eq!(tool_calls.len(), 1, "fragmented={fragmented}");
        assert_eq!(
            tool_calls[0].name.as_deref(),
            Some("calculate"),
            "fragmented={fragmented}"
        );
        assert_eq!(
            serde_json::from_str::<Value>(&tool_calls[0].arguments).unwrap(),
            serde_json::json!({"expression": "937 * 18 + 42"}),
            "fragmented={fragmented}"
        );
        assert_eq!(
            finish_reasons,
            vec![FinishReason::ToolCalls],
            "fragmented={fragmented}"
        );
    }
}

#[tokio::test]
async fn tool_calls_qwen3_coder_auto_preserves_tool_output_and_finish_reason() {
    let xml = "<tool_call>\n<function=get_weather>\n<parameter=location>\nSan Francisco\n</parameter>\n</function>\n</tool_call>";
    let preprocessor = build_preprocessor(None, Some("qwen3_coder"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Auto);
    let input_stream = stream::iter(
        vec![mock_content_chunk(xml), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        content,
        tool_calls,
        finish_reasons,
        ..
    } = drain_stream(output_stream).await;

    let path = "qwen3_coder auto tool output";
    assert_clean_tool_call(path, &content, &tool_calls, "San Francisco");
    // Both paths must honor the OpenAI contract: a tool-call stream terminates with
    // finish_reason=ToolCalls — v1 via the jail's fix_finish_reason, v2 via apply_stream.
    assert!(
        finish_reasons.contains(&FinishReason::ToolCalls),
        "{path}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
    );
}

async fn forbidden_qwen3_coder_tool_call(
    request: &NvCreateChatCompletionRequest,
) -> Vec<Annotated<NvCreateChatCompletionStreamResponse>> {
    let tool_call = concat!(
        "<tool_call>\n<function=get_weather>\n",
        "<parameter=location>San Francisco</parameter>\n",
        "</function>\n</tool_call>"
    );
    let preprocessor = build_preprocessor(Some("qwen3"), Some("qwen3_coder"));
    let input_stream = stream::iter(
        vec![mock_content_chunk(tool_call), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );

    preprocessor
        .postprocessor_parsing_stream(input_stream, request, false, false)
        .expect("postprocessor_parsing_stream should build")
        .collect()
        .await
}

fn assert_forbidden_tool_call_is_suppressed(
    case: &str,
    responses: &[Annotated<NvCreateChatCompletionStreamResponse>],
) {
    let choices: Vec<_> = responses
        .iter()
        .filter_map(|response| response.data.as_ref())
        .flat_map(|response| response.inner.choices.iter())
        .collect();
    assert!(
        choices
            .iter()
            .all(|choice| choice.delta.tool_calls.is_none()),
        "{case}: a request that forbids tools exposed delta.tool_calls"
    );
    assert!(
        choices
            .iter()
            .all(|choice| choice.finish_reason != Some(FinishReason::ToolCalls)),
        "{case}: a request that forbids tools retained finish_reason=tool_calls"
    );
    let terminal = choices
        .iter()
        .position(|choice| choice.finish_reason == Some(FinishReason::Stop))
        .expect("the suppressed call must terminate with finish_reason=stop");
    assert!(
        choices[terminal + 1..]
            .iter()
            .all(|choice| choice.finish_reason.is_none()),
        "{case}: another terminal choice appeared after finish_reason=stop"
    );
}

#[tokio::test]
async fn unified_stream_with_no_tools_suppresses_parser_tool_call() {
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "What's the weather?"}],
        "stream": true
    }))
    .unwrap();

    let responses = forbidden_qwen3_coder_tool_call(&request).await;
    assert_forbidden_tool_call_is_suppressed("no tools", &responses);
}

#[tokio::test]
async fn unified_stream_with_tool_choice_none_suppresses_parser_tool_call() {
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::None);

    let responses = forbidden_qwen3_coder_tool_call(&request).await;
    assert_forbidden_tool_call_is_suppressed("tool_choice=none", &responses);
}

/// DeepSeek V4/GLM + required + `prompt_injected_reasoning=true` +
/// reasoning-close-marker JSON. This is not bare JSON; the reasoning parser
/// must strip the pre-`</think>` prefix before the immediate jail sees JSON.
#[tokio::test]
async fn tool_choice_prompt_injected_close_marker_json_keeps_reasoning_parser_for_dsv4_glm() {
    let stream_text = r#"Let me check.</think>[{"name":"get_weather","parameters":{"location":"San Francisco"}}]"#;

    for (case, reasoning_parser, tool_call_parser) in [
        ("DeepSeek V4", "deepseek_v4", "deepseek_v4"),
        ("GLM45", "glm45", "glm47"),
    ] {
        let preprocessor = build_preprocessor(Some(reasoning_parser), Some(tool_call_parser));
        let request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
        let input_stream = stream::iter(
            vec![mock_content_chunk(stream_text), mock_final_chunk()]
                .into_iter()
                .map(Annotated::from_data),
        );
        let output_stream = preprocessor
            .postprocessor_parsing_stream(input_stream, &request, true, false)
            .expect("postprocessor_parsing_stream should build");
        let DrainOutput {
            reasoning,
            content,
            tool_calls,
            finish_reasons,
        } = drain_stream(output_stream).await;

        assert_eq!(
            reasoning.trim(),
            "Let me check.",
            "{case}: reasoning_content should hold only the pre-</think> text, got: {reasoning:?}"
        );
        assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
        assert!(
            finish_reasons.contains(&FinishReason::ToolCalls),
            "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
        );
    }
}

/// DeepSeek V4 + named tool_choice + `prompt_injected_reasoning=true` + bare
/// parameters object. Same bug as the required case, but exercises the named
/// SingleObject immediate-jail path.
#[tokio::test]
async fn tool_choice_deepseek_v4_named_prompt_injected_bare_params_recovers() {
    let bare_params = r#"{"location":"San Francisco"}"#;
    let preprocessor = build_preprocessor(Some("deepseek_v4"), Some("deepseek_v4"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Named(
        "get_weather".to_string().into(),
    ));
    let input_stream = stream::iter(
        vec![mock_content_chunk(bare_params), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        finish_reasons,
    } = drain_stream(output_stream).await;

    let case = "DeepSeek V4 named + prompt_injected=true + bare params";
    assert!(
        reasoning.is_empty(),
        "{case}: guided JSON must not be classified as reasoning_content, got: {reasoning:?}"
    );
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
    assert!(
        finish_reasons.contains(&FinishReason::ToolCalls),
        "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
    );
}

/// MiniMax M3 + named tool_choice + `prompt_injected_reasoning=true` + bare
/// parameters object. Exercises the named SingleObject immediate-jail path.
#[tokio::test]
async fn tool_choice_minimax_m3_named_prompt_injected_bare_params_recovers() {
    let bare_params = r#"{"location":"San Francisco"}"#;
    let preprocessor = build_preprocessor(Some("minimax-m3"), Some("minimax-m3"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Named(
        "get_weather".to_string().into(),
    ));
    let input_stream = stream::iter(
        vec![mock_content_chunk(bare_params), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        finish_reasons,
    } = drain_stream(output_stream).await;

    let case = "MiniMax M3 named + prompt_injected=true + bare params";
    assert!(
        reasoning.is_empty(),
        "{case}: guided JSON must not be classified as reasoning_content, got: {reasoning:?}"
    );
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
    assert!(
        finish_reasons.contains(&FinishReason::ToolCalls),
        "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
    );
}

/// GLM + required + `prompt_injected_reasoning=true` + bare JSON.
///
/// Mirrors the DeepSeek V4 guided-decoding failure shape for the `glm45`
/// reasoning parser paired with the `glm47` tool-call parser used by GLM-5.1.
#[tokio::test]
async fn tool_choice_glm45_required_prompt_injected_bare_json_recovers() {
    let bare_json = r#"[{"name":"get_weather","parameters":{"location":"San Francisco"}}]"#;
    let preprocessor = build_preprocessor(Some("glm45"), Some("glm47"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    let input_stream = stream::iter(
        vec![mock_content_chunk(bare_json), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        finish_reasons,
    } = drain_stream(output_stream).await;

    let case = "GLM45 required + prompt_injected=true + bare JSON";
    assert!(
        reasoning.is_empty(),
        "{case}: guided JSON must not be classified as reasoning_content, got: {reasoning:?}"
    );
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
    assert!(
        finish_reasons.contains(&FinishReason::ToolCalls),
        "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
    );
}

/// GLM + named tool_choice + `prompt_injected_reasoning=true` + bare
/// parameters object. Exercises the named SingleObject immediate-jail path.
#[tokio::test]
async fn tool_choice_glm45_named_prompt_injected_bare_params_recovers() {
    let bare_params = r#"{"location":"San Francisco"}"#;
    let preprocessor = build_preprocessor(Some("glm45"), Some("glm47"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Named(
        "get_weather".to_string().into(),
    ));
    let input_stream = stream::iter(
        vec![mock_content_chunk(bare_params), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        finish_reasons,
    } = drain_stream(output_stream).await;

    let case = "GLM45 named + prompt_injected=true + bare params";
    assert!(
        reasoning.is_empty(),
        "{case}: guided JSON must not be classified as reasoning_content, got: {reasoning:?}"
    );
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
    assert!(
        finish_reasons.contains(&FinishReason::ToolCalls),
        "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
    );
}

/// Structural tags must preserve both prompt-injected and force reasoners.
#[tokio::test]
async fn tool_choice_structural_tag_keeps_reasoning_parser() {
    for (case, reasoning_parser, tool_call_parser, structural_tool_call, prompt_injected) in [
        (
            "DeepSeek V4 DSML",
            "deepseek_v4",
            "deepseek_v4",
            "<｜DSML｜tool_calls>\n\
<｜DSML｜invoke name=\"get_weather\">\n\
<｜DSML｜parameter name=\"location\" string=\"true\">San Francisco</｜DSML｜parameter>\n\
</｜DSML｜invoke>\n\
</｜DSML｜tool_calls>",
            true,
        ),
        (
            "GLM XML",
            "glm45",
            "glm47",
            "<tool_call>get_weather\
<arg_key>location</arg_key><arg_value>San Francisco</arg_value>\
</tool_call>",
            true,
        ),
        (
            "Nemotron v3 Qwen3-Coder XML",
            "nemotron_v3",
            "qwen3_coder",
            "<tool_call>\n\
<function=get_weather>\n\
<parameter=location>\n\
San Francisco\n\
</parameter>\n\
</function>\n\
</tool_call>",
            false,
        ),
    ] {
        let preprocessor = build_preprocessor(Some(reasoning_parser), Some(tool_call_parser));
        let request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
        let stream_text = format!("Let me check.</think>{structural_tool_call}");
        let input_stream = stream::iter(
            vec![mock_content_chunk(&stream_text), mock_final_chunk()]
                .into_iter()
                .map(Annotated::from_data),
        );
        let output_stream = preprocessor
            .postprocessor_parsing_stream(input_stream, &request, prompt_injected, true)
            .expect("postprocessor_parsing_stream should build");
        let DrainOutput {
            reasoning,
            content,
            tool_calls,
            finish_reasons,
        } = drain_stream(output_stream).await;

        assert_eq!(
            reasoning.trim(),
            "Let me check.",
            "{case}: reasoning_content should hold only the pre-</think> text, got: {reasoning:?}"
        );
        assert!(
            content.is_empty(),
            "{case}: reasoning prefix or structural tags leaked into content: {content:?}"
        );
        assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
        assert!(
            finish_reasons.contains(&FinishReason::ToolCalls),
            "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
        );
    }
}

/// CASE 6 — Immediate jail mode + first chunk has only `reasoning_content`
/// (no text delta) + JSON arrives in a later chunk. Regression for the
/// `jail.rs:678` fix: before the fix, the else branch hardcoded
/// `starts_jailed=false`, silently disabling Immediate mode whenever the
/// first chunk for a choice initialized through the no-content path. After
/// the fix, the state respects `JailMode::Immediate` and the JSON in the
/// later chunk is captured by the jail.
#[tokio::test]
async fn tool_choice_matrix_immediate_jail_reasoning_only_first_chunk() {
    let bare_json = r#"[{"name":"get_weather","parameters":{"location":"San Francisco"}}]"#;
    let preprocessor = build_preprocessor(Some("qwen3"), Some("hermes"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    let input_stream = stream::iter(
        vec![
            mock_reasoning_only_chunk("thinking briefly"),
            mock_content_chunk(bare_json),
            mock_final_chunk(),
        ]
        .into_iter()
        .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        ..
    } = drain_stream(output_stream).await;

    let case = "6: Immediate jail + reasoning-only first chunk + JSON later";
    assert!(
        reasoning.contains("thinking briefly"),
        "{case}: reasoning_content from the first chunk must reach the client, got: {reasoning:?}"
    );
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
}

/// Recovered text must ship on the terminal chunk, not after it.
///
/// The held reasoning is only known to be the answer once the stream finishes,
/// but emitting it as an extra chunk would place `content` after
/// `finish_reason=stop` and after the trailing usage chunk. A streaming client
/// that stops reading at the terminal chunk would then see empty content — the
/// exact failure `force_nonempty_content` exists to prevent. So the drain
/// happens on the chunk that carries `finish_reason`, and usage stays last.
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_force_nonempty_recovers_on_terminal_chunk() {
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({ "force_nonempty_content": true })).unwrap(),
    );

    let input_chunks = vec![
        mock_content_chunk("<think>answer"),
        mock_final_chunk(),
        mock_usage_only_chunk(),
    ];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build")
        .collect()
        .await;

    let mut finish_index = None;
    let mut content_indices = Vec::new();
    let mut usage_indices = Vec::new();
    let mut content = String::new();
    for (i, output) in output_chunks.iter().enumerate() {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        if data.inner.usage.is_some() {
            usage_indices.push(i);
        }
        for choice in &data.inner.choices {
            if choice.finish_reason.is_some() {
                finish_index = Some(i);
            }
            if let Some(c) = &choice.delta.content {
                content_indices.push(i);
                content.push_str(get_text(c));
            }
        }
    }

    assert_eq!(content, "answer", "the held text must still be recovered");
    let finish_index = finish_index.expect("terminal chunk must survive");
    assert!(
        content_indices.iter().all(|i| *i <= finish_index),
        "content must not be emitted after finish_reason: content at {content_indices:?}, finish at {finish_index}"
    );
    assert!(
        usage_indices.iter().all(|i| *i > finish_index),
        "the usage chunk must stay last"
    );
}

/// Once an answer has streamed as content, the non-empty-content promise is met,
/// so a later truncated reasoning block must stay in `reasoning_content` rather
/// than being appended to the answer. Input `<think>r1</think>A<think>r2</th`
/// ends mid-`</think>` of a second reasoning block: `content` is exactly the
/// answer and the dangling `</th` is reported as reasoning.
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_force_nonempty_second_block_stays_reasoning() {
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({ "force_nonempty_content": true })).unwrap(),
    );

    let input_chunks = vec![mock_content_chunk("<think>r1</think>A<think>r2</th")];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build")
        .collect()
        .await;

    let mut reasoning = String::new();
    let mut content = String::new();
    for output in &output_chunks {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        for choice in &data.inner.choices {
            if let Some(r) = &choice.delta.reasoning_content {
                reasoning.push_str(r);
            }
            if let Some(c) = &choice.delta.content {
                content.push_str(get_text(c));
            }
        }
    }

    assert_eq!(
        content, "A",
        "a truncated later reasoning block must not leak into the answer"
    );
    assert_eq!(
        reasoning, "r1r2</th",
        "the dangling reasoning bytes stay in reasoning_content"
    );
}

/// Pins the streaming granularity cost of the deferred path, which the
/// concatenating assertions elsewhere cannot see.
///
/// With no `</think>` in the turn, the held text is the answer, so it can only
/// be released once the stream is known to be over — it arrives as one delta on
/// the terminal chunk instead of token by token. That is a real regression in
/// granularity versus `main` for this case, accepted because these parsers emit
/// reasoning with no opening `<think>`: until `</think>` arrives the bytes are
/// equally consistent with reasoning and with a plain answer, and emitting
/// eagerly is what leaked reasoning into `content`. If a future change restores
/// incremental delivery here, this test should fail and force that tradeoff to
/// be re-decided rather than drifting silently.
///
/// The contrast case is deliberate: once `</think>` has arrived the ambiguity is
/// gone and the answer streams one delta per chunk again.
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_force_nonempty_delta_shape() {
    async fn content_delta_count(chunks: Vec<NvCreateChatCompletionStreamResponse>) -> usize {
        let preprocessor = build_preprocessor(Some("nemotron_v3"), None);
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_str(REQUEST_JSON).unwrap();
        request.chat_template_args = Some(
            serde_json::from_value(serde_json::json!({ "force_nonempty_content": true })).unwrap(),
        );
        let input_stream = stream::iter(chunks.into_iter().map(Annotated::from_data));
        let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> = preprocessor
            .postprocessor_parsing_stream(input_stream, &request, false, false)
            .expect("postprocessor_parsing_stream should build")
            .collect()
            .await;
        output_chunks
            .iter()
            .filter_map(|o| o.data.as_ref())
            .flat_map(|d| d.inner.choices.iter())
            .filter(|c| c.delta.content.is_some())
            .count()
    }

    // No `</think>`: three source chunks of answer text collapse into one delta.
    let no_close = vec![
        mock_content_chunk("Hel"),
        mock_content_chunk("lo"),
        mock_content_chunk("!"),
        mock_final_chunk(),
    ];
    assert_eq!(
        content_delta_count(no_close).await,
        1,
        "without </think> the whole answer must arrive as a single delta"
    );

    // Same answer after a closing marker: streams one delta per source chunk.
    let with_close = vec![
        mock_content_chunk("r</think>Hel"),
        mock_content_chunk("lo"),
        mock_content_chunk("!"),
        mock_final_chunk(),
    ];
    assert_eq!(
        content_delta_count(with_close).await,
        3,
        "after </think> the answer must stream incrementally again"
    );
}

/// The end-of-stream fallback clones the last content-bearing chunk as its
/// envelope, and that chunk's tokens were already counted. `metrics.rs` sums
/// `chunk_tokens` across chunks carrying `llm_metrics` and samples one ITL point
/// per such chunk, so carrying the annotation over would double-count the tokens
/// and add a latency sample for a chunk that generated nothing. The recovery
/// chunk re-channels bytes the parser was already holding, so it must report no
/// metrics of its own.
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_force_nonempty_flush_drops_llm_metrics() {
    use dynamo_frontend_protocols::annotations::LLMMetricAnnotation;

    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({ "force_nonempty_content": true })).unwrap(),
    );

    // No terminal chunk, so the stream takes the EOF fallback that clones the
    // envelope. The source chunk carries metrics, as it would in production.
    let mut source = mock_content_chunk("<thi");
    source.llm_metrics = Some(LLMMetricAnnotation {
        input_tokens: 7,
        output_tokens: 3,
        chunk_tokens: 3,
        ..Default::default()
    });

    let input_stream = stream::iter(vec![Annotated::from_data(source)]);
    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build")
        .collect()
        .await;

    let metric_bearing: Vec<usize> = output_chunks
        .iter()
        .enumerate()
        .filter(|(_, o)| {
            o.data
                .as_ref()
                .is_some_and(|d| d.llm_metrics.as_ref().is_some_and(|m| m.chunk_tokens > 0))
        })
        .map(|(i, _)| i)
        .collect();

    assert_eq!(
        metric_bearing.len(),
        1,
        "exactly one chunk may report chunk_tokens; the recovery chunk must not \
         re-report the envelope's, got chunks {metric_bearing:?}"
    );

    let recovered: String = output_chunks
        .iter()
        .filter_map(|o| o.data.as_ref())
        .flat_map(|d| d.inner.choices.iter())
        .filter_map(|c| c.delta.content.as_ref().map(get_text))
        .collect();
    assert_eq!(recovered, "<thi", "the recovery itself must still happen");
}

#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_force_nonempty_post_finish_behavior() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::postprocessor_parsing_stream_nemotron_v3_force_nonempty_post_finish_behavior"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({ "force_nonempty_content": true })).unwrap(),
    );

    let input_chunks = vec![
        mock_content_chunk("<think>r1</think>A"),
        mock_final_chunk(),
        mock_content_chunk("<think>r2</th"),
    ];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build")
        .collect()
        .await;

    let mut reasoning = String::new();
    let mut content = String::new();
    for output in &output_chunks {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        for choice in &data.inner.choices {
            if let Some(r) = &choice.delta.reasoning_content {
                reasoning.push_str(r);
            }
            if let Some(c) = &choice.delta.content {
                content.push_str(get_text(c));
            }
        }
    }

    assert_eq!(content, "A", "the answer is unchanged by the stray chunk");
    assert_eq!(reasoning, "r1");
}

/// Streaming and non-streaming must agree on a turn whose only answer text is
/// whitespace. The aggregator counts whitespace-only content as empty (matching
/// vLLM's `not final_content.strip()`) and replaces it with the reasoning, so the
/// streaming path holds whitespace back instead of treating it as the answer.
/// Releasing it would settle the turn early and leave streaming with
/// content="\n" and reasoning kept, disagreeing with non-streaming on the same
/// input.
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_force_nonempty_whitespace_answer_parity() {
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({ "force_nonempty_content": true })).unwrap(),
    );

    let input_chunks = vec![
        mock_content_chunk("<think>r1</think>\n"),
        mock_final_chunk(),
    ];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build")
        .collect()
        .await;

    let mut reasoning = String::new();
    let mut content = String::new();
    for output in &output_chunks {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        for choice in &data.inner.choices {
            if let Some(r) = &choice.delta.reasoning_content {
                reasoning.push_str(r);
            }
            if let Some(c) = &choice.delta.content {
                content.push_str(get_text(c));
            }
        }
    }

    assert_eq!(
        content, "r1",
        "a whitespace-only answer is empty, so the reasoning becomes the content"
    );
    assert_eq!(
        reasoning, "",
        "the moved text must not also be reported as reasoning"
    );
}

/// The deferred drain attaches a choice's whole buffered payload to the chunk
/// carrying `finish_reason`, which is a shape the downstream tool-call jail never
/// saw before: every other test feeds content and the terminal chunk separately.
/// If the jail finalized on `finish_reason` before consuming that chunk's own
/// content, tool markup delivered this way would be dropped or leaked as raw text.
///
/// It does not. Both orderings extract the call cleanly with nothing leaking into
/// `content`. The no-`</think>` case is strictly better than without the flag:
/// there the force-reasoning parser swallows the markup as `reasoning_content` and
/// no tool call is produced at all, whereas the drain routes it to the jail.
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_force_nonempty_tool_call_survives_terminal_drain()
{
    let xml = "<tool_call>\n<function=get_weather>\n<parameter=location>\nSan Francisco\n</parameter>\n</function>\n</tool_call>";

    for (case, payload) in [
        // Reasoning closes first, so the jail sees the call mid-stream as usual.
        ("reasoning then tool call", format!("thinking</think>{xml}")),
        // No `</think>`: the call is held and drained onto the terminal chunk.
        ("tool call with no </think>", xml.to_string()),
    ] {
        let preprocessor = build_preprocessor(Some("nemotron_v3"), Some("qwen3_coder"));
        let mut request = streaming_tool_request(ChatCompletionToolChoiceOption::Auto);
        request.chat_template_args = Some(
            serde_json::from_value(serde_json::json!({ "force_nonempty_content": true })).unwrap(),
        );

        let input_stream = stream::iter(
            vec![mock_content_chunk(&payload), mock_final_chunk()]
                .into_iter()
                .map(Annotated::from_data),
        );
        let output_stream = preprocessor
            .postprocessor_parsing_stream(input_stream, &request, true, false)
            .expect("postprocessor_parsing_stream should build");
        let DrainOutput {
            content,
            tool_calls,
            ..
        } = drain_stream(output_stream).await;

        assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
    }
}

#[tokio::test]
async fn postprocessor_parsing_stream_force_nonempty_guided_bypass_stays_quiet_at_eof() {
    let preprocessor = build_preprocessor(Some("nemotron_v3"), Some("nemotron_nano"));
    let mut request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({ "force_nonempty_content": true })).unwrap(),
    );

    let json = r#"[{"name":"get_weather","parameters":{"location":"San Francisco"}}]"#;
    let input_stream = stream::iter(vec![Annotated::from_data(mock_content_chunk(json))]);
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        ..
    } = drain_stream(output_stream).await;

    assert!(reasoning.is_empty());
    assert_clean_tool_call(
        "bare guided JSON at EOF",
        &content,
        &tool_calls,
        "San Francisco",
    );
}

/// The streaming and non-streaming paths must produce the same `content` and
/// `reasoning_content` for the same model output. They reach it by different
/// means — the aggregator moves reasoning into empty content, while the stream
/// holds reasoning until it knows whether an answer follows — so nothing but a
/// direct comparison proves they agree.
///
/// This is also why the streaming side buffers rather than emitting reasoning
/// live and re-emitting it as content at the end: that alternative would leave a
/// reasoning-only turn with the same text in BOTH fields on the streaming path
/// and in only `content` on the non-streaming path, which is a different observable
/// result for identical model output.
#[tokio::test]
async fn postprocessor_parsing_stream_nemotron_v3_force_nonempty_stream_matches_aggregated() {
    for (case, payload) in [
        ("reasoning-only", "<think>Let me greet them."),
        (
            "reasoning+answer",
            "<think>Let me greet them.</think>Hello!",
        ),
        ("plain, no <think>", "Hello!"),
    ] {
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_str(REQUEST_JSON).unwrap();
        request.chat_template_args = Some(
            serde_json::from_value(serde_json::json!({ "force_nonempty_content": true })).unwrap(),
        );

        // Streaming: accumulate the deltas a client would receive.
        let preprocessor = build_preprocessor(Some("nemotron_v3"), None);
        let input_stream = stream::iter(
            vec![mock_content_chunk(payload), mock_final_chunk()]
                .into_iter()
                .map(Annotated::from_data),
        );
        let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> = preprocessor
            .postprocessor_parsing_stream(input_stream, &request, false, false)
            .expect("postprocessor_parsing_stream should build")
            .collect()
            .await;
        let mut streamed_content = String::new();
        let mut streamed_reasoning = String::new();
        for output in &output_chunks {
            let Some(data) = output.data.as_ref() else {
                continue;
            };
            for choice in &data.inner.choices {
                if let Some(c) = &choice.delta.content {
                    streamed_content.push_str(get_text(c));
                }
                if let Some(r) = &choice.delta.reasoning_content {
                    streamed_reasoning.push_str(r);
                }
            }
        }

        // Non-streaming: the same stream aggregated the way the chat handler does.
        let preprocessor = build_preprocessor(Some("nemotron_v3"), None);
        let input_stream = stream::iter(
            vec![mock_content_chunk(payload), mock_final_chunk()]
                .into_iter()
                .map(Annotated::from_data),
        );
        let response = NvCreateChatCompletionResponse::from_annotated_stream(
            preprocessor
                .postprocessor_parsing_stream(input_stream, &request, false, false)
                .expect("postprocessor_parsing_stream should build"),
            ParsingOptions::default().with_move_reasoning_to_content_when_empty(true),
        )
        .await
        .expect("aggregate");
        let message = &response.inner.choices[0].message;
        let aggregated_content = message
            .content
            .as_ref()
            .map(get_text)
            .unwrap_or_default()
            .to_string();
        let aggregated_reasoning = message.reasoning_content.clone().unwrap_or_default();

        assert_eq!(
            streamed_content, aggregated_content,
            "{case}: content must match across paths"
        );
        assert_eq!(
            streamed_reasoning, aggregated_reasoning,
            "{case}: reasoning_content must match across paths"
        );
    }
}

/// `force_nonempty_content` is a request-level contract, not a model feature, so
/// it is honored after parsing for ANY model rather than being keyed on a
/// parser allow-list. `qwen3` is neither a Nemotron parser nor a force-reasoning
/// one — before this was made generic the flag was ignored for it entirely, and
/// a reasoning-only turn returned empty `content`.
///
/// The flag must also not over-reach: when an answer WAS generated, reasoning
/// stays in `reasoning_content`.
#[tokio::test]
async fn postprocessor_parsing_stream_force_nonempty_applies_to_any_model() {
    async fn run(force: bool, payload: &str) -> (String, String) {
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_str(REQUEST_JSON).unwrap();
        request.chat_template_args = Some(
            serde_json::from_value(serde_json::json!({ "force_nonempty_content": force })).unwrap(),
        );
        let preprocessor = build_preprocessor(Some("qwen3"), None);
        let input_stream = stream::iter(
            vec![mock_content_chunk(payload), mock_final_chunk()]
                .into_iter()
                .map(Annotated::from_data),
        );
        let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> = preprocessor
            .postprocessor_parsing_stream(input_stream, &request, false, false)
            .expect("postprocessor_parsing_stream should build")
            .collect()
            .await;
        let (mut content, mut reasoning) = (String::new(), String::new());
        for output in &output_chunks {
            let Some(data) = output.data.as_ref() else {
                continue;
            };
            for choice in &data.inner.choices {
                if let Some(c) = &choice.delta.content {
                    content.push_str(get_text(c));
                }
                if let Some(r) = &choice.delta.reasoning_content {
                    reasoning.push_str(r);
                }
            }
        }
        (content, reasoning)
    }

    // Reasoning-only turn: with the flag the reasoning becomes the answer.
    assert_eq!(
        run(true, "<think>Hm...</think>").await,
        ("Hm...".to_string(), String::new()),
        "a non-Nemotron model must honor force_nonempty_content"
    );
    // Without the flag the same turn is untouched.
    assert_eq!(
        run(false, "<think>Hm...</think>").await,
        (String::new(), "Hm...".to_string()),
        "requests without the flag must be unchanged"
    );
    // An answer was generated, so reasoning stays where it belongs.
    assert_eq!(
        run(true, "<think>Hm...</think>Hi!").await,
        ("Hi!".to_string(), "Hm...".to_string()),
        "the flag must not move reasoning when content exists"
    );
}

/// A turn whose entire output is whitespace still has to come back with that
/// whitespace under `force_nonempty_content=true`. Held whitespace is normally
/// dropped in favour of the reasoning text (matching the aggregator), but when
/// whitespace is genuinely all the model produced there is nothing to prefer it
/// to — dropping it would hand back a completely empty `content` to the one
/// request that asked for the opposite.
#[tokio::test]
async fn postprocessor_parsing_stream_force_nonempty_whitespace_only_turn_survives() {
    let preprocessor = build_preprocessor(Some("nemotron_v3"), None);

    let mut request: NvCreateChatCompletionRequest = serde_json::from_str(REQUEST_JSON).unwrap();
    request.chat_template_args = Some(
        serde_json::from_value(serde_json::json!({ "force_nonempty_content": true })).unwrap(),
    );

    // `</think>` leaves the reasoning block, so "\n  " is normal text — and it is
    // whitespace-only, so it is held rather than settling the turn. Nothing else
    // follows, so the held whitespace is the whole response.
    let input_chunks = vec![mock_content_chunk("</think>\n  "), mock_final_chunk()];
    let input_stream = stream::iter(input_chunks.into_iter().map(Annotated::from_data));
    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build")
        .collect()
        .await;

    let mut content = String::new();
    for output in &output_chunks {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        for choice in &data.inner.choices {
            if let Some(c) = &choice.delta.content {
                content.push_str(get_text(c));
            }
        }
    }

    assert_eq!(
        content, "\n  ",
        "whitespace-only output must not vanish for a force_nonempty_content request"
    );
}

// ── Muse unified parser routing under auto selection ─────────────────────────

/// One muse turn: a `to=self` thought, one `get_weather` call, then the visible
/// `to=user` answer. Raw model markup, one channel per streamed chunk.
const MUSE_MARKUP_SHAPE: [&str; 3] = [
    "<|start|>assistant to=self<|message|>Look it up.<|eom|>",
    "<|start|>assistant to=get_weather<|message|><atem:invoke name=\"get_weather\"><atem:parameter name=\"location\">Paris</atem:parameter></atem:invoke><|eom|>",
    "<|start|>assistant to=user<|message|>It's 18C.<|eot|>",
];

/// Auto routing: `tool_call_parser=muse_glimmer`, NO reasoning parser. The
/// guard routes the whole turn through the v2 UNIFIED parser, which owns
/// reasoning + content + tool calls in one pass — all three surface cleanly with
/// no marker leak, and neither the v1 reasoning stage nor the jail runs.
#[tokio::test]
async fn postprocessor_parsing_stream_muse_routes_to_unified() {
    let preprocessor = build_preprocessor(None, Some("muse_glimmer"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Auto);

    let out = solo_output(&preprocessor, &request, &MUSE_MARKUP_SHAPE).await;

    assert_eq!(
        out.reasoning, "Look it up.",
        "reasoning_content must come from the unified parser"
    );
    assert_eq!(
        out.content, "It's 18C.",
        "content must be the stripped answer"
    );
    assert_eq!(
        out.tool_calls.len(),
        1,
        "expected one tool call: {:?}",
        out.tool_calls
    );
    assert_eq!(out.tool_calls[0].0.as_deref(), Some("get_weather"));
    let args: Value = serde_json::from_str(&out.tool_calls[0].1).unwrap();
    assert_eq!(args, serde_json::json!({"location": "Paris"}));
    for marker in ["<|start|>", "<|message|>", "<atem:invoke"] {
        assert!(
            !out.content.contains(marker) && !out.reasoning.contains(marker),
            "marker {marker:?} leaked: content={:?} reasoning={:?}",
            out.content,
            out.reasoning
        );
    }
}

#[tokio::test]
async fn postprocessor_parsing_stream_muse_auto_honors_disabled_reasoning() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::postprocessor_parsing_stream_muse_auto_honors_disabled_reasoning"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "auto")],
    ) {
        return;
    }

    let preprocessor = build_preprocessor(None, Some("muse_glimmer"));
    let mut request = streaming_tool_request(ChatCompletionToolChoiceOption::Auto);
    request.chat_template_args =
        Some(serde_json::from_value(serde_json::json!({"thinking": false})).unwrap());

    let out = solo_output(&preprocessor, &request, &MUSE_MARKUP_SHAPE).await;

    assert!(out.reasoning.is_empty());
    assert!(out.content.contains("Look it up."));
    assert_eq!(out.content, "Look it up.It's 18C.");
    assert_eq!(out.tool_calls.len(), 1);
}

#[tokio::test]
async fn postprocessor_parsing_stream_preserves_repeated_qwen_reason_text_tool_order() {
    let preprocessor = build_preprocessor(Some("qwen3"), Some("qwen3_coder"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Auto);
    let use_unified_v2 = dynamo_frontend_protocols::parser_version::selected_parser_version()
        .unwrap()
        == dynamo_frontend_protocols::parser_version::ParserVersion::V2;
    eprintln!(
        "repeated Qwen3 test route: {}",
        if use_unified_v2 {
            "UnifiedParser v2"
        } else {
            "legacy v1"
        }
    );
    let locations = ["Paris", "Tokyo", "Oslo"];
    let cycles = 100;
    let (input_tx, input_rx) = futures::channel::mpsc::unbounded();
    let input_stream = stream::unfold(input_rx, |mut rx| async move {
        rx.next().await.map(|item| (item, rx))
    });
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    tokio::pin!(output_stream);
    let mut output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> = Vec::new();
    for cycle in 0..cycles {
        input_tx
            .unbounded_send(Annotated::from_data(mock_content_chunk(if cycle == 0 {
                "start "
            } else {
                " middle "
            })))
            .unwrap();
        input_tx
            .unbounded_send(Annotated::from_data(mock_content_chunk(
                "<think>reason one</think>",
            )))
            .unwrap();
        let call = format!(
            "<tool_call>\n<function=get_weather>\n<parameter=location>\n{}\n</parameter>\n</function>\n</tool_call>",
            locations[cycle % locations.len()]
        );
        input_tx
            .unbounded_send(Annotated::from_data(mock_content_chunk(&call)))
            .unwrap();

        let mut saw_tool_call = false;
        while !saw_tool_call {
            let output =
                tokio::time::timeout(std::time::Duration::from_secs(1), output_stream.next())
                    .await
                    .unwrap_or_else(|_| {
                        panic!("cycle {cycle}: no tool output before more input or EOF")
                    })
                    .unwrap_or_else(|| {
                        panic!("cycle {cycle}: postprocessor ended before EOF was sent")
                    });
            saw_tool_call = output.data.as_ref().is_some_and(|data| {
                data.inner.choices.iter().any(|choice| {
                    choice
                        .delta
                        .tool_calls
                        .as_ref()
                        .is_some_and(|calls| !calls.is_empty())
                })
            });
            output_chunks.push(output);
        }
        let current = demux_by_choice(&output_chunks)
            .remove(&0)
            .unwrap_or_else(|| panic!("cycle {cycle}: choice zero output missing"));
        assert_eq!(current.tool_calls.len(), cycle + 1);
        for (index, call) in current.tool_calls.values().enumerate() {
            assert_eq!(call.name.as_deref(), Some("get_weather"));
            let arguments: serde_json::Value = serde_json::from_str(&call.arguments)
                .unwrap_or_else(|e| panic!("cycle {cycle}: incomplete tool arguments: {e}"));
            assert_eq!(arguments["location"], locations[index % locations.len()]);
        }
    }
    input_tx
        .unbounded_send(Annotated::from_data(mock_content_chunk(" end")))
        .unwrap();
    input_tx
        .unbounded_send(Annotated::from_data(mock_final_chunk()))
        .unwrap();
    drop(input_tx);
    output_chunks.extend(output_stream.collect::<Vec<_>>().await);

    let mut event_order = Vec::new();
    let mut content = String::new();
    let mut reasoning = String::new();
    for output in &output_chunks {
        let Some(data) = output.data.as_ref() else {
            continue;
        };
        for choice in &data.inner.choices {
            let mut kinds = Vec::new();
            if let Some(value) = &choice.delta.content {
                let text = get_text(value);
                content.push_str(text);
                if !text.is_empty() {
                    kinds.push("text");
                }
            }
            if let Some(value) = &choice.delta.reasoning_content {
                reasoning.push_str(value);
                if !value.is_empty() {
                    kinds.push("reasoning");
                }
            }
            if choice
                .delta
                .tool_calls
                .as_ref()
                .is_some_and(|calls| !calls.is_empty())
            {
                kinds.push("tool");
            }
            if kinds.len() > 1 {
                event_order.push("multiple-fields");
            } else if let Some(kind) = kinds.first()
                && event_order.last() != Some(kind)
            {
                event_order.push(kind);
            }
        }
    }

    assert_eq!(
        content,
        format!("start {} end", " middle ".repeat(cycles - 1))
    );
    assert_eq!(reasoning, "reason one".repeat(cycles));
    let mut expected_order = Vec::with_capacity(cycles * 3 + 1);
    for _ in 0..cycles {
        expected_order.extend(["text", "reasoning", "tool"]);
    }
    expected_order.push("text");
    assert_eq!(event_order, expected_order, "streamed event order changed");
    let choice = demux_by_choice(&output_chunks)
        .remove(&0)
        .expect("choice zero output");
    assert_eq!(choice.tool_calls.len(), cycles);
    for (index, call) in choice.tool_calls.values().enumerate() {
        assert_eq!(call.name.as_deref(), Some("get_weather"));
        let arguments: serde_json::Value = serde_json::from_str(&call.arguments).unwrap();
        assert_eq!(arguments["location"], locations[index % locations.len()]);
    }
    assert!(choice.content.find("start").unwrap() < choice.content.find("middle").unwrap());
}

#[tokio::test]
async fn postprocessor_parsing_stream_muse_force_nonempty_matches_batch_policy() {
    let preprocessor = build_preprocessor(None, Some("muse_glimmer"));
    let mut request = streaming_tool_request(ChatCompletionToolChoiceOption::None);
    request.chat_template_args =
        Some(serde_json::from_value(serde_json::json!({"force_nonempty_content": true})).unwrap());

    let reasoning_only = solo_output(&preprocessor, &request, &MUSE_MARKUP_SHAPE[..1]).await;
    assert_eq!(reasoning_only.content, "Look it up.");
    assert!(reasoning_only.reasoning.is_empty());

    let reasoning_and_answer = solo_output(
        &preprocessor,
        &request,
        &[MUSE_MARKUP_SHAPE[0], MUSE_MARKUP_SHAPE[2]],
    )
    .await;
    assert_eq!(reasoning_and_answer.reasoning, "Look it up.");
    assert_eq!(reasoning_and_answer.content, "It's 18C.");
}

#[tokio::test]
async fn muse_force_nonempty_keeps_reasoning_before_a_tool_call_on_the_wire() {
    let preprocessor = build_preprocessor(None, Some("muse_glimmer"));
    let mut request = streaming_tool_request(ChatCompletionToolChoiceOption::Auto);
    request.chat_template_args =
        Some(serde_json::from_value(serde_json::json!({"force_nonempty_content": true})).unwrap());
    let input_stream = stream::iter(
        vec![
            mock_content_chunk(MUSE_MARKUP_SHAPE[0]),
            mock_content_chunk(MUSE_MARKUP_SHAPE[1]),
            mock_final_chunk(),
        ]
        .into_iter()
        .map(Annotated::from_data),
    );
    let responses = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor stream")
        .collect::<Vec<_>>()
        .await;
    let choices: Vec<_> = responses
        .iter()
        .filter_map(|response| response.data.as_ref())
        .flat_map(|data| data.inner.choices.iter())
        .collect();
    let reasoning = choices
        .iter()
        .position(|choice| choice.delta.reasoning_content.is_some())
        .expect("reasoning delta");
    let tool = choices
        .iter()
        .position(|choice| choice.delta.tool_calls.is_some())
        .expect("tool-call delta");

    assert!(reasoning < tool, "reasoning must precede the tool call");
    assert!(choices.iter().all(|choice| {
        !(choice.delta.reasoning_content.is_some() && choice.delta.tool_calls.is_some())
    }));
}

/// Without a structural tag, Required installs a JSON tool schema. Native XML is
/// outside that generated constraint; exercise valid guided output through Unified.
#[tokio::test]
async fn postprocessor_parsing_stream_muse_required_guided_json_routes_to_unified() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::postprocessor_parsing_stream_muse_required_guided_json_routes_to_unified"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }
    let preprocessor = build_preprocessor(None, Some("muse_glimmer"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    let guided = [
        MUSE_MARKUP_SHAPE[0],
        "[{\"name\":\"get_weather\",\"parameters\":{\"location\":\"Paris\"}}]",
        MUSE_MARKUP_SHAPE[2],
    ];
    let raw = guided.concat();
    for split in 0..=raw.len() {
        let out = solo_output(&preprocessor, &request, &[&raw[..split], &raw[split..]]).await;
        assert_native_muse_output(&out);
    }
}

fn assert_native_muse_output(out: &ChoiceOutput) {
    assert_eq!(out.reasoning, "Look it up.");
    assert_eq!(out.content, "It's 18C.");
    assert_eq!(out.tool_calls.len(), 1);
    assert_eq!(out.tool_calls[0].0.as_deref(), Some("get_weather"));
    assert_eq!(
        serde_json::from_str::<Value>(&out.tool_calls[0].1).unwrap(),
        serde_json::json!({"location":"Paris"})
    );
}

/// Structural tags select native output; the Unified parser must own all three channels.
#[tokio::test]
async fn postprocessor_parsing_stream_muse_structural_tag_routes_to_unified() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::postprocessor_parsing_stream_muse_structural_tag_routes_to_unified"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }
    let preprocessor = build_preprocessor(None, Some("muse_glimmer"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Auto);

    let mut input: Vec<NvCreateChatCompletionStreamResponse> = MUSE_MARKUP_SHAPE
        .iter()
        .map(|text| mock_multi_choice_content_chunk(&[(0, *text)]))
        .collect();
    input.push(mock_multi_choice_final_chunk(&[0]));

    let output_stream = preprocessor
        .postprocessor_parsing_stream(
            stream::iter(input.into_iter().map(Annotated::from_data)),
            &request,
            false,
            // The one axis under test.
            true,
        )
        .expect("postprocessor_parsing_stream should build");
    let output_chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> =
        output_stream.collect().await;
    let out = demux_by_choice(&output_chunks)
        .remove(&0)
        .map(|acc| ChoiceOutput {
            reasoning: acc.reasoning,
            content: acc.content,
            tool_calls: acc
                .tool_calls
                .into_values()
                .map(|tc| (tc.name, tc.arguments))
                .collect(),
        })
        .unwrap_or_default();

    assert_native_muse_output(&out);
}

/// `unified_family` keys on EITHER parser name, so a card that sets only
/// `--dyn-reasoning-parser muse_glimmer` must route the stream to unified as well.
/// The batch path pins this (`test_muse_unified_batch_finalize_routes_on_reasoning_name_only`);
/// streaming had no equivalent.
#[tokio::test]
async fn postprocessor_parsing_stream_muse_reasoning_name_only_routes_to_unified() {
    let preprocessor = build_preprocessor(Some("muse_glimmer"), None);
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Auto);

    let out = solo_output(&preprocessor, &request, &MUSE_MARKUP_SHAPE).await;

    assert_eq!(out.reasoning, "Look it up.");
    assert_eq!(out.content, "It's 18C.");
}

/// Explicit `tool_choice=None` must route to unified like auto — the guard's
/// "auto/none only" contract. A stream guard that matched only unset+auto let None fall
/// through to the Basic reasoning fallback, which leaked raw markers into content and
/// dropped reasoning; the batch path always routed it, so only streaming regressed.
#[tokio::test]
async fn postprocessor_parsing_stream_muse_none_routes_to_unified() {
    let preprocessor = build_preprocessor(None, Some("muse_glimmer"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::None);

    let out = solo_output(&preprocessor, &request, &MUSE_MARKUP_SHAPE).await;

    assert_eq!(
        out.reasoning, "Look it up.",
        "tool_choice=None must route to unified; reasoning_content must come from it"
    );
    assert_eq!(
        out.content, "It's 18C.",
        "content must be the stripped answer"
    );
    for marker in ["<|start|>", "<|message|>", "<atem:invoke"] {
        assert!(
            !out.content.contains(marker) && !out.reasoning.contains(marker),
            "marker {marker:?} leaked under tool_choice=None: content={:?} reasoning={:?}",
            out.content,
            out.reasoning
        );
    }
    // Routing here is for the split and the stripping ONLY. The caller disabled tool
    // calling, so the parsed call must be dropped rather than surfaced — the contract
    // every other family gets from `should_apply_tool_jail` returning false for `none`.
    assert!(
        out.tool_calls.is_empty(),
        "tool_choice=None must not return tool_calls, got {:?}",
        out.tool_calls
    );
}

// Guided tool-call routing matrix.
//
// For a forced `tool_choice` (`Required` or `Named`), a per-choice pre-commit
// classifier buffers the stream until the first non-whitespace byte arrives.
// `[` (required) or `{` (named) means the model is emitting guided JSON, so the
// request streams as guided JSON. Anything else means NATIVE markup, and the
// buffer is replayed UNTOUCHED into the existing v1 jail. Nothing may be emitted
// before that decision is made.
//
// | # | Row                                                        | Proves                                                                        |
// |---|------------------------------------------------------------|-------------------------------------------------------------------------------|
// | 1 | minimax_m2 + required + native XML (thinking disabled)      | NATIVE classification does not break the existing v1 jail extraction (regression) |
// | 2 | minimax_m2 + required + reasoning then native XML           | NATIVE replay preserves the pre-`</think>` reasoning split                     |
// | 3 | qwen3_coder + required + guided JSON array                  | leading `[` under Required routes to guided JSON, args stay valid JSON         |
// | 4 | qwen3_coder + named + bare guided arguments object          | leading `{` under Named routes to guided JSON, name comes from the request     |
// | 5 | qwen3_coder + required + whitespace then guided array       | leading whitespace is skipped, classification lands on the first real byte     |
// | 6 | minimax_m2 + required + native XML containing a later `{`   | only the FIRST non-whitespace byte classifies; an inner brace stays NATIVE     |
// | 7 | qwen3_coder + required + whitespace-only first chunk        | classification survives a chunk boundary and lands on the later `[`            |
// | 8 | minimax_m2 + named + native XML containing a later `{`      | named classification also uses only the first non-whitespace byte               |

/// Row 1 - Regression. MiniMax M2 with thinking disabled emits its native
/// `<minimax:tool_call>` XML directly. The first non-whitespace byte is `<`, so
/// the classifier must pick NATIVE and replay the buffer into the v1 jail
/// untouched: the tool call still extracts cleanly, no markup leaks into
/// content, and the turn terminates with `finish_reason=ToolCalls`.
#[tokio::test]
async fn route_matrix_minimax_m2_required_native_xml_stays_native() {
    let preprocessor = build_preprocessor(Some("minimax_m2"), Some("minimax_m2"));
    let mut request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    request.chat_template_args =
        Some(serde_json::from_value(serde_json::json!({"thinking": false})).unwrap());
    let tool_call = "<minimax:tool_call>\
<invoke name=\"get_weather\"><parameter name=\"location\">San Francisco</parameter></invoke>\
</minimax:tool_call>";
    let input_stream = stream::iter(
        vec![mock_content_chunk(tool_call), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        finish_reasons,
    } = drain_stream(output_stream).await;

    let case = "row 1: minimax_m2 + required + native XML";
    assert!(
        reasoning.is_empty(),
        "{case}: native markup must not become reasoning_content, got: {reasoning:?}"
    );
    assert!(
        !content.contains("minimax:tool_call"),
        "{case}: native markup must not leak into content, got: {content:?}"
    );
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
    assert!(
        finish_reasons.contains(&FinishReason::ToolCalls),
        "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
    );
}

/// Row 2 - Same NATIVE classification, but reasoning precedes the XML. The
/// classifier sees `I` (not `[`/`{`), routes NATIVE, and the replayed buffer
/// still splits at `</think>`: reasoning lands in `reasoning_content`, the tool
/// call is extracted, and neither the think markers nor the XML leak.
#[tokio::test]
async fn route_matrix_minimax_m2_required_reasoning_before_native_xml_stays_native() {
    let preprocessor = build_preprocessor(Some("minimax_m2"), Some("minimax_m2"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    let tool_call = "<minimax:tool_call>\
<invoke name=\"get_weather\"><parameter name=\"location\">San Francisco</parameter></invoke>\
</minimax:tool_call>";
    let input_stream = stream::iter(
        vec![
            mock_content_chunk("I should call weather."),
            mock_content_chunk("</think>"),
            mock_content_chunk(tool_call),
            mock_final_chunk(),
        ]
        .into_iter()
        .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        finish_reasons,
    } = drain_stream(output_stream).await;

    let case = "row 2: minimax_m2 + required + reasoning before native XML";
    assert_eq!(
        reasoning, "I should call weather.",
        "{case}: reasoning_content should hold only the pre-</think> text"
    );
    assert!(
        !content.contains("minimax:tool_call"),
        "{case}: native markup must not leak into content, got: {content:?}"
    );
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
    assert!(
        finish_reasons.contains(&FinishReason::ToolCalls),
        "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
    );
}

/// Row 3 - `tool_choice=Required` with a guided JSON array payload. The first
/// non-whitespace byte is `[`, so the request streams as guided JSON even though
/// the model family (`qwen3_coder`) has a native markup parser configured. The
/// tool call is extracted, arguments are valid JSON, and nothing leaks.
#[tokio::test]
async fn route_matrix_qwen3_coder_required_guided_json_array_routes_guided() {
    let guided = r#"[{"name": "get_weather", "parameters": {"location": "San Francisco"}}]"#;
    let preprocessor = build_preprocessor(None, Some("qwen3_coder"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    let input_stream = stream::iter(
        vec![mock_content_chunk(guided), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        finish_reasons,
    } = drain_stream(output_stream).await;

    let case = "row 3: qwen3_coder + required + guided JSON array";
    assert!(
        reasoning.is_empty(),
        "{case}: guided JSON must not become reasoning_content, got: {reasoning:?}"
    );
    assert!(
        content.trim().is_empty(),
        "{case}: guided JSON must be fully consumed, content should be empty, got: {content:?}"
    );
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
    assert!(
        finish_reasons.contains(&FinishReason::ToolCalls),
        "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
    );
}

/// Row 4 - `tool_choice=Named` with a bare guided arguments object. The first
/// non-whitespace byte is `{`, so the stream routes as guided JSON; the payload
/// carries only the arguments, so the function name must come from the request's
/// named tool choice.
#[tokio::test]
async fn route_matrix_qwen3_coder_named_bare_arguments_object_routes_guided() {
    let bare_params = r#"{"location": "San Francisco"}"#;
    let preprocessor = build_preprocessor(None, Some("qwen3_coder"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Named(
        ChatCompletionNamedToolChoice {
            r#type: ChatCompletionToolType::Function,
            function: FunctionName {
                name: "get_weather".to_string(),
            },
        },
    ));
    let input_stream = stream::iter(
        vec![mock_content_chunk(bare_params), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        finish_reasons,
    } = drain_stream(output_stream).await;

    let case = "row 4: qwen3_coder + named + bare guided arguments object";
    assert!(
        reasoning.is_empty(),
        "{case}: guided JSON must not become reasoning_content, got: {reasoning:?}"
    );
    assert!(
        content.trim().is_empty(),
        "{case}: guided JSON must be fully consumed, content should be empty, got: {content:?}"
    );
    // The name is NOT in the payload; it can only come from the named tool choice.
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
    assert!(
        finish_reasons.contains(&FinishReason::ToolCalls),
        "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
    );
}

/// Row 5 - Leading whitespace before the guided payload. The classifier skips
/// whitespace and decides on the first REAL byte (`[`), so the request still
/// routes as guided JSON and the whitespace never reaches the client.
#[tokio::test]
async fn route_matrix_qwen3_coder_required_leading_whitespace_still_guided() {
    let guided =
        "  \n\t [{\"name\": \"get_weather\", \"parameters\": {\"location\": \"San Francisco\"}}]";
    let preprocessor = build_preprocessor(None, Some("qwen3_coder"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    let input_stream = stream::iter(
        vec![mock_content_chunk(guided), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        finish_reasons,
    } = drain_stream(output_stream).await;

    let case = "row 5: qwen3_coder + required + leading whitespace + guided JSON array";
    assert!(
        reasoning.is_empty(),
        "{case}: guided JSON must not become reasoning_content, got: {reasoning:?}"
    );
    assert!(
        content.trim().is_empty(),
        "{case}: guided JSON must be fully consumed, content should be empty, got: {content:?}"
    );
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
    assert!(
        finish_reasons.contains(&FinishReason::ToolCalls),
        "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
    );
}

/// Row 6 - Native markup whose TEXT contains a `{` after the opening tag. The
/// classifier looks only at the first non-whitespace byte (`<`), so this must be
/// classified NATIVE and handled by the v1 jail. The inner brace stays part of
/// the parameter value; it must never be reinterpreted as tool arguments, and the
/// markup must not leak into content.
#[tokio::test]
async fn route_matrix_minimax_m2_required_native_xml_with_inner_brace_stays_native() {
    let preprocessor = build_preprocessor(Some("minimax_m2"), Some("minimax_m2"));
    let mut request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    request.chat_template_args =
        Some(serde_json::from_value(serde_json::json!({"thinking": false})).unwrap());
    // The `{` appears well after the first byte and inside a parameter value.
    let tool_call = "<minimax:tool_call>\
<invoke name=\"get_weather\"><parameter name=\"location\">San Francisco {CA}</parameter></invoke>\
</minimax:tool_call>";
    let input_stream = stream::iter(
        vec![mock_content_chunk(tool_call), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        finish_reasons,
    } = drain_stream(output_stream).await;

    let case = "row 6: minimax_m2 + required + native XML containing a later `{`";
    assert!(
        reasoning.is_empty(),
        "{case}: native markup must not become reasoning_content, got: {reasoning:?}"
    );
    assert!(
        !content.contains("minimax:tool_call") && !content.contains('{'),
        "{case}: native markup must not leak into content, got: {content:?}"
    );
    // The brace is data, not structure: it stays inside the argument value.
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco {CA}");
    assert!(
        finish_reasons.contains(&FinishReason::ToolCalls),
        "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
    );
}

/// Row 7 - The guided payload is split across chunks and the FIRST chunk is
/// whitespace only. The classifier must stay undecided across that chunk
/// boundary (emitting nothing) and commit on the `[` that arrives in a later
/// chunk, then stream the reassembled payload as guided JSON.
#[tokio::test]
async fn route_matrix_qwen3_coder_required_whitespace_only_first_chunk_defers_classification() {
    let preprocessor = build_preprocessor(None, Some("qwen3_coder"));
    let request = streaming_tool_request(ChatCompletionToolChoiceOption::Required);
    let input_stream = stream::iter(
        vec![
            mock_content_chunk(" \n "),
            mock_content_chunk("  "),
            mock_content_chunk("[{\"name\": \"get_weather\", "),
            mock_content_chunk("\"parameters\": {\"location\": "),
            mock_content_chunk("\"San Francisco\"}}]"),
            mock_final_chunk(),
        ]
        .into_iter()
        .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, true, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        reasoning,
        content,
        tool_calls,
        finish_reasons,
    } = drain_stream(output_stream).await;

    let case = "row 7: qwen3_coder + required + whitespace-only first chunk + split guided JSON";
    assert!(
        reasoning.is_empty(),
        "{case}: guided JSON must not become reasoning_content, got: {reasoning:?}"
    );
    assert!(
        content.trim().is_empty(),
        "{case}: guided JSON must be fully consumed, content should be empty, got: {content:?}"
    );
    assert_clean_tool_call(case, &content, &tool_calls, "San Francisco");
    assert!(
        finish_reasons.contains(&FinishReason::ToolCalls),
        "{case}: expected ToolCalls finish_reason, got: {finish_reasons:?}"
    );
}

/// Row 8: NAMED choice + native markup whose text contains a later `{`.
///
/// This is the row that actually pins "first non-whitespace byte only". A named choice
/// looks for `{`, and native MiniMax XML frequently contains one inside a parameter
/// value - so a classifier that scanned anywhere would mistake that brace for the start
/// of an argument object and stream the markup as tool arguments. Row 6 cannot catch
/// this: it is a `required` row, whose opener is `[`, and the XML contains no `[`.
#[tokio::test]
async fn route_matrix_minimax_m2_named_native_xml_with_inner_brace_stays_native() {
    let preprocessor = build_preprocessor(Some("minimax_m2"), Some("minimax_m2"));
    let mut request = streaming_tool_request(ChatCompletionToolChoiceOption::Named(
        ChatCompletionNamedToolChoice {
            r#type: ChatCompletionToolType::Function,
            function: FunctionName {
                name: "get_weather".to_string(),
            },
        },
    ));
    request.chat_template_args =
        Some(serde_json::from_value(serde_json::json!({"thinking": false})).unwrap());
    let tool_call = "<minimax:tool_call>\
<invoke name=\"get_weather\"><parameter name=\"location\">San Francisco {CA}</parameter></invoke>\
</minimax:tool_call>";
    let input_stream = stream::iter(
        vec![mock_content_chunk(tool_call), mock_final_chunk()]
            .into_iter()
            .map(Annotated::from_data),
    );
    let output_stream = preprocessor
        .postprocessor_parsing_stream(input_stream, &request, false, false)
        .expect("postprocessor_parsing_stream should build");
    let DrainOutput {
        content,
        tool_calls,
        ..
    } = drain_stream(output_stream).await;

    let case = "row 8: minimax_m2 + named + native XML containing an inner brace";
    assert!(
        !content.contains("minimax:tool_call"),
        "{case}: native markup must not leak into content, got: {content:?}"
    );
    assert_eq!(tool_calls.len(), 1, "{case}: expected one tool call");
    assert_eq!(
        tool_calls[0].name.as_deref(),
        Some("get_weather"),
        "{case}: wrong tool name"
    );
    let args: serde_json::Value = serde_json::from_str(&tool_calls[0].arguments)
        .unwrap_or_else(|e| panic!("{case}: arguments not valid JSON: {e}"));
    assert_eq!(
        args,
        serde_json::json!({"location": "San Francisco {CA}"}),
        "{case}: the inner brace must stay argument DATA, not become structure"
    );
}

#[tokio::test]
async fn research_per_chunk_interleaving() {
    if test_utils::run_isolated(
        concat!(module_path!(), "::research_per_chunk_interleaving"),
        &[(env_llm::DYN_PARSER_VERSION, "1")],
    ) {
        return;
    }
    use futures::FutureExt;
    for family in ["qwen3_coder", "deepseek_v4", "kimi_k2"] {
        // Hold reasoning grammar fixed to isolate the selected tool parser and its routing.
        let preprocessor = build_preprocessor(Some("qwen3"), Some(family));
        let (header, value_end, inner_end, outer_end) = match family {
            "qwen3_coder" => (
                "<tool_call>\n<function=get_weather>\n<parameter=location>\n",
                "\n</parameter>",
                "\n</function>",
                "\n</tool_call>",
            ),
            "deepseek_v4" => (
                "<｜DSML｜tool_calls><｜DSML｜invoke name=\"get_weather\"><｜DSML｜parameter name=\"location\" string=\"true\">",
                "</｜DSML｜parameter>",
                "</｜DSML｜invoke>",
                "</｜DSML｜tool_calls>",
            ),
            "kimi_k2" => (
                "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"location\":\"",
                "\"",
                "}",
                "<|tool_call_end|><|tool_calls_section_end|>",
            ),
            _ => unreachable!(),
        };
        let request = streaming_tool_request(ChatCompletionToolChoiceOption::Auto);
        let (tx, rx) = futures::channel::mpsc::unbounded();
        let consumed = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counter = consumed.clone();
        let input = rx.inspect(move |_| {
            counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });
        let output = preprocessor
            .postprocessor_parsing_stream(input, &request, false, false)
            .unwrap();
        tokio::pin!(output);
        let mut all = Vec::new();
        let second_header = header.replace("functions.get_weather:0", "functions.get_weather:1");
        let chunks = [
            "text1 ",
            "<think>",
            "reason1",
            "</think>",
            header,
            "Par",
            "is",
            value_end,
            inner_end,
            outer_end,
            " text2 ",
            "<think>",
            "reason2",
            "</think>",
            second_header.as_str(),
            "Tok",
            "yo",
            value_end,
            inner_end,
            outer_end,
            " end",
        ];
        for (i, chunk) in chunks.iter().enumerate() {
            tx.unbounded_send(Annotated::from_data(mock_content_chunk(chunk)))
                .unwrap();
            let mut rows = Vec::new();
            while let Some(item) = output.next().now_or_never() {
                let item = item.expect("source remains open");
                if let Some(data) = &item.data {
                    for choice in &data.inner.choices {
                        rows.push(serde_json::to_value(&choice.delta).unwrap());
                    }
                }
                all.push(item);
            }
            assert_eq!(consumed.load(std::sync::atomic::Ordering::SeqCst), i + 1);
            let tool_call_emitted = rows.iter().any(|delta| {
                delta["tool_calls"]
                    .as_array()
                    .is_some_and(|calls| !calls.is_empty())
            });
            let expected_tool_call = [4, 14].into_iter().any(|header_index| {
                let outer_end_index = header_index + 5;
                i == outer_end_index
            });
            assert_eq!(
                tool_call_emitted,
                expected_tool_call,
                "family {family}, input chunk {}: unexpected tool-call release timing",
                i + 1
            );
            if i == 9 || i == 19 {
                let choice = demux_by_choice(&all).remove(&0).unwrap();
                assert_eq!(choice.tool_calls.len(), if i == 9 { 1 } else { 2 });
                for (j, call) in choice.tool_calls.values().enumerate() {
                    assert_eq!(call.name.as_deref(), Some("get_weather"));
                    assert_eq!(
                        serde_json::from_str::<Value>(&call.arguments).unwrap(),
                        serde_json::json!({"location": (["Paris", "Tokyo"][j])})
                    );
                }
            }
        }
        tx.unbounded_send(Annotated::from_data(mock_final_chunk()))
            .unwrap();
        drop(tx);
        all.extend(output.collect::<Vec<_>>().await);
        let choice = demux_by_choice(&all).remove(&0).unwrap();
        assert_eq!(choice.content, "text1  text2  end");
        assert_eq!(choice.reasoning, "reason1reason2");
        assert_eq!(choice.tool_calls.len(), 2);
    }
}

fn kimi_native_chunk(
    text: &str,
    finish: Option<&str>,
) -> Annotated<NvCreateChatCompletionStreamResponse> {
    Annotated::from_data(
        serde_json::from_value(serde_json::json!({
            "id":"kimi-regression", "object":"chat.completion.chunk", "created":0, "model":"test",
            "choices":[{"index":0,"delta":{"content":text},"finish_reason":finish,"logprobs":null}]
        }))
        .unwrap(),
    )
}

fn kimi_native_calls(
    chunks: &[Annotated<NvCreateChatCompletionStreamResponse>],
) -> BTreeMap<u32, MergedToolCall> {
    let mut calls: BTreeMap<u32, MergedToolCall> = BTreeMap::new();
    for response in chunks.iter().filter_map(|chunk| chunk.data.as_ref()) {
        for choice in &response.inner.choices {
            if let Some(deltas) = &choice.delta.tool_calls {
                for delta in deltas {
                    calls.entry(delta.index).or_default().merge_from(delta);
                }
            }
        }
    }
    calls
}

#[tokio::test]
async fn kimi_k3_completed_retry_survives_single_tool_responses_sse_at_every_split() {
    use axum::response::{IntoResponse, Sse};
    use dynamo_frontend_protocols::openai::responses::{
        ResponseParams, chat_completion_to_response, stream_converter::ResponseStreamConverter,
    };

    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::kimi_k3_completed_retry_survives_single_tool_responses_sse_at_every_split"
        ),
        &[
            (env_llm::DYN_PARSER_VERSION, "2"),
            (env_llm::DYN_KIMI_K3_TOOL_CALL_STREAMING, "false"),
        ],
    ) {
        return;
    }
    let preprocessor = build_preprocessor(Some("kimi_k3"), Some("kimi_k3"));
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test", "messages": [{"role": "user", "content": "run the command"}],
        "stream": true, "parallel_tool_calls": false,
        "tools": [{"type": "function", "function": {
            "name": "bash", "parameters": {"type": "object", "properties": {
                "command": {"type": "string"}
            }}
        }}]
    }))
    .unwrap();
    let raw = concat!(
        "<|open|>response<|sep|>Start text<|close|>response<|sep|>",
        "<|open|>tools<|sep|><|open|>call tool=\"bash\" index=\"0\"<|sep|>",
        "<|open|>argument key=\"command\" type=\"string\"<|sep|>echo first",
        "<|close|>response<|sep|><|open|>tools<|sep|>",
        "<|open|>call tool=\"bash\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"command\" type=\"string\"<|sep|>echo retry",
        "<|close|>argument<|sep|><|close|>call<|sep|>",
        "<|close|>tools<|sep|><|close|>message<|sep|>",
    );
    // Every internal byte boundary is a valid UTF-8 split for this ASCII fixture.
    // This includes the call-abandonment/retry boundaries that exposed index 1.
    assert_eq!(raw.len() - 1, 412);
    let params = ResponseParams {
        parallel_tool_calls: Some(false),
        ..Default::default()
    };
    for split in 1..raw.len() {
        let parsed = preprocessor
            .postprocessor_parsing_stream(
                stream::iter([
                    kimi_native_chunk(&raw[..split], None),
                    kimi_native_chunk(&raw[split..], Some("stop")),
                ]),
                &request,
                false,
                false,
            )
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert!(
            parsed.iter().all(|chunk| chunk.data.is_some()),
            "split {split}"
        );
        let calls = kimi_native_calls(&parsed);
        assert_eq!(calls.len(), 1, "split {split}");
        let call = calls
            .get(&0)
            .expect("the first completed call must use public index 0");
        assert_eq!(call.name.as_deref(), Some("bash"), "split {split}");
        assert_eq!(
            serde_json::from_str::<Value>(&call.arguments).unwrap(),
            serde_json::json!({"command": "echo retry"}),
            "split {split}"
        );

        let mut converter = ResponseStreamConverter::new("test".into(), params.clone());
        let mut events = converter.emit_start_events();
        for chunk in parsed.iter().filter_map(|chunk| chunk.data.as_ref()) {
            events.extend(converter.process_chunk(chunk));
        }
        events.extend(converter.emit_end_events());
        let body = Sse::new(stream::iter(events)).into_response().into_body();
        let bytes = axum::body::to_bytes(body, usize::MAX).await.unwrap();
        let wire = std::str::from_utf8(&bytes).unwrap();
        let payloads: Vec<Value> = wire
            .split("\n\n")
            .filter_map(|frame| frame.lines().find_map(|line| line.strip_prefix("data: ")))
            .filter(|data| *data != "[DONE]")
            .map(|data| serde_json::from_str(data).unwrap())
            .collect();
        let completed_calls: Vec<_> = payloads
            .iter()
            .filter(|payload| {
                payload["type"] == "response.output_item.done"
                    && payload["item"]["type"] == "function_call"
            })
            .map(|payload| &payload["item"])
            .collect();
        assert_eq!(completed_calls.len(), 1, "SSE split {split}: {wire}");
        assert_eq!(completed_calls[0]["name"], "bash", "split {split}");
        assert_eq!(
            serde_json::from_str::<Value>(completed_calls[0]["arguments"].as_str().unwrap())
                .unwrap(),
            serde_json::json!({"command": "echo retry"}),
            "SSE split {split}"
        );
        let completed = payloads
            .iter()
            .find(|payload| payload["type"] == "response.completed")
            .expect("Responses SSE must complete");
        let streamed_calls: Vec<_> = completed["response"]["output"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| item["type"] == "function_call")
            .collect();
        assert_eq!(streamed_calls, completed_calls, "split {split}");
        assert!(
            !wire.contains("echo first"),
            "abandoned call leaked at split {split}"
        );

        let unary = NvCreateChatCompletionResponse::from_annotated_stream(
            stream::iter(parsed),
            ParsingOptions::new(Some("kimi_k3".into()), Some("kimi_k3".into())),
        )
        .await
        .unwrap();
        assert_eq!(
            unary.inner.choices[0].finish_reason,
            Some(FinishReason::ToolCalls)
        );
        let unary_response = chat_completion_to_response(unary, &params, None).unwrap();
        let unary_json = serde_json::to_value(unary_response).unwrap();
        let unary_calls: Vec<_> = unary_json["output"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| item["type"] == "function_call")
            .collect();
        assert_eq!(unary_calls.len(), 1, "unary split {split}");
        // Response item IDs belong to each conversion; the backend call ID and
        // completed tool payload must agree across unary and streaming APIs.
        for field in ["call_id", "name", "arguments", "status"] {
            assert_eq!(
                unary_calls[0][field], streamed_calls[0][field],
                "unary/SSE {field} split {split}"
            );
        }
    }
}

// This asserts the serving adapter's pre-close progress and transport evidence;
// parser-only conformance cannot express an open downstream stream or OpenAI IDs.
#[tokio::test]
async fn kimi_native_adapter_releases_open_strings_and_keeps_completed_siblings() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::kimi_native_adapter_releases_open_strings_and_keeps_completed_siblings"
        ),
        &[(env_llm::DYN_KIMI_K3_TOOL_CALL_STREAMING, "false")],
    ) {
        return;
    }
    kimi_native_adapter_streaming_policy(false).await;
}

#[tokio::test]
async fn kimi_native_adapter_k3_streaming_opt_in_releases_open_strings() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::kimi_native_adapter_k3_streaming_opt_in_releases_open_strings"
        ),
        &[
            (env_llm::DYN_PARSER_VERSION, "2"),
            (env_llm::DYN_KIMI_K3_TOOL_CALL_STREAMING, "true"),
        ],
    ) {
        return;
    }
    kimi_native_adapter_streaming_policy(true).await;
}

async fn kimi_native_adapter_streaming_policy(kimi_k3_streaming: bool) {
    // Kimi K2 streams count-before-string calls by default. Kimi K3 waits for
    // parser completion unless DYN_KIMI_K3_TOOL_CALL_STREAMING opts in.
    let uses_unified = dynamo_frontend_protocols::parser_version::selected_parser_version()
        .unwrap()
        != dynamo_frontend_protocols::parser_version::ParserVersion::V1;
    let q = "q".repeat(4096);
    let mut k3_ids = std::collections::BTreeSet::new();
    let shapes = [
        (
            "kimi_k2",
            "kimi_k25",
            "<think>reasoning</think>",
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.write_file:0<|tool_call_argument_begin|>{\"count\":7,\"content\":\"",
            "\"}",
            "<|tool_call_end|>",
            "<|tool_calls_section_end|>",
        ),
        (
            "kimi_k3",
            "kimi_k3",
            "<|open|>think<|sep|>reasoning<|close|>think<|sep|>",
            "<|open|>tools<|sep|><|open|>call tool=\"write_file\" index=\"1\"<|sep|><|open|>argument key=\"count\" type=\"number\"<|sep|>7<|close|>argument<|sep|><|open|>argument key=\"content\" type=\"string\"<|sep|>",
            "<|close|>argument<|sep|>",
            "<|close|>call<|sep|>",
            "<|close|>tools<|sep|>",
        ),
        (
            "kimi-k3",
            "kimi-k3",
            "<|open|>think<|sep|>reasoning<|close|>think<|sep|>",
            "<|open|>tools<|sep|><|open|>call tool=\"write_file\" index=\"1\"<|sep|><|open|>json type=\"object\"<|sep|>{\"count\":7,\"content\":\"",
            "\"}<|close|>json<|sep|>",
            "<|close|>call<|sep|>",
            "<|close|>tools<|sep|>",
        ),
    ];
    for (tool, reason, warmup, header, value_end, call_end, section_end) in shapes {
        for size in [7, 1024] {
            for thinking in ["default", "disabled", "prefill"] {
                for tail in ["complete", "truncated", "sibling", "unclosed_valid_json"] {
                    if !uses_unified
                        && (thinking == "prefill" || !matches!(tail, "complete" | "truncated"))
                    {
                        continue;
                    }
                    // Structural tags use the same native bytes; generation-time backend installation is tested separately.
                    for structural in [false, true] {
                        let preprocessor = build_preprocessor(Some(reason), Some(tool));
                        let mut request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
                            "model":"test", "messages":[{"role":"user","content":"write"}], "stream":true,
                            "tools":[{"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"count":{"type":"integer"},"content":{"type":"string"}}}}}]
                        })).unwrap();
                        if thinking == "disabled" {
                            request.chat_template_args = Some(
                                serde_json::from_value(
                                    serde_json::json!({"enable_thinking":false}),
                                )
                                .unwrap(),
                            );
                        }
                        let (tx, rx) = mpsc::unbounded();
                        let output = preprocessor
                            .postprocessor_parsing_stream(
                                rx,
                                &request,
                                thinking == "prefill",
                                structural,
                            )
                            .unwrap();
                        futures::pin_mut!(output);
                        let warmup = if thinking == "disabled" {
                            ""
                        } else if thinking == "prefill" {
                            if tool == "kimi_k2" {
                                "reasoning</think>"
                            } else {
                                "reasoning<|close|>think<|sep|>"
                            }
                        } else {
                            warmup
                        };
                        tx.unbounded_send(kimi_native_chunk(warmup, None)).unwrap();
                        tx.unbounded_send(kimi_native_chunk(header, None)).unwrap();
                        for bytes in q.as_bytes()[..3072].chunks(size) {
                            tx.unbounded_send(kimi_native_chunk(
                                std::str::from_utf8(bytes).unwrap(),
                                None,
                            ))
                            .unwrap();
                        }
                        let mut chunks = Vec::new();
                        while let Some(item) = output.next().now_or_never() {
                            chunks.push(item.expect("source remains open"));
                        }
                        let early = kimi_native_calls(&chunks);
                        let release_early =
                            uses_unified && (tool == "kimi_k2" || kimi_k3_streaming);
                        let first_id = if release_early {
                            assert_eq!(early.len(), 1, "{tool}/{size}/{thinking}");
                            let call = early.get(&0).unwrap();
                            let id = call.id.as_deref().expect("first chunk carries an ID");
                            if tool == "kimi_k2" {
                                assert_eq!(id, "functions.write_file:0");
                            } else {
                                let uuid = uuid::Uuid::parse_str(id.strip_prefix("call-").unwrap())
                                    .unwrap();
                                assert_eq!(uuid.get_version_num(), 4);
                                assert!(k3_ids.insert(id.to_owned()), "K3 ID reused: {id}");
                            }
                            assert_eq!(call.name.as_deref(), Some("write_file"));
                            assert_eq!(
                                call.arguments.bytes().filter(|byte| *byte == b'q').count(),
                                3072
                            );
                            Some(id.to_owned())
                        } else {
                            assert!(early.is_empty(), "legacy calls remain buffered");
                            None
                        };
                        if tail != "truncated" {
                            tx.unbounded_send(kimi_native_chunk(
                                &format!("{}{value_end}", &q[3072..]),
                                None,
                            ))
                            .unwrap();
                            if tail != "unclosed_valid_json" {
                                tx.unbounded_send(kimi_native_chunk(call_end, None))
                                    .unwrap();
                                if tail == "sibling" {
                                    // Remove the section opener, retaining an incomplete second native call.
                                    let sibling_header = header
                                        .strip_prefix(if tool == "kimi_k2" {
                                            "<|tool_calls_section_begin|>"
                                        } else {
                                            "<|open|>tools<|sep|>"
                                        })
                                        .unwrap();
                                    let sibling_header = if tool == "kimi_k2" {
                                        sibling_header.replace(":0", ":1")
                                    } else {
                                        sibling_header.replace("index=\"1\"", "index=\"2\"")
                                    };
                                    tx.unbounded_send(kimi_native_chunk(
                                        &format!("{sibling_header}unfinished"),
                                        None,
                                    ))
                                    .unwrap();
                                } else {
                                    tx.unbounded_send(kimi_native_chunk(section_end, None))
                                        .unwrap();
                                }
                            }
                        }
                        let finish = if tail == "complete" { "stop" } else { "length" };
                        tx.unbounded_send(kimi_native_chunk("", Some(finish)))
                            .unwrap();
                        drop(tx);
                        chunks.extend(output.collect::<Vec<_>>().await);
                        // Internal serialization must retain evidence through a serving hop.
                        let chunks: Vec<Annotated<NvCreateChatCompletionStreamResponse>> = chunks
                            .into_iter()
                            .map(|chunk| {
                                serde_json::from_value(serde_json::to_value(chunk).unwrap())
                                    .unwrap()
                            })
                            .collect();
                        let calls = kimi_native_calls(&chunks);
                        if uses_unified && tail != "truncated" {
                            let call_id = calls[&0]
                                .id
                                .as_deref()
                                .expect("completed call carries an ID");
                            if release_early {
                                assert_eq!(Some(call_id), first_id.as_deref());
                            } else {
                                let uuid =
                                    uuid::Uuid::parse_str(call_id.strip_prefix("call-").unwrap())
                                        .unwrap();
                                assert_eq!(uuid.get_version_num(), 4);
                                assert!(
                                    k3_ids.insert(call_id.to_owned()),
                                    "K3 ID reused: {call_id}"
                                );
                            }
                            assert_eq!(
                                serde_json::from_str::<Value>(&calls[&0].arguments).unwrap(),
                                serde_json::json!({"count":7,"content":q})
                            );
                        }
                        let options = ParsingOptions::new(Some(tool.into()), Some(reason.into()));
                        let aggregate = NvCreateChatCompletionResponse::from_annotated_stream(
                            stream::iter(chunks),
                            options,
                        )
                        .await
                        .unwrap();
                        let choice = &aggregate.inner.choices[0];
                        let final_calls = choice.message.tool_calls.as_deref().unwrap_or_default();
                        // Reviewed Kimi parsers recover complete argument bodies at EOF;
                        // mid-string truncation still leaves the call incomplete.
                        let expected_count = usize::from(
                            tail == "complete"
                                || (uses_unified && tail == "sibling")
                                || (uses_unified && tail == "unclosed_valid_json"),
                        );
                        assert_eq!(
                            final_calls.len(),
                            expected_count,
                            "{tool}/{tail}/{thinking}/{structural}"
                        );
                        if !final_calls.is_empty() {
                            assert_eq!(
                                serde_json::from_str::<Value>(&final_calls[0].function.arguments)
                                    .unwrap(),
                                serde_json::json!({"count":7,"content":q})
                            );
                            if uses_unified {
                                if release_early {
                                    assert_eq!(
                                        Some(final_calls[0].id.as_str()),
                                        first_id.as_deref()
                                    );
                                } else {
                                    assert_eq!(
                                        Some(final_calls[0].id.as_str()),
                                        calls[&0].id.as_deref()
                                    );
                                }
                            }
                        }
                        assert_eq!(
                            choice
                                .message
                                .reasoning_content
                                .as_deref()
                                .unwrap_or_default(),
                            if thinking == "disabled" {
                                ""
                            } else {
                                "reasoning"
                            }
                        );
                        assert!(
                            choice
                                .message
                                .content
                                .as_ref()
                                .map(get_text)
                                .unwrap_or_default()
                                .is_empty()
                        );
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn legacy_backend_arguments_survive_postprocessing_and_aggregation() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::legacy_backend_arguments_survive_postprocessing_and_aggregation"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "1")],
    ) {
        return;
    }
    backend_arguments_survive_postprocessing_and_aggregation(false).await;
}

#[tokio::test]
async fn auto_backend_arguments_survive_postprocessing_and_aggregation() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::auto_backend_arguments_survive_postprocessing_and_aggregation"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "auto")],
    ) {
        return;
    }
    backend_arguments_survive_postprocessing_and_aggregation(true).await;
}

async fn backend_arguments_survive_postprocessing_and_aggregation(include_default_on: bool) {
    let mut parser_pairs = vec![(None, None), (Some("hermes"), None)];
    if include_default_on {
        parser_pairs.push((Some("deepseek_v41"), Some("deepseek_v41")));
    }
    for (parser, reasoning) in parser_pairs {
        let preprocessor = build_preprocessor(reasoning, parser);
        let request = streaming_tool_request(ChatCompletionToolChoiceOption::Auto);
        let requires_complete_call = include_default_on && parser == Some("hermes");
        for finish in [
            None,
            Some(FinishReason::Stop),
            Some(FinishReason::ToolCalls),
            Some(FinishReason::Length),
            Some(FinishReason::ContentFilter),
        ] {
            for arguments in [r#"{"location":"SF"}"#, r#"{"location":"SF""#, ""] {
                let valid_json = serde_json::from_str::<serde_json::Value>(arguments).is_ok();
                // Hermes unified parsing completes empty fragments only with a tool terminal.
                let complete =
                    valid_json || (arguments.is_empty() && finish == Some(FinishReason::ToolCalls));
                let expected_finish = match finish {
                    Some(FinishReason::Length) => FinishReason::Length,
                    Some(FinishReason::ContentFilter) => FinishReason::ContentFilter,
                    _ if requires_complete_call && !complete => FinishReason::Length,
                    _ => FinishReason::ToolCalls,
                };
                let mixed_modes: &[bool] = if parser == Some("deepseek_v41") {
                    &[false, true]
                } else {
                    &[false]
                };
                for &mixed in mixed_modes {
                    for separate_terminal in [false, true] {
                        if separate_terminal && finish.is_none() {
                            continue;
                        }
                        let split = arguments.len() / 2;
                        let mut first = mock_content_chunk("");
                        first.inner.choices[0].delta.content =
                            mixed.then(|| ChatCompletionMessageContent::Text("prefix ".into()));
                        first.inner.choices[0].delta.tool_calls = Some(
                    serde_json::from_value(serde_json::json!([{
                        "index": 0, "id": "backend-call", "type": "function",
                        "function": {"name": "get_weather", "arguments": &arguments[..split]}
                    }]))
                    .unwrap(),
                );
                        let mut second = mock_content_chunk("");
                        second.inner.choices[0].delta.content =
                            mixed.then(|| ChatCompletionMessageContent::Text("suffix".into()));
                        second.inner.choices[0].delta.tool_calls = Some(
                            serde_json::from_value(serde_json::json!([{
                                "index": 0, "function": {"arguments": &arguments[split..]}
                            }]))
                            .unwrap(),
                        );
                        second.inner.choices[0].finish_reason =
                            if separate_terminal { None } else { finish };
                        let mut input =
                            vec![Annotated::from_data(first), Annotated::from_data(second)];
                        if separate_terminal {
                            let mut terminal = mock_content_chunk("");
                            terminal.inner.choices[0].finish_reason = finish;
                            input.push(Annotated::from_data(terminal));
                        }
                        let responses = preprocessor
                            .postprocessor_parsing_stream(
                                stream::iter(input),
                                &request,
                                false,
                                false,
                            )
                            .unwrap()
                            .collect::<Vec<_>>()
                            .await;
                        let streamed: String = responses
                            .iter()
                            .filter_map(|r| r.data.as_ref())
                            .flat_map(|r| &r.inner.choices)
                            .filter_map(|c| c.delta.tool_calls.as_ref())
                            .flatten()
                            .filter_map(|call| call.function.as_ref()?.arguments.as_deref())
                            .collect();
                        assert_eq!(streamed, arguments, "stream {parser:?}/{finish:?}");
                        if requires_complete_call
                            || (parser == Some("deepseek_v41")
                                && matches!(
                                    finish,
                                    None | Some(FinishReason::Stop | FinishReason::ToolCalls)
                                ))
                        {
                            let streamed_finish = responses
                                .iter()
                                .filter_map(|response| response.data.as_ref())
                                .flat_map(|response| &response.inner.choices)
                                .filter_map(|choice| choice.finish_reason)
                                .next_back();
                            assert_eq!(
                                streamed_finish,
                                Some(expected_finish),
                                "stream finish {parser:?}/{arguments}/{finish:?}/mixed={mixed}/separate={separate_terminal}"
                            );
                        }
                        let response = NvCreateChatCompletionResponse::from_annotated_stream(
                            stream::iter(responses),
                            ParsingOptions::new(
                                parser.map(str::to_string),
                                reasoning.map(str::to_string),
                            ),
                        )
                        .await
                        .unwrap();
                        let choice = &response.inner.choices[0];
                        let retained = expected_finish != FinishReason::Length || valid_json;
                        assert_eq!(
                            choice.message.tool_calls.is_some(),
                            retained,
                            "aggregate {parser:?}/{finish:?}/{arguments}"
                        );
                        if retained {
                            let call = &choice.message.tool_calls.as_ref().unwrap()[0];
                            assert_eq!(call.id, "backend-call");
                            assert_eq!(call.function.name, "get_weather");
                            assert_eq!(call.function.arguments, arguments);
                        }
                        assert_eq!(choice.finish_reason, Some(expected_finish));
                        assert_eq!(
                            match &choice.message.content {
                                Some(ChatCompletionMessageContent::Text(text)) => text.as_str(),
                                None => "",
                                other => panic!("unexpected content: {other:?}"),
                            },
                            if mixed { "prefix suffix" } else { "" }
                        );
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn explicit_v2_rejects_legacy_and_mixed_stream_parser_pairs() {
    if test_utils::run_isolated(
        concat!(
            module_path!(),
            "::explicit_v2_rejects_legacy_and_mixed_stream_parser_pairs"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }
    for (reasoning, parser) in [
        (None, Some("nemotron_deci")),
        (Some("qwen3"), Some("deepseek_v4")),
        (Some("qwen3"), Some("kimi_k2")),
    ] {
        let preprocessor = build_preprocessor(reasoning, parser);
        let request = streaming_tool_request(ChatCompletionToolChoiceOption::Auto);
        let result = preprocessor.postprocessor_parsing_stream(
            stream::iter([Annotated::from_data(mock_final_chunk())]),
            &request,
            false,
            false,
        );
        let error = match result {
            Ok(_) => panic!("explicit V2 accepted unsupported pair {reasoning:?}/{parser:?}"),
            Err(error) => error,
        };
        assert!(
            error
                .to_string()
                .contains("no compatible unified v2 implementation"),
            "{reasoning:?}/{parser:?}: {error}"
        );
    }
}
