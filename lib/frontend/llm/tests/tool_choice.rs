// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_frontend_protocols::worker;
use dynamo_frontend_protocols::worker::llm_backend::BackendOutput;
use dynamo_protocols::types::{
    ChatCompletionMessageContent, ChatCompletionNamedToolChoice, ChatCompletionRequestMessage,
    ChatCompletionRequestUserMessage, ChatCompletionRequestUserMessageContent,
    ChatCompletionToolChoiceOption, ChatCompletionToolType, CreateChatCompletionRequest,
    FunctionName, FunctionType,
};

/// Helper to extract text from ChatCompletionMessageContent
fn get_text(content: &ChatCompletionMessageContent) -> &str {
    match content {
        ChatCompletionMessageContent::Text(text) => text.as_str(),
        ChatCompletionMessageContent::Parts(_) => "",
    }
}
use dynamo_frontend_protocols::openai::DeltaGeneratorExt;
use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest;
use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionStreamResponse;
use dynamo_parsers::tool_calling::jail::{Annotated as JailAnnotated, JailedStream};

// The jail moved to dynamo-parsers, where it operates on the shared
// CreateChatCompletionStreamResponse. Drive it with dynamo `Nv` stream
// responses by unwrapping to `inner` on the way in and re-wrapping on the way
// out (mirrors OpenAIPreprocessor::apply_tool_calling_jail).
fn drive_moved_jail(
    jail: JailedStream,
    nv_inputs: Vec<NvCreateChatCompletionStreamResponse>,
) -> impl futures::Stream<Item = NvCreateChatCompletionStreamResponse> {
    use futures::StreamExt;
    let input = futures::stream::iter(nv_inputs.into_iter().map(|nv| JailAnnotated {
        data: Some(nv.inner),
        id: None,
        event: None,
        comment: None,
        error: None,
    }));
    jail.apply_with_finish_reason(input)
        .filter_map(|a| async move {
            a.data.map(|inner| NvCreateChatCompletionStreamResponse {
                message_boundary: None,
                inner,
                nvext: None,
                prompt_logprobs: None,
                llm_metrics: None,
                tool_call_completion: Vec::new(),
                model_eos: Vec::new(),
            })
        })
}

fn create_test_request() -> NvCreateChatCompletionRequest {
    let messages = vec![ChatCompletionRequestMessage::User(
        ChatCompletionRequestUserMessage {
            content: ChatCompletionRequestUserMessageContent::Text("test".to_string()),
            name: None,
        },
    )];

    NvCreateChatCompletionRequest {
        preserve_thinking: None,
        responses_tools: None,
        chat_template_tools: None,
        inner: CreateChatCompletionRequest {
            model: "test-model".to_string(),
            messages,
            stream: Some(false),
            stream_options: None,
            ..Default::default()
        },
        common: Default::default(),
        nvext: None,
        chat_template_args: None,
        thinking: None,
        media_io_kwargs: None,
        return_tokens_as_token_ids: None,
        thinking_token_budget: None,
        unsupported_fields: Default::default(),
    }
}

async fn apply_jail_transformation(
    raw_response: dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionStreamResponse,
    tool_choice: Option<ChatCompletionToolChoiceOption>,
) -> dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionStreamResponse {
    use futures::StreamExt;

    let mut builder = JailedStream::builder();

    match tool_choice {
        Some(ChatCompletionToolChoiceOption::Named(ref named)) => {
            builder = builder.tool_choice_named(named.function.name.clone());
        }
        Some(ChatCompletionToolChoiceOption::Required) => {
            builder = builder.tool_choice_required();
        }
        _ => {}
    }

    let jail = builder.build();
    let output_stream = drive_moved_jail(jail, vec![raw_response]);

    tokio::pin!(output_stream);
    output_stream.next().await.unwrap()
}

async fn apply_jail_transformation_streaming(
    raw_responses: Vec<
        dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionStreamResponse,
    >,
    tool_choice: Option<ChatCompletionToolChoiceOption>,
) -> Vec<dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionStreamResponse>
{
    use futures::StreamExt;

    let mut builder = JailedStream::builder();

    match tool_choice {
        Some(ChatCompletionToolChoiceOption::Named(ref named)) => {
            builder = builder.tool_choice_named(named.function.name.clone());
        }
        Some(ChatCompletionToolChoiceOption::Required) => {
            builder = builder.tool_choice_required();
        }
        _ => {}
    }

    let jail = builder.build();
    drive_moved_jail(jail, raw_responses).collect().await
}

fn build_backend_output_with_finish(text: &str, finish: worker::FinishReason) -> BackendOutput {
    BackendOutput {
        token_ids: vec![],
        tokens: vec![],
        text: Some(text.to_string()),
        cum_log_probs: None,
        log_probs: None,
        top_logprobs: None,
        finish_reason: Some(finish),
        stop_reason: None,
        index: Some(0),
        completion_usage: None,
        disaggregated_params: None,
        encoder_result: None,
        worker_trace_link: None,
        engine_data: None,
        routing_data: None,
        jailed_text: None,
    }
}

fn build_backend_output(text: &str) -> BackendOutput {
    build_backend_output_with_finish(text, worker::FinishReason::Stop)
}

#[tokio::test]
async fn test_named_tool_choice_parses_json() {
    let mut request = create_test_request();
    let tool_choice = Some(ChatCompletionToolChoiceOption::Named(
        ChatCompletionNamedToolChoice {
            r#type: ChatCompletionToolType::Function,
            function: FunctionName {
                name: "get_weather".to_string(),
            },
        },
    ));
    request.inner.tool_choice = tool_choice.clone();

    let mut generator = request.response_generator("req-1".to_string());
    let backend_output = build_backend_output(r#"{"location":"Paris"}"#);
    let raw_response = generator
        .choice_from_postprocessor(backend_output)
        .expect("choice generation");

    let response = apply_jail_transformation(raw_response, tool_choice).await;
    let choice = &response.inner.choices[0];

    assert_eq!(
        choice.finish_reason,
        Some(dynamo_protocols::types::FinishReason::ToolCalls)
    );
    let delta = &choice.delta;
    assert!(delta.content.is_none() || delta.content.as_ref().map(get_text) == Some(""));
    let tool_calls = delta.tool_calls.as_ref().unwrap();

    assert_eq!(tool_calls.len(), 1);

    let tool_call = &tool_calls[0];
    assert_eq!(tool_call.index, 0);
    assert!(tool_call.id.as_ref().unwrap().starts_with("call-"));
    assert_eq!(tool_call.r#type, Some(FunctionType::Function));
    assert_eq!(
        tool_call.function.as_ref().unwrap().name.as_deref(),
        Some("get_weather")
    );
    assert_eq!(
        tool_call.function.as_ref().unwrap().arguments.as_deref(),
        Some(r#"{"location":"Paris"}"#)
    );
}

#[tokio::test]
async fn test_required_tool_choice_parses_json_array() {
    let mut request = create_test_request();
    let tool_choice = Some(ChatCompletionToolChoiceOption::Required);
    request.inner.tool_choice = tool_choice.clone();

    let mut generator = request.response_generator("req-2".to_string());
    let backend_output = build_backend_output(
        r#"[{"name":"search","parameters":{"query":"rust"}},
            {"name":"summarize","parameters":{"topic":"memory"}}]"#,
    );
    let raw_response = generator
        .choice_from_postprocessor(backend_output)
        .expect("choice generation");

    let response = apply_jail_transformation(raw_response, tool_choice).await;
    let choice = &response.inner.choices[0];

    assert_eq!(
        choice.finish_reason,
        Some(dynamo_protocols::types::FinishReason::ToolCalls)
    );
    let delta = &choice.delta;
    assert!(delta.content.is_none() || delta.content.as_ref().map(get_text) == Some(""));
    let tool_calls = delta.tool_calls.as_ref().unwrap();

    assert_eq!(tool_calls.len(), 2);

    assert_eq!(tool_calls[0].index, 0);
    assert!(tool_calls[0].id.as_ref().unwrap().starts_with("call-"));
    assert_eq!(tool_calls[0].r#type, Some(FunctionType::Function));
    assert_eq!(
        tool_calls[0].function.as_ref().unwrap().name.as_deref(),
        Some("search")
    );
    assert_eq!(
        tool_calls[0]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref(),
        Some(r#"{"query":"rust"}"#)
    );

    assert_eq!(tool_calls[1].index, 1);
    assert!(tool_calls[1].id.as_ref().unwrap().starts_with("call-"));
    assert_eq!(tool_calls[1].r#type, Some(FunctionType::Function));
    assert_eq!(
        tool_calls[1].function.as_ref().unwrap().name.as_deref(),
        Some("summarize")
    );
    assert_eq!(
        tool_calls[1]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref(),
        Some(r#"{"topic":"memory"}"#)
    );
    assert_responses_preserves_forced_calls(response).await;
}

#[tokio::test]
async fn test_tool_choice_parse_failure_returns_as_content() {
    let mut request = create_test_request();
    let tool_choice = Some(ChatCompletionToolChoiceOption::Required);
    request.inner.tool_choice = tool_choice.clone();

    let mut generator = request.response_generator("req-3".to_string());
    let backend_output = build_backend_output("not-json");
    let raw_response = generator
        .choice_from_postprocessor(backend_output)
        .expect("choice generation");

    let response = apply_jail_transformation(raw_response, tool_choice).await;
    let delta = &response.inner.choices[0].delta;

    // Jail stream behavior: if parsing fails, return accumulated content as-is
    // This matches marker-based FC behavior
    assert_eq!(delta.content.as_ref().map(get_text), Some("not-json"));
    assert!(delta.tool_calls.is_none());
}

#[tokio::test]
async fn test_streaming_named_tool_buffers_until_finish() {
    let mut request = create_test_request();
    let tool_choice = Some(ChatCompletionToolChoiceOption::Named(
        ChatCompletionNamedToolChoice {
            r#type: ChatCompletionToolType::Function,
            function: FunctionName {
                name: "get_weather".to_string(),
            },
        },
    ));
    request.inner.tool_choice = tool_choice.clone();

    let mut generator = request.response_generator("req-stream-1".to_string());

    let chunks = [r#"{"location":""#, r#"Paris","unit":""#, r#"celsius"}"#];

    let mut raw_responses = Vec::new();
    for (i, chunk) in chunks.iter().enumerate() {
        let backend_output = BackendOutput {
            token_ids: vec![],
            tokens: vec![],
            text: Some(chunk.to_string()),
            cum_log_probs: None,
            log_probs: None,
            top_logprobs: None,
            finish_reason: if i == chunks.len() - 1 {
                Some(worker::FinishReason::Stop)
            } else {
                None
            },
            stop_reason: None,
            index: Some(0),
            completion_usage: None,
            disaggregated_params: None,
            encoder_result: None,
            worker_trace_link: None,
            engine_data: None,
            routing_data: None,
            jailed_text: None,
        };

        let response = generator
            .choice_from_postprocessor(backend_output)
            .expect("streaming chunk");
        raw_responses.push(response);
    }

    let all_responses = apply_jail_transformation_streaming(raw_responses, tool_choice).await;

    // Jail stream buffers content until valid JSON, then emits once
    assert_eq!(all_responses.len(), 1);

    let response = &all_responses[0];
    assert_eq!(
        response.inner.choices[0].finish_reason,
        Some(dynamo_protocols::types::FinishReason::ToolCalls)
    );

    let tool_calls = response.inner.choices[0].delta.tool_calls.as_ref().unwrap();
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(
        tool_calls[0].function.as_ref().unwrap().name.as_deref(),
        Some("get_weather")
    );
    assert_eq!(
        tool_calls[0]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref(),
        Some(r#"{"location":"Paris","unit":"celsius"}"#)
    );
}

#[tokio::test]
async fn test_streaming_required_tool_parallel() {
    let mut request = create_test_request();
    let tool_choice = Some(ChatCompletionToolChoiceOption::Required);
    request.inner.tool_choice = tool_choice.clone();

    let mut generator = request.response_generator("req-stream-2".to_string());

    let chunks = [
        r#"[{"name":"search","parameters":{"query":"rust"}},"#,
        r#"{"name":"summarize","parameters":{"topic":"memory"}}]"#,
    ];

    let mut raw_responses = Vec::new();
    for (i, chunk) in chunks.iter().enumerate() {
        let backend_output = BackendOutput {
            token_ids: vec![],
            tokens: vec![],
            text: Some(chunk.to_string()),
            cum_log_probs: None,
            log_probs: None,
            top_logprobs: None,
            finish_reason: if i == chunks.len() - 1 {
                Some(worker::FinishReason::Stop)
            } else {
                None
            },
            stop_reason: None,
            index: Some(0),
            completion_usage: None,
            disaggregated_params: None,
            encoder_result: None,
            worker_trace_link: None,
            engine_data: None,
            routing_data: None,
            jailed_text: None,
        };

        let response = generator
            .choice_from_postprocessor(backend_output)
            .expect("streaming chunk");
        raw_responses.push(response);
    }

    let all_responses = apply_jail_transformation_streaming(raw_responses, tool_choice).await;

    // Jail stream buffers until complete JSON array
    assert_eq!(all_responses.len(), 1);

    let response = &all_responses[0];
    assert_eq!(
        response.inner.choices[0].finish_reason,
        Some(dynamo_protocols::types::FinishReason::ToolCalls)
    );

    let tool_calls = response.inner.choices[0].delta.tool_calls.as_ref().unwrap();
    assert_eq!(tool_calls.len(), 2);

    assert_eq!(
        tool_calls[0].function.as_ref().unwrap().name.as_deref(),
        Some("search")
    );
    assert_eq!(
        tool_calls[0]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref(),
        Some(r#"{"query":"rust"}"#)
    );

    assert_eq!(
        tool_calls[1].function.as_ref().unwrap().name.as_deref(),
        Some("summarize")
    );
    assert_eq!(
        tool_calls[1]
            .function
            .as_ref()
            .unwrap()
            .arguments
            .as_deref(),
        Some(r#"{"topic":"memory"}"#)
    );
}

#[test]
fn test_no_tool_choice_outputs_normal_text() {
    let request = create_test_request();

    let mut generator = request.response_generator("req-stream-4".to_string());

    let backend_output = BackendOutput {
        token_ids: vec![],
        tokens: vec![],
        text: Some("Hello world".to_string()),
        cum_log_probs: None,
        log_probs: None,
        top_logprobs: None,
        finish_reason: None,
        stop_reason: None,
        index: Some(0),
        completion_usage: None,
        disaggregated_params: None,
        encoder_result: None,
        worker_trace_link: None,
        engine_data: None,
        routing_data: None,
        jailed_text: None,
    };

    let response = generator
        .choice_from_postprocessor(backend_output)
        .expect("normal text");

    assert_eq!(
        response.inner.choices[0]
            .delta
            .content
            .as_ref()
            .map(get_text),
        Some("Hello world")
    );
    assert!(response.inner.choices[0].delta.tool_calls.is_none());
}

// ---------------------------------------------------------------------------
// tool_choice=named + tool_call_parser enforcement (CodeRabbit PR #7589)
// ---------------------------------------------------------------------------

/// Build a raw streaming response chunk with arbitrary text content.
fn make_text_chunk(
    text: &str,
    finish: bool,
) -> dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionStreamResponse {
    use dynamo_protocols::types::{
        ChatChoiceStream, ChatCompletionMessageContent, ChatCompletionStreamResponseDelta, Role,
    };
    #[allow(deprecated)]
    dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionStreamResponse {
        message_boundary: None,
        inner: dynamo_protocols::types::CreateChatCompletionStreamResponse {
            id: "test-named-parser".to_string(),
            choices: vec![ChatChoiceStream {
                index: 0,
                delta: ChatCompletionStreamResponseDelta {
                    role: Some(Role::Assistant),
                    content: Some(ChatCompletionMessageContent::Text(text.to_string())),
                    tool_calls: None,
                    function_call: None,
                    refusal: None,
                    reasoning_content: None,
                },
                finish_reason: if finish {
                    Some(dynamo_protocols::types::FinishReason::Stop)
                } else {
                    None
                },
                logprobs: None,
            }],
            created: 1234567890,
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
    }
}

/// Apply jail with both a tool_call_parser and a named_tool_filter, returning all chunks.
async fn apply_jail_named_with_parser(
    chunks: Vec<
        dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionStreamResponse,
    >,
    parser: &str,
    named_tool: &str,
) -> Vec<dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionStreamResponse>
{
    use futures::StreamExt;

    let jail = JailedStream::builder()
        .tool_call_parser(parser)
        .named_tool_filter(named_tool)
        .build();
    drive_moved_jail(jail, chunks).collect().await
}

/// When tool_choice=named, a tool_call_parser is configured, and the model emits
/// the **correct** tool, the parsed tool call must pass through with the right name.
#[tokio::test]
async fn test_named_tool_with_parser_correct_tool_passes() {
    // Hermes format: <tool_call>{"name":"get_weather","arguments":{...}}\n</tool_call>
    let hermes_payload = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris\"}}\n</tool_call>";

    let chunks = vec![
        make_text_chunk(hermes_payload, false),
        make_text_chunk("", true), // final empty chunk with finish_reason
    ];

    let responses = apply_jail_named_with_parser(chunks, "hermes", "get_weather").await;

    // Should have at least one response with tool calls
    let tool_call_response = responses
        .iter()
        .find(|r| {
            r.inner
                .choices
                .first()
                .and_then(|c| c.delta.tool_calls.as_ref())
                .is_some()
        })
        .expect("expected a response with tool calls for the correct named tool");

    let tool_calls = tool_call_response.inner.choices[0]
        .delta
        .tool_calls
        .as_ref()
        .unwrap();
    assert_eq!(tool_calls.len(), 1, "expected exactly one tool call");
    assert_eq!(
        tool_calls[0].function.as_ref().unwrap().name.as_deref(),
        Some("get_weather"),
        "tool call name should be get_weather"
    );
}

/// When tool_choice=named, a tool_call_parser is configured, and the model emits
/// the **wrong** tool, the parsed call must be filtered out (not emitted).
/// Regression test for CodeRabbit review on PR #7589.
#[tokio::test]
async fn test_named_tool_with_parser_wrong_tool_is_filtered() {
    // Model emits "search" but we required "get_weather"
    let hermes_wrong_tool = "<tool_call>\n{\"name\": \"search\", \"arguments\": {\"query\": \"Paris weather\"}}\n</tool_call>";

    let chunks = vec![
        make_text_chunk(hermes_wrong_tool, false),
        make_text_chunk("", true),
    ];

    let responses = apply_jail_named_with_parser(chunks, "hermes", "get_weather").await;

    assert!(
        collect_tool_calls(&responses).is_empty(),
        "the named-tool filter must drop every call when the model selects a different tool"
    );
}

// ---------------------------------------------------------------------------
// TOOLCALLING.11 — tool_choice × parser-name parametrisation (cross-parser tool_choice parametrisation work-item (tracked separately))
//
// The hermes tests above exercise TOOLCALLING.11 only for the hermes parser. These
// tests cover auto and named choices across the model-specific parser formats.
// Kimi's native structural tags also provide a supported required-choice contract.
// ---------------------------------------------------------------------------

/// Helper: send a single text payload through the jail with both a parser
/// configured and an optional tool_choice variant, then collect every chunk.
async fn apply_jail_with_parser_and_choice(
    payload: &str,
    parser: &str,
    tool_choice: Option<ChatCompletionToolChoiceOption>,
) -> Vec<dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionStreamResponse>
{
    use futures::StreamExt;

    let chunks = vec![make_text_chunk(payload, false), make_text_chunk("", true)];

    let mut builder = JailedStream::builder().tool_call_parser(parser);
    match tool_choice {
        Some(ChatCompletionToolChoiceOption::Named(named)) => {
            builder = builder.named_tool_filter(named.function.name.clone());
        }
        Some(ChatCompletionToolChoiceOption::Required) => {
            builder = builder.tool_choice_required();
        }
        _ => {}
    }
    let jail = builder.build();

    drive_moved_jail(jail, chunks).collect().await
}

/// Parse a model-native payload with structural-tag response handling enabled.
async fn apply_structural_tag_jail_with_parser_and_choice(
    payload: &str,
    parser: &str,
    tool_choice: Option<ChatCompletionToolChoiceOption>,
) -> Vec<dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionStreamResponse>
{
    use futures::StreamExt;

    let chunks = vec![make_text_chunk(payload, false), make_text_chunk("", true)];
    let input = futures::stream::iter(chunks.into_iter().map(|nv| JailAnnotated {
        data: Some(nv.inner),
        id: None,
        event: None,
        comment: None,
        error: None,
    }));

    dynamo_parsers::tool_calling::jail::apply_tool_calling_jail(
        Some(parser.to_string()),
        tool_choice,
        None,
        true,
        input,
    )
    .filter_map(|a| async move {
        a.data.map(|inner| NvCreateChatCompletionStreamResponse {
            message_boundary: None,
            inner,
            nvext: None,
            prompt_logprobs: None,
            llm_metrics: None,
            tool_call_completion: Vec::new(),
            model_eos: Vec::new(),
        })
    })
    .collect()
    .await
}

/// Collect every emitted tool call across all chunks in the response stream.
fn collect_tool_calls(
    responses: &[dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionStreamResponse],
) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for r in responses {
        if let Some(choice) = r.inner.choices.first()
            && let Some(tcs) = &choice.delta.tool_calls
        {
            for tc in tcs {
                let name = tc
                    .function
                    .as_ref()
                    .and_then(|f| f.name.as_deref())
                    .unwrap_or("")
                    .to_string();
                let args = tc
                    .function
                    .as_ref()
                    .and_then(|f| f.arguments.as_deref())
                    .unwrap_or("")
                    .to_string();
                out.push((name, args));
            }
        }
    }
    out
}

const KIMI_K2_GET_WEATHER: &str = "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"location\":\"Paris\"}<|tool_call_end|><|tool_calls_section_end|>";
const KIMI_K2_SEARCH: &str = "<|tool_calls_section_begin|><|tool_call_begin|>functions.search:0<|tool_call_argument_begin|>{\"query\":\"Paris weather\"}<|tool_call_end|><|tool_calls_section_end|>";

const DSV4_GET_WEATHER: &str = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">Paris</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";
const DSV4_SEARCH: &str = "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"search\">\n<｜DSML｜parameter name=\"query\" string=\"true\">Paris weather</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>";

fn named_choice(name: &str) -> Option<ChatCompletionToolChoiceOption> {
    Some(ChatCompletionToolChoiceOption::Named(
        ChatCompletionNamedToolChoice {
            r#type: ChatCompletionToolType::Function,
            function: FunctionName {
                name: name.to_string(),
            },
        },
    ))
}

// --- Kimi K2 × tool_choice variants ---

/// `TOOLCALLING.11` — Kimi K2 + tool_choice=auto. No filter, no immediate jail —
/// parser path detects the call and emits it through the stream.
#[tokio::test]
async fn test_kimi_k2_tool_choice_auto() {
    let responses = apply_jail_with_parser_and_choice(KIMI_K2_GET_WEATHER, "kimi_k2", None).await;
    let calls = collect_tool_calls(&responses);
    assert_eq!(
        calls.len(),
        1,
        "auto + parser path must emit the parsed call; got {:?}",
        calls
    );
    assert_eq!(calls[0].0, "get_weather");
    assert_eq!(calls[0].1, r#"{"location":"Paris"}"#);
}

/// `TOOLCALLING.11` — Kimi K2 + tool_choice=required uses Kimi's native
/// structural-tag envelope, so the response must stay on the marker parser
/// instead of the legacy raw JSON-array immediate path.
#[tokio::test]
async fn test_kimi_k2_tool_choice_required_parses_native_structural_tag() {
    let responses = apply_structural_tag_jail_with_parser_and_choice(
        KIMI_K2_GET_WEATHER,
        "kimi_k2",
        Some(ChatCompletionToolChoiceOption::Required),
    )
    .await;
    let calls = collect_tool_calls(&responses);
    assert_eq!(
        calls.len(),
        1,
        "required Kimi call must be parsed; got {calls:?}"
    );
    assert_eq!(calls[0].0, "get_weather");
    assert_eq!(calls[0].1, r#"{"location":"Paris"}"#);
    assert!(responses.iter().any(|response| {
        response.inner.choices.first().is_some_and(|choice| {
            choice.finish_reason == Some(dynamo_protocols::types::FinishReason::ToolCalls)
        })
    }));
}

/// `TOOLCALLING.11` — Kimi K2 + tool_choice=named with the **correct** tool name.
/// `named_tool_filter` should pass the call through unchanged.
#[tokio::test]
async fn test_kimi_k2_tool_choice_named_correct_tool_passes() {
    let responses = apply_jail_with_parser_and_choice(
        KIMI_K2_GET_WEATHER,
        "kimi_k2",
        named_choice("get_weather"),
    )
    .await;
    let calls = collect_tool_calls(&responses);
    assert_eq!(
        calls.len(),
        1,
        "correct named tool must pass; got {:?}",
        calls
    );
    assert_eq!(calls[0].0, "get_weather");
}

/// `TOOLCALLING.11` — Kimi K2 + tool_choice=named with the **wrong** tool name.
/// `named_tool_filter` must drop the call.
#[tokio::test]
async fn test_kimi_k2_tool_choice_named_wrong_tool_filtered() {
    let responses =
        apply_jail_with_parser_and_choice(KIMI_K2_SEARCH, "kimi_k2", named_choice("get_weather"))
            .await;
    let calls = collect_tool_calls(&responses);
    assert!(
        calls.is_empty(),
        "wrong tool must be filtered by named_tool_filter; got {calls:?}"
    );
}

// --- DSv4 × tool_choice variants ---

/// `TOOLCALLING.11` — DSv4 + tool_choice=auto. Parser path detects the DSML
/// envelope and emits the parsed invoke.
#[tokio::test]
async fn test_deepseek_v4_tool_choice_auto() {
    let responses = apply_jail_with_parser_and_choice(DSV4_GET_WEATHER, "deepseek_v4", None).await;
    let calls = collect_tool_calls(&responses);
    assert_eq!(
        calls.len(),
        1,
        "auto + parser path must emit the parsed call; got {:?}",
        calls
    );
    assert_eq!(calls[0].0, "get_weather");
    let args: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
    assert_eq!(args["location"], "Paris");
}

/// `TOOLCALLING.11` — DSv4 + tool_choice=named with the **correct** tool name.
#[tokio::test]
async fn test_deepseek_v4_tool_choice_named_correct_tool_passes() {
    let responses = apply_jail_with_parser_and_choice(
        DSV4_GET_WEATHER,
        "deepseek_v4",
        named_choice("get_weather"),
    )
    .await;
    let calls = collect_tool_calls(&responses);
    assert_eq!(
        calls.len(),
        1,
        "correct named tool must pass; got {:?}",
        calls
    );
    assert_eq!(calls[0].0, "get_weather");
}

/// `TOOLCALLING.11` — DSv4 + tool_choice=named with the **wrong** tool name.
#[tokio::test]
async fn test_deepseek_v4_tool_choice_named_wrong_tool_filtered() {
    let responses =
        apply_jail_with_parser_and_choice(DSV4_SEARCH, "deepseek_v4", named_choice("get_weather"))
            .await;
    let calls = collect_tool_calls(&responses);
    assert!(
        calls.is_empty(),
        "wrong tool must be filtered by named_tool_filter; got {calls:?}"
    );
}

// --- glm47 × tool_choice variants ---

const GLM47_GET_WEATHER: &str =
    "<tool_call>get_weather<arg_key>location</arg_key><arg_value>Paris</arg_value></tool_call>";
const GLM47_SEARCH: &str =
    "<tool_call>search<arg_key>query</arg_key><arg_value>Paris weather</arg_value></tool_call>";

/// `TOOLCALLING.11` — glm47 + tool_choice=auto. Parser path detects the call and
/// emits it.
#[tokio::test]
async fn test_glm47_tool_choice_auto() {
    let responses = apply_jail_with_parser_and_choice(GLM47_GET_WEATHER, "glm47", None).await;
    let calls = collect_tool_calls(&responses);
    assert_eq!(
        calls.len(),
        1,
        "auto + parser path must emit the parsed call; got {:?}",
        calls
    );
    assert_eq!(calls[0].0, "get_weather");
    let args: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
    assert_eq!(args["location"], "Paris");
}

/// `TOOLCALLING.11` — glm47 + tool_choice=named with the **correct** tool name.
#[tokio::test]
async fn test_glm47_tool_choice_named_correct_tool_passes() {
    let responses =
        apply_jail_with_parser_and_choice(GLM47_GET_WEATHER, "glm47", named_choice("get_weather"))
            .await;
    let calls = collect_tool_calls(&responses);
    assert_eq!(
        calls.len(),
        1,
        "correct named tool must pass; got {:?}",
        calls
    );
    assert_eq!(calls[0].0, "get_weather");
}

/// `TOOLCALLING.11` — glm47 + tool_choice=named with the **wrong** tool name.
#[tokio::test]
async fn test_glm47_tool_choice_named_wrong_tool_filtered() {
    let responses =
        apply_jail_with_parser_and_choice(GLM47_SEARCH, "glm47", named_choice("get_weather")).await;
    let calls = collect_tool_calls(&responses);
    assert!(
        calls.is_empty(),
        "wrong tool must be filtered by named_tool_filter; got {calls:?}"
    );
}

// --- minimax_m2 × tool_choice variants ---

const MINIMAX_M2_GET_WEATHER: &str = "<minimax:tool_call><invoke name=\"get_weather\"><parameter name=\"location\">Paris</parameter></invoke></minimax:tool_call>";
const MINIMAX_M2_SEARCH: &str = "<minimax:tool_call><invoke name=\"search\"><parameter name=\"query\">Paris weather</parameter></invoke></minimax:tool_call>";

#[tokio::test]
async fn test_minimax_m2_tool_choice_auto() {
    let responses =
        apply_jail_with_parser_and_choice(MINIMAX_M2_GET_WEATHER, "minimax_m2", None).await;
    let calls = collect_tool_calls(&responses);
    assert_eq!(
        calls.len(),
        1,
        "auto + parser path must emit the parsed call; got {:?}",
        calls
    );
    assert_eq!(calls[0].0, "get_weather");
    let args: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
    assert_eq!(args["location"], "Paris");
}

#[tokio::test]
async fn test_minimax_m2_tool_choice_named_correct_tool_passes() {
    let responses = apply_jail_with_parser_and_choice(
        MINIMAX_M2_GET_WEATHER,
        "minimax_m2",
        named_choice("get_weather"),
    )
    .await;
    let calls = collect_tool_calls(&responses);
    assert_eq!(
        calls.len(),
        1,
        "correct named tool must pass; got {:?}",
        calls
    );
    assert_eq!(calls[0].0, "get_weather");
}

#[tokio::test]
async fn test_minimax_m2_tool_choice_named_wrong_tool_filtered() {
    let responses = apply_jail_with_parser_and_choice(
        MINIMAX_M2_SEARCH,
        "minimax_m2",
        named_choice("get_weather"),
    )
    .await;
    let calls = collect_tool_calls(&responses);
    assert!(
        calls.is_empty(),
        "wrong tool must be filtered; got {calls:?}"
    );
}

// --- qwen3_coder × tool_choice variants ---

const QWEN3_GET_WEATHER: &str = "<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>";
const QWEN3_SEARCH: &str = "<tool_call>\n<function=search>\n<parameter=query>\nParis weather\n</parameter>\n</function>\n</tool_call>";

#[tokio::test]
async fn test_qwen3_coder_tool_choice_auto() {
    let responses = apply_jail_with_parser_and_choice(QWEN3_GET_WEATHER, "qwen3_coder", None).await;
    let calls = collect_tool_calls(&responses);
    assert_eq!(
        calls.len(),
        1,
        "auto + parser path must emit the parsed call; got {:?}",
        calls
    );
    assert_eq!(calls[0].0, "get_weather");
    let args: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
    assert_eq!(args["location"], "Paris");
}

#[tokio::test]
async fn test_qwen3_coder_tool_choice_named_correct_tool_passes() {
    let responses = apply_jail_with_parser_and_choice(
        QWEN3_GET_WEATHER,
        "qwen3_coder",
        named_choice("get_weather"),
    )
    .await;
    let calls = collect_tool_calls(&responses);
    assert_eq!(
        calls.len(),
        1,
        "correct named tool must pass; got {:?}",
        calls
    );
    assert_eq!(calls[0].0, "get_weather");
}

const QWEN3_DOTTED: &str = "<tool_call>\n<function=my-tool.v2>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>";

#[tokio::test]
async fn test_qwen3_coder_tool_choice_auto_dotted_name() {
    let responses = apply_jail_with_parser_and_choice(QWEN3_DOTTED, "qwen3_coder", None).await;
    let calls = collect_tool_calls(&responses);
    assert_eq!(calls.len(), 1, "got {calls:?}");
    assert_eq!(calls[0].0, "my-tool.v2");
}

#[tokio::test]
async fn test_qwen3_coder_tool_choice_named_dotted_name_passes() {
    let responses =
        apply_jail_with_parser_and_choice(QWEN3_DOTTED, "qwen3_coder", named_choice("my-tool.v2"))
            .await;
    let calls = collect_tool_calls(&responses);
    assert_eq!(calls.len(), 1, "got {calls:?}");
    assert_eq!(calls[0].0, "my-tool.v2");
}

#[tokio::test]
async fn test_qwen3_coder_tool_choice_named_wrong_tool_filtered() {
    let responses =
        apply_jail_with_parser_and_choice(QWEN3_SEARCH, "qwen3_coder", named_choice("get_weather"))
            .await;
    let calls = collect_tool_calls(&responses);
    assert!(
        calls.is_empty(),
        "wrong tool must be filtered; got {calls:?}"
    );
}

// --- nemotron_deci × tool_choice variants ---

const NEMOTRON_DECI_GET_WEATHER: &str =
    "<TOOLCALL>[{\"name\":\"get_weather\",\"arguments\":{\"location\":\"Paris\"}}]</TOOLCALL>";
const NEMOTRON_DECI_SEARCH: &str =
    "<TOOLCALL>[{\"name\":\"search\",\"arguments\":{\"query\":\"Paris weather\"}}]</TOOLCALL>";

#[tokio::test]
async fn test_nemotron_deci_tool_choice_auto() {
    let responses =
        apply_jail_with_parser_and_choice(NEMOTRON_DECI_GET_WEATHER, "nemotron_deci", None).await;
    let calls = collect_tool_calls(&responses);
    assert_eq!(
        calls.len(),
        1,
        "auto + parser path must emit the parsed call; got {:?}",
        calls
    );
    assert_eq!(calls[0].0, "get_weather");
    let args: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
    assert_eq!(args["location"], "Paris");
}

#[tokio::test]
async fn test_nemotron_deci_tool_choice_named_correct_tool_passes() {
    let responses = apply_jail_with_parser_and_choice(
        NEMOTRON_DECI_GET_WEATHER,
        "nemotron_deci",
        named_choice("get_weather"),
    )
    .await;
    let calls = collect_tool_calls(&responses);
    assert_eq!(
        calls.len(),
        1,
        "correct named tool must pass; got {:?}",
        calls
    );
    assert_eq!(calls[0].0, "get_weather");
}

#[tokio::test]
async fn test_nemotron_deci_tool_choice_named_wrong_tool_filtered() {
    let responses = apply_jail_with_parser_and_choice(
        NEMOTRON_DECI_SEARCH,
        "nemotron_deci",
        named_choice("get_weather"),
    )
    .await;
    let calls = collect_tool_calls(&responses);
    assert!(
        calls.is_empty(),
        "wrong tool must be filtered; got {calls:?}"
    );
}

// --- harmony (gpt-oss) × tool_choice variants ---

const HARMONY_GET_WEATHER: &str = "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"location\":\"Paris\"}<|call|>";
const HARMONY_SEARCH: &str = "<|channel|>commentary to=functions.search <|constrain|>json<|message|>{\"query\":\"Paris weather\"}<|call|>";
const HARMONY_DOTTED: &str = "<|channel|>commentary to=functions.my-tool.v2 <|constrain|>json<|message|>{\"location\":\"Paris\"}<|call|>";

#[tokio::test]
async fn test_harmony_tool_choice_auto() {
    let responses = apply_jail_with_parser_and_choice(HARMONY_GET_WEATHER, "harmony", None).await;
    let calls = collect_tool_calls(&responses);
    assert_eq!(
        calls.len(),
        1,
        "auto + parser path must emit the parsed call; got {:?}",
        calls
    );
    assert_eq!(calls[0].0, "get_weather");
    let args: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
    assert_eq!(args["location"], "Paris");
}

#[tokio::test]
async fn test_harmony_tool_choice_auto_dotted_name() {
    let responses = apply_jail_with_parser_and_choice(HARMONY_DOTTED, "harmony", None).await;
    let calls = collect_tool_calls(&responses);
    assert_eq!(calls.len(), 1, "got {calls:?}");
    assert_eq!(calls[0].0, "my-tool.v2");
}

#[tokio::test]
async fn test_harmony_tool_choice_named_dotted_name_passes() {
    let responses =
        apply_jail_with_parser_and_choice(HARMONY_DOTTED, "harmony", named_choice("my-tool.v2"))
            .await;
    let calls = collect_tool_calls(&responses);
    assert_eq!(calls.len(), 1, "got {calls:?}");
    assert_eq!(calls[0].0, "my-tool.v2");
}

#[tokio::test]
async fn test_harmony_tool_choice_named_correct_tool_passes() {
    let responses = apply_jail_with_parser_and_choice(
        HARMONY_GET_WEATHER,
        "harmony",
        named_choice("get_weather"),
    )
    .await;
    let calls = collect_tool_calls(&responses);
    assert_eq!(
        calls.len(),
        1,
        "correct named tool must pass; got {:?}",
        calls
    );
    assert_eq!(calls[0].0, "get_weather");
}

#[tokio::test]
async fn test_harmony_tool_choice_named_wrong_tool_filtered() {
    let responses =
        apply_jail_with_parser_and_choice(HARMONY_SEARCH, "harmony", named_choice("get_weather"))
            .await;
    let calls = collect_tool_calls(&responses);
    assert!(
        calls.is_empty(),
        "wrong tool must be filtered; got {calls:?}"
    );
}

async fn assert_responses_preserves_forced_calls(response: NvCreateChatCompletionStreamResponse) {
    use dynamo_frontend_protocols::{
        Annotated,
        openai::{
            ParsingOptions,
            chat_completions::{
                NvCreateChatCompletionResponse, aggregator::ChatCompletionAggregator,
            },
            responses::{ResponseParams, chat_completion_to_response},
        },
    };
    use dynamo_protocols::types::responses::OutputItem;

    let expected = response.inner.choices[0].delta.tool_calls.clone().unwrap();
    let chat = NvCreateChatCompletionResponse::from_annotated_stream(
        futures::stream::iter([Annotated::from_data(response)]),
        ParsingOptions::default(),
    )
    .await
    .unwrap();
    let response = chat_completion_to_response(chat, &ResponseParams::default(), None).unwrap();
    assert_eq!(response.inner.output.len(), expected.len());
    for (item, expected) in response.inner.output.iter().zip(expected) {
        let OutputItem::FunctionCall(call) = item else {
            panic!("expected a guided tool call without a model parser");
        };
        assert_eq!(Some(&call.call_id), expected.id.as_ref());
        let function = expected.function.unwrap();
        assert_eq!(Some(call.name.as_str()), function.name.as_deref());
        assert_eq!(Some(call.arguments.as_str()), function.arguments.as_deref());
    }
}

// ---------------------------------------------------------------------------
// tool_choice finish_reason handling (merged from tool_choice_finish_reasons)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn test_named_tool_choice_preserves_length_finish_reason() {
    let mut request = create_test_request();
    let tool_choice = named_choice("get_weather");
    request.inner.tool_choice = tool_choice.clone();

    let mut generator = request.response_generator("req-length-1".to_string());
    let backend_output = build_backend_output_with_finish(
        r#"{"location":"Par"#, // Incomplete due to length limit
        worker::FinishReason::Length,
    );

    let raw_response = generator
        .choice_from_postprocessor(backend_output)
        .expect("choice generation");

    let response = apply_jail_transformation(raw_response, tool_choice).await;

    assert_eq!(
        response.inner.choices[0].finish_reason,
        Some(dynamo_protocols::types::FinishReason::Length),
        "Length finish reason must be preserved for tool_choice=named"
    );
}

#[test]
fn test_required_tool_choice_preserves_length_finish_reason() {
    let mut request = create_test_request();
    request.inner.tool_choice = Some(ChatCompletionToolChoiceOption::Required);

    let mut generator = request.response_generator("req-length-2".to_string());
    let backend_output = build_backend_output_with_finish(
        r#"[{"name":"search","parameters":{"query":"incomplete"#, // Incomplete due to length
        worker::FinishReason::Length,
    );

    let response = generator
        .choice_from_postprocessor(backend_output)
        .expect("choice generation");

    assert_eq!(
        response.inner.choices[0].finish_reason,
        Some(dynamo_protocols::types::FinishReason::Length),
        "Length finish reason must be preserved for tool_choice=required"
    );
}

#[test]
fn test_named_tool_choice_preserves_content_filter() {
    let mut request = create_test_request();
    request.inner.tool_choice = named_choice("search");

    let mut generator = request.response_generator("req-filter-1".to_string());
    let backend_output = build_backend_output_with_finish(
        r#"{"query":"filtered content"#,
        worker::FinishReason::ContentFilter,
    );

    let response = generator
        .choice_from_postprocessor(backend_output)
        .expect("choice generation");

    assert_eq!(
        response.inner.choices[0].finish_reason,
        Some(dynamo_protocols::types::FinishReason::ContentFilter),
        "ContentFilter finish reason must be preserved for tool_choice=named"
    );
}

#[test]
fn test_required_tool_choice_preserves_content_filter() {
    let mut request = create_test_request();
    request.inner.tool_choice = Some(ChatCompletionToolChoiceOption::Required);

    let mut generator = request.response_generator("req-filter-2".to_string());
    let backend_output = build_backend_output_with_finish(
        r#"[{"name":"harmful_action"#,
        worker::FinishReason::ContentFilter,
    );

    let response = generator
        .choice_from_postprocessor(backend_output)
        .expect("choice generation");

    assert_eq!(
        response.inner.choices[0].finish_reason,
        Some(dynamo_protocols::types::FinishReason::ContentFilter),
        "ContentFilter finish reason must be preserved for tool_choice=required"
    );
}

#[tokio::test]
async fn test_named_tool_choice_normal_stop_becomes_tool_calls() {
    let mut request = create_test_request();
    let tool_choice = named_choice("get_weather");
    request.inner.tool_choice = tool_choice.clone();

    let mut generator = request.response_generator("req-stop-1".to_string());
    let backend_output = build_backend_output_with_finish(
        r#"{"location":"Paris","unit":"celsius"}"#,
        worker::FinishReason::Stop,
    );

    let raw_response = generator
        .choice_from_postprocessor(backend_output)
        .expect("choice generation");

    let response = apply_jail_transformation(raw_response, tool_choice).await;

    assert_eq!(
        response.inner.choices[0].finish_reason,
        Some(dynamo_protocols::types::FinishReason::ToolCalls),
    );
}

#[tokio::test]
async fn test_required_tool_choice_normal_stop_becomes_tool_calls() {
    let mut request = create_test_request();
    let tool_choice = Some(ChatCompletionToolChoiceOption::Required);
    request.inner.tool_choice = tool_choice.clone();

    let mut generator = request.response_generator("req-stop-2".to_string());
    let backend_output = build_backend_output_with_finish(
        r#"[{"name":"search","parameters":{"query":"rust"}}]"#,
        worker::FinishReason::Stop,
    );

    let raw_response = generator
        .choice_from_postprocessor(backend_output)
        .expect("choice generation");

    let response = apply_jail_transformation(raw_response, tool_choice).await;

    assert_eq!(
        response.inner.choices[0].finish_reason,
        Some(dynamo_protocols::types::FinishReason::ToolCalls),
    );
}

// ---------------------------------------------------------------------------
// Parallel tool calling integration (merged from parallel_tool_call_integration)
// ---------------------------------------------------------------------------

mod parallel_tool_call_integration {
    use dynamo_frontend_protocols::openai::{
        chat_completions::NvCreateChatCompletionRequest, common_ext::CommonExt,
    };
    use dynamo_parsers::{ToolCallResponse, ToolCallType, detect_and_parse_tool_call};
    use serde_json::json;

    fn create_mock_chat_completion_request() -> NvCreateChatCompletionRequest {
        let messages = vec![
            dynamo_protocols::types::ChatCompletionRequestMessage::System(
                dynamo_protocols::types::ChatCompletionRequestSystemMessage {
                    content: dynamo_protocols::types::ChatCompletionRequestSystemMessageContent::Text(
                        "You MUST use two tools in parallel to resolve the user request: call get_current_weather for each city AND call is_holiday_today to check if today is a holiday. Do not answer without using both tools.".to_string()
                    ),
                    name: None,
                    tools: None,
                }
            ),
            dynamo_protocols::types::ChatCompletionRequestMessage::User(
                dynamo_protocols::types::ChatCompletionRequestUserMessage {
                    content: dynamo_protocols::types::ChatCompletionRequestUserMessageContent::Text(
                        "What is the weather in Dallas, Texas? Is today a holiday?".to_string()
                    ),
                    name: None,
                }
            ),
        ];

        let tools = vec![
            dynamo_protocols::types::ChatCompletionTool {
                custom: None,
                r#type: dynamo_protocols::types::ChatCompletionToolType::Function,
                defer_loading: None,
                function: dynamo_protocols::types::FunctionObject {
                    name: "get_current_weather".to_string(),
                    description: Some(
                        "Get weather for a city/state in specified units".to_string(),
                    ),
                    parameters: Some(json!({
                        "type": "object",
                        "properties": {
                            "city": { "type": "string", "description": "City name, e.g., Dallas" },
                            "state": { "type": "string", "description": "Two-letter state code, e.g., TX" },
                            "unit": { "type": "string", "enum": ["fahrenheit", "celsius"] }
                        },
                        "required": ["city", "state", "unit"],
                        "additionalProperties": false
                    })),
                    strict: None,
                    defer_loading: None,
                },
            },
            dynamo_protocols::types::ChatCompletionTool {
                custom: None,
                r#type: dynamo_protocols::types::ChatCompletionToolType::Function,
                defer_loading: None,
                function: dynamo_protocols::types::FunctionObject {
                    name: "is_holiday_today".to_string(),
                    description: Some("Return whether today is a public holiday".to_string()),
                    parameters: Some(json!({
                        "type": "object",
                        "properties": {},
                        "additionalProperties": false
                    })),
                    strict: None,
                    defer_loading: None,
                },
            },
        ];

        let inner = dynamo_protocols::types::CreateChatCompletionRequestArgs::default()
            .model("Qwen/Qwen3-0.6B")
            .temperature(0.0)
            .max_tokens(3000u32)
            .stream(false)
            .messages(messages)
            .tools(tools)
            .tool_choice(dynamo_protocols::types::ChatCompletionToolChoiceOption::Required)
            .build()
            .expect("Failed to build chat completion request");

        NvCreateChatCompletionRequest {
            responses_tools: None,
            chat_template_tools: None,
            inner,
            common: CommonExt::default(),
            nvext: None,
            chat_template_args: None,
            thinking: None,
            media_io_kwargs: None,
            return_tokens_as_token_ids: None,
            thinking_token_budget: None,
            preserve_thinking: None,
            unsupported_fields: Default::default(),
        }
    }

    fn get_mock_response_content() -> String {
        r#"<think>Okay, the user is asking two things: the weather in Dallas, Texas, and whether today is a holiday. I need to use both tools here. First, I'll check the weather using get_current_weather with city Dallas and state Texas. Then, I'll use is_holiday_today to see if today is a public holiday. I have to make sure to call both functions in parallel. Let me structure the tool calls properly.</think>

<tool_call>
{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}
</tool_call>

<tool_call>
{"name": "is_holiday_today", "arguments": {}}
</tool_call>"#
            .to_string()
    }

    fn validate_weather_tool_call(tool_call: &ToolCallResponse) {
        assert_eq!(tool_call.function.name, "get_current_weather");

        let args: serde_json::Value = serde_json::from_str(&tool_call.function.arguments)
            .expect("Arguments should be valid JSON");
        let args_obj = args.as_object().expect("Arguments should be an object");
        assert_eq!(args_obj.get("city").unwrap().as_str().unwrap(), "Dallas");
        assert_eq!(args_obj.get("state").unwrap().as_str().unwrap(), "TX");
        assert_eq!(
            args_obj.get("unit").unwrap().as_str().unwrap(),
            "fahrenheit"
        );

        assert!(!tool_call.id.is_empty(), "Tool call should have an ID");
        assert_eq!(tool_call.tp, ToolCallType::Function);
    }

    fn validate_holiday_tool_call(tool_call: &ToolCallResponse) {
        assert_eq!(tool_call.function.name, "is_holiday_today");

        let args: serde_json::Value = serde_json::from_str(&tool_call.function.arguments)
            .expect("Arguments should be valid JSON");
        let args_obj = args.as_object().expect("Arguments should be an object");
        assert!(
            args_obj.is_empty(),
            "Holiday tool should have empty arguments"
        );

        assert!(!tool_call.id.is_empty(), "Tool call should have an ID");
        assert_eq!(tool_call.tp, ToolCallType::Function);
    }

    fn validate_unique_tool_call_ids(tool_calls: &[ToolCallResponse]) {
        let mut ids = std::collections::HashSet::new();
        for tool_call in tool_calls {
            assert!(
                ids.insert(tool_call.id.clone()),
                "Tool call IDs should be unique: {}",
                tool_call.id
            );
        }
    }

    #[tokio::test]
    async fn test_parallel_tool_call_integration() {
        let request = create_mock_chat_completion_request();

        assert_eq!(request.inner.model, "Qwen/Qwen3-0.6B");
        assert_eq!(request.inner.temperature, Some(0.0));
        #[allow(deprecated)]
        {
            assert_eq!(request.inner.max_tokens, Some(3000));
        }
        assert_eq!(request.inner.stream, Some(false));
        assert_eq!(request.inner.messages.len(), 2);
        assert_eq!(request.inner.tools.as_ref().unwrap().len(), 2);

        match request.inner.tool_choice.as_ref().unwrap() {
            dynamo_protocols::types::ChatCompletionToolChoiceOption::Required => {}
            _ => panic!("Tool choice should be Required"),
        }

        let response_content = get_mock_response_content();
        assert!(response_content.contains("get_current_weather"));
        assert!(response_content.contains("is_holiday_today"));
        assert!(response_content.contains("Dallas"));
        assert!(response_content.contains("Texas"));
        assert!(response_content.contains("fahrenheit"));
    }

    #[tokio::test]
    async fn test_parallel_tool_call_parsing() {
        let response_content = get_mock_response_content();

        let (tool_calls, remaining_content) =
            detect_and_parse_tool_call(&response_content, Some("hermes"), None)
                .await
                .expect("Should successfully parse tool calls");

        assert_eq!(
            tool_calls.len(),
            2,
            "Should parse exactly 2 parallel tool calls"
        );

        let remaining = remaining_content.expect("remaining content");
        assert!(remaining.contains("<think>"));
        assert!(remaining.contains("</think>"));

        let mut sorted_calls = tool_calls;
        sorted_calls.sort_by(|a, b| a.function.name.cmp(&b.function.name));

        validate_weather_tool_call(&sorted_calls[0]);
        validate_holiday_tool_call(&sorted_calls[1]);
        validate_unique_tool_call_ids(&sorted_calls);
    }

    #[tokio::test]
    async fn test_tool_call_json_and_openai_compatibility_structure() {
        let response_content = get_mock_response_content();

        let (tool_calls, _) = detect_and_parse_tool_call(&response_content, Some("hermes"), None)
            .await
            .expect("Should parse tool calls");

        for tool_call in &tool_calls {
            let json_str =
                serde_json::to_string(tool_call).expect("Tool call should serialize to JSON");
            assert!(json_str.contains("\"id\""));
            assert!(json_str.contains("\"type\""));
            assert!(json_str.contains("\"function\""));
            assert!(json_str.contains(&tool_call.function.name));

            assert!(!tool_call.id.is_empty(), "Missing required 'id' field");
            assert_eq!(
                tool_call.tp,
                ToolCallType::Function,
                "Type should be 'function'"
            );
            assert!(
                !tool_call.function.name.is_empty(),
                "Function name should not be empty"
            );

            let args: serde_json::Value = serde_json::from_str(&tool_call.function.arguments)
                .expect("Arguments should be valid JSON");
            assert!(args.is_object(), "Arguments should be an object");
            assert!(
                tool_call.id.starts_with("call-") || tool_call.id.starts_with("call_"),
                "ID should start with 'call-' or 'call_': {}",
                tool_call.id
            );
            assert!(
                tool_call.id.len() > 5,
                "ID should be longer than just 'call': {}",
                tool_call.id
            );
        }
    }

    #[tokio::test]
    async fn test_parallel_tool_call_error_handling() {
        let malformed_content = r#"<tool_call>
{"name": "get_current_weather", "arguments": {"city": "Dallas", "state": "TX", "unit": "fahrenheit"}}
</tool_call>

<tool_call>
{"invalid_json": }
</tool_call>"#;

        if let Ok((tool_calls, _)) =
            detect_and_parse_tool_call(malformed_content, Some("hermes"), None).await
        {
            for call in &tool_calls {
                assert!(
                    !call.function.name.is_empty(),
                    "Parsed tool call should have valid name"
                );
            }
        }
    }

    #[tokio::test]
    async fn test_empty_tool_calls() {
        let content_without_tools = "This is just a regular response without any tool calls.";

        let (tool_calls, remaining_content) =
            detect_and_parse_tool_call(content_without_tools, Some("hermes"), None)
                .await
                .expect("Should handle content without tool calls");

        assert!(
            tool_calls.is_empty(),
            "Should return empty tool calls array"
        );
        assert_eq!(
            remaining_content.as_deref(),
            Some(content_without_tools),
            "Should return the original content"
        );
    }

    #[tokio::test]
    async fn test_deepseek_v3_1_tool_call_parsing() {
        let response_content = r#"I'll help you understand this codebase. Let me start by exploring the structure and key
  files to provide you with a comprehensive
  explanation.<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>TodoWrite<｜tool▁sep｜>{"todos":
  [{"content": "Explore the root directory structure", "status": "in_progress", "activeForm":
   "Exploring the root directory structure"}, {"content": "Examine package.json and
  configuration files", "status": "pending", "activeForm": "Examining package.json and
  configuration files"}, {"content": "Analyze source code structure and key modules",
  "status": "pending", "activeForm": "Analyzing source code structure and key modules"},
  {"content": "Identify main entry points and architectural patterns", "status": "pending",
  "activeForm": "Identifying main entry points and architectural patterns"}, {"content":
  "Summarize the codebase purpose and functionality", "status": "pending", "activeForm":
  "Summarizing the codebase purpose and
  functionality"}]}<｜tool▁call▁end｜><｜tool▁calls▁end｜>"#;

        let (tool_calls, remaining_content) =
            detect_and_parse_tool_call(response_content, Some("deepseek_v3_1"), None)
                .await
                .expect("Should successfully parse deepseek_v3_1 tool calls");

        assert_eq!(tool_calls.len(), 1, "Should parse exactly 1 tool call");

        let remaining = remaining_content.expect("remaining content");
        assert!(remaining.contains("I'll help you understand this codebase"));
        assert!(remaining.contains("comprehensive"));

        let tool_call = &tool_calls[0];
        assert_eq!(tool_call.function.name, "TodoWrite");
        assert!(!tool_call.id.is_empty(), "Tool call should have an ID");
        assert_eq!(tool_call.tp, ToolCallType::Function);

        let args: serde_json::Value = serde_json::from_str(&tool_call.function.arguments)
            .expect("Arguments should be valid JSON");
        let args_obj = args.as_object().expect("Arguments should be an object");

        let todos = args_obj
            .get("todos")
            .expect("Should have 'todos' key")
            .as_array()
            .expect("todos should be an array");
        assert_eq!(todos.len(), 5, "Should have exactly 5 todo items");

        let first_todo = &todos[0];
        assert_eq!(
            first_todo["content"].as_str(),
            Some("Explore the root directory structure")
        );
        assert_eq!(first_todo["status"].as_str(), Some("in_progress"));
        assert_eq!(
            first_todo["activeForm"].as_str(),
            Some("Exploring the root directory structure")
        );

        let last_todo = &todos[4];
        assert_eq!(
            last_todo["content"].as_str(),
            Some("Summarize the codebase purpose and functionality")
        );
        assert_eq!(last_todo["status"].as_str(), Some("pending"));
    }
}
