// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use super::super::*;
use dynamo_model_card_types::parser_family::ConfiguredParsers;
use dynamo_renderer::{
    ChatTemplate, ContextMixins, OAIChatLikeRequest, OAIPromptFormatter, PromptFormatter,
    ergo::ErgoFormatter, mistral::MistralFormatter,
};
use serde_json::{Value, json};

const TEMPLATE: &str = include_str!("../../../../tests/data/muse_spark_open_deferred_tools.jinja");

fn formatter(template: &str) -> std::sync::Arc<dyn OAIPromptFormatter> {
    let config: ChatTemplate = serde_json::from_value(json!({"chat_template":template})).unwrap();
    let PromptFormatter::OAI(formatter) =
        PromptFormatter::from_parts(config, ContextMixins::new(&[]), true).unwrap();
    formatter
}

fn func(name: &str) -> Value {
    json!({"type":"function","name":name,"description":"d","parameters":{"type":"object","properties":{"q":{"type":"string"}}}})
}

fn http_params(request: &NvCreateResponse) -> ResponseParams {
    let loaded: Vec<_> = effective_response_tools(request)
        .unwrap()
        .into_iter()
        .map(|t| t.inner)
        .collect();
    ResponseParams {
        tool_names: Some(ToolNameMap::new(&loaded, Some(&request.inner.input))),
        tools: request
            .inner
            .tools
            .as_ref()
            .map(|tools| tools.iter().map(|tool| tool.inner.clone()).collect()),
        template_tools: request.inner.tools.clone(),
        loaded_tools: loaded,
        tool_choice: request.inner.tool_choice.clone(),
        ..Default::default()
    }
}

fn unary(params: &ResponseParams, name: &str, args: &str) -> anyhow::Result<NvResponse> {
    let response: NvCreateChatCompletionResponse = serde_json::from_value(json!({
        "id":"chat-1", "object":"chat.completion", "created":0, "model":"/model",
        "choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[
            {"id":"call-1","type":"function","function":{"name":name,"arguments":args}}
        ]},"finish_reason":"tool_calls","logprobs":null}]
    }))?;
    chat_completion_to_response(response, params, None)
}

/// `allowed_tools` narrows the backend tools; a legacy template still renders
/// every declared tool.
#[test]
fn allowed_tools_keep_declared_catalog_in_legacy_prompt() {
    let req: NvCreateResponse = serde_json::from_value(json!({"model":"m","input":"hi",
        "tools":[func("alpha"), func("beta")],
        "tool_choice":{"type":"allowed_tools","mode":"auto","tools":[{"type":"function","name":"alpha"}]}}))
    .unwrap();
    let mut chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
    let f = formatter("{{ tools | tojson }}");
    chat.normalize_responses_tools(f.supports_native_tools(&chat))
        .unwrap();
    let inner: Vec<_> = chat
        .inner
        .tools
        .as_ref()
        .unwrap()
        .iter()
        .map(|t| t.function.name.clone())
        .collect();
    let rendered = f.render(&chat).unwrap();
    assert_eq!(inner, vec!["alpha".to_string()]);
    assert!(rendered.contains("alpha"), "{rendered}");
    assert!(
        rendered.contains("beta"),
        "declared tool missing from prompt: {rendered}"
    );
}

/// Python processors receive the declared catalog as `chat_template_tools`
/// while `tools` stays limited to the allowed functions.
#[test]
fn allowed_tools_keep_declared_catalog_for_python_processors() {
    let mut get_time = func("get_time");
    get_time["description"] = json!("Default city is Oslo.");
    let tools = json!([func("get_weather"), get_time]);
    let names = |value: &Value| -> Vec<String> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| tool["function"]["name"].as_str().unwrap().to_string())
            .collect()
    };
    for mode in ["auto", "required"] {
        let req: NvCreateResponse = serde_json::from_value(json!({"model":"m","input":"hi",
            "tools":tools,
            "tool_choice":{"type":"allowed_tools","mode":mode,"tools":[{"type":"function","name":"get_weather"}]}}))
        .unwrap();
        let chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let python = chat
            .python_chat_processor_request_json(Default::default())
            .unwrap();
        assert_eq!(names(&python["tools"]), vec!["get_weather"]);
        assert_eq!(python["tool_choice"], mode);
        let catalog = &python["chat_template_tools"];
        assert_eq!(names(catalog), vec!["get_weather", "get_time"]);
        assert_eq!(
            catalog[1]["function"]["description"],
            "Default city is Oslo."
        );
        assert_eq!(
            catalog[1]["function"]["parameters"]["properties"]["q"]["type"],
            "string"
        );
        assert!(python.get("responses_native_tools").is_none());
        let wire = serde_json::to_value(&chat).unwrap();
        assert!(wire.get("chat_template_tools").is_none());
    }

    let unrestricted: NvCreateResponse =
        serde_json::from_value(json!({"model":"m","input":"hi","tools":tools})).unwrap();
    let chat: NvCreateChatCompletionRequest = unrestricted.try_into().unwrap();
    let python = chat
        .python_chat_processor_request_json(Default::default())
        .unwrap();
    assert!(python.get("chat_template_tools").is_none());
}

#[test]
fn tool_less_responses_do_not_enable_template_tool_instructions() {
    use dynamo_renderer::OAIChatLikeRequest;
    let f = formatter("{% if tools is not none %}TOOLS{% else %}CHAT{% endif %}");
    for tools in [Value::Null, json!([])] {
        for native in [false, true] {
            let request: NvCreateResponse =
                serde_json::from_value(json!({"model":"m","input":"hi","tools":tools})).unwrap();
            let mut chat: NvCreateChatCompletionRequest = request.try_into().unwrap();
            chat.normalize_responses_tools(native).unwrap();
            assert!(chat.tools().is_none());
            assert_eq!(f.render(&chat).unwrap(), "CHAT");
        }
    }
}

#[test]
fn phase_replay_is_independent_of_native_tool_template_support() {
    let template = TEMPLATE.replace("deferred_render_mode", "tool_render_style");
    let f = formatter(&template);
    let request: NvCreateResponse = serde_json::from_value(json!({"model":"m","input":[
        {"role":"assistant","phase":"commentary","content":"Checking."},
        {"role":"assistant","phase":"final_answer","content":"Done."},
        {"role":"user","content":"Continue."}
    ]}))
    .unwrap();
    let mut chat: NvCreateChatCompletionRequest = request.try_into().unwrap();
    chat.normalize_responses_history_phases(true);
    assert!(!f.supports_native_tools(&chat));
    chat.normalize_responses_tools(false).unwrap();
    let prompt = f.render(&chat).unwrap();
    assert!(prompt.contains("assistant to=commentary<|message|>Checking.<|eom|>"));
    assert!(prompt.contains("assistant to=user<|message|>Done.<|eot|>"));
}

/// Native top-level names remain allowed across a namespace collision; the
/// unselected namespace member stays forbidden.
#[test]
fn native_collision_accepts_allowed_top_level_call() {
    let req: NvCreateResponse = serde_json::from_value(json!({"model":"m","input":"hi",
        "tools":[func("search"), {"type":"namespace","name":"web","description":"Web","tools":[func("search")]}],
        "tool_choice":{"type":"allowed_tools","mode":"auto","tools":[{"type":"function","name":"search"}]}}))
    .unwrap();
    let params = http_params(&req);
    let mut chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
    let f = formatter(TEMPLATE);
    let native = f.supports_native_tools(&chat);
    chat.normalize_responses_tools(native).unwrap();
    let inner: Vec<_> = chat
        .inner
        .tools
        .as_ref()
        .unwrap()
        .iter()
        .map(|t| t.function.name.clone())
        .collect();
    let result = unary(&params, "search", r#"{"q":"x"}"#);
    assert!(native);
    assert_eq!(inner, vec!["search".to_string()]);
    let value = serde_json::to_value(result.unwrap()).unwrap();
    assert_eq!(value["output"][0]["name"], "search");
    assert!(value["output"][0]["namespace"].is_null());
    assert!(
        unary(&params, "web.search", r#"{"q":"x"}"#)
            .unwrap_err()
            .to_string()
            .contains("outside allowed_tools")
    );
}

/// Legacy templates retain main's coalesced assistant turns even if the
/// caller replays Responses phase metadata.
#[test]
fn legacy_history_coalescing_ignores_phases() {
    let make = |phase: Option<&str>| {
        let mut msg = json!({"type":"message","role":"assistant","id":"msg_1","status":"completed",
            "content":[{"type":"output_text","text":"C","annotations":[]}]});
        if let Some(phase) = phase {
            msg["phase"] = json!(phase);
        }
        let req: NvCreateResponse = serde_json::from_value(json!({"model":"m","tools":[func("alpha")],"input":[
            {"type":"message","role":"user","content":"hi"},
            {"type":"reasoning","id":"rs_1","summary":[],"content":[{"type":"reasoning_text","text":"R"}]},
            msg,
            {"type":"function_call","call_id":"c1","name":"alpha","arguments":"{}"},
            {"type":"function_call_output","call_id":"c1","output":"ok"}
        ]})).unwrap();
        let mut chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
        chat.normalize_responses_tools(false).unwrap();
        serde_json::to_value(&chat.inner.messages).unwrap()
    };
    let without = make(None);
    let with = make(Some("commentary"));
    let count = |v: &Value| {
        v.as_array()
            .unwrap()
            .iter()
            .filter(|m| m["role"] == "assistant")
            .count()
    };
    assert_eq!(count(&without), 1);
    assert_eq!(with, without);
    assert_eq!(count(&with), 1);
}

/// Freeform input remains byte-exact even when it happens to spell JSON.
#[tokio::test]
async fn custom_input_is_byte_exact_for_json_looking_payloads() {
    use dynamo_error::annotated::Annotated;
    let req: NvCreateResponse = serde_json::from_value(json!({"model":"m","input":"hi",
        "tools":[{"type":"custom","name":"run","description":"d"}]}))
    .unwrap();
    let params = http_params(&req);
    for payload in [
        r#"{"a":1}"#,
        "42",
        r#""quoted""#,
        "plain text",
        "true",
        "null",
    ] {
        let turn = format!(
            "<|start|>assistant to=run<|message|><atem:function_calls><atem:invoke name=\"run\"><atem:parameter name=\"input\">{payload}</atem:parameter></atem:invoke></atem:function_calls><|eom|>"
        );
        let raw: crate::openai::chat_completions::NvCreateChatCompletionStreamResponse = serde_json::from_value(
            json!({"id":"chat-1","object":"chat.completion.chunk","created":0,"model":"/model",
            "choices":[{"index":0,"delta":{"content":turn},"finish_reason":"stop","logprobs":null}]}),
        ).unwrap();
        let chat = crate::openai::chat_completions::DeltaAggregator::apply(
            futures::stream::iter([Annotated::from_data(raw)]),
            crate::openai::ParsingOptions::new(Some("muse_spark".into()), None).with_tools(vec![
                dynamo_parsers::tool_calling::ToolDefinition {
                    name: "run".into(),
                    parameters: Some(custom_tool_parameters()),
                    strict: None,
                },
            ]),
        )
        .await
        .unwrap();
        let args = chat.inner.choices[0]
            .message
            .tool_calls
            .as_ref()
            .map(|c| c[0].function.arguments.clone());
        let out = chat_completion_to_response(chat, &params, None)
            .map(|r| serde_json::to_value(r).unwrap()["output"].to_string())
            .map_err(|e| e.to_string());
        let out: Value = serde_json::from_str(&out.unwrap()).unwrap();
        assert_eq!(out[0]["input"], payload, "args={args:?}");
    }
}

/// Unary and streaming expose the same interleaved reasoning/message order.
#[tokio::test]
async fn unary_and_streaming_preserve_interleaved_reasoning_order() {
    use dynamo_error::annotated::Annotated;
    use futures::StreamExt;
    const TURN: &str = concat!(
        "<|start|>assistant to=self<|message|>R1<|eom|>",
        "<|start|>assistant to=commentary<|message|>C<|eom|>",
        "<|start|>assistant to=self<|message|>R2<|eom|>",
        "<|start|>assistant to=user<|message|>Done.<|eot|>"
    );
    let raw: crate::openai::chat_completions::NvCreateChatCompletionStreamResponse =
        serde_json::from_value(
            json!({"id":"chat-1","object":"chat.completion.chunk","created":0,"model":"/model",
        "choices":[{"index":0,"delta":{"content":TURN},"finish_reason":null,"logprobs":null}]}),
        )
        .unwrap();
    let fin: crate::openai::chat_completions::NvCreateChatCompletionStreamResponse =
        serde_json::from_value(
            json!({"id":"chat-1","object":"chat.completion.chunk","created":0,"model":"/model",
        "choices":[{"index":0,"delta":{"content":""},"finish_reason":"stop","logprobs":null}]}),
        )
        .unwrap();
    let chunks: Vec<_> = crate::openai::chat_completions::unified_parser::apply_stream_with_policy(
        futures::stream::iter([Annotated::from_data(raw), Annotated::from_data(fin)]),
        None,
        crate::openai::GuidedToolConstraint::None,
        dynamo_parsers_v2::unified::UnifiedParserStartingState::None,
        "muse_spark",
        false,
        Default::default(),
    )
    .filter_map(|chunk| async move { chunk.data })
    .collect()
    .await;
    let params = ResponseParams {
        reasoning: Some(serde_json::from_value(json!({"summary":"auto"})).unwrap()),
        ..Default::default()
    };
    let mut converter =
        stream_converter::ResponseStreamConverter::new("/model".into(), params.clone());
    let mut events = converter.emit_start_events();
    for chunk in &chunks {
        events.extend(converter.process_chunk(chunk));
    }
    events.extend(converter.emit_end_events());
    use axum::response::IntoResponse;
    let response = axum::response::Sse::new(futures::stream::iter(events)).into_response();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let parsed: Vec<Value> = std::str::from_utf8(&bytes)
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let completed = &parsed.last().unwrap()["response"]["output"];
    let stream_items: Vec<String> = completed
        .as_array()
        .unwrap()
        .iter()
        .map(|i| {
            format!(
                "{}:{}",
                i["type"],
                i.get("phase").cloned().unwrap_or(Value::Null)
            )
        })
        .collect();
    let chat = crate::openai::chat_completions::DeltaAggregator::apply(
        futures::stream::iter(chunks.into_iter().map(Annotated::from_data)),
        Default::default(),
    )
    .await
    .unwrap();
    let unary =
        serde_json::to_value(chat_completion_to_response(chat, &params, None).unwrap()).unwrap();
    let unary_shape: Vec<_> = unary["output"]
        .as_array()
        .unwrap()
        .iter()
        .map(|i| {
            format!(
                "{}:{}",
                i["type"],
                i.get("phase").cloned().unwrap_or(Value::Null)
            )
        })
        .collect();
    assert_eq!(unary_shape, stream_items);
    assert_eq!(unary["output"][0]["content"][0]["text"], "R1");
    assert_eq!(unary["output"][2]["content"][0]["text"], "R2");
    assert_eq!(unary["output"][3]["content"][0]["text"], "Done.");
}

/// Phase metadata must not hide typed images from the media collector.
#[test]
fn phased_history_keeps_typed_images_for_media_collection() {
    use dynamo_renderer::OAIChatLikeRequest;
    let req: NvCreateResponse = serde_json::from_value(json!({"model":"m","input":[
        {"type":"message","role":"assistant","id":"msg_1","status":"completed","phase":"final_answer",
         "content":[{"type":"output_text","text":"Earlier.","annotations":[]}]},
        {"type":"message","role":"user","content":[
            {"type":"input_text","text":"What is in this image?"},
            {"type":"input_image","image_url":"data:image/png;base64,iVBORw0KGgo=","detail":"auto"}]}
    ]})).unwrap();
    let chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
    let has_image = serde_json::to_string(&chat.inner.messages)
        .unwrap()
        .contains("image_url");
    assert!(has_image);
    assert!(chat.typed_messages().is_some());
}

#[test]
fn allowed_tools_keep_declared_native_namespace_members() {
    let req: NvCreateResponse = serde_json::from_value(json!({"model":"m","input":"hi",
        "tools":[{"type":"namespace","name":"web","description":"Web","defer_loading":true,"tools":[func("alpha"),func("beta")]}],
        "tool_choice":{"type":"allowed_tools","mode":"auto","tools":[{"type":"function","name":"alpha","namespace":"web"}]}})).unwrap();
    let chat: NvCreateChatCompletionRequest = req.clone().try_into().unwrap();
    let python = chat
        .python_chat_processor_request_json(Default::default())
        .unwrap();
    assert!(python.get("responses_native_tools").is_some());
    assert!(python.get("chat_template_tools").is_none());
    for template in [TEMPLATE, "{{ tools | tojson }}"] {
        let f = formatter(template);
        let mut chat: NvCreateChatCompletionRequest = req.clone().try_into().unwrap();
        chat.normalize_responses_tools(f.supports_native_tools(&chat))
            .unwrap();
        // The native namespace is deferred, so use name-only mode to make the
        // member set visible in the rendered prompt as well as its metadata.
        chat.chat_template_args
            .get_or_insert_default()
            .insert("deferred_render_mode".into(), json!("tool_name_only"));
        let rendered = f.render(&chat).unwrap();
        assert!(rendered.contains("alpha"), "{rendered}");
        assert!(rendered.contains("beta"), "{rendered}");
        assert_eq!(chat.inner.tools.as_ref().unwrap().len(), 1);
    }
}

#[test]
fn custom_allowed_tools_accept_text_and_grammar_formats() {
    for format in [
        json!({"type":"text"}),
        json!({"type":"grammar","syntax":"regex","definition":"[a-z]+"}),
        json!({"type":"grammar","syntax":"lark","definition":"start: \"patch\""}),
    ] {
        let req: NvCreateResponse = serde_json::from_value(json!({
            "model":"m","input":"hi",
            "tools":[{"type":"custom","name":"run","format":format}],
            "tool_choice":{"type":"allowed_tools","mode":"auto","tools":[{"type":"custom","name":"run"}]}
        })).unwrap();
        let chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
        let tool = &chat.inner.tools.as_ref().unwrap()[0];
        assert_eq!(tool.function.name, "run");
        assert_eq!(
            tool.function.parameters.as_ref().unwrap()["properties"]["input"]["type"],
            "string"
        );
        assert_ne!(tool.function.strict, Some(true));
        let declared = &chat.responses_tools.as_ref().unwrap().declared_tools[0];
        assert_eq!(serde_json::to_value(declared).unwrap()["format"], format);
    }
}

#[test]
fn native_tool_support_alone_does_not_enable_phase_replay_for_other_models() {
    let req: NvCreateResponse = serde_json::from_value(json!({"model":"m","input":[
        {"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"R"}]},
        {"role":"assistant","phase":"commentary","content":"C"}
    ]}))
    .unwrap();
    let mut chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
    chat.normalize_responses_history_phases(false);
    chat.normalize_responses_tools(true).unwrap();
    assert_eq!(chat.inner.messages.len(), 1);
    assert!(
        chat.responses_tools
            .as_ref()
            .unwrap()
            .history_phases
            .is_empty()
    );
    chat.normalize_responses_history_phases(true);
    chat.normalize_responses_tools(true).unwrap();
    assert_eq!(chat.inner.messages.len(), 2);
    assert_eq!(
        chat.responses_tools.as_ref().unwrap().history_phases.len(),
        1
    );
}

#[test]
fn python_history_defaults_to_legacy_coalescing_before_model_selection() {
    for extra_system in [false, true] {
        let request = |phase: bool| -> NvCreateResponse {
            let mut message = json!({"role":"assistant","content":"Checking."});
            if phase {
                message["phase"] = json!("commentary");
            }
            let mut input = vec![];
            if extra_system {
                input.push(json!({"role":"developer","content":"Developer rules"}));
            }
            input.extend([
                json!({"role":"user","content":[{"type":"input_text","text":"Look"},
                    {"type":"input_image","image_url":"https://example.com/a.png","detail":"auto"}]}),
                json!({"type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"R"}]}),
                message,
                json!({"type":"function_call","call_id":"call-1","name":"alpha","arguments":"{}"}),
                json!({"type":"function_call_output","call_id":"call-1","output":"ok"}),
                json!({"role":"user","content":"Continue"}),
            ]);
            let mut body = json!({"model":"m","tools":[func("alpha")],"input":input});
            if extra_system {
                body["instructions"] = json!("System rules");
            }
            serde_json::from_value(body).unwrap()
        };
        let phased: NvCreateChatCompletionRequest = request(true).try_into().unwrap();
        let plain: NvCreateChatCompletionRequest = request(false).try_into().unwrap();
        assert_eq!(
            serde_json::to_value(&phased.inner.messages).unwrap(),
            serde_json::to_value(&plain.inner.messages).unwrap(),
            "model-independent conversion must retain legacy history"
        );
        let python = phased
            .python_chat_processor_request_json(Default::default())
            .unwrap();
        assert_eq!(
            python["messages"],
            serde_json::to_value(&plain.inner.messages).unwrap()
        );
        assert!(python.get("responses_history_phases").is_none());
        for (tool, reasoning) in [(Some("muse_spark_open"), None), (None, Some("muse_spark"))] {
            let config = ConfiguredParsers {
                tool_call_parser: tool,
                reasoning_parser: reasoning,
            };
            let spark = phased.python_chat_processor_request_json(config).unwrap();
            assert_eq!(
                spark["responses_history_phases"],
                json!([null, "commentary", null])
            );
            assert_eq!(
                spark["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|m| m["role"] == "assistant")
                    .count(),
                3
            );
            assert_eq!(
                spark["messages"][0]["role"],
                if extra_system { "system" } else { "user" }
            );
        }
        // Even a previously selected phase view cannot leak to another model.
        let mut reused = phased;
        reused.normalize_responses_history_phases(true);
        let other = ConfiguredParsers {
            reasoning_parser: Some("qwen3"),
            ..Default::default()
        };
        assert_eq!(
            reused.python_chat_processor_request_json(other).unwrap()["messages"],
            python["messages"]
        );
    }
}

#[test]
fn unary_boundaries_preserve_aggregate_reasoning_and_refusal() {
    use crate::openai::chat_completions::{MessageBoundary, ResponseOutputEvent};
    for ordered_reasoning in [false, true] {
        let mut chat: NvCreateChatCompletionResponse=serde_json::from_value(json!({
            "id":"chat-r","object":"chat.completion","created":0,"model":"m",
            "choices":[{"index":0,"message":{"role":"assistant","reasoning_content":"Aggregate thought","content":"Cannot comply.","refusal":"Unsafe request"},"finish_reason":"stop","logprobs":null}]
        })).unwrap();
        if ordered_reasoning {
            chat.response_events
                .push(ResponseOutputEvent::Reasoning("Ordered thought".into()));
        }
        chat.response_events.extend([
            ResponseOutputEvent::Boundary(MessageBoundary::Start(MessagePhase::FinalAnswer)),
            ResponseOutputEvent::Text("Cannot comply.".into()),
            ResponseOutputEvent::Boundary(MessageBoundary::End),
        ]);
        let params = ResponseParams {
            reasoning: Some(serde_json::from_value(json!({"summary":"auto"})).unwrap()),
            ..Default::default()
        };
        let value = serde_json::to_value(chat_completion_to_response(chat, &params, None).unwrap())
            .unwrap();
        let items = value["output"].as_array().unwrap();
        let thoughts: Vec<_> = items.iter().filter(|i| i["type"] == "reasoning").collect();
        assert_eq!(thoughts.len(), 1, "reasoning lost or duplicated: {value}");
        assert_eq!(
            thoughts[0]["content"][0]["text"],
            if ordered_reasoning {
                "Ordered thought"
            } else {
                "Aggregate thought"
            }
        );
        let message = items.iter().find(|i| i["type"] == "message").unwrap();
        assert_eq!(message["phase"], "final_answer");
        assert_eq!(message["content"][0]["text"], "Cannot comply.");
        assert!(
            items
                .iter()
                .filter(|i| i["type"] == "message")
                .flat_map(|i| i["content"].as_array().unwrap())
                .any(|c| c["refusal"] == "Unsafe request"),
            "refusal lost: {value}"
        );
    }
}

fn prompt_tools(
    formatter: &dyn OAIPromptFormatter,
    chat: &NvCreateChatCompletionRequest,
    start: &str,
    end: &str,
) -> Value {
    let prompt = formatter.render(chat).unwrap();
    let tools = prompt
        .split_once(start)
        .unwrap()
        .1
        .split_once(end)
        .unwrap()
        .0;
    serde_json::from_str(tools).unwrap()
}

fn tool_names(tools: &Value) -> Vec<&str> {
    tools
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["function"]["name"].as_str().unwrap())
        .collect()
}

#[test]
fn allowed_tools_keep_full_raw_catalog_for_native_formatters() {
    use crate::openai::tools::get_json_schema_from_tools;

    for mode in ["auto", "required"] {
        let req: NvCreateResponse = serde_json::from_value(json!({
            "model":"m", "input":"hi", "tools":[func("lookup"),
                {"type":"namespace","name":"fs","description":"Files","tools":[func("read"),func("write")]},
                {"type":"namespace","name":"db","description":"Database","tools":[func("read")]}
            ],
            "tool_choice":{"type":"allowed_tools","mode":mode,"tools":[
                {"type":"function","namespace":"fs","name":"read"}
            ]}
        })).unwrap();
        let mut chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
        chat.normalize_responses_tools(false).unwrap();
        let raw = serde_json::to_value(chat.raw_tools().unwrap()).unwrap();
        let expected = ["lookup", "fs__read", "write", "db__read"];
        assert_eq!(tool_names(&raw), expected);
        let callable = chat.inner.tools.as_ref().unwrap();
        assert_eq!(callable.len(), 1);
        assert_eq!(callable[0].function.name, "fs__read");
        assert_eq!(serde_json::to_value(&chat.inner.tool_choice).unwrap(), mode);
        let schema = get_json_schema_from_tools(
            chat.inner.tool_choice.as_ref(),
            chat.inner.tools.as_deref(),
            None,
        )
        .unwrap();
        if mode == "required" {
            let schema = schema.unwrap();
            let alternatives = schema["items"]["anyOf"].as_array().unwrap();
            assert_eq!(alternatives.len(), 1);
            assert_eq!(
                alternatives[0]["properties"]["name"]["enum"],
                json!(["fs__read"])
            );
        } else {
            assert!(schema.is_none());
        }

        let formatters: [(Box<dyn OAIPromptFormatter>, &str, &str); 2] = [
            (Box::new(ErgoFormatter), "```json\n", "\n```"),
            (
                Box::new(MistralFormatter::new(13, None).unwrap()),
                "[AVAILABLE_TOOLS]",
                "[/AVAILABLE_TOOLS]",
            ),
        ];
        for (formatter, start, end) in formatters {
            let rendered = prompt_tools(formatter.as_ref(), &chat, start, end);
            assert_eq!(tool_names(&rendered), expected);
        }
    }
}

#[test]
fn named_namespace_choice_matches_raw_alias_in_native_prompt() {
    let req: NvCreateResponse = serde_json::from_value(json!({
        "model":"m", "input":"hi", "tools":[
            {"type":"namespace","name":"fs","description":"Files","tools":[func("read")]},
            {"type":"namespace","name":"db","description":"Database","tools":[func("read")]}
        ],
        "tool_choice":{"type":"function","name":"fs.read"}
    }))
    .unwrap();
    let mut chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
    chat.normalize_responses_tools(false).unwrap();
    let raw = serde_json::to_value(chat.raw_tools().unwrap()).unwrap();
    assert_eq!(tool_names(&raw), ["fs__read", "db__read"]);
    let choice = serde_json::to_value(chat.tool_choice().unwrap()).unwrap();
    assert_eq!(choice["function"]["name"], "fs__read");
    let rendered = prompt_tools(&ErgoFormatter, &chat, "```json\n", "\n```");
    assert_eq!(tool_names(&rendered), ["fs__read"]);
}

#[test]
fn native_raw_tools_preserve_unrepaired_schema_for_responses_and_chat() {
    let response: NvCreateResponse = serde_json::from_value(json!({
        "model":"m", "input":"hi", "tools":[
            {"type":"function","name":"lookup","parameters":{}}
        ]
    }))
    .unwrap();
    let chat: NvCreateChatCompletionRequest = serde_json::from_value(json!({
        "model":"m", "messages":[{"role":"user","content":"hi"}], "tools":[
            {"type":"function","function":{"name":"lookup","parameters":{}}}
        ]
    }))
    .unwrap();
    let formatter = MistralFormatter::new(13, None).unwrap();
    for request in [
        NvCreateChatCompletionRequest::try_from(response).unwrap(),
        chat,
    ] {
        let raw = serde_json::to_value(request.raw_tools().unwrap()).unwrap();
        assert_eq!(raw[0]["function"]["parameters"], json!({}));
        let repaired = serde_json::to_value(request.tools().unwrap()).unwrap();
        assert_ne!(
            repaired[0]["function"]["parameters"],
            raw[0]["function"]["parameters"]
        );
        let rendered = prompt_tools(
            &formatter,
            &request,
            "[AVAILABLE_TOOLS]",
            "[/AVAILABLE_TOOLS]",
        );
        assert_eq!(tool_names(&rendered), ["lookup"]);
        assert_eq!(rendered[0]["function"]["parameters"], json!({}));
    }
}

#[test]
fn python_responses_catalog_preserves_aliases_and_allowed_subset() {
    for namespaced in [false, true] {
        for mode in ["auto", "required"] {
            let (tools, selected) = if namespaced {
                (
                    json!([
                        func("fs__read"),
                        {"type":"namespace","name":"fs","description":"Files","defer_loading":true,
                         "tools":[func("read"), func("write")]},
                        {"type":"namespace","name":"db","description":"Database","tools":[func("read")]}
                    ]),
                    json!({"type":"function","namespace":"fs","name":"read"}),
                )
            } else {
                (
                    json!([func("read"), func("reference")]),
                    json!({"type":"function","name":"read"}),
                )
            };
            let req: NvCreateResponse = serde_json::from_value(json!({
                "model":"m", "input":"hi", "tools":tools,
                "tool_choice":{"type":"allowed_tools","mode":mode,"tools":[selected]}
            }))
            .unwrap();
            let chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
            let before = serde_json::to_value(&chat).unwrap();
            let full_catalog = chat.declared_template_tools().unwrap();
            let payload = chat
                .python_chat_processor_request_json(Default::default())
                .unwrap();
            assert_eq!(payload["responses_declared_template_tools"], full_catalog);
            assert_eq!(payload["tools"], before["tools"]);
            assert_eq!(payload["tool_choice"], before["tool_choice"]);
            assert_eq!(payload["messages"], before["messages"]);
            assert!(payload.get("chat_template_tools").is_none());
            let callable = payload["tools"].as_array().unwrap();
            assert_eq!(callable.len(), 1);
            let alias = callable[0]["function"]["name"].as_str().unwrap();
            let names = tool_names(&full_catalog);
            assert_eq!(names.len(), if namespaced { 4 } else { 2 });
            assert_eq!(names.iter().filter(|name| **name == alias).count(), 1);
            if namespaced {
                assert_ne!(
                    alias, "fs__read",
                    "top-level collision must retain its own alias"
                );
                assert!(names.contains(&"fs__read"));
                assert_eq!(
                    payload["responses_native_tools"]["template_tools"][1]["type"],
                    "namespace"
                );
            } else {
                assert_eq!(names, ["read", "reference"]);
                assert!(payload.get("responses_native_tools").is_none());
            }
        }
    }
}

#[test]
fn python_catalog_metadata_keeps_native_tool_views_separate() {
    let req: NvCreateResponse = serde_json::from_value(json!({
        "model":"m", "input":"hi", "tools":[
            {"type":"namespace","name":"fs","description":"Files","tools":[func("read")]},
            {"type":"namespace","name":"db","description":"Database","tools":[func("read")]}
        ],
        "tool_choice":{"type":"function","name":"fs.read"}
    }))
    .unwrap();
    let chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
    let before = serde_json::to_value(&chat).unwrap();
    let mut native = chat.clone();
    native.normalize_responses_tools(true).unwrap();
    let native = serde_json::to_value(native).unwrap();
    for parser in [None, Some("mistral"), Some("muse_spark_open")] {
        let config = ConfiguredParsers {
            tool_call_parser: parser,
            ..Default::default()
        };
        let payload = chat.python_chat_processor_request_json(config).unwrap();
        assert!(payload.get("responses_declared_template_tools").is_none());
        assert_eq!(payload["tools"], chat.declared_template_tools().unwrap());
        for field in ["tools", "tool_choice", "messages"] {
            assert_eq!(payload[field], before[field], "outer {field}: {parser:?}");
            assert_eq!(
                payload["responses_native_tools"][field], native[field],
                "native {field}: {parser:?}"
            );
        }
        assert_eq!(
            payload["responses_native_tools"]["render_named_tool_eagerly"],
            parser == Some("muse_spark_open")
        );
        assert!(payload.get("chat_template_tools").is_none());
    }
}

#[test]
fn loaded_search_tools_keep_aliases_in_native_prompts_and_python_catalogs() {
    for namespaced in [false, true] {
        for restricted in [false, true] {
            let loaded = if namespaced {
                json!([
                    {"type":"namespace","name":"fs","tools":[func("status")]},
                    {"type":"namespace","name":"db","tools":[func("status")]}
                ])
            } else {
                json!([func("status")])
            };
            let selected = if namespaced && restricted {
                json!({"type":"function","namespace":"fs","name":"status"})
            } else if namespaced {
                json!({"type":"function","name":"fs.status"})
            } else {
                json!({"type":"function","name":"status"})
            };
            let choice = if restricted {
                json!({"type":"allowed_tools","mode":"required","tools":[selected]})
            } else {
                selected
            };
            let req: NvCreateResponse = serde_json::from_value(json!({
                "model":"m", "tools":[{"type":"tool_search","execution":"client"}],
                "tool_choice":choice,
                "input":[
                    {"role":"user","content":"Find status"},
                    {"type":"tool_search_call","call_id":"search-1","execution":"client","arguments":{}},
                    {"type":"tool_search_output","call_id":"search-1","execution":"client","tools":loaded}
                ]
            })).unwrap();
            let mut chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
            chat.normalize_responses_tools(false).unwrap();
            let expected = if namespaced {
                vec!["tool_search", "fs__status", "db__status"]
            } else {
                vec!["tool_search", "status"]
            };
            let raw = serde_json::to_value(chat.raw_tools().unwrap()).unwrap();
            assert_eq!(tool_names(&raw), expected);
            let payload = chat
                .python_chat_processor_request_json(Default::default())
                .unwrap();
            let catalog = payload
                .get("responses_declared_template_tools")
                .unwrap_or(&payload["tools"]);
            assert_eq!(tool_names(catalog), expected);
            assert_eq!(
                payload.get("responses_declared_template_tools").is_some(),
                restricted
            );
            if restricted {
                assert_eq!(payload["tools"].as_array().unwrap().len(), 1);
            }
            let ergo = prompt_tools(&ErgoFormatter, &chat, "```json\n", "\n```");
            if restricted {
                assert_eq!(tool_names(&ergo), expected);
            } else {
                assert_eq!(
                    tool_names(&ergo),
                    [if namespaced { "fs__status" } else { "status" }]
                );
            }
            let mistral = prompt_tools(
                &MistralFormatter::new(13, None).unwrap(),
                &chat,
                "[AVAILABLE_TOOLS]",
                "[/AVAILABLE_TOOLS]",
            );
            assert_eq!(tool_names(&mistral), expected);
        }
    }
}

#[test]
fn python_catalog_omits_duplicate_complete_tool_metadata() {
    for native in [false, true] {
        let req: NvCreateResponse = serde_json::from_value(json!({
            "model":"m", "input":"hi", "tools":[func("first"),func("second")]
        }))
        .unwrap();
        let mut chat: NvCreateChatCompletionRequest = req.try_into().unwrap();
        chat.normalize_responses_tools(native).unwrap();
        let payload = chat
            .python_chat_processor_request_json(Default::default())
            .unwrap();
        assert!(payload.get("responses_declared_template_tools").is_none());
        assert_eq!(tool_names(&payload["tools"]), ["first", "second"]);
    }
}
