// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::test_fixtures::preprocessed_budget_request;
use super::*;
use dynamo_frontend_protocols::annotations::ANNOTATION_LLM_METRICS;
use dynamo_frontend_protocols::worker::preprocessor::MultimodalData;
use dynamo_frontend_protocols::worker::{OutputOptions, SamplingOptions, StopConditions};
use dynamo_frontend_protocols::{
    nvext::AGENT_CONTEXT_CONTEXT_KEY, worker::preprocessor::AgentContext,
};
use dynamo_model_card::local_model::runtime_config::TOKEN_BUDGET_RUNTIME_KEY;
use dynamo_protocols::types::{
    ChatChoiceStream, ChatCompletionStreamResponseDelta, CreateChatCompletionStreamResponse,
    FinishReason, Role,
};
use std::path::PathBuf;

#[test]
fn video_routing_startup_does_not_claim_active_routing() {
    use std::io::{Read, Seek, SeekFrom};

    for frontend_video_decoding in [false, true] {
        let mut output = tempfile::tempfile().unwrap();
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_writer(output.try_clone().unwrap())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            log_video_routing_capability("test-model", "qwen3_vl", frontend_video_decoding);
        });
        output.seek(SeekFrom::Start(0)).unwrap();
        let mut logs = String::new();
        output.read_to_string(&mut logs).unwrap();

        assert!(logs.contains("video routing processor available"));
        assert!(logs.contains("KV router mode and eligible requests"));
        assert!(logs.contains(&format!(
            "frontend_video_decoding={frontend_video_decoding}"
        )));
        assert!(!logs.contains("exact video-aware KV routing enabled"));
        assert_eq!(
            logs.contains("video requests use text-prefix routing"),
            !frontend_video_decoding
        );
    }
}

#[tokio::test]
async fn gpt_oss_disabled_aliases_keep_reasoning_separate() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::gpt_oss_disabled_aliases_keep_reasoning_separate"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }
    let mut preprocessor = Arc::try_unwrap(mock_llama_preprocessor()).ok().unwrap();
    preprocessor.tool_call_parser = Some("harmony".into());
    preprocessor.runtime_config.reasoning_parser = Some("gpt_oss".into());
    let input = "<|channel|>analysis<|message|>private thought<|end|><|start|>assistant<|channel|>final<|message|>answer<|return|>";
    for (alias_index, args) in [
        serde_json::json!({}),
        serde_json::json!({"thinking": false}),
        serde_json::json!({"enable_thinking": false}),
        serde_json::json!({"thinking_mode": "disabled"}),
    ]
    .into_iter()
    .enumerate()
    {
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(serde_json::json!({
                "model": "test", "messages": [{"role": "user", "content": "hello"}],
                "chat_template_kwargs": args,
            }))
            .unwrap();
        OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some("gpt_oss"), Some("harmony"));
        preprocessor.validate_model_request(&request).unwrap();
        let reasoning_disabled = OpenAIPreprocessor::request_disables_reasoning_with_family(
            &request,
            Some("harmony"),
            Some("gpt_oss"),
            None,
            Some("gpt_oss"),
        );
        let batch = dynamo_frontend_protocols::openai::chat_completions::unified_parser::parse_complete_with_policy(
            "gpt_oss", input, &dynamo_frontend_protocols::openai::GuidedToolConstraint::None, &[],
            dynamo_frontend_protocols::openai::chat_completions::unified_parser::UnifiedRequestPolicy {
                reasoning_disabled, ..Default::default()
            },
        ).unwrap();
        assert_eq!(
            (batch.text.as_str(), batch.reasoning.as_str()),
            ("answer", "private thought"),
            "args={args}"
        );
        let mut chunk = chat_stream_chunk(0, None);
        let choice = &mut chunk.data.as_mut().unwrap().inner.choices[0];
        choice.delta.content = Some(ChatCompletionMessageContent::Text(input.into()));
        choice.finish_reason = Some(FinishReason::Stop);
        let output = preprocessor
            .postprocessor_parsing_stream(futures::stream::iter([chunk]), &request, false, false)
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        let (content, reasoning) = gpt_oss_stream_text(&output);
        assert_eq!(content, "answer", "args={args}");
        assert_eq!(reasoning, "private thought", "args={args}");

        if alias_index == 0 {
            for split in 0..=input.len() {
                let chunks =
                    [(&input[..split], false), (&input[split..], true)].map(|(text, terminal)| {
                        let mut chunk = chat_stream_chunk(0, None);
                        let choice = &mut chunk.data.as_mut().unwrap().inner.choices[0];
                        choice.delta.content =
                            Some(ChatCompletionMessageContent::Text(text.into()));
                        choice.finish_reason = terminal.then_some(FinishReason::Stop);
                        chunk
                    });
                let output = preprocessor
                    .postprocessor_parsing_stream(
                        futures::stream::iter(chunks),
                        &request,
                        false,
                        false,
                    )
                    .unwrap()
                    .collect::<Vec<_>>()
                    .await;
                let (content, reasoning) = gpt_oss_stream_text(&output);
                assert_eq!(content, "answer", "args={args} split={split}");
                assert_eq!(reasoning, "private thought", "args={args} split={split}");
            }
        }
    }
}

#[test]
fn gpt_oss_prefill_does_not_retain_plain_continued_message_bodies() {
    let header = "<|start|>assistant<|channel|>final<|message|>";
    let prompt = format!("{header}{}", "x".repeat(64 * 1024));
    let prefill = OpenAIPreprocessor::prompt_reasoning_prefill_for_parsers(
        None,
        Some("gpt_oss"),
        Some(&prompt),
    );

    assert_eq!(
        prefill.prefix.as_deref().map(str::len),
        Some(header.len()),
        "plain message body is irrelevant to the parser seed"
    );

    for body in ["quoted marker <|ghissue|> remains structural", "partial <|"] {
        let structural_prompt = format!("{header}{body}");
        let structural_prefill = OpenAIPreprocessor::prompt_reasoning_prefill_for_parsers(
            None,
            Some("gpt_oss"),
            Some(&structural_prompt),
        );
        assert_eq!(
            structural_prefill.prefix.as_deref().map(str::len),
            Some(structural_prompt.len()),
            "marker-bearing bodies must retain their parser state"
        );
    }

    let incomplete_header = "<|start|>assistant to=";
    let incomplete_prefill = OpenAIPreprocessor::prompt_reasoning_prefill_for_parsers(
        None,
        Some("gpt_oss"),
        Some(incomplete_header),
    );
    assert_eq!(
        incomplete_prefill.prefix.as_deref(),
        Some(incomplete_header),
        "incomplete headers must remain intact"
    );
}

// The parser corpus cannot exercise preprocessing seed compaction.
#[test]
fn gpt_oss_tool_prefill_preserves_consumed_json_state() {
    use dynamo_frontend_protocols::openai::chat_completions::unified_parser::{
        ChoiceState, StreamPrefill,
    };
    use dynamo_parsers_v2::{
        UnifiedParserEvent, UnifiedParserStartingState, UnifiedToolOutputMode,
    };
    for header in [
        "<|start|>assistant to=functions.lookup<|channel|>commentary<|message|>",
        "<|start|>assistant<|channel|>commentary to=functions.lookup<|message|>",
        "<|start|>assistant to=functions.lookup<|channel|>analysis<|message|>",
    ] {
        for (body, input, expected_arguments, expected_completed) in [
            ("{\"q\":\"hé", "llo🙂\"}<|call|>", "llo🙂\"}", 1),
            ("{\"q\":\"hello\"}", "<|call|>", "", 1),
            ("not-json", "<|call|>", "", 0),
        ] {
            let prompt = format!("{header}{body}");
            let prefill = OpenAIPreprocessor::prompt_reasoning_prefill_for_parsers(
                Some("harmony"),
                Some("gpt_oss"),
                Some(&prompt),
            );
            assert_eq!(prefill.prefix.as_deref(), Some(prompt.as_str()));
            for split in (0..=input.len()).filter(|at| input.is_char_boundary(*at)) {
                let mut state = ChoiceState::new(
                    "gpt_oss",
                    &[],
                    StreamPrefill {
                        starting_state: UnifiedParserStartingState::None,
                        prefix: prefill.prefix.clone(),
                    },
                    UnifiedToolOutputMode::Native,
                    true,
                    dynamo_parsers_v2::ArgumentFraming::default(),
                )
                .unwrap();
                let mut events = state.push(&input[..split]);
                events.extend(state.push(&input[split..]));
                events.extend(state.finish());
                let mut arguments = String::new();
                let mut completed = 0;
                for event in events {
                    let UnifiedParserEvent::ToolCall(call) = event else {
                        panic!("continued tool body must not become text or reasoning");
                    };
                    assert_eq!(call.tool_index, 0);
                    assert!(
                        call.name.is_none(),
                        "consumed tool name must not be replayed"
                    );
                    arguments.push_str(&call.arguments);
                    completed += usize::from(call.complete);
                }
                assert_eq!(
                    arguments, expected_arguments,
                    "header={header} split={split}"
                );
                assert_eq!(
                    completed, expected_completed,
                    "header={header} split={split}"
                );
            }
        }
    }
}

// The corpus cannot install preprocessing guidance or render a continued request.
#[tokio::test]
async fn gpt_oss_structural_array_ignores_consumed_tool_recipient() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::gpt_oss_structural_array_ignores_consumed_tool_recipient"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }
    let mut preprocessor = Arc::try_unwrap(mock_llama_preprocessor()).ok().unwrap();
    preprocessor.tool_call_parser = Some("harmony".into());
    preprocessor.runtime_config.reasoning_parser = Some("gpt_oss".into());
    preprocessor.runtime_config.structural_tag = Some(Default::default());
    let input = "<|end|><|start|>assistant<|channel|>final<|message|>[{\"name\":\"lookup\",\"parameters\":{\"q\":\"x\"}}]<|return|>";
    for channel in ["commentary", "analysis"] {
        preprocessor.formatter = test_prompt_formatter(&format!(
            "{{% for message in messages %}}<|start|>{{{{ message.role }}}} to=functions.lookup<|channel|>{channel}<|message|>{{{{ message.content }}}}<|return|>{{% endfor %}}"
        ));
        for body in ["{\"q\":\"he", "{\"q\":\"hello\"}"] {
            let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "model":"test", "messages":[{"role":"assistant","content":body}],
                "continue_final_message":true, "add_generation_prompt":false,
                "tool_choice":"required", "parallel_tool_calls":true,
                "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}}}],
            })).unwrap();
            let (_, prefill) = preprocessor.apply_template_and_prefill(&request).unwrap();
            for split in 0..=input.len() {
                let mut common = preprocessor
                    .builder(&request)
                    .unwrap()
                    .token_ids(vec![1])
                    .build()
                    .unwrap();
                let constraint = preprocessor
                    .apply_tool_choice_guided_decoding(&request, &mut common, prefill.unified)
                    .unwrap();
                assert!(matches!(
                    &constraint,
                    dynamo_frontend_protocols::openai::GuidedToolConstraint::GuidedJsonRequired
                ));
                let route = preprocessor
                    .tool_processing_route(&request, &constraint)
                    .unwrap();
                let chunks =
                    [(&input[..split], false), (&input[split..], true)].map(|(text, terminal)| {
                        let mut chunk = chat_stream_chunk(0, None);
                        let choice = &mut chunk.data.as_mut().unwrap().inner.choices[0];
                        choice.delta.content =
                            Some(ChatCompletionMessageContent::Text(text.into()));
                        choice.finish_reason = terminal.then_some(FinishReason::Stop);
                        chunk
                    });
                let output = preprocessor
                    .postprocessor_parsing_stream_with_constraint(
                        futures::stream::iter(chunks),
                        &request,
                        prefill.clone(),
                        constraint,
                        route,
                        ResponseGrammarContext::default(),
                    )
                    .unwrap()
                    .collect::<Vec<_>>()
                    .await;
                assert_eq!(gpt_oss_stream_text(&output), (String::new(), String::new()));
                let calls: Vec<_> = output
                    .iter()
                    .filter_map(|response| response.data.as_ref())
                    .flat_map(|data| &data.inner.choices)
                    .flat_map(|choice| choice.delta.tool_calls.iter().flatten())
                    .collect();
                let name: String = calls
                    .iter()
                    .filter_map(|call| call.function.as_ref()?.name.as_deref())
                    .collect();
                let arguments: String = calls
                    .iter()
                    .filter_map(|call| call.function.as_ref()?.arguments.as_deref())
                    .collect();
                assert_eq!(
                    name, "lookup",
                    "channel={channel} body={body} split={split}"
                );
                assert_eq!(
                    serde_json::from_str::<serde_json::Value>(&arguments).unwrap(),
                    serde_json::json!({"q":"x"})
                );
            }
        }
    }
}

// The parser corpus cannot express rendered-message boundaries; exercise that adapter here.
#[test]
fn gpt_oss_prefill_keeps_headers_quoted_in_tool_arguments() {
    let mut preprocessor = Arc::try_unwrap(mock_llama_preprocessor()).ok().unwrap();
    preprocessor.tool_call_parser = Some("harmony".into());
    preprocessor.runtime_config.reasoning_parser = Some("gpt_oss".into());
    for body in [
        "{\"q\":\"<|start|>assistant<|channel|>analysis<|message|>literal\"}",
        "{\"q\":\"<|start|>user literal\"}",
    ] {
        for content in [
            serde_json::json!(body),
            serde_json::json!([{ "type": "text", "text": body }]),
        ] {
            preprocessor.formatter = test_prompt_formatter(if content.is_string() {
                "{% for message in messages %}<|start|>{{ message.role }} to=functions.lookup<|channel|>commentary<|message|>{{ message.content }}<|return|>{% endfor %}"
            } else {
                "{% for message in messages %}<|start|>{{ message.role }} to=functions.lookup<|channel|>commentary<|message|>{% for part in message.content %}{{ part.text }}{% endfor %}<|return|>{% endfor %}"
            });
            let request: NvCreateChatCompletionRequest =
                serde_json::from_value(serde_json::json!({
                    "model": "test", "messages": [{"role": "assistant", "content": content}],
                    "continue_final_message": true, "add_generation_prompt": false,
                }))
                .unwrap();
            let (prompt, prefill) = preprocessor.apply_template_and_prefill(&request).unwrap();
            let prompt = prompt.unwrap();
            assert_eq!(prefill.prefix.as_deref(), Some(prompt.as_str()));
            assert!(prompt.as_str().ends_with(body));
            assert!(!prompt.as_str().contains("DYNAMO_FINAL_MESSAGE_"));
            assert!(!prefill.unified, "quoted analysis is tool data");
            let input = "<|call|>";
            for split in 0..=input.len() {
                use dynamo_frontend_protocols::openai::chat_completions::unified_parser::{
                    ChoiceState, StreamPrefill,
                };
                use dynamo_parsers_v2::{
                    UnifiedParserEvent, UnifiedParserStartingState, UnifiedToolOutputMode,
                };
                let mut state = ChoiceState::new(
                    "gpt_oss",
                    &[],
                    StreamPrefill {
                        starting_state: UnifiedParserStartingState::None,
                        prefix: prefill.prefix.clone(),
                    },
                    UnifiedToolOutputMode::Native,
                    true,
                    dynamo_parsers_v2::ArgumentFraming::default(),
                )
                .unwrap();
                let mut events = state.push(&input[..split]);
                events.extend(state.push(&input[split..]));
                events.extend(state.finish());
                // Initialization already consumed the completed name and arguments;
                // the generated handoff must complete that call, without replaying them.
                assert!(
                    matches!(events.as_slice(), [UnifiedParserEvent::ToolCall(call)]
                    if call.tool_index == 0 && call.name.is_none()
                        && call.arguments.is_empty() && call.complete),
                    "split={split} events={events:?}"
                );
            }
        }
    }
}

#[test]
fn gpt_oss_rendered_boundary_preserves_trim_and_repeated_content() {
    let mut preprocessor = Arc::try_unwrap(mock_llama_preprocessor()).ok().unwrap();
    preprocessor.tool_call_parser = Some("harmony".into());
    preprocessor.runtime_config.reasoning_parser = Some("gpt_oss".into());
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test", "messages": [{"role":"assistant", "content":"  Hello"}],
        "continue_final_message":true, "add_generation_prompt":false,
    }))
    .unwrap();
    for (template, expected) in [
        (
            "{% for message in messages %}<|start|>{{ message.role }}<|channel|>analysis<|message|>{{ message.content | trim }}<|return|>{% endfor %}",
            "Hello",
        ),
        (
            "{% for message in messages %}<|start|>{{ message.role }}<|channel|>analysis<|message|>{{ message.content }}{{ message.content }}<|return|>{% endfor %}",
            "  Hello  Hello",
        ),
    ] {
        preprocessor.formatter = test_prompt_formatter(template);
        let (prompt, prefill) = preprocessor.apply_template_and_prefill(&request).unwrap();
        assert_eq!(
            prompt.unwrap().as_str(),
            format!("<|start|>assistant<|channel|>analysis<|message|>{expected}")
        );
        assert!(prefill.unified);
    }
}

#[test]
fn gpt_oss_rendered_boundary_excludes_repeated_body_markers() {
    let mut preprocessor = Arc::try_unwrap(mock_llama_preprocessor()).ok().unwrap();
    preprocessor.tool_call_parser = Some("harmony".into());
    preprocessor.runtime_config.reasoning_parser = Some("gpt_oss".into());
    let body = "keep CONTINUE_FINAL_MESSAGE_TAG <|start|>user";
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model":"test", "messages":[{"role":"assistant","content":body}],
        "continue_final_message":true, "add_generation_prompt":false,
    }))
    .unwrap();
    for template in [
        "{% for message in messages %}preamble {{ message.content }}<|start|>assistant<|channel|>analysis<|message|>{{ message.content }}<|return|>{% endfor %}",
        "{% for message in messages %}<|start|>assistant<|channel|>final<|message|>{{ message.content }}<|end|><|start|>assistant<|channel|>analysis<|message|>{{ message.content }}<|return|>{% endfor %}",
        "{% for message in messages %}<|start|>assistant<|channel|>analysis<|message|>{{ message.content }}{{ message.content }}<|return|>{% endfor %}",
    ] {
        preprocessor.formatter = test_prompt_formatter(template);
        let (prompt, prefill) = preprocessor.apply_template_and_prefill(&request).unwrap();
        let prompt = prompt.unwrap();
        assert_eq!(prompt.as_str().matches(body).count(), 2);
        assert!(!prompt.as_str().contains("DYNAMO_FINAL_MESSAGE_"));
        assert!(prefill.unified);
        assert!(
            prefill
                .prefix
                .as_deref()
                .unwrap()
                .starts_with("<|start|>assistant<|channel|>analysis<|message|>")
        );
    }
}

#[test]
fn gpt_oss_prefill_only_restores_assistant_messages() {
    for role in [
        "assistant",
        "user",
        "system",
        "developer",
        "tool",
        "assistant_extra",
        "assistantx",
    ] {
        for metadata in [
            "",
            " to=python",
            "<|channel|>analysis",
            "<|channel|>final",
            "<|constrain|>json",
            " to=python<|channel|>analysis",
            "<|channel|>analysis to=python",
        ] {
            let body = "Hello";
            let prompt = format!(
                "<|start|>assistant<|channel|>analysis<|message|>earlier<|end|><|start|>{role}{metadata}<|message|>{body}"
            );
            let prefill = OpenAIPreprocessor::prompt_reasoning_prefill_for_parsers(
                None,
                Some("gpt_oss"),
                Some(&prompt),
            );
            assert_eq!(
                prefill.prefix.is_some(),
                role == "assistant",
                "role={role} metadata={metadata} body={body}"
            );
            assert_eq!(
                prefill.unified_starting_state,
                (role != "assistant")
                    .then_some(dynamo_parsers_v2::UnifiedParserStartingState::Response),
                "role={role} metadata={metadata}"
            );
            let reasoning = role == "assistant" && metadata.contains("<|channel|>analysis");
            assert_eq!(
                prefill.unified, reasoning,
                "role={role} metadata={metadata}"
            );
            assert_eq!(prefill.legacy, reasoning, "role={role} metadata={metadata}");
        }
    }
}

#[tokio::test]
async fn gpt_oss_large_plain_continuation_prefill_supports_multiple_choices() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::gpt_oss_large_plain_continuation_prefill_supports_multiple_choices"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }
    let mut preprocessor = Arc::try_unwrap(mock_llama_preprocessor()).ok().unwrap();
    preprocessor.tool_call_parser = Some("harmony".into());
    preprocessor.runtime_config.reasoning_parser = Some("gpt_oss".into());
    preprocessor.formatter = test_prompt_formatter(
        "{% for message in messages %}<|start|>{{ message.role }}<|channel|>final<|message|>{{ message.content }}<|return|>{% endfor %}",
    );
    let message_body = "x".repeat(64 * 1024);
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test", "messages": [{"role": "assistant", "content": message_body}],
        "n": 2, "continue_final_message": true, "add_generation_prompt": false,
    }))
    .unwrap();
    let prompt = preprocessor.apply_template(&request).unwrap().unwrap();
    let prefill = preprocessor.configured_prompt_prefill(Some(prompt.as_str()));
    let header = "<|start|>assistant<|channel|>final<|message|>";
    assert_eq!(prefill.prefix.as_deref().map(str::len), Some(header.len()));

    let mut common = preprocessor
        .builder(&request)
        .unwrap()
        .token_ids(vec![1])
        .build()
        .unwrap();
    let constraint = preprocessor
        .apply_tool_choice_guided_decoding(&request, &mut common, prefill.unified)
        .unwrap();
    let route = preprocessor
        .tool_processing_route(&request, &constraint)
        .unwrap();
    let mut chunk = chat_stream_chunk(0, None);
    let data = chunk.data.as_mut().unwrap();
    let mut second = data.inner.choices[0].clone();
    for choice in [&mut data.inner.choices[0], &mut second] {
        choice.delta.content = Some(ChatCompletionMessageContent::Text(" world".into()));
        choice.finish_reason = Some(FinishReason::Stop);
    }
    second.index = 1;
    data.inner.choices.push(second);

    let output = preprocessor
        .postprocessor_parsing_stream_with_constraint(
            futures::stream::iter([chunk]),
            &request,
            prefill,
            constraint,
            route,
            ResponseGrammarContext::default(),
        )
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    let mut content = std::collections::BTreeMap::<u32, String>::new();
    for choice in output
        .iter()
        .filter_map(|response| response.data.as_ref())
        .flat_map(|data| &data.inner.choices)
    {
        if let Some(ChatCompletionMessageContent::Text(text)) = &choice.delta.content {
            content.entry(choice.index).or_default().push_str(text);
        }
    }
    assert_eq!(content.len(), 2);
    assert!(content.values().all(|text| text == " world"));
}

#[tokio::test]
async fn gpt_oss_continuations_keep_the_rendered_channel() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::gpt_oss_continuations_keep_the_rendered_channel"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }
    let mut preprocessor = Arc::try_unwrap(mock_llama_preprocessor()).ok().unwrap();
    preprocessor.tool_call_parser = Some("harmony".into());
    preprocessor.runtime_config.reasoning_parser = Some("gpt_oss".into());
    for (role, channel, input, content, reasoning, structured, forced) in [
        (
            "assistant",
            "final",
            " wörld🙂<|return|>",
            " wörld🙂",
            "",
            false,
            None,
        ),
        (
            "assistant",
            "analysis",
            " next<|end|><|start|>assistant<|channel|>final<|message|>answer<|return|>",
            "answer",
            " next",
            false,
            None,
        ),
        (
            "assistant",
            "analysis",
            "[1,2]<|end|><|start|>assistant<|channel|>final<|message|>{\"answer\":1}<|return|>",
            "{\"answer\":1}",
            "[1,2]",
            true,
            None,
        ),
        (
            "assistant",
            "analysis",
            "[1,2]<|end|><|start|>assistant<|channel|>final<|message|>[{\"name\":\"lookup\",\"parameters\":{\"q\":\"x\"}}]<|return|>",
            "",
            "[1,2]",
            false,
            Some(true),
        ),
        (
            "assistant",
            "analysis",
            "[{\"name\":\"lookup\",\"parameters\":{\"q\":\"x\"}}]",
            "",
            "",
            false,
            Some(false),
        ),
        (
            "user",
            "",
            " wörld🙂<|return|>",
            " wörld🙂",
            "",
            false,
            None,
        ),
        (
            "system",
            "",
            " wörld🙂<|return|>",
            " wörld🙂",
            "",
            false,
            None,
        ),
        (
            "developer",
            "",
            " wörld🙂<|return|>",
            " wörld🙂",
            "",
            false,
            None,
        ),
        (
            "tool",
            "",
            " wörld🙂<|return|>",
            " wörld🙂",
            "",
            false,
            None,
        ),
        (
            "user",
            "analysis",
            " wörld🙂<|return|>",
            " wörld🙂",
            "",
            false,
            None,
        ),
        (
            "system",
            "analysis",
            " wörld🙂<|return|>",
            " wörld🙂",
            "",
            false,
            None,
        ),
        (
            "developer",
            "analysis",
            " wörld🙂<|return|>",
            " wörld🙂",
            "",
            false,
            None,
        ),
        (
            "tool",
            "analysis",
            " wörld🙂<|return|>",
            " wörld🙂",
            "",
            false,
            None,
        ),
        (
            "user",
            "final",
            " wörld🙂<|return|>",
            " wörld🙂",
            "",
            false,
            None,
        ),
        (
            "user",
            "",
            "{\"answer\":1}",
            "{\"answer\":1}",
            "",
            true,
            None,
        ),
        (
            "user",
            "",
            "[{\"name\":\"lookup\",\"parameters\":{\"q\":\"x\"}}]",
            "",
            "",
            false,
            Some(false),
        ),
        (
            "user",
            "",
            "[{\"name\":\"lookup\",\"parameters\":{\"q\":\"x\"}}]",
            "",
            "",
            false,
            Some(true),
        ),
    ] {
        let channel_header = if channel.is_empty() {
            String::new()
        } else {
            format!("<|channel|>{channel}")
        };
        preprocessor.formatter = test_prompt_formatter(&format!(
            "{{% for message in messages %}}<|start|>{{{{ message.role }}}}{channel_header}<|message|>{{{{ message.content }}}}<|return|>{{% endfor %}}"
        ));
        preprocessor.runtime_config.structural_tag = forced
            .filter(|enabled| *enabled)
            .map(|_| Default::default());
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(serde_json::json!({
                "model": "test", "messages": [{"role": role, "content": "Hello", "tool_call_id": "call_0"}],
                "continue_final_message": true, "add_generation_prompt": false,
                "response_format": if structured { serde_json::json!({"type":"json_object"}) } else { serde_json::Value::Null },
            }))
            .unwrap();
        if forced.is_some() {
            request.inner.tools = Some(serde_json::from_value(serde_json::json!([
                {"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}}}
            ])).unwrap());
            request.inner.tool_choice = Some(ChatCompletionToolChoiceOption::Required);
        }
        let prompt = preprocessor.apply_template(&request).unwrap().unwrap();
        assert!(prompt.as_str().ends_with("<|message|>Hello"));
        for split in (0..=input.len()).filter(|split| input.is_char_boundary(*split)) {
            let prefill = preprocessor.configured_prompt_prefill(Some(prompt.as_str()));
            assert!(!format!("{prefill:?}").contains("Hello"));
            let mut common = preprocessor
                .builder(&request)
                .unwrap()
                .token_ids(vec![1])
                .build()
                .unwrap();
            let constraint = preprocessor
                .apply_tool_choice_guided_decoding(&request, &mut common, prefill.unified)
                .unwrap();
            let route = preprocessor
                .tool_processing_route(&request, &constraint)
                .unwrap();
            let chunks =
                [(&input[..split], false), (&input[split..], true)].map(|(text, terminal)| {
                    let mut chunk = chat_stream_chunk(0, None);
                    let choice = &mut chunk.data.as_mut().unwrap().inner.choices[0];
                    choice.delta.content = Some(ChatCompletionMessageContent::Text(text.into()));
                    choice.finish_reason = terminal.then_some(FinishReason::Stop);
                    chunk
                });
            let output = preprocessor
                .postprocessor_parsing_stream_with_constraint(
                    futures::stream::iter(chunks),
                    &request,
                    prefill,
                    constraint,
                    route,
                    ResponseGrammarContext::default(),
                )
                .unwrap()
                .collect::<Vec<_>>()
                .await;
            assert_eq!(
                gpt_oss_stream_text(&output),
                (content.into(), reasoning.into()),
                "role={role} channel={channel} split={split}"
            );
            let choices: Vec<_> = output
                .iter()
                .filter_map(|response| response.data.as_ref())
                .flat_map(|data| &data.inner.choices)
                .collect();
            let calls: Vec<_> = choices
                .iter()
                .filter_map(|choice| choice.delta.tool_calls.as_ref())
                .flatten()
                .collect();
            if forced.is_some() {
                let names: Vec<_> = calls
                    .iter()
                    .filter_map(|call| call.function.as_ref()?.name.as_deref())
                    .collect();
                assert_eq!(names, ["lookup"]);
                let arguments: String = calls
                    .iter()
                    .filter_map(|call| call.function.as_ref()?.arguments.as_deref())
                    .collect();
                assert_eq!(
                    serde_json::from_str::<serde_json::Value>(&arguments).unwrap(),
                    serde_json::json!({"q":"x"})
                );
            } else {
                assert!(calls.is_empty());
            }
            assert_eq!(
                choices
                    .iter()
                    .filter(|choice| choice.finish_reason.is_some())
                    .count(),
                1
            );
        }
    }
}

// These cases exercise request policy and consumed prompts, which the parser corpus does not carry.
fn gpt_oss_stream_text(
    output: &[Annotated<NvCreateChatCompletionStreamResponse>],
) -> (String, String) {
    let mut content = String::new();
    let mut reasoning = String::new();
    for response in output {
        assert!(!response.is_error());
        if let Some(data) = &response.data {
            for choice in &data.inner.choices {
                if let Some(ChatCompletionMessageContent::Text(text)) = &choice.delta.content {
                    content.push_str(text);
                }
                if let Some(text) = &choice.delta.reasoning_content {
                    reasoning.push_str(text);
                }
            }
        }
    }
    (content, reasoning)
}

#[tokio::test]
async fn eight_family_routes_and_tool_suppression() {
    use dynamo_frontend_protocols::openai::chat_completions::unified_parser;
    let card = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    let mut preprocessor = match Arc::try_unwrap(OpenAIPreprocessor::new(card).unwrap()) {
        Ok(value) => value,
        Err(_) => panic!("unexpected shared preprocessor"),
    };
    for (tool, reason, family) in [
        (Some("qwen3_coder"), Some("qwen3"), "qwen3"),
        (Some("kimi_k2"), Some("kimi_k25"), "kimi_k2"),
        (Some("kimi-k3"), Some("kimi-k3"), "kimi_k3"),
        (Some("deepseekv4"), Some("deepseek-v4"), "deepseek_v4"),
        (Some("deepseek_v41"), Some("deepseek_v41"), "deepseek_v41"),
        (Some("gemma-4"), Some("gemma4"), "gemma4"),
        (Some("glm47"), Some("glm45"), "glm47"),
        (Some("muse"), None, "muse_glimmer"),
        (None, Some("muse_glimmer"), "muse_glimmer"),
    ] {
        preprocessor.tool_call_parser = tool.map(str::to_string);
        preprocessor.runtime_config.reasoning_parser = reason.map(str::to_string);
        if matches!(family, "gemma4" | "muse_glimmer") {
            let prompt = if family == "gemma4" {
                "<|channel>"
            } else {
                "assistant to=self<|message|>"
            };
            assert!(preprocessor.configured_prompt_prefill(Some(prompt)).unified);
        }
        for choice in [
            serde_json::Value::Null,
            serde_json::json!("auto"),
            serde_json::json!("none"),
            serde_json::json!("required"),
            serde_json::json!({"type":"function","function":{"name":"write_file"}}),
        ] {
            let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({"model":"test", "messages":[{"role":"user","content":"test"}], "tool_choice":choice, "tools":[{"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{}}}}]})).unwrap();
            let constraint =
                crate::tool_choice::guided_tool_constraint(&request, tool, reason, false).unwrap();
            let route = preprocessor
                .tool_processing_route(&request, &constraint)
                .unwrap();
            if let Some(expected) = unified_parser::selected_family(tool, reason) {
                assert!(
                    matches!(route, ToolProcessingRoute::Unified(actual) if actual == expected),
                    "{family} {choice}"
                );
            } else {
                assert!(!matches!(route, ToolProcessingRoute::Unified(_)));
            }
        }
        if unified_parser::selected_family(tool, reason).is_none() {
            continue;
        }
        for no_tools in [false, true] {
            let mut request = serde_json::json!({"model":"test","messages":[{"role":"user","content":"test"}],"tool_choice":"none"});
            if no_tools {
                request.as_object_mut().unwrap().remove("tool_choice");
            } else {
                request["tools"] = serde_json::json!([{"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{}}}}]);
            }
            let request: NvCreateChatCompletionRequest = serde_json::from_value(request).unwrap();
            let source: NvCreateChatCompletionStreamResponse = serde_json::from_value(serde_json::json!({"id":"test","object":"chat.completion.chunk","created":0,"model":"test","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call-1","type":"function","function":{"name":"write_file","arguments":"{}"}}]},"finish_reason":"tool_calls"}]})).unwrap();
            let result = preprocessor
                .postprocessor_parsing_stream(
                    futures::stream::iter([Annotated::from_data(source)]),
                    &request,
                    false,
                    false,
                )
                .unwrap()
                .collect::<Vec<_>>()
                .await;
            assert!(
                result
                    .iter()
                    .filter_map(|r| r.data.as_ref())
                    .flat_map(|r| &r.inner.choices)
                    .all(|c| c.delta.tool_calls.is_none()
                        && c.finish_reason != Some(FinishReason::ToolCalls)),
                "{family} no_tools={no_tools}"
            );
        }
    }
}

#[tokio::test]
async fn eight_family_request_initialization() {
    use dynamo_frontend_protocols::openai::chat_completions::unified_parser;
    for (family, native) in unified_parser::test_fixtures::eight_family_calls("é initialized") {
        let (tool, reason) = match family {
            "qwen3" => ("qwen3_coder", "qwen3"),
            "kimi_k2" => ("kimi_k2", "kimi_k25"),
            "glm47" => ("glm47", "glm45"),
            other => (other, other),
        };
        if unified_parser::selected_family(Some(tool), Some(reason)).is_none() {
            continue;
        }
        let card = ModelDeploymentCard::load_from_disk(
            "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
            None,
        )
        .unwrap();
        let mut preprocessor = match Arc::try_unwrap(OpenAIPreprocessor::new(card).unwrap()) {
            Ok(value) => value,
            Err(_) => panic!("unexpected shared preprocessor"),
        };
        preprocessor.tool_call_parser = Some(tool.into());
        preprocessor.runtime_config.reasoning_parser = Some(reason.into());
        let (open, close) = unified_parser::test_fixtures::reasoning_markers(family);
        for thinking in [false, true] {
            for prefilled in [false, true] {
                for choice in [
                    serde_json::Value::Null,
                    serde_json::json!("auto"),
                    serde_json::json!("required"),
                    serde_json::json!({"type":"function","function":{"name":"write_file"}}),
                ] {
                    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({"model":"test","messages":[{"role":"user","content":"write it"}], "chat_template_kwargs":{"thinking":thinking},"tool_choice":choice,"tools":[{"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"count":{"type":"integer"},"content":{"type":"string"}}}}}]})).unwrap();
                    let constraint = crate::tool_choice::guided_tool_constraint(
                        &request,
                        Some(tool),
                        Some(reason),
                        false,
                    )
                    .unwrap();
                    let args = serde_json::json!({"count":2,"content":"é initialized"});
                    let payload = match &constraint {
                        dynamo_frontend_protocols::openai::GuidedToolConstraint::GuidedJsonNamed {
                            ..
                        } => args.to_string(),
                        dynamo_frontend_protocols::openai::GuidedToolConstraint::GuidedJsonRequired => {
                            serde_json::json!([{"name":"write_file","arguments":args}])
                                .to_string()
                        }
                        _ => native.clone(),
                    };
                    let prompt = if thinking && prefilled {
                        open
                    } else {
                        "assistant"
                    };
                    let injected = preprocessor.configured_prompt_prefill(Some(prompt));
                    assert_eq!(injected.unified, thinking && prefilled, "{family}");
                    let raw = if thinking {
                        format!(
                            "{}private{close}{payload}",
                            if prefilled { "" } else { open }
                        )
                    } else {
                        payload
                    };
                    let chunks = raw.chars().map(|ch| Annotated::from_data(serde_json::from_value::<NvCreateChatCompletionStreamResponse>(serde_json::json!({"id":"init","object":"chat.completion.chunk","created":0,"model":"test","choices":[{"index":0,"delta":{"content":ch.to_string()},"finish_reason":null}]})).unwrap())).collect::<Vec<_>>();
                    let result = preprocessor
                        .postprocessor_parsing_stream_with_constraint(
                            futures::stream::iter(chunks),
                            &request,
                            injected,
                            constraint.clone(),
                            preprocessor
                                .tool_processing_route(&request, &constraint)
                                .unwrap(),
                            ResponseGrammarContext::default(),
                        )
                        .unwrap()
                        .collect::<Vec<_>>()
                        .await;
                    let choices = result
                        .iter()
                        .filter_map(|r| r.data.as_ref())
                        .flat_map(|r| &r.inner.choices)
                        .collect::<Vec<_>>();
                    let reasoning = choices
                        .iter()
                        .filter_map(|c| c.delta.reasoning_content.as_deref())
                        .collect::<String>();
                    assert_eq!(
                        reasoning,
                        if thinking { "private" } else { "" },
                        "{family} thinking={thinking} prefilled={prefilled} choice={choice}"
                    );
                    let content = choices
                        .iter()
                        .filter_map(|choice| match &choice.delta.content {
                            Some(ChatCompletionMessageContent::Text(text)) => Some(text.as_str()),
                            _ => None,
                        })
                        .collect::<String>();
                    assert_eq!(
                        content,
                        String::new(),
                        "visible reasoning {family}/{choice}"
                    );
                    let arguments = choices
                        .iter()
                        .filter_map(|c| c.delta.tool_calls.as_ref())
                        .flatten()
                        .filter_map(|c| c.function.as_ref()?.arguments.as_deref())
                        .collect::<String>();
                    assert_eq!(
                        serde_json::from_str::<serde_json::Value>(&arguments).unwrap(),
                        args,
                        "{family} {choice}"
                    );
                }
            }
        }
    }
}

#[tokio::test]
async fn kimi2_plain_response_without_prompt_prefill_stays_content() {
    let mut card = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    card.runtime_config.tool_call_parser = Some("kimi_k2".into());
    card.runtime_config.reasoning_parser = Some("kimi_k25".into());
    let preprocessor = OpenAIPreprocessor::new(card).unwrap();
    for thinking in [None, Some(true), Some(false)] {
        let mut request = serde_json::json!({"model":"test", "messages":[{"role":"user", "content":"answer"}], "stream":true});
        if let Some(thinking) = thinking {
            request["chat_template_args"] = serde_json::json!({"enable_thinking":thinking});
        }
        let request: NvCreateChatCompletionRequest = serde_json::from_value(request).unwrap();
        let source: NvCreateChatCompletionStreamResponse = serde_json::from_value(serde_json::json!({"id":"plain", "object":"chat.completion.chunk", "created":0,"model":"test","choices":[{"index":0,"delta":{"content":"answer"},"finish_reason":"stop"}]})).unwrap();
        let output = preprocessor
            .postprocessor_parsing_stream_with_constraint(
                futures::stream::iter([Annotated::from_data(source)]),
                &request,
                false.into(),
                dynamo_frontend_protocols::openai::GuidedToolConstraint::None,
                ToolProcessingRoute::Unified(
                    dynamo_model_card::parser_family::KIMI_K2_UNIFIED_FAMILY,
                ),
                ResponseGrammarContext::default(),
            )
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        let choices = output
            .iter()
            .filter_map(|response| response.data.as_ref())
            .flat_map(|data| &data.inner.choices)
            .collect::<Vec<_>>();
        let text: String = choices
            .iter()
            .filter_map(|choice| match &choice.delta.content {
                Some(ChatCompletionMessageContent::Text(text)) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "answer", "thinking={thinking:?}");
        assert!(
            choices
                .iter()
                .all(|choice| choice.delta.reasoning_content.is_none()),
            "thinking={thinking:?}"
        );
    }
}

#[test]
fn test_unified_mistral_keeps_reasoning_when_effort_none() {
    use dynamo_frontend_protocols::openai::GuidedToolConstraint;
    use dynamo_frontend_protocols::openai::chat_completions::unified_parser::{
        UnifiedRequestPolicy, parse_complete_with_policy,
    };
    for body in [
        serde_json::json!({
            "model": "mistral",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
        }),
        serde_json::json!({
            "model": "mistral",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"reasoning_effort": "none"},
        }),
    ] {
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(body.clone()).unwrap();
        request.normalize_reasoning_template_args().unwrap();
        assert_eq!(
            dynamo_renderer::thinking_bool_from_args(request.chat_template_args.as_ref()),
            Some(false),
            "{body}"
        );
        let reasoning_disabled = OpenAIPreprocessor::request_disables_reasoning_with_family(
            &request,
            Some("mistral"),
            Some("mistral"),
            None,
            Some(dynamo_model_card::parser_family::MISTRAL_UNIFIED_FAMILY),
        );
        let output = parse_complete_with_policy(
            dynamo_model_card::parser_family::MISTRAL_UNIFIED_FAMILY,
            "[THINK]plan[/THINK]answer",
            &GuidedToolConstraint::None,
            &[],
            UnifiedRequestPolicy {
                reasoning_disabled,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(output.reasoning, "plan", "{body}");
        assert_eq!(output.text, "answer", "{body}");
    }
}

// The Unified mistral_4 family is the default generation, and its forced-choice
// grammar keeps the native call format, so the stream parser must read native
// calls for `auto` and forced choices alike.
#[tokio::test]
async fn unified_mistral_streams_native_calls() {
    if crate::test_utils::run_isolated(
        concat!(module_path!(), "::unified_mistral_streams_native_calls"),
        &[],
    ) {
        return;
    }
    let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../llm/tests/data/sample-models/mock-mistral-tekken");
    let mut card = ModelDeploymentCard::load_from_disk(model_path, None).unwrap();
    card.model_type = dynamo_model_card::model_type::ModelType::Chat;
    card.runtime_config.tool_call_parser = Some("mistral".to_string());
    card.runtime_config.reasoning_parser = Some("mistral".to_string());
    let preprocessor = OpenAIPreprocessor::new(card).unwrap();
    for tool_choice in [
        ChatCompletionToolChoiceOption::Auto,
        ChatCompletionToolChoiceOption::Required,
    ] {
        let request = parser_route_test_request(tool_choice);
        let chunks = [
            serde_json::json!({"content": "[THINK]need the weather[/THINK][TOOL_CALLS]get_"}),
            serde_json::json!({"content": "weather[ARGS]{\"city\":\"Paris\"}"}),
            serde_json::json!({}),
        ]
        .into_iter()
        .enumerate()
        .map(|(index, delta)| {
            let finish_reason = (index == 2).then_some("stop");
            Annotated::from_data(
                serde_json::from_value::<NvCreateChatCompletionStreamResponse>(
                    serde_json::json!({"id":"test", "object":"chat.completion.chunk",
                    "created":0, "model":"test", "choices":[{"index":0,
                    "delta":delta, "finish_reason":finish_reason}]}),
                )
                .unwrap(),
            )
        });
        let output = preprocessor
            .postprocessor_parsing_stream(stream::iter(chunks), &request, false, false)
            .unwrap();
        // Default options skip the batch pass, so the calls come from the stream.
        let result =
            dynamo_frontend_protocols::openai::chat_completions::aggregator::DeltaAggregator::apply(
                output,
                dynamo_frontend_protocols::openai::ParsingOptions::default(),
            )
            .await
            .unwrap();
        let choice = &result.inner.choices[0];
        assert_eq!(
            choice.message.reasoning_content.as_deref(),
            Some("need the weather")
        );
        assert_eq!(choice.message.content, None);
        assert_eq!(choice.finish_reason, Some(FinishReason::ToolCalls));
        let calls = choice.message.tool_calls.as_ref().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap(),
            serde_json::json!({"city":"Paris"})
        );
    }
}

// A tokenizer whose vocabulary has no `[ARGS]` predates the v11 Mistral call
// format, so `mistral` fails chat setup unless DYN_PARSER_VERSION=1 selects the
// v1 parsers. Completions pipelines parse no tool calls and still build.
#[test]
fn pre_v11_mistral_tokenizer_requires_v1_parsers() {
    const CHILD: &str = "DYNAMO_PRE_V11_MISTRAL_CHILD";
    if std::env::var_os(CHILD).is_none() {
        for version in [None, Some("1"), Some("2")] {
            let mut command = crate::test_utils::isolated_command(
                "tests::pre_v11_mistral_tokenizer_requires_v1_parsers",
            );
            command.env(CHILD, "1");
            if let Some(version) = version {
                command.env(env_llm::DYN_PARSER_VERSION, version);
            }
            crate::test_utils::assert_isolated_success(
                &command.output().expect("run isolated test executable"),
            );
        }
        return;
    }
    let v1_selected = std::env::var(env_llm::DYN_PARSER_VERSION).as_deref() == Ok("1");
    let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct");
    let mut card = ModelDeploymentCard::load_from_disk(model_path, None).unwrap();
    card.model_type = dynamo_model_card::model_type::ModelType::Chat;
    card.runtime_config.tool_call_parser = Some("mistral".to_string());
    let tokenizer = card.tokenizer().unwrap();
    assert!(OpenAIPreprocessor::new_for_completions(card.clone(), tokenizer).is_ok());
    if !v1_selected {
        let error = OpenAIPreprocessor::new(card)
            .err()
            .expect("a pre-v11 tokenizer must fail chat setup");
        assert!(
            error.to_string().contains("DYN_PARSER_VERSION=1"),
            "{error:#}"
        );
        return;
    }
    let preprocessor = OpenAIPreprocessor::new(card).unwrap();

    let route = preprocessor
        .tool_processing_route(
            &parser_route_test_request(ChatCompletionToolChoiceOption::Auto),
            &dynamo_frontend_protocols::openai::GuidedToolConstraint::None,
        )
        .unwrap();
    assert!(!matches!(route, ToolProcessingRoute::Unified(_)));
    assert_eq!(preprocessor.unified_family(), None);
}

#[tokio::test]
async fn gemma_prompt_channel_preserves_optional_label_ownership() {
    use dynamo_frontend_protocols::openai::chat_completions::unified_parser;
    if unified_parser::selected_family(Some("gemma4"), Some("gemma4")).is_none() {
        return;
    }
    let card = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    let mut preprocessor = match Arc::try_unwrap(OpenAIPreprocessor::new(card).unwrap()) {
        Ok(value) => value,
        Err(_) => panic!("unexpected shared preprocessor"),
    };
    preprocessor.tool_call_parser = Some("gemma4".into());
    preprocessor.runtime_config.reasoning_parser = Some("gemma4".into());
    let request: NvCreateChatCompletionRequest = serde_json::from_value(
        serde_json::json!({"model":"test","messages":[{"role":"user","content":"answer"}], "chat_template_args": {"enable_thinking": true}}),
    )
    .unwrap();
    for (prompt, raw, expected) in [
        ("<|channel>", "private<channel|>answer", "private"),
        ("<|channel>thought", "\nprivate<channel|>answer", "private"),
        ("<|channel>thou", "ght\nprivate<channel|>answer", "private"),
        (
            "<|channel> ",
            "thought\nprivate<channel|>answer",
            "thought\nprivate",
        ),
        ("<|channel>", "thought\nprivate<channel|>answer", "private"),
        (
            "<|channel>thought\n",
            "thought\nprivate<channel|>answer",
            "thought\nprivate",
        ),
    ] {
        let prefill = preprocessor.configured_prompt_prefill(Some(prompt));
        for split in raw
            .char_indices()
            .map(|(at, _)| at)
            .chain(std::iter::once(raw.len()))
        {
            let chunks = [&raw[..split], &raw[split..]].into_iter().map(|content| Annotated::from_data(serde_json::from_value::<NvCreateChatCompletionStreamResponse>(serde_json::json!({"id":"gemma-init","object":"chat.completion.chunk","created":0,"model":"test","choices":[{"index":0,"delta":{"content":content},"finish_reason":null}]})).unwrap())).collect::<Vec<_>>();
            let result = preprocessor
                .postprocessor_parsing_stream_with_constraint(
                    futures::stream::iter(chunks),
                    &request,
                    prefill.clone(),
                    dynamo_frontend_protocols::openai::GuidedToolConstraint::None,
                    ToolProcessingRoute::Unified("gemma4"),
                    ResponseGrammarContext::default(),
                )
                .unwrap()
                .collect::<Vec<_>>()
                .await;
            let choices = result
                .iter()
                .filter_map(|r| r.data.as_ref())
                .flat_map(|r| &r.inner.choices)
                .collect::<Vec<_>>();
            assert_eq!(
                choices
                    .iter()
                    .filter_map(|c| c.delta.reasoning_content.as_deref())
                    .collect::<String>(),
                expected,
                "prompt={prompt} split={split}"
            );
            assert_eq!(
                choices
                    .iter()
                    .filter_map(|c| match &c.delta.content {
                        Some(ChatCompletionMessageContent::Text(text)) => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<String>(),
                "answer",
                "prompt={prompt} split={split}"
            );
        }
    }
}

struct SystemOneCountingTokenizer(Arc<std::sync::atomic::AtomicUsize>);

impl dynamo_tokenizers::traits::Encoder for SystemOneCountingTokenizer {
    fn encode(&self, input: &str) -> anyhow::Result<Encoding> {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Encoding::Sp(input.bytes().map(u32::from).collect()))
    }

    fn encode_batch(&self, inputs: &[&str]) -> anyhow::Result<Vec<Encoding>> {
        inputs.iter().map(|input| self.encode(input)).collect()
    }
}

impl dynamo_tokenizers::traits::Decoder for SystemOneCountingTokenizer {
    fn decode(
        &self,
        _token_ids: &[TokenIdType],
        _skip_special_tokens: bool,
    ) -> anyhow::Result<dynamo_tokenizers::traits::DecodeResult> {
        Ok(dynamo_tokenizers::traits::DecodeResult::Complete(
            String::new(),
        ))
    }
}

impl Tokenizer for SystemOneCountingTokenizer {}

const TOKENIZER_PANIC: &str =
    "called `Result::unwrap()` on an `Err` value: RuntimeError(StackOverflow)";

/// Fails every encode, by panicking (as `tiktoken-rs` does when its split
/// regex fails) or by returning `Err` (as the Tekken tokenizer does).
struct FailingTokenizer {
    panics: bool,
}

impl FailingTokenizer {
    fn fail(&self) -> anyhow::Result<Encoding> {
        if self.panics {
            panic!("{TOKENIZER_PANIC}");
        }
        anyhow::bail!("Max limit for backtracking count exceeded")
    }
}

impl dynamo_tokenizers::traits::Encoder for FailingTokenizer {
    fn encode(&self, _input: &str) -> anyhow::Result<Encoding> {
        self.fail()
    }

    fn encode_batch(&self, _inputs: &[&str]) -> anyhow::Result<Vec<Encoding>> {
        self.fail().map(|encoding| vec![encoding])
    }

    fn encode_segments(
        &self,
        _segments: &[dynamo_tokenizers::EncodeSegment<'_>],
    ) -> anyhow::Result<Encoding> {
        self.fail()
    }
}

impl dynamo_tokenizers::traits::Decoder for FailingTokenizer {
    fn decode(
        &self,
        _token_ids: &[TokenIdType],
        _skip_special_tokens: bool,
    ) -> anyhow::Result<dynamo_tokenizers::traits::DecodeResult> {
        Ok(dynamo_tokenizers::traits::DecodeResult::Complete(
            String::new(),
        ))
    }
}

impl Tokenizer for FailingTokenizer {}

#[tokio::test]
async fn tokenizer_failure_is_invalid_argument_with_public_message() {
    for panics in [true, false] {
        let mdc = ModelDeploymentCard::load_from_disk(
            "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
            None,
        )
        .unwrap();
        let mut embedding_mdc = mdc.clone();
        let mut preprocessor = match Arc::try_unwrap(OpenAIPreprocessor::new(mdc).unwrap()) {
            Ok(preprocessor) => preprocessor,
            Err(_) => panic!("test preprocessor unexpectedly shared"),
        };
        preprocessor.tokenizer = Arc::new(FailingTokenizer { panics });

        let chat: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();
        let completion: NvCreateCompletionRequest =
            serde_json::from_value(serde_json::json!({"model": "test-model", "prompt": "hello"}))
                .unwrap();
        embedding_mdc.model_type = dynamo_model_card::model_type::ModelType::Embedding;
        let embedder =
            match Arc::try_unwrap(OpenAIPreprocessor::new_for_embeddings(embedding_mdc).unwrap()) {
                Ok(preprocessor) => preprocessor,
                Err(_) => panic!("test preprocessor unexpectedly shared"),
            };
        let embedding_tokenizers = embedder.embedding_tokenizers.as_ref().unwrap();
        for tokenizer in [
            &embedding_tokenizers.with_special_tokens,
            &embedding_tokenizers.without_special_tokens,
        ] {
            assert!(tokenizer.set(Arc::new(FailingTokenizer { panics })).is_ok());
        }
        let embed = |input: serde_json::Value| -> NvCreateEmbeddingRequest {
            serde_json::from_value(serde_json::json!({"model": "test-model", "input": input}))
                .unwrap()
        };

        let errors = [
            preprocessor
                .preprocess_request(&chat, None)
                .await
                .unwrap_err(),
            preprocessor
                .gather_tokens(&completion, None, None)
                .await
                .unwrap_err(),
            embedder
                .preprocess_embedding_request(&embed(serde_json::json!("hello")))
                .await
                .unwrap_err(),
            embedder
                .preprocess_embedding_request(&embed(serde_json::json!(["hello", "world"])))
                .await
                .unwrap_err(),
        ];
        for error in errors {
            let dynamo_error = error
                .downcast_ref::<DynamoError>()
                .unwrap_or_else(|| panic!("panics={panics}: {error:#}"));
            assert_eq!(dynamo_error.error_type(), ErrorType::InvalidArgument);
            assert_eq!(
                dynamo_error.public_message(),
                Some(UNTOKENIZABLE_PROMPT_MESSAGE)
            );
        }
    }
}

#[test]
fn systemone_prompt_budget_rejects_before_candidate_tokenization() {
    let mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    let mut preprocessor = match Arc::try_unwrap(OpenAIPreprocessor::new(mdc).unwrap()) {
        Ok(preprocessor) => preprocessor,
        Err(_) => panic!("test preprocessor unexpectedly shared"),
    };
    let encodes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    preprocessor.tokenizer = Arc::new(SystemOneCountingTokenizer(encodes.clone()));
    let labels: Vec<_> = ('A'..='Z').map(|label| label.to_string()).collect();
    let error = preprocessor
        .render_systemone_question("test-model", &"x".repeat(4096), None, &labels, (65_536, 8))
        .unwrap_err();
    assert_eq!(
        error
            .downcast_ref::<SystemOneEncodingTooLarge>()
            .unwrap()
            .limit,
        8
    );
    assert_eq!(encodes.load(std::sync::atomic::Ordering::Relaxed), 0);
    let error = preprocessor
        .render_systemone_question(
            "test-model",
            &"x".repeat(4096),
            None,
            &labels,
            (8, usize::MAX),
        )
        .unwrap_err();
    let oversized = error.downcast_ref::<SystemOnePromptTooLong>().unwrap();
    assert_eq!(oversized.limit, 8);
    assert!(oversized.tokens > oversized.limit);
    assert_eq!(encodes.load(std::sync::atomic::Ordering::Relaxed), 1);
}

#[test]
fn systemone_rejects_always_on_reasoning_before_tokenization() {
    for parser in ["deepseek_r1", "step3", "gpt_oss", "kimi"] {
        let mdc = ModelDeploymentCard::load_from_disk(
            "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
            None,
        )
        .unwrap();
        let mut preprocessor = match Arc::try_unwrap(OpenAIPreprocessor::new(mdc).unwrap()) {
            Ok(preprocessor) => preprocessor,
            Err(_) => panic!("test preprocessor unexpectedly shared"),
        };
        preprocessor.runtime_config.reasoning_parser = Some(parser.to_string());
        let encodes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        preprocessor.tokenizer = Arc::new(SystemOneCountingTokenizer(encodes.clone()));
        let kwargs = serde_json::Map::from_iter([
            ("enable_thinking".to_string(), serde_json::json!(false)),
            ("thinking_mode".to_string(), serde_json::json!("disabled")),
        ]);
        let error = preprocessor
            .render_systemone_question(
                "test-model",
                "A decision",
                Some(&kwargs),
                &["yes".to_string(), "no".to_string()],
                (65_536, usize::MAX),
            )
            .unwrap_err();
        assert!(error.to_string().contains("reasoning disabled"), "{parser}");
        assert_eq!(encodes.load(std::sync::atomic::Ordering::Relaxed), 0);
    }
}

#[test]
fn systemone_resolves_labels_at_real_bpe_boundaries() {
    let mut card =
        ModelDeploymentCard::load_from_disk("../llm/tests/data/sample-models/TinyLlama_v1.1", None)
            .unwrap();
    card.runtime_config.tokenizer_backend =
        Some(dynamo_model_card::local_model::runtime_config::TokenizerBackend::Default);
    let mut preprocessor = OpenAIPreprocessor::new(card).unwrap();
    let (prompt_ids, label_ids, _) = preprocessor
        .render_systemone_question(
            "test-model",
            "A decision",
            None,
            &["A".into(), " B".into()],
            (65_536, usize::MAX),
        )
        .unwrap();
    assert_eq!(label_ids, vec![29909, 350]);
    assert!(!prompt_ids.is_empty());

    for labels in [
        vec!["not one token".into()],
        vec![" A".into(), "▁A".into()],
        vec!["A".into(), "A".into()],
    ] {
        let error = preprocessor
            .render_systemone_question(
                "test-model",
                "A decision",
                None,
                &labels,
                (65_536, usize::MAX),
            )
            .unwrap_err();
        let incompatible = error
            .downcast_ref::<SystemOneCandidateLabelsIncompatible>()
            .unwrap();
        assert_eq!(incompatible.requested_candidates, labels.len());
        assert!(incompatible.validated_candidates < labels.len());
        assert!(error.to_string().contains("for this request"));
        assert!(error.to_string().contains("reduce candidates"));
        assert!(!error.to_string().contains("A decision"));
        if labels == ["A", "A"] {
            assert_eq!(incompatible.validated_candidates, 1);
        }
    }

    Arc::get_mut(&mut preprocessor).unwrap().formatter = test_prompt_formatter("Answer: ");
    let prompt_ids = preprocessor.tokenize("Answer: ").unwrap();
    let merged_ids = preprocessor.tokenize("Answer: nswer").unwrap();
    assert_eq!(
        merged_ids.token_ids().len(),
        prompt_ids.token_ids().len() + 1
    );
    assert_ne!(
        &merged_ids.token_ids()[..prompt_ids.token_ids().len()],
        prompt_ids.token_ids()
    );
    let error = preprocessor
        .render_systemone_question(
            "test-model",
            "A decision",
            None,
            &["nswer".into()],
            (65_536, usize::MAX),
        )
        .unwrap_err();
    let incompatible = error
        .downcast_ref::<SystemOneCandidateLabelsIncompatible>()
        .unwrap();
    assert_eq!(incompatible.requested_candidates, 1);
    assert_eq!(incompatible.validated_candidates, 0);
}

#[test]
fn systemone_rejects_tool_only_reasoning_prefixes() {
    for (family, prefix) in [
        ("gemma4", "<|channel>thought\n"),
        ("kimi_k3", "<|open|>think<|sep|>"),
        ("minimax_m3", "<mm:think>"),
    ] {
        let card = ModelDeploymentCard::load_from_disk(
            "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
            None,
        )
        .unwrap();
        let mut preprocessor = OpenAIPreprocessor::new(card).unwrap();
        let preprocessor = Arc::get_mut(&mut preprocessor).unwrap();
        preprocessor.tool_call_parser = Some(family.into());
        preprocessor.formatter = test_prompt_formatter(prefix);
        let encodes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        preprocessor.tokenizer = Arc::new(SystemOneCountingTokenizer(encodes.clone()));
        let kwargs = serde_json::Map::from_iter([
            ("enable_thinking".into(), serde_json::json!(false)),
            ("thinking_mode".into(), serde_json::json!("disabled")),
        ]);
        let error = preprocessor
            .render_systemone_question(
                "test-model",
                "A decision",
                Some(&kwargs),
                &["A".into()],
                (65_536, usize::MAX),
            )
            .unwrap_err();
        assert!(
            error.to_string().contains("closes or disables reasoning"),
            "{family}: {error}"
        );
        assert_eq!(encodes.load(std::sync::atomic::Ordering::Relaxed), 0);
    }
}

struct SystemOneSegmentedFormatter;

impl OAIPromptFormatter for SystemOneSegmentedFormatter {
    fn supports_add_generation_prompt(&self) -> bool {
        true
    }

    fn render(&self, request: &dyn OAIChatLikeRequest) -> anyhow::Result<String> {
        Ok(self.render_prompt(request)?.into_text())
    }

    fn render_prompt(&self, request: &dyn OAIChatLikeRequest) -> anyhow::Result<RenderedPrompt> {
        let messages = serde_json::to_value(request.messages())?;
        Ok(RenderedPrompt::segmented(vec![
            dynamo_renderer::RenderedSegment::new(messages[0]["content"].as_str().unwrap(), false),
        ]))
    }
}

#[test]
fn systemone_special_token_text_is_an_input_error() {
    let mut card =
        ModelDeploymentCard::load_from_disk("../llm/tests/data/sample-models/TinyLlama_v1.1", None)
            .unwrap();
    card.runtime_config.tokenizer_backend =
        Some(dynamo_model_card::local_model::runtime_config::TokenizerBackend::Fastokens);
    let mut preprocessor = OpenAIPreprocessor::new(card).unwrap();
    Arc::get_mut(&mut preprocessor).unwrap().formatter = Arc::new(SystemOneSegmentedFormatter);
    let error = preprocessor
        .render_systemone_question(
            "test-model",
            "literal </s> text",
            None,
            &[" A".into()],
            (65_536, usize::MAX),
        )
        .unwrap_err();
    assert!(error.to_string().contains("round-trips"), "{error:#}");
    assert_eq!(
        error.downcast_ref::<DynamoError>().unwrap().error_type(),
        ErrorType::InvalidArgument
    );
}

#[test]
fn deepseek_v41_preserves_markers_and_initializes_backend_reasoning() {
    for (tool, reasoning) in [(Some("deepseek_v41"), None), (None, Some("deepseek_v41"))] {
        assert!(
            OpenAIPreprocessor::parser_requires_special_tokens(
                dynamo_frontend_protocols::openai::chat_completions::unified_parser::selected_family(
                    tool, reasoning,
                ),
                tool,
                reasoning,
            )
            .unwrap()
        );
    }
    assert_eq!(
        OpenAIPreprocessor::prompt_injected_reasoning_ended_arg(
            Some("deepseek_v41"),
            Some("<｜Assistant｜><think>"),
        ),
        Some(false)
    );
    assert_eq!(
        OpenAIPreprocessor::prompt_injected_reasoning_ended_arg(
            Some("deepseek_v41"),
            Some("<｜Assistant｜></think>"),
        ),
        None
    );
    let disabled = HashMap::from([("thinking".to_string(), serde_json::json!(false))]);
    assert!(OpenAIPreprocessor::is_reasoning_disabled_by_request(
        Some("deepseek_v41"),
        Some(&disabled)
    ));
}

#[test]
fn lifecycle_preprocessing_requires_frontend_capture() {
    const CHILD: &str = "DYNAMO_PREPROCESSOR_LIFECYCLE_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        // Enable the process-cached knob without racing other tests.
        let output = crate::test_utils::isolated_command(
            "tests::lifecycle_preprocessing_requires_frontend_capture",
        )
        .env(CHILD, "1")
        .env("DYN_LIFECYCLE_TRACE_ENABLED", "true")
        .output()
        .unwrap();
        crate::test_utils::assert_isolated_success(&output);
        return;
    }

    assert!(
        LifecycleTrace::from_request_id_with_role(
            "knob-probe",
            dynamo_runtime::telemetry::LifecycleOperationRole::Worker,
        )
        .is_enabled()
    );
    let mut context = PipelineContext::new(());
    assert!(!preprocessing_lifecycle(&context).is_enabled());
    context.insert(LIFECYCLE_TRACE_CONTEXT_KEY, LifecycleTrace::new(false));
    assert!(!preprocessing_lifecycle(&context).is_enabled());
    context.insert(LIFECYCLE_TRACE_CONTEXT_KEY, LifecycleTrace::new(true));
    assert!(preprocessing_lifecycle(&context).is_enabled());
}

#[test]
fn guided_tool_streaming_release_only_when_guided_json_and_not_rolled_back() {
    assert!(
        OpenAIPreprocessor::guided_tool_streaming_release(true, false),
        "a forced tool_choice with an installed grammar releases incrementally by default"
    );
    assert!(
        !OpenAIPreprocessor::guided_tool_streaming_release(true, true),
        "DYN_ENABLE_GUIDED_TOOL_STREAMING=false must fall back to buffer-to-completion \
         even when guided JSON is installed"
    );
    assert!(
        !OpenAIPreprocessor::guided_tool_streaming_release(false, false),
        "no installed grammar means nothing to release incrementally, rollback or not"
    );
    assert!(
        !OpenAIPreprocessor::guided_tool_streaming_release(false, true),
        "no installed grammar means nothing to release incrementally, rollback or not"
    );
}

fn parser_route_test_request(
    tool_choice: ChatCompletionToolChoiceOption,
) -> NvCreateChatCompletionRequest {
    NvCreateChatCompletionRequest {
        responses_tools: None,
        chat_template_tools: None,
        inner: dynamo_protocols::types::CreateChatCompletionRequestArgs::default()
            .model("test")
            .messages(vec![
                dynamo_protocols::types::ChatCompletionRequestMessage::User(
                    dynamo_protocols::types::ChatCompletionRequestUserMessage {
                        content:
                            dynamo_protocols::types::ChatCompletionRequestUserMessageContent::Text(
                                "test".to_string(),
                            ),
                        name: None,
                    },
                ),
            ])
            .tools(vec![dynamo_protocols::types::ChatCompletionTool {
                custom: None,
                r#type: dynamo_protocols::types::ChatCompletionToolType::Function,
                defer_loading: None,
                function: dynamo_protocols::types::FunctionObject {
                    name: "get_weather".to_string(),
                    description: None,
                    parameters: None,
                    strict: None,
                    defer_loading: None,
                },
            }])
            .tool_choice(tool_choice)
            .build()
            .unwrap(),
        common: Default::default(),
        nvext: None,
        chat_template_args: None,
        thinking: None,
        thinking_token_budget: None,
        preserve_thinking: None,
        media_io_kwargs: None,
        return_tokens_as_token_ids: None,
        unsupported_fields: Default::default(),
    }
}

// Dynamo chooses the route after rendering and installing guidance. The parser
// corpus cannot express this prompt-to-route handoff or the batch consumer.
#[tokio::test]
async fn muse_forced_choice_preserves_calls_after_native_prompt_prefill() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::muse_forced_choice_preserves_calls_after_native_prompt_prefill"
        ),
        &[],
    ) {
        return;
    }
    let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct");
    let mut card = ModelDeploymentCard::load_from_disk(model_path, None).unwrap();
    card.runtime_config.reasoning_parser = Some("muse_glimmer".to_string());
    let preprocessor = OpenAIPreprocessor::new(card).unwrap();
    let request = parser_route_test_request(ChatCompletionToolChoiceOption::Required);
    let prefill = OpenAIPreprocessor::prompt_reasoning_prefill_for_parsers(
        None,
        Some("muse_glimmer"),
        Some("assistant to=self<|message|>"),
    );
    let raw = r#"[{"name":"get_weather","parameters":{"city":"Tokyo"}}]"#;
    let chunks = [
        serde_json::json!({"id":"test", "object":"chat.completion.chunk", "created":0,
            "model":"test", "choices":[{"index":0,"delta":{"content":raw},"finish_reason":null}]}),
        serde_json::json!({"id":"test", "object":"chat.completion.chunk", "created":0,
            "model":"test", "choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}),
    ]
    .into_iter()
    .map(|chunk| {
        Annotated::from_data(
            serde_json::from_value::<NvCreateChatCompletionStreamResponse>(chunk).unwrap(),
        )
    });
    let output = preprocessor
        .postprocessor_parsing_stream(stream::iter(chunks), &request, prefill, false)
        .unwrap();
    let result =
        dynamo_frontend_protocols::openai::chat_completions::aggregator::DeltaAggregator::apply(
            output,
            dynamo_frontend_protocols::openai::ParsingOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(
        result.inner.choices[0].finish_reason,
        Some(dynamo_protocols::types::FinishReason::ToolCalls)
    );
    let calls = result.inner.choices[0].message.tool_calls.as_ref().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "get_weather");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap(),
        serde_json::json!({"city":"Tokyo"})
    );
}

#[tokio::test]
async fn muse_prompt_prefill_follows_request_route() {
    const CHILD: &str = "DYNAMO_MUSE_PREFILL_ROUTE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        for version in ["auto", "2"] {
            let output = crate::test_utils::isolated_command(
                "tests::muse_prompt_prefill_follows_request_route",
            )
            .env(CHILD, version)
            .env(env_llm::DYN_PARSER_VERSION, version)
            .output()
            .unwrap();
            crate::test_utils::assert_isolated_success(&output);
        }
        return;
    }
    let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct");
    let named = serde_json::from_value::<ChatCompletionToolChoiceOption>(
        serde_json::json!({"type":"function","function":{"name":"get_weather"}}),
    )
    .unwrap();
    for alias in ["muse_glimmer", "muse"] {
        for (tool, reasoning) in [
            (None, Some(alias)),
            (Some("muse_glimmer"), Some(alias)),
            (Some("muse_glimmer"), None),
        ] {
            for choice in [
                ChatCompletionToolChoiceOption::Required,
                named.clone(),
                ChatCompletionToolChoiceOption::Auto,
                ChatCompletionToolChoiceOption::None,
            ] {
                let forced = matches!(
                    choice,
                    ChatCompletionToolChoiceOption::Required
                        | ChatCompletionToolChoiceOption::Named(_)
                );
                let request = parser_route_test_request(choice.clone());
                for structural_tag in [false, true] {
                    let mut card =
                        ModelDeploymentCard::load_from_disk(model_path.clone(), None).unwrap();
                    card.runtime_config.tool_call_parser = tool.map(str::to_string);
                    card.runtime_config.reasoning_parser = reasoning.map(str::to_string);
                    let mut preprocessor = OpenAIPreprocessor::new(card).unwrap();
                    let constraint = crate::tool_choice::guided_tool_constraint(
                        &request,
                        tool,
                        reasoning,
                        structural_tag,
                    )
                    .unwrap();
                    let route = preprocessor
                        .tool_processing_route(&request, &constraint)
                        .unwrap();
                    let unified = true;
                    assert_eq!(matches!(route, ToolProcessingRoute::Unified(_)), unified);
                    for (prompt, native_open, generic_open) in [
                        ("assistant to=self<|message|>", true, false),
                        ("assistant<think>", false, true),
                        ("assistant", false, false),
                    ] {
                        // Exercise the same rendered-prompt handoff as generate, without a model.
                        Arc::get_mut(&mut preprocessor).unwrap().formatter =
                            test_prompt_formatter(prompt);
                        let (_, _, prefill) = preprocessor
                            .preprocess_request(&request, None)
                            .await
                            .unwrap();
                        let expected_prefill = if unified {
                            native_open
                        } else if reasoning.is_some() {
                            generic_open
                        } else {
                            native_open
                        };
                        assert_eq!(prefill.for_route(&route), expected_prefill);
                        let body = match (&choice, structural_tag) {
                            (ChatCompletionToolChoiceOption::Required, _)
                                if !unified || !structural_tag =>
                            {
                                r#"[{"name":"get_weather","parameters":{"city":"Tokyo"}}]"#
                            }
                            (ChatCompletionToolChoiceOption::Named(_), _)
                                if !unified || !structural_tag =>
                            {
                                r#"{"city":"Tokyo"}"#
                            }
                            _ => "answer",
                        };
                        let raw = if !unified && reasoning.is_some() && generic_open {
                            format!("thought</think>{body}")
                        } else if unified && native_open && !forced {
                            format!(
                                "thought<|eom|><|start|>assistant to=user<|message|>{body}<|eot|>"
                            )
                        } else {
                            body.to_string()
                        };
                        for split in 0..=raw.len() {
                            let input = || {
                                [Some(&raw[..split]), Some(&raw[split..]), None].into_iter().map(|text| {
                                    Annotated::from_data(serde_json::from_value::<NvCreateChatCompletionStreamResponse>(serde_json::json!({
                                        "id":"test", "object":"chat.completion.chunk", "created":0, "model":"test",
                                        "choices":[{"index":0,"delta":{"content":text},"finish_reason": if text.is_none() { Some("stop") } else { None }}]
                                    })).unwrap())
                                }).collect::<Vec<_>>()
                            };
                            let actual: Vec<_> = preprocessor
                                .postprocessor_parsing_stream(
                                    stream::iter(input()),
                                    &request,
                                    prefill.clone(),
                                    structural_tag,
                                )
                                .unwrap()
                                .collect()
                                .await;
                            // Legacy expectations come from the pre-PR Basic <think> contract;
                            // native expectations belong only to unified routes. Explicit booleans
                            // also pin compatibility for existing postprocessor callers.
                            let expected: Vec<_> = preprocessor
                                .postprocessor_parsing_stream(
                                    stream::iter(input()),
                                    &request,
                                    expected_prefill,
                                    structural_tag,
                                )
                                .unwrap()
                                .collect()
                                .await;
                            let snapshot = |chunks: &[Annotated<
                                NvCreateChatCompletionStreamResponse,
                            >]| {
                                chunks
                                    .iter()
                                    .map(|chunk| {
                                        let mut value = serde_json::to_value(chunk).unwrap();
                                        if let Some(data) = value.get_mut("data") {
                                            for choice in data["choices"].as_array_mut().unwrap() {
                                                if let Some(calls) =
                                                    choice["delta"]["tool_calls"].as_array_mut()
                                                {
                                                    for call in calls {
                                                        if call.get("id").is_some() {
                                                            call["id"] =
                                                                serde_json::json!("generated-id");
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        value
                                    })
                                    .collect::<Vec<_>>()
                            };
                            assert_eq!(
                                snapshot(&actual),
                                snapshot(&expected),
                                "{alias} {choice:?} tag={structural_tag} prompt={prompt} split={split}"
                            );
                            assert!(actual.iter().all(|chunk| chunk.error.is_none()));
                            // TODO: the published legacy Basic parser loses split
                            // </think> markers. Preserve its boolean-path output above, but
                            // qualify call recovery below only for unsplit generic-prefill input.
                            if !unified
                                && reasoning.is_some()
                                && generic_open
                                && split != 0
                                && split != raw.len()
                            {
                                continue;
                            }
                            assert!(
                                actual
                                    .iter()
                                    .filter_map(|chunk| chunk.data.as_ref())
                                    .flat_map(|chunk| &chunk.inner.choices)
                                    .any(|choice| choice.finish_reason.is_some()),
                                "missing finish: {alias} {choice:?} tag={structural_tag} prompt={prompt} split={split} chunks={:?}",
                                snapshot(&actual)
                            );
                            let batch = dynamo_frontend_protocols::openai::chat_completions::aggregator::DeltaAggregator::apply(
                                stream::iter(actual), dynamo_frontend_protocols::openai::ParsingOptions::default(),
                            ).await.unwrap();
                            if forced && !structural_tag {
                                let calls =
                                    batch.inner.choices[0].message.tool_calls.as_ref().unwrap();
                                assert_eq!(calls.len(), 1);
                                assert_eq!(calls[0].function.name, "get_weather");
                                assert_eq!(
                                    serde_json::from_str::<serde_json::Value>(
                                        &calls[0].function.arguments
                                    )
                                    .unwrap(),
                                    serde_json::json!({"city":"Tokyo"})
                                );
                                assert_eq!(
                                    batch.inner.choices[0].finish_reason,
                                    Some(dynamo_protocols::types::FinishReason::ToolCalls)
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn all_requested_families_use_unified_serving_route_for_every_tool_policy() {
    const CHILD: &str = "DYNAMO_ALL_UNIFIED_SERVING_ROUTE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        for (version, experimental) in [
            (None, None),
            (Some("auto"), None),
            (Some("2"), None),
            (None, Some("false")),
            (None, Some("true")),
        ] {
            let mut command = crate::test_utils::isolated_command(
                "tests::all_requested_families_use_unified_serving_route_for_every_tool_policy",
            );
            command.arg("--test-threads=1").env(CHILD, "1");
            if let Some(version) = version {
                command.env(env_llm::DYN_PARSER_VERSION, version);
            } else {
                command.env_remove(env_llm::DYN_PARSER_VERSION);
            }
            if let Some(experimental) = experimental {
                command.env(env_llm::DYN_ENABLE_EXPERIMENTAL_PARSERS_V2, experimental);
            } else {
                command.env_remove(env_llm::DYN_ENABLE_EXPERIMENTAL_PARSERS_V2);
            }
            let output = command.output().unwrap();
            crate::test_utils::assert_isolated_success(&output);
        }
        return;
    }
    let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct");
    for (tool, reasoning, family) in [
        ("deepseek_v4", "deepseek_v4", "deepseek_v4"),
        ("deepseek_v41", "deepseek_v41", "deepseek_v41"),
        ("gemma4", "gemma4", "gemma4"),
        ("glm47", "glm45", "glm47"),
        ("kimi_k2", "kimi_k25", "kimi_k2"),
        ("kimi_k3", "kimi_k3", "kimi_k3"),
        ("muse", "muse", "muse_glimmer"),
        ("qwen3_coder", "qwen3", "qwen3"),
    ] {
        let mut card = ModelDeploymentCard::load_from_disk(model_path.clone(), None).unwrap();
        card.runtime_config.tool_call_parser = Some(tool.to_string());
        card.runtime_config.reasoning_parser = Some(reasoning.to_string());
        let preprocessor = OpenAIPreprocessor::new(card).unwrap();
        for choice in [
            ChatCompletionToolChoiceOption::Auto,
            ChatCompletionToolChoiceOption::None,
            ChatCompletionToolChoiceOption::Required,
            serde_json::from_value(
                serde_json::json!({"type":"function","function":{"name":"get_weather"}}),
            )
            .unwrap(),
        ] {
            for structural_tag in [false, true] {
                let mut request = parser_route_test_request(choice.clone());
                for has_tools in [true, false] {
                    if !has_tools {
                        request.inner.tools = None;
                    }
                    let constraint = crate::tool_choice::guided_tool_constraint(
                        &request,
                        Some(tool),
                        Some(reasoning),
                        structural_tag,
                    );
                    if !has_tools
                        && !matches!(
                            choice,
                            ChatCompletionToolChoiceOption::Auto
                                | ChatCompletionToolChoiceOption::None
                        )
                    {
                        // Forced choices require declared tools at request validation.
                        continue;
                    }
                    let constraint = constraint.unwrap();
                    assert_eq!(
                        preprocessor
                            .tool_processing_route(&request, &constraint)
                            .unwrap(),
                        ToolProcessingRoute::Unified(family),
                        "{tool}/{reasoning} {choice:?} structural_tag={structural_tag} has_tools={has_tools}"
                    );
                }
            }
        }
    }
}

#[test]
fn experimental_flag_uses_explicit_v2_compatibility_validation() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::experimental_flag_uses_explicit_v2_compatibility_validation"
        ),
        &[(env_llm::DYN_ENABLE_EXPERIMENTAL_PARSERS_V2, "true")],
    ) {
        return;
    }
    for (tool, reasoning) in [
        ("llama3_json", None),
        ("qwen3_coder", Some("deepseek_r1")),
        ("qwen3_coder", Some("hermes")),
    ] {
        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct");
        let mut card = ModelDeploymentCard::load_from_disk(model_path, None).unwrap();
        card.model_type = dynamo_model_card::model_type::ModelType::Chat;
        card.runtime_config.tool_call_parser = Some(tool.to_string());
        card.runtime_config.reasoning_parser = reasoning.map(str::to_string);
        let error = OpenAIPreprocessor::new(card)
            .err()
            .expect("unsupported V2 configuration must fail");
        assert!(error.to_string().contains("DYN_PARSER_VERSION=2"));
    }
}

#[test]
fn explicit_v2_rejects_modes_that_require_the_v1_jail() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::explicit_v2_rejects_modes_that_require_the_v1_jail"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }

    let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct");
    for (parser, structural_tag) in [
        ("muse_glimmer", false),
        ("muse_glimmer", true),
        ("qwen3_coder", false),
        ("qwen3_coder", true),
    ] {
        let mut card = ModelDeploymentCard::load_from_disk(model_path.clone(), None).unwrap();
        card.runtime_config.tool_call_parser = Some(parser.to_string());
        let preprocessor = OpenAIPreprocessor::new(card).unwrap();
        let request = parser_route_test_request(ChatCompletionToolChoiceOption::Required);
        let constraint = crate::tool_choice::guided_tool_constraint(
            &request,
            Some(parser),
            None,
            structural_tag,
        )
        .unwrap();
        assert_eq!(
            preprocessor
                .tool_processing_route(&request, &constraint)
                .unwrap(),
            ToolProcessingRoute::Unified(if parser == "muse_glimmer" {
                "muse_glimmer"
            } else {
                "qwen3"
            }),
        );
    }

    let card = ModelDeploymentCard::load_from_disk(model_path, None).unwrap();
    let preprocessor = OpenAIPreprocessor::new(card).unwrap();
    let request = parser_route_test_request(ChatCompletionToolChoiceOption::Required);
    let constraint =
        crate::tool_choice::guided_tool_constraint(&request, None, None, false).unwrap();
    let error = preprocessor
        .tool_processing_route(&request, &constraint)
        .expect_err("explicit v2 must not construct an unconfigured immediate jail");
    let dynamo_error = error
        .downcast_ref::<DynamoError>()
        .expect("request-route errors must retain their InvalidArgument classification");
    assert_eq!(dynamo_error.error_type(), ErrorType::InvalidArgument);
    assert!(
        dynamo_error
            .message()
            .contains("requires the v1 tool-call jail")
    );
    match dynamo_error::http::http_action_for_error(dynamo_error) {
        dynamo_error::http::ClientErrorAction::Respond { status, .. } => {
            assert_eq!(status.as_u16(), 400);
        }
        dynamo_error::http::ClientErrorAction::NoDelivery => {
            panic!("invalid parser-route requests must return an HTTP response");
        }
    }
}

#[test]
fn legacy_jail_rejects_multiple_choices_for_choice_specific_nvext() {
    let engine_data = vec!["engine_data".to_string()];
    let request_level = vec!["timing".to_string(), "worker_id".to_string()];

    assert!(validate_legacy_jail_nvext_choice_count(2, Some(&engine_data), true).is_err());
    assert!(validate_legacy_jail_nvext_choice_count(1, Some(&engine_data), true).is_ok());
    assert!(validate_legacy_jail_nvext_choice_count(2, Some(&request_level), true).is_ok());

    for route in [
        ToolProcessingRoute::Unified("muse_glimmer"),
        ToolProcessingRoute::Unified("qwen3"),
        ToolProcessingRoute::PassThrough,
    ] {
        assert!(
            validate_legacy_jail_nvext_choice_count(
                2,
                Some(&engine_data),
                route.uses_legacy_jail(),
            )
            .is_ok()
        );
    }
}

fn chat_stream_chunk(
    index: u32,
    role: Option<Role>,
) -> Annotated<NvCreateChatCompletionStreamResponse> {
    #[allow(deprecated)]
    let choice = ChatChoiceStream {
        index,
        delta: ChatCompletionStreamResponseDelta {
            role,
            content: Some(ChatCompletionMessageContent::Text("content".to_string())),
            tool_calls: None,
            function_call: None,
            refusal: None,
            reasoning_content: None,
        },
        finish_reason: None,
        logprobs: None,
    };
    Annotated::from_data(NvCreateChatCompletionStreamResponse {
        message_boundary: None,
        inner: CreateChatCompletionStreamResponse {
            id: "test".to_string(),
            choices: vec![choice],
            created: 0,
            model: "test".to_string(),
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
    })
}

fn reasoning_usage_chunk(
    reasoning: Option<&str>,
    content: Option<&str>,
    chunk_tokens: usize,
) -> Annotated<NvCreateChatCompletionStreamResponse> {
    let mut chunk = chat_stream_chunk(0, None);
    let data = chunk.data.as_mut().unwrap();
    data.inner.choices[0].delta.reasoning_content = reasoning.map(str::to_string);
    data.inner.choices[0].delta.content = content
        .map(str::to_string)
        .map(ChatCompletionMessageContent::Text);
    data.llm_metrics = Some(LLMMetricAnnotation {
        chunk_tokens,
        ..Default::default()
    });
    chunk
}

fn reasoning_usage_trailer(
    completion_tokens: u32,
    backend_reasoning_tokens: Option<u32>,
) -> Annotated<NvCreateChatCompletionStreamResponse> {
    let mut chunk = chat_stream_chunk(0, None);
    let data = chunk.data.as_mut().unwrap();
    data.inner.choices.clear();
    let mut usage = dynamo_protocols::types::CompletionUsage {
        prompt_tokens: 5,
        completion_tokens,
        total_tokens: 5 + completion_tokens,
        prompt_tokens_details: None,
        completion_tokens_details: None,
    };
    if let Some(reasoning_tokens) = backend_reasoning_tokens {
        usage
            .completion_tokens_details
            .get_or_insert_default()
            .reasoning_tokens = Some(reasoning_tokens);
    }
    data.inner.usage = Some(usage);
    data.llm_metrics = Some(LLMMetricAnnotation {
        output_tokens: completion_tokens as usize,
        ..Default::default()
    });
    chunk
}

#[tokio::test]
async fn reasoning_usage_estimator_stamps_shared_chat_usage() {
    let output = annotate_reasoning_usage(stream::iter(vec![
        reasoning_usage_chunk(Some("think"), None, 1),
        reasoning_usage_chunk(Some(" more"), None, 1),
        reasoning_usage_chunk(None, None, 1),
        reasoning_usage_chunk(None, Some("answer"), 1),
        reasoning_usage_trailer(4, None),
    ]))
    .collect::<Vec<_>>()
    .await;

    let usage = output
        .last()
        .and_then(|response| response.data.as_ref())
        .and_then(|chunk| chunk.inner.usage.as_ref())
        .unwrap();
    assert_eq!(
        usage
            .completion_tokens_details
            .as_ref()
            .and_then(|details| details.reasoning_tokens),
        Some(3)
    );
}

#[tokio::test]
async fn reasoning_usage_estimator_documents_mixed_chunk_overcount() {
    let output = annotate_reasoning_usage(stream::iter(vec![
        reasoning_usage_chunk(Some("think"), Some("answer"), 4),
        reasoning_usage_trailer(4, None),
    ]))
    .collect::<Vec<_>>()
    .await;

    let usage = output
        .last()
        .and_then(|response| response.data.as_ref())
        .and_then(|chunk| chunk.inner.usage.as_ref())
        .unwrap();
    assert_eq!(
        usage
            .completion_tokens_details
            .as_ref()
            .and_then(|details| details.reasoning_tokens),
        Some(4),
        "the chunk-granular estimate intentionally attributes the mixed chunk to reasoning"
    );
}

#[tokio::test]
async fn reasoning_usage_estimator_preserves_positive_backend_count() {
    let output = annotate_reasoning_usage(stream::iter(vec![
        reasoning_usage_chunk(Some("two estimated tokens"), None, 2),
        reasoning_usage_trailer(2, Some(1)),
    ]))
    .collect::<Vec<_>>()
    .await;

    let usage = output
        .last()
        .and_then(|response| response.data.as_ref())
        .and_then(|chunk| chunk.inner.usage.as_ref())
        .unwrap();
    assert_eq!(
        usage
            .completion_tokens_details
            .as_ref()
            .and_then(|details| details.reasoning_tokens),
        Some(1)
    );
}

#[tokio::test]
async fn reasoning_usage_excludes_a_held_tool_call() {
    use dynamo_frontend_protocols::openai::GuidedToolConstraint;
    use dynamo_frontend_protocols::openai::chat_completions::unified_parser;
    let thought = ["The user", " wants", " a file", ".</think>"];
    let call = format!(
        "<tool_call>write<arg_key>content</arg_key><arg_value>{}</arg_value></tool_call>",
        "x".repeat(40)
    );
    let pieces: Vec<String> = thought
        .iter()
        .map(|piece| piece.to_string())
        .chain(
            call.as_bytes()
                .chunks(4)
                .map(|piece| String::from_utf8(piece.to_vec()).unwrap()),
        )
        .collect();
    let mut chunks: Vec<_> = pieces
        .iter()
        .map(|piece| reasoning_usage_chunk(None, Some(piece), 1))
        .collect();
    chunks
        .last_mut()
        .unwrap()
        .data
        .as_mut()
        .unwrap()
        .inner
        .choices[0]
        .finish_reason = Some(FinishReason::ToolCalls);
    chunks.push(reasoning_usage_trailer(pieces.len() as u32, None));
    let tools = vec![dynamo_parsers::tool_calling::ToolDefinition {
        name: "write".to_string(),
        parameters: Some(serde_json::json!({
            "type": "object",
            "properties": {"content": {"type": "string"}}
        })),
        strict: None,
    }];
    let raw = unified_parser::apply_stream_with_constraint(
        stream::iter(chunks),
        Some(tools),
        GuidedToolConstraint::None,
        dynamo_parsers_v2::UnifiedParserStartingState::Reasoning,
        "glm47",
        true,
    );
    let output =
        OpenAIPreprocessor::apply_unified_response_policies(Box::pin(raw), true, false, false)
            .collect::<Vec<_>>()
            .await;

    assert!(
        output
            .iter()
            .filter_map(|response| response.data.as_ref())
            .flat_map(|chunk| &chunk.inner.choices)
            .any(|choice| choice.delta.tool_calls.is_some()),
        "the parser must emit the held call"
    );
    let usage = output
        .last()
        .and_then(|response| response.data.as_ref())
        .and_then(|chunk| chunk.inner.usage.as_ref())
        .unwrap();
    assert_eq!(
        usage
            .completion_tokens_details
            .as_ref()
            .and_then(|details| details.reasoning_tokens),
        Some(thought.len() as u32),
        "only the thought chunks are reasoning, not the chunks of the held call"
    );
}

#[tokio::test]
async fn reasoning_usage_settles_held_tokens_per_choice() {
    let on_choice = |index: u32, mut chunk: Annotated<NvCreateChatCompletionStreamResponse>| {
        chunk.data.as_mut().unwrap().inner.choices[0].index = index;
        chunk
    };
    let mut tool_call = on_choice(1, reasoning_usage_chunk(None, None, 1));
    tool_call.data.as_mut().unwrap().inner.choices[0]
        .delta
        .tool_calls = Some(vec![
        dynamo_protocols::types::ChatCompletionMessageToolCallChunk {
            index: 0,
            id: Some("call-1".to_string()),
            r#type: None,
            function: Some(dynamo_protocols::types::FunctionCallStream {
                name: Some("write".to_string()),
                arguments: Some("{}".to_string()),
            }),
            custom: None,
        },
    ]);
    let output = annotate_reasoning_usage(stream::iter(vec![
        on_choice(0, reasoning_usage_chunk(Some("a"), None, 1)),
        on_choice(1, reasoning_usage_chunk(Some("b"), None, 1)),
        on_choice(0, reasoning_usage_chunk(None, None, 1)),
        on_choice(1, reasoning_usage_chunk(None, None, 1)),
        tool_call,
        reasoning_usage_trailer(5, None),
    ]))
    .collect::<Vec<_>>()
    .await;

    let usage = output
        .last()
        .and_then(|response| response.data.as_ref())
        .and_then(|chunk| chunk.inner.usage.as_ref())
        .unwrap();
    assert_eq!(
        usage
            .completion_tokens_details
            .as_ref()
            .and_then(|details| details.reasoning_tokens),
        Some(3),
        "choice 0's unreleased token stays reasoning; choice 1's call drops only its own"
    );
}

#[tokio::test]
async fn disabled_unified_reasoning_keeps_interleaved_text_order_in_stream_and_batch() {
    use dynamo_frontend_protocols::openai::GuidedToolConstraint;
    use dynamo_frontend_protocols::openai::chat_completions::unified_parser;
    for (family, input) in [
        (
            "kimi_k3",
            "<|open|>response<|sep|>before<|close|>response<|sep|><|open|>think<|sep|>hidden<|close|>think<|sep|><|open|>response<|sep|>after<|close|>response<|sep|>",
        ),
        (
            "muse_glimmer",
            "<|start|>assistant to=user<|message|>before<|eom|><|start|>assistant to=self<|message|>hidden<|eom|><|start|>assistant to=user<|message|>after<|eot|>",
        ),
    ] {
        let batch = unified_parser::parse_complete_with_policy(
            family,
            input,
            &GuidedToolConstraint::None,
            &[],
            unified_parser::UnifiedRequestPolicy {
                reasoning_disabled: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(batch.text, "beforehiddenafter", "{family}");
        assert!(batch.reasoning.is_empty());
        for split in input.char_indices().map(|(offset, _)| offset) {
            let (first, second) = input.split_at(split);
            let mut terminal = chat_stream_chunk(0, None);
            terminal.data.as_mut().unwrap().inner.choices[0]
                .delta
                .content = Some(ChatCompletionMessageContent::Text(second.to_string()));
            let mut first_chunk = chat_stream_chunk(0, None);
            first_chunk.data.as_mut().unwrap().inner.choices[0]
                .delta
                .content = Some(ChatCompletionMessageContent::Text(first.to_string()));
            terminal.data.as_mut().unwrap().inner.choices[0].finish_reason =
                Some(FinishReason::Stop);
            let raw = unified_parser::apply_stream_with_constraint(
                stream::iter([first_chunk, terminal]),
                None,
                GuidedToolConstraint::None,
                dynamo_parsers_v2::UnifiedParserStartingState::None,
                family,
                true,
            );
            let output = OpenAIPreprocessor::apply_unified_response_policies(
                Box::pin(raw),
                true,
                false,
                true,
            )
            .collect::<Vec<_>>()
            .await;
            let mut text = String::new();
            for choice in output
                .iter()
                .filter_map(|r| r.data.as_ref())
                .flat_map(|r| &r.inner.choices)
            {
                assert!(
                    choice.delta.reasoning_content.is_none(),
                    "{family} split={split}"
                );
                if let Some(ChatCompletionMessageContent::Text(t)) = &choice.delta.content {
                    text.push_str(t);
                }
            }
            assert_eq!(text, batch.text, "{family} split={split}");
        }
    }
}

#[tokio::test]
async fn force_nonempty_deferral_preserves_reasoning_usage() {
    let reasoning = reasoning_usage_chunk(Some("deferred thought"), None, 3);
    let mut terminal = chat_stream_chunk(0, None);
    let terminal_choice = &mut terminal.data.as_mut().unwrap().inner.choices[0];
    terminal_choice.delta.content = None;
    terminal_choice.finish_reason = Some(FinishReason::Stop);

    let output = OpenAIPreprocessor::apply_unified_response_policies(
        stream::iter(vec![reasoning, terminal, reasoning_usage_trailer(3, None)]),
        true,
        true,
        false,
    )
    .collect::<Vec<_>>()
    .await;
    let usage = output
        .last()
        .and_then(|response| response.data.as_ref())
        .and_then(|chunk| chunk.inner.usage.as_ref())
        .expect("held usage trailer");

    assert_eq!(
        usage
            .completion_tokens_details
            .as_ref()
            .and_then(|details| details.reasoning_tokens),
        Some(3),
        "deferral must not erase the parser's reasoning classification"
    );
    assert_eq!(
        output
            .iter()
            .filter_map(|response| response.data.as_ref())
            .filter(|chunk| chunk.llm_metrics.is_some())
            .count(),
        2,
        "one source metric and one usage-trailer metric must survive"
    );
}

#[tokio::test]
async fn test_normalize_chat_stream_roles_recovers_missing_first_role_per_choice() {
    let input = stream::iter(vec![
        // Mirrors a parser releasing buffered content without the role that
        // arrived on the original, swallowed chunk.
        chat_stream_chunk(0, None),
        chat_stream_chunk(1, None),
        chat_stream_chunk(0, Some(Role::Assistant)),
        chat_stream_chunk(1, Some(Role::Assistant)),
    ]);

    let output: Vec<_> = OpenAIPreprocessor::normalize_chat_stream_roles(input)
        .collect()
        .await;
    let roles: Vec<_> = output
        .iter()
        .map(|response| response.data.as_ref().unwrap().inner.choices[0].delta.role)
        .collect();

    assert_eq!(
        roles,
        vec![Some(Role::Assistant), Some(Role::Assistant), None, None,]
    );
}

#[tokio::test]
async fn legacy_jail_preserves_prompt_logprobs_metadata() {
    let expected: dynamo_frontend_protocols::worker::llm_backend::PromptLogprobs =
        serde_json::from_value(serde_json::json!([
            null,
            {"17": {"logprob": -0.25, "rank": 1, "decoded_token": " hello"}}
        ]))
        .expect("valid prompt logprobs");
    let mut chunk = terminal_chat_stream_chunk();
    chunk.data.as_mut().unwrap().prompt_logprobs = Some(Arc::new(expected.clone()));

    let output = OpenAIPreprocessor::apply_tool_calling_jail(
        None,
        None,
        None,
        false,
        false,
        stream::iter(vec![chunk]),
    )
    .collect::<Vec<_>>()
    .await;

    assert_eq!(
        output
            .iter()
            .filter_map(|response| response.data.as_ref())
            .find_map(|data| data.prompt_logprobs.as_deref()),
        Some(&expected)
    );
}

/// `required` starts the jail active. With no text to flush, it swallows a contentless
/// score, so only the end-of-stream choice can deliver it after the finish.
#[tokio::test]
async fn legacy_jail_delivers_swallowed_eos_score_after_finish() {
    let score = |token: &str| {
        Some(
            serde_json::from_value(serde_json::json!({
                "content": [{"token": token, "logprob": -0.5, "bytes": [], "top_logprobs": []}],
                "refusal": null
            }))
            .unwrap(),
        )
    };
    let mut finish = terminal_chat_stream_chunk();
    let choice = &mut finish.data.as_mut().unwrap().inner.choices[0];
    choice.delta.reasoning_content = Some("thought".to_string());
    choice.logprobs = score("thought");
    let mut eos = chat_stream_chunk(0, None);
    let choice = &mut eos.data.as_mut().unwrap().inner.choices[0];
    choice.delta.content = None;
    choice.logprobs = score("eos");

    let output = OpenAIPreprocessor::apply_tool_calling_jail(
        Some("hermes".to_string()),
        Some(ChatCompletionToolChoiceOption::Required),
        None,
        false,
        false,
        stream::iter(vec![finish, eos]),
    )
    .collect::<Vec<_>>()
    .await;

    let choices: Vec<_> = output
        .iter()
        .flat_map(|response| response.data.iter())
        .flat_map(|data| data.inner.choices.iter())
        .collect();
    assert_eq!(choices.len(), 2);
    assert_eq!(choices[0].finish_reason, Some(FinishReason::Stop));
    assert_eq!(choices[0].logprobs, score("thought"));
    let mut score_only =
        dynamo_frontend_protocols::openai::chat_completions::unified_parser::empty_choice(0);
    score_only.logprobs = score("eos");
    assert_eq!(choices[1], &score_only);
}

fn kimi_k3_reasoning_chunk(reasoning: &str) -> Annotated<NvCreateChatCompletionStreamResponse> {
    let mut chunk = chat_stream_chunk(0, Some(Role::Assistant));
    let choice = &mut chunk.data.as_mut().unwrap().inner.choices[0];
    choice.delta.content = None;
    choice.delta.reasoning_content = Some(reasoning.to_string());
    chunk
}

fn terminal_chat_stream_chunk() -> Annotated<NvCreateChatCompletionStreamResponse> {
    let mut chunk = chat_stream_chunk(0, None);
    let choice = &mut chunk.data.as_mut().unwrap().inner.choices[0];
    choice.delta.content = None;
    choice.finish_reason = Some(FinishReason::Stop);
    chunk
}

#[test]
fn a_tool_call_on_any_choice_marks_the_reply() {
    fn chunk(
        finish_reasons: &[Option<FinishReason>],
    ) -> Annotated<NvCreateChatCompletionStreamResponse> {
        let mut chunk = chat_stream_chunk(0, None);
        let choices = &mut chunk.data.as_mut().unwrap().inner.choices;
        let choice = choices.pop().unwrap();
        choices.extend(
            finish_reasons
                .iter()
                .zip(0..)
                .map(|(&finish_reason, index)| ChatChoiceStream {
                    index,
                    finish_reason,
                    ..choice.clone()
                }),
        );
        chunk
    }
    fn recorded(
        chunks: &[Annotated<NvCreateChatCompletionStreamResponse>],
        is_single_choice: bool,
    ) -> (Option<bool>, Option<bool>) {
        let (progress, updater) = dynamo_admission::host::request_progress(0);
        let tracker = RequestTracker::new();
        tracker.set_classifier_progress(updater);
        for chunk in chunks {
            record_reply_end(&tracker, chunk, is_single_choice);
        }
        (
            progress.reply_tool_call(),
            progress.reply_single_choice_stop(),
        )
    }
    use FinishReason::{Length, Stop, ToolCalls};

    let both = chunk(&[Some(Stop), Some(ToolCalls)]);
    assert_eq!(recorded(&[both], false), (Some(true), Some(false)));
    // A choice that stops later does not clear it.
    let then_stop = [chunk(&[Some(ToolCalls)]), chunk(&[Some(Stop)])];
    assert_eq!(recorded(&then_stop, false), (Some(true), Some(false)));
    assert_eq!(
        recorded(&[chunk(&[Some(Stop)])], false),
        (Some(false), Some(false))
    );
    assert_eq!(
        recorded(&[chunk(&[Some(Stop)])], true),
        (Some(false), Some(true))
    );
    assert_eq!(
        recorded(&[chunk(&[Some(Length)])], true),
        (Some(false), Some(false))
    );
    assert_eq!(recorded(&[chunk(&[None])], true), (None, None));

    for finishes in [[Stop, Length], [Length, Stop]] {
        let chunks = finishes.map(|finish| chunk(&[Some(finish)]));
        assert_eq!(recorded(&chunks, true), (Some(false), Some(false)));
    }

    let error = Annotated::from_error("invalid choice index 1");
    assert_eq!(recorded(std::slice::from_ref(&error), true), (None, None));
    assert_eq!(
        recorded(&[chunk(&[Some(Stop)]), error], true),
        (Some(false), Some(false))
    );
}

fn glm47_stream_chunk(
    content: &str,
    finish_reason: Option<FinishReason>,
) -> Annotated<NvCreateChatCompletionStreamResponse> {
    let mut chunk = chat_stream_chunk(0, Some(Role::Assistant));
    let choice = &mut chunk.data.as_mut().unwrap().inner.choices[0];
    choice.delta.content = Some(ChatCompletionMessageContent::Text(content.to_string()));
    choice.finish_reason = finish_reason;
    chunk
}

async fn apply_glm47_streaming_with_terminal(
    chunks: &[&str],
    terminal: FinishReason,
) -> Vec<Annotated<NvCreateChatCompletionStreamResponse>> {
    let chunks: Vec<String> = chunks.iter().map(|chunk| (*chunk).to_string()).collect();
    let chunk_count = chunks.len();
    OpenAIPreprocessor::apply_tool_calling_jail(
        Some("glm47".to_string()),
        None,
        None,
        false,
        false,
        stream::iter(chunks.into_iter().enumerate().map(move |(index, content)| {
            glm47_stream_chunk(&content, (index + 1 == chunk_count).then_some(terminal))
        })),
    )
    .collect()
    .await
}

async fn apply_glm47_streaming_length(
    chunks: &[&str],
) -> Vec<Annotated<NvCreateChatCompletionStreamResponse>> {
    apply_glm47_streaming_with_terminal(chunks, FinishReason::Length).await
}

fn has_finish_reason(
    output: &[Annotated<NvCreateChatCompletionStreamResponse>],
    reason: FinishReason,
) -> bool {
    output
        .iter()
        .flat_map(|response| response.data.iter())
        .flat_map(|data| data.inner.choices.iter())
        .any(|choice| choice.finish_reason == Some(reason))
}

fn emitted_tool_call_count(output: &[Annotated<NvCreateChatCompletionStreamResponse>]) -> usize {
    output
        .iter()
        .flat_map(|response| response.data.iter())
        .flat_map(|data| data.inner.choices.iter())
        .filter_map(|choice| choice.delta.tool_calls.as_ref())
        .map(|tool_calls| tool_calls.len())
        .sum()
}

fn stream_content(output: &[Annotated<NvCreateChatCompletionStreamResponse>]) -> String {
    output
        .iter()
        .flat_map(|response| response.data.iter())
        .flat_map(|data| data.inner.choices.iter())
        .filter_map(|choice| match &choice.delta.content {
            Some(ChatCompletionMessageContent::Text(content)) => Some(content.as_str()),
            _ => None,
        })
        .collect()
}

fn assert_glm47_streaming_length_output(
    output: &[Annotated<NvCreateChatCompletionStreamResponse>],
    expected_content: &str,
    split: usize,
) {
    assert_eq!(
        stream_content(output),
        expected_content,
        "split at byte {split} must reconstruct the complete visible response"
    );
    assert!(
        output
            .iter()
            .flat_map(|response| response.data.iter())
            .flat_map(|data| data.inner.choices.iter())
            .any(|choice| choice.finish_reason == Some(FinishReason::Length)),
        "split at byte {split} must preserve the terminal length delta"
    );
}

#[tokio::test]
async fn glm47_streaming_length_preserves_prose_and_suppresses_incomplete_marker() {
    let output = apply_glm47_streaming_length(&[
        "I can help. <tool_call>get_weather<arg_key>city</arg_key><arg_value>Par",
    ])
    .await;

    assert_eq!(stream_content(&output), "I can help. ");
    assert!(
        output
            .iter()
            .flat_map(|response| response.data.iter())
            .flat_map(|data| data.inner.choices.iter())
            .any(|choice| choice.finish_reason == Some(FinishReason::Length))
    );
}

#[tokio::test]
async fn glm47_streaming_length_preserves_quoted_marker_prose() {
    let content = r#"The literal "<tool_call>" marker is part of the explanation."#;
    for split in content.char_indices().map(|(index, _)| index).skip(1) {
        let output = apply_glm47_streaming_length(&[&content[..split], &content[split..]]).await;
        assert_glm47_streaming_length_output(&output, content, split);
    }
}

#[tokio::test]
async fn glm47_streaming_length_suppresses_incomplete_marker_at_every_split() {
    let input = "I can help. <tool_call>get_weather<arg_key>city</arg_key><arg_value>Par";
    for split in input.char_indices().map(|(index, _)| index).skip(1) {
        let output = apply_glm47_streaming_length(&[&input[..split], &input[split..]]).await;
        assert_glm47_streaming_length_output(&output, "I can help. ", split);
    }
}

#[tokio::test]
async fn glm47_streaming_stop_after_bare_tool_call_marker_reports_length() {
    let output =
        apply_glm47_streaming_with_terminal(&["I'll check. ", "<tool_call>"], FinishReason::Stop)
            .await;

    assert_eq!(stream_content(&output), "I'll check. ");
    assert!(has_finish_reason(&output, FinishReason::Length));
    assert!(!has_finish_reason(&output, FinishReason::Stop));
    assert_eq!(emitted_tool_call_count(&output), 0);
}

#[tokio::test]
async fn glm47_streaming_stop_after_partial_function_name_reports_length() {
    let output =
        apply_glm47_streaming_with_terminal(&["I'll check. <tool_call>ipy"], FinishReason::Stop)
            .await;

    assert_eq!(stream_content(&output), "I'll check. ");
    assert!(has_finish_reason(&output, FinishReason::Length));
    assert!(!has_finish_reason(&output, FinishReason::Stop));
}

#[tokio::test]
async fn glm47_streaming_stop_after_partial_arguments_reports_length_without_markup() {
    let output = apply_glm47_streaming_with_terminal(
        &["<tool_call>get_weather<arg_key>city</arg_key><arg_value>Par"],
        FinishReason::Stop,
    )
    .await;

    assert!(stream_content(&output).is_empty());
    assert!(has_finish_reason(&output, FinishReason::Length));
    assert!(!has_finish_reason(&output, FinishReason::Stop));
    assert_eq!(emitted_tool_call_count(&output), 0);
}

#[tokio::test]
async fn glm47_streaming_stop_without_marker_keeps_stop() {
    let output = apply_glm47_streaming_with_terminal(
        &["Done. ", "The worker exited normally."],
        FinishReason::Stop,
    )
    .await;

    assert_eq!(stream_content(&output), "Done. The worker exited normally.");
    assert!(has_finish_reason(&output, FinishReason::Stop));
    assert!(!has_finish_reason(&output, FinishReason::Length));
}

#[tokio::test]
async fn glm47_streaming_stop_with_quoted_marker_keeps_stop() {
    let content = r#"The literal "<tool_call>" marker is part of the explanation."#;
    let output = apply_glm47_streaming_with_terminal(&[content], FinishReason::Stop).await;

    assert!(has_finish_reason(&output, FinishReason::Stop));
    assert!(!has_finish_reason(&output, FinishReason::Length));
    assert_eq!(emitted_tool_call_count(&output), 0);
}

#[tokio::test]
async fn glm47_streaming_complete_call_on_stop_keeps_tool_calls() {
    let output = apply_glm47_streaming_with_terminal(
        &["<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"],
        FinishReason::Stop,
    )
    .await;

    assert_eq!(emitted_tool_call_count(&output), 1);
    assert!(has_finish_reason(&output, FinishReason::ToolCalls));
    assert!(!has_finish_reason(&output, FinishReason::Length));
}

/// A prose-only answer never completes a call, so nothing drains the recovery
/// buffer through the marker path. The buffer must still stay proportional to the
/// unemitted tail, or every chunk rescans the whole response.
#[tokio::test]
async fn glm47_streaming_prose_only_round_trips_without_retaining_the_response() {
    let chunk_text = "the quick brown fox ";
    let chunks: Vec<&str> = std::iter::repeat_n(chunk_text, 400).collect();
    let output = apply_glm47_streaming_length(&chunks).await;

    assert_eq!(stream_content(&output), chunk_text.repeat(400));
}

/// The recovery buffer holds only what the client has not seen yet, so a long
/// prose answer must still arrive whole. Without the compaction this text is
/// retained and rescanned in full on every chunk.
#[tokio::test]
async fn glm47_streaming_long_prose_survives_buffer_compaction() {
    let chunks: Vec<String> = (0..400).map(|i| format!("chunk {i} of prose. ")).collect();
    let expected: String = chunks.concat();
    let borrowed: Vec<&str> = chunks.iter().map(String::as_str).collect();

    let output = apply_glm47_streaming_length(&borrowed).await;

    assert_eq!(stream_content(&output), expected);
}

#[tokio::test]
async fn glm47_streaming_length_keeps_an_empty_safe_terminal_recovery_delta() {
    let output = apply_glm47_streaming_length(&[
        "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Par",
    ])
    .await;

    assert!(stream_content(&output).is_empty());
    let terminal_choices: Vec<_> = output
        .iter()
        .flat_map(|response| response.data.iter())
        .flat_map(|data| data.inner.choices.iter())
        .filter(|choice| choice.finish_reason == Some(FinishReason::Length))
        .collect();
    assert_eq!(
        terminal_choices.len(),
        1,
        "the recovery event must be observable"
    );
    assert!(
        terminal_choices[0].delta.content.is_none()
            && terminal_choices[0].delta.tool_calls.is_none(),
        "the observable recovery delta must not expose raw markup or partial arguments"
    );
}

#[test]
fn effective_tool_predicates_match_protocol_definition() {
    let cases = [
        (
            "no tools",
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "test"}]
            }),
        ),
        (
            "empty top-level tools",
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "test"}],
                "tools": []
            }),
        ),
        (
            "top-level tools",
            serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "test"}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {"type": "object"}
                    }
                }]
            }),
        ),
        (
            "empty system tools",
            serde_json::json!({
                "model": "test-model",
                "messages": [
                    {"role": "system", "content": "", "tools": []},
                    {"role": "user", "content": "test"}
                ]
            }),
        ),
        (
            "system tools",
            serde_json::json!({
                "model": "test-model",
                "messages": [
                    {"role": "system", "content": "", "tools": [{"name": "lookup"}]},
                    {"role": "user", "content": "test"}
                ]
            }),
        ),
        (
            "later system tools",
            serde_json::json!({
                "model": "test-model",
                "messages": [
                    {"role": "system", "content": "", "tools": []},
                    {"role": "user", "content": "test"},
                    {"role": "system", "content": "", "tools": [{"name": "lookup"}]}
                ]
            }),
        ),
    ];

    for (case, value) in cases {
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(value).expect("request must deserialize");
        assert_eq!(
            OpenAIPreprocessor::request_has_effective_tools(&request),
            request.inner.has_effective_tools(),
            "effective-tool predicates diverged for {case}"
        );
    }

    let developer_tools =
        serde_json::from_value::<NvCreateChatCompletionRequest>(serde_json::json!({
            "model": "test-model",
            "messages": [
                {"role": "developer", "content": "policy", "tools": [{"name": "lookup"}]},
                {"role": "user", "content": "test"}
            ]
        }));
    match developer_tools {
        Ok(request) => assert_eq!(
            OpenAIPreprocessor::request_has_effective_tools(&request),
            request.inner.has_effective_tools(),
            "generic predicate must track newly supported developer tools"
        ),
        Err(error) => assert!(
            error
                .to_string()
                .contains("`tools` is only accepted on system messages, not on role developer"),
            "unexpected developer-tools rejection: {error}"
        ),
    }
}

const HARMONY_CALL_TOKEN_ID: TokenIdType = 42;
const HARMONY_RETURN_TOKEN_ID: TokenIdType = 43;

struct HiddenStopTokenizer;

impl dynamo_tokenizers::traits::Encoder for HiddenStopTokenizer {
    fn encode(&self, input: &str) -> anyhow::Result<Encoding> {
        match input {
            "<|call|>" => Ok(Encoding::Sp(vec![HARMONY_CALL_TOKEN_ID])),
            "<|return|>" => Ok(Encoding::Sp(vec![HARMONY_RETURN_TOKEN_ID])),
            _ => anyhow::bail!("unexpected Harmony tool-call end token {input:?}"),
        }
    }

    fn encode_batch(&self, inputs: &[&str]) -> anyhow::Result<Vec<Encoding>> {
        inputs.iter().map(|input| self.encode(input)).collect()
    }
}

impl dynamo_tokenizers::traits::Decoder for HiddenStopTokenizer {
    fn decode(
        &self,
        _token_ids: &[TokenIdType],
        _skip_special_tokens: bool,
    ) -> anyhow::Result<dynamo_tokenizers::traits::DecodeResult> {
        Ok(dynamo_tokenizers::traits::DecodeResult::Complete(
            String::new(),
        ))
    }
}

impl Tokenizer for HiddenStopTokenizer {}

fn hidden_stop_preprocessor() -> OpenAIPreprocessor {
    let mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    let mut preprocessor = match Arc::try_unwrap(OpenAIPreprocessor::new(mdc).unwrap()) {
        Ok(preprocessor) => preprocessor,
        Err(_) => panic!("test preprocessor unexpectedly shared"),
    };
    preprocessor.tool_call_parser = Some("harmony".to_string());
    preprocessor.tokenizer = Arc::new(HiddenStopTokenizer);
    preprocessor
}

#[test]
fn hidden_stop_path_recognizes_dynamic_system_tools_and_tool_choice_none() {
    let dynamic: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "moonshotai/Kimi-K3",
        "messages": [
            {"role": "system", "content": "", "tools": [{"name": "lookup"}]},
            {"role": "user", "content": "test"}
        ]
    }))
    .unwrap();
    let none: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "moonshotai/Kimi-K3",
        "messages": [
            {"role": "system", "content": "", "tools": [{"name": "lookup"}]},
            {"role": "user", "content": "test"}
        ],
        "tool_choice": "none"
    }))
    .unwrap();
    assert!(dynamic.inner.tools.is_none());
    assert!(none.inner.tools.is_none());

    let preprocessor = hidden_stop_preprocessor();
    let mut dynamic_hidden = vec![HARMONY_CALL_TOKEN_ID, HARMONY_RETURN_TOKEN_ID, 7];
    let dynamic_visible = preprocessor
        .remove_tool_parser_end_tokens_from_hidden_stops(&dynamic, &mut dynamic_hidden)
        .unwrap();
    assert_eq!(
        dynamic_visible,
        [HARMONY_CALL_TOKEN_ID, HARMONY_RETURN_TOKEN_ID]
    );
    assert_eq!(dynamic_hidden, [7]);

    let mut none_hidden = vec![HARMONY_CALL_TOKEN_ID, HARMONY_RETURN_TOKEN_ID, 7];
    let none_visible = preprocessor
        .remove_tool_parser_end_tokens_from_hidden_stops(&none, &mut none_hidden)
        .unwrap();
    assert!(none_visible.is_empty());
    assert_eq!(
        none_hidden,
        [HARMONY_CALL_TOKEN_ID, HARMONY_RETURN_TOKEN_ID, 7]
    );
}

async fn apply_kimi_k3_no_tools(
    leaked_reasoning: &str,
) -> Vec<Annotated<NvCreateChatCompletionStreamResponse>> {
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "moonshotai/Kimi-K3",
        "messages": [{"role": "user", "content": "test"}]
    }))
    .unwrap();
    let tool_call_parsing_enabled = OpenAIPreprocessor::tool_call_parsing_enabled(&request);
    assert!(!tool_call_parsing_enabled, "request has no tools");

    let jailed = OpenAIPreprocessor::apply_tool_calling_jail(
        Some("kimi_k3".to_string()),
        request.inner.tool_choice.clone(),
        None,
        false,
        // No tools and no forced choice, so no JSON grammar was installed.
        false,
        stream::iter(vec![
            kimi_k3_reasoning_chunk(leaked_reasoning),
            terminal_chat_stream_chunk(),
        ]),
    );

    OpenAIPreprocessor::apply_tool_call_response_policy(Box::pin(jailed), tool_call_parsing_enabled)
        .collect()
        .await
}

async fn apply_kimi_k3_dynamic_tools(
    leaked_reasoning: &str,
) -> Vec<Annotated<NvCreateChatCompletionStreamResponse>> {
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "moonshotai/Kimi-K3",
        "messages": [
            {
                "role": "system",
                "content": "",
                "tools": [{
                    "name": "lookup",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"]
                    }
                }]
            },
            {"role": "user", "content": "test"}
        ]
    }))
    .unwrap();
    let tool_call_parsing_enabled = OpenAIPreprocessor::tool_call_parsing_enabled(&request);
    assert!(
        tool_call_parsing_enabled,
        "dynamic system tools grant tool-call response permission"
    );
    let tool_definitions = crate::tool_choice::effective_tool_definitions(&request).unwrap();

    let jailed = OpenAIPreprocessor::apply_tool_calling_jail(
        Some("kimi_k3".to_string()),
        request.inner.tool_choice.clone(),
        Some(tool_definitions),
        false,
        false,
        stream::iter(vec![
            kimi_k3_reasoning_chunk(leaked_reasoning),
            terminal_chat_stream_chunk(),
        ]),
    );

    OpenAIPreprocessor::apply_tool_call_response_policy(Box::pin(jailed), tool_call_parsing_enabled)
        .collect()
        .await
}

#[tokio::test]
async fn test_kimi_k3_no_tools_preserves_decoded_content_and_reasoning() {
    let responses = apply_kimi_k3_no_tools(concat!(
        "The user requested an exact integer.",
        "<|open|>response<|sep|>",
        "323",
        "<|close|>response<|sep|>",
        "<|close|>message<|sep|>",
        "<|end_of_msg|>"
    ))
    .await;

    let choices: Vec<_> = responses
        .iter()
        .flat_map(|response| response.data.iter())
        .flat_map(|data| data.inner.choices.iter())
        .collect();
    let content: String = choices
        .iter()
        .filter_map(|choice| match &choice.delta.content {
            Some(ChatCompletionMessageContent::Text(text)) => Some(text.as_str()),
            _ => None,
        })
        .collect();
    let reasoning: String = choices
        .iter()
        .filter_map(|choice| choice.delta.reasoning_content.as_deref())
        .collect();

    assert_eq!(content, "323");
    assert_eq!(reasoning, "The user requested an exact integer.");
    assert!(!content.contains("<|"));
    assert!(!reasoning.contains("<|"));
}

#[tokio::test]
async fn test_kimi_k3_no_tools_suppresses_structured_calls_for_stream_and_batch() {
    let responses = apply_kimi_k3_no_tools(concat!(
        "Use the calculator.",
        "<|open|>tools<|sep|>",
        "<|open|>call tool=\"calc\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"x\" type=\"number\"<|sep|>323",
        "<|close|>argument<|sep|>",
        "<|close|>call<|sep|>",
        "<|close|>tools<|sep|>",
        "<|close|>message<|sep|>",
        "<|end_of_msg|>"
    ))
    .await;

    let choices: Vec<_> = responses
        .iter()
        .flat_map(|response| response.data.iter())
        .flat_map(|data| data.inner.choices.iter())
        .collect();
    assert!(
        choices
            .iter()
            .all(|choice| choice.delta.tool_calls.is_none()),
        "streaming output must not expose parser-produced tool calls"
    );
    assert!(
        choices
            .iter()
            .all(|choice| choice.finish_reason != Some(FinishReason::ToolCalls))
    );
    assert!(
        choices
            .iter()
            .any(|choice| choice.finish_reason == Some(FinishReason::Stop))
    );
    let content = choices
        .iter()
        .filter_map(|choice| match &choice.delta.content {
            Some(ChatCompletionMessageContent::Text(text)) => Some(text.as_str()),
            _ => None,
        })
        .collect::<String>();
    assert!(
        content.is_empty(),
        "a suppressed tool-only turn deliberately fails closed instead of exposing raw XTML"
    );
    assert_eq!(
        choices
            .iter()
            .filter_map(|choice| choice.delta.reasoning_content.as_deref())
            .collect::<String>(),
        "Use the calculator."
    );

    let response =
        dynamo_frontend_protocols::openai::chat_completions::aggregator::DeltaAggregator::apply(
            stream::iter(responses),
            dynamo_frontend_protocols::openai::ParsingOptions::new(None, None),
        )
        .await
        .unwrap();
    let choice = &response.inner.choices[0];
    assert!(
        choice.message.content.as_ref().is_none_or(|content| {
            matches!(content, ChatCompletionMessageContent::Text(text) if text.is_empty())
        }),
        "batch output must not reconstruct the suppressed call as assistant content"
    );
    assert!(choice.message.tool_calls.is_none());
    assert_eq!(choice.finish_reason, Some(FinishReason::Stop));
    assert_eq!(
        choice.message.reasoning_content.as_deref(),
        Some("Use the calculator.")
    );
}

#[tokio::test]
async fn test_kimi_k3_dynamic_only_tools_survive_stream_and_batch_response_policy() {
    let responses = apply_kimi_k3_dynamic_tools(concat!(
        "Use the dynamic lookup tool.",
        "<|open|>tools<|sep|>",
        "<|open|>call tool=\"lookup\" index=\"1\"<|sep|>",
        "<|open|>argument key=\"query\" type=\"string\"<|sep|>weather",
        "<|close|>argument<|sep|>",
        "<|close|>call<|sep|>",
        "<|close|>tools<|sep|>",
        "<|close|>message<|sep|>",
        "<|end_of_msg|>"
    ))
    .await;

    let choices: Vec<_> = responses
        .iter()
        .flat_map(|response| response.data.iter())
        .flat_map(|data| data.inner.choices.iter())
        .collect();
    assert!(
        choices
            .iter()
            .any(|choice| choice.delta.tool_calls.is_some()),
        "streaming output must retain a dynamically declared tool call"
    );
    assert!(
        choices
            .iter()
            .any(|choice| choice.finish_reason == Some(FinishReason::ToolCalls)),
        "streaming finish reason must remain tool_calls"
    );

    let response =
        dynamo_frontend_protocols::openai::chat_completions::aggregator::DeltaAggregator::apply(
            stream::iter(responses),
            dynamo_frontend_protocols::openai::ParsingOptions::new(None, None),
        )
        .await
        .unwrap();
    let choice = &response.inner.choices[0];
    let calls = choice
        .message
        .tool_calls
        .as_ref()
        .expect("batch output must retain the dynamic call");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "lookup");
    assert_eq!(choice.finish_reason, Some(FinishReason::ToolCalls));
}

#[test]
fn prompt_invalid_request_maps_to_invalid_argument() {
    let error = PromptRenderError::invalid_request("unsupported model parameter").into();
    let mapped = OpenAIPreprocessor::map_prompt_render_error(error);
    let mapped = mapped
        .downcast_ref::<DynamoError>()
        .expect("prompt validation should map to a DynamoError");

    assert!(matches!(mapped.error_type(), ErrorType::InvalidArgument));
    assert_eq!(mapped.message(), "unsupported model parameter");
}

#[test]
fn ordinary_prompt_error_maps_to_invalid_argument() {
    let mapped = OpenAIPreprocessor::map_prompt_render_error(anyhow::anyhow!(
        "template configuration failed"
    ));
    let mapped = mapped
        .downcast_ref::<DynamoError>()
        .expect("any prompt render failure should map to a DynamoError");

    assert!(matches!(mapped.error_type(), ErrorType::InvalidArgument));
    assert_eq!(mapped.message(), "template configuration failed");
}

fn url_entry(u: &str) -> MultimodalData {
    MultimodalData::Url(url::Url::parse(u).unwrap())
}

fn preprocessed_with_media(media: Option<MultimodalDataMap>) -> PreprocessedRequest {
    let mut b = PreprocessedRequest::builder();
    b.model("m".to_string())
        .token_ids(vec![1, 2, 3])
        .stop_conditions(StopConditions::default())
        .sampling_options(SamplingOptions::default())
        .output_options(OutputOptions::default());
    if let Some(m) = media {
        b.multi_modal_data(Some(m));
    }
    b.build().unwrap()
}

#[test]
fn test_multimodal_counts_from_preprocessed_mixed() {
    // 2 images, 1 video, 0 audio -> counts reflect vec lengths per modality.
    let mut map: MultimodalDataMap = HashMap::new();
    map.insert(
        "image_url".to_string(),
        vec![url_entry("http://x/a.png"), url_entry("http://x/b.png")],
    );
    map.insert("video_url".to_string(), vec![url_entry("http://x/c.mp4")]);

    let req = preprocessed_with_media(Some(map));
    let counts = MultimodalCounts::from_preprocessed(&req);
    assert_eq!(counts.image, 2);
    assert_eq!(counts.video, 1);
    assert_eq!(counts.audio, 0);
}

#[test]
fn test_multimodal_counts_from_preprocessed_text_only() {
    // No multi_modal_data -> all zero.
    let req = preprocessed_with_media(None);
    let counts = MultimodalCounts::from_preprocessed(&req);
    assert_eq!(counts.image, 0);
    assert_eq!(counts.video, 0);
    assert_eq!(counts.audio, 0);
}

#[test]
fn tool_message_exposes_multimodal_content_parts() {
    let message: ChatCompletionRequestMessage = serde_json::from_value(serde_json::json!({
        "role": "tool",
        "tool_call_id": "call_media",
        "content": [
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64,aGVsbG8="
                }
            },
            {
                "type": "video_url",
                "video_url": {
                    "url": "https://example.com/clip.mp4"
                }
            },
            {
                "type": "audio_url",
                "audio_url": {
                    "url": "https://example.com/audio.wav"
                }
            }
        ]
    }))
    .unwrap();

    let parts: Vec<_> = multimodal_content_parts(&message).unwrap().collect();
    assert!(matches!(
        parts[0].as_user().as_ref(),
        ChatCompletionRequestUserMessageContentPart::ImageUrl(_)
    ));
    assert!(matches!(
        parts[1].as_user().as_ref(),
        ChatCompletionRequestUserMessageContentPart::VideoUrl(_)
    ));
    assert!(matches!(
        parts[2].as_user().as_ref(),
        ChatCompletionRequestUserMessageContentPart::AudioUrl(_)
    ));
}

#[cfg(feature = "mm-routing")]
#[test]
fn image_token_aggregate_requires_complete_trustworthy_counts() {
    assert_eq!(aggregate_image_tokens(Some(300), 2, 2, false), Some(300));
    assert_eq!(aggregate_image_tokens(Some(300), 2, 3, false), None);
    assert_eq!(aggregate_image_tokens(Some(300), 2, 2, true), None);
    assert_eq!(aggregate_image_tokens(None, 2, 2, false), None);
    assert_eq!(aggregate_image_tokens(Some(0), 0, 0, false), None);
    assert_eq!(
        checked_add_image_tokens(Some(usize::MAX), 1),
        None,
        "overflow must omit the aggregate rather than wrap"
    );
}

#[cfg(feature = "mm-routing")]
struct RoutingTestTokenizer {
    atomic_controls: bool,
    fail_plain_text: bool,
}

#[cfg(feature = "mm-routing")]
impl dynamo_tokenizers::traits::Encoder for RoutingTestTokenizer {
    fn encode(&self, input: &str) -> anyhow::Result<Encoding> {
        let ids = match input {
            "<image>" => vec![18],
            "<img>" => vec![19],
            "</img>" => vec![20],
            _ => input.bytes().map(|byte| 1000 + u32::from(byte)).collect(),
        };
        Ok(Encoding::Sp(ids))
    }

    fn encode_batch(&self, inputs: &[&str]) -> anyhow::Result<Vec<Encoding>> {
        inputs.iter().map(|input| self.encode(input)).collect()
    }

    fn encode_segments(
        &self,
        segments: &[dynamo_tokenizers::EncodeSegment<'_>],
    ) -> anyhow::Result<Encoding> {
        let mut ids = Vec::new();
        for segment in segments {
            if segment.allow_special {
                if !self.atomic_controls {
                    ids.extend([9000, 9001]);
                    continue;
                }
                ids.push(match segment.text {
                    "<|media_begin|>" => 163602,
                    "<|media_content|>" => 163603,
                    "<|media_end|>" => 163604,
                    "<img>" => 19,
                    "<image>" => 18,
                    "</img>" => 20,
                    other => anyhow::bail!("unexpected control segment {other:?}"),
                });
            } else {
                if self.fail_plain_text {
                    anyhow::bail!("injected plain-text routing encode failure");
                }
                ids.extend(segment.text.bytes().map(|byte| 1000 + u32::from(byte)));
            }
        }
        Ok(Encoding::Sp(ids))
    }
}

#[cfg(feature = "mm-routing")]
impl dynamo_tokenizers::traits::Decoder for RoutingTestTokenizer {
    fn decode(
        &self,
        _token_ids: &[TokenIdType],
        _skip_special_tokens: bool,
    ) -> anyhow::Result<dynamo_tokenizers::traits::DecodeResult> {
        Ok(dynamo_tokenizers::traits::DecodeResult::Complete(
            String::new(),
        ))
    }
}

#[cfg(feature = "mm-routing")]
impl Tokenizer for RoutingTestTokenizer {}

#[cfg(feature = "mm-routing")]
#[test]
fn kimi_k3_routing_replacement_includes_dimensions_and_structural_tokens() {
    let tokenizer = RoutingTestTokenizer {
        atomic_controls: true,
        fail_plain_text: false,
    };
    let layout = resolve_routing_image_prompt_layout(
        &tokenizer,
        mm_routing::image::ImagePromptKind::KimiK3,
        None,
    )
    .unwrap();
    let image = MmImageEntry {
        mm_hash: 0x1234,
        width: 320,
        height: 240,
    };
    let fill = dynamo_kv_hashing::multimodal::pad_value_for_mm_hash(image.mm_hash);
    let dimension_ids: Vec<TokenIdType> = "image 320x240"
        .bytes()
        .map(|byte| 1000 + u32::from(byte))
        .collect();
    let mut expanded = vec![7];

    append_mm_routing_replacement(&mut expanded, &tokenizer, layout, image, 3).unwrap();

    let mut expected = vec![7, 163602];
    expected.extend(dimension_ids);
    expected.push(163603);
    expected.extend([fill; 3]);
    expected.push(163604);
    assert_eq!(expanded, expected);
}

#[cfg(feature = "mm-routing")]
#[test]
fn kimi_k2_routing_replacement_remains_repeated_pad_only() {
    let tokenizer = RoutingTestTokenizer {
        atomic_controls: true,
        fail_plain_text: false,
    };
    let image = MmImageEntry {
        mm_hash: 0x5678,
        width: 320,
        height: 240,
    };
    let fill = dynamo_kv_hashing::multimodal::pad_value_for_mm_hash(image.mm_hash);
    let mut expanded = vec![7];

    append_mm_routing_replacement(
        &mut expanded,
        &tokenizer,
        RoutingImagePromptLayout::RepeatedPad,
        image,
        3,
    )
    .unwrap();

    assert_eq!(expanded, vec![7, fill, fill, fill]);
}

#[cfg(feature = "mm-routing")]
#[test]
fn nemotron_routing_replacement_preserves_image_wrappers() {
    let tokenizer = RoutingTestTokenizer {
        // The HF tokenizer backend does not implement segmented encoding;
        // Nemotron must resolve its fixed added tokens through `encode`.
        atomic_controls: false,
        fail_plain_text: false,
    };
    let layout = resolve_routing_image_prompt_layout(
        &tokenizer,
        mm_routing::image::ImagePromptKind::Nemotron,
        Some(18),
    )
    .unwrap();
    let image = MmImageEntry {
        mm_hash: 0x1234,
        width: 224,
        height: 224,
    };
    let fill = dynamo_kv_hashing::multimodal::pad_value_for_mm_hash(image.mm_hash);
    let mut expanded = vec![7];

    append_mm_routing_replacement(&mut expanded, &tokenizer, layout, image, 3).unwrap();

    assert_eq!(expanded, vec![7, 19, fill, fill, fill, 20]);
}

#[cfg(feature = "mm-routing")]
#[test]
fn nemotron_layout_rejects_tokenizer_and_config_id_mismatch() {
    let tokenizer = RoutingTestTokenizer {
        atomic_controls: true,
        fail_plain_text: false,
    };

    let error = resolve_routing_image_prompt_layout(
        &tokenizer,
        mm_routing::image::ImagePromptKind::Nemotron,
        Some(99),
    )
    .unwrap_err();

    assert!(error.to_string().contains("does not match config id"));
}

#[cfg(feature = "mm-routing")]
#[test]
fn kimi_k3_layout_resolution_rejects_non_atomic_control_tokens() {
    let tokenizer = RoutingTestTokenizer {
        atomic_controls: false,
        fail_plain_text: false,
    };

    let error = resolve_routing_image_prompt_layout(
        &tokenizer,
        mm_routing::image::ImagePromptKind::KimiK3,
        None,
    )
    .unwrap_err();

    assert!(error.to_string().contains("expected exactly one"));
}

/// Splits the Kimi size text as the checkpoint's tokenizer does: "image",
/// " ", "x" and each group of up to three digits are one token.
#[cfg(feature = "mm-routing")]
struct KimiSizeTextTokenizer;

#[cfg(feature = "mm-routing")]
fn kimi_size_text_ids(text: &str) -> Vec<TokenIdType> {
    let mut ids = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(tail) = rest.strip_prefix("image") {
            ids.push(2001);
            rest = tail;
        } else if let Some(tail) = rest.strip_prefix(' ') {
            ids.push(2002);
            rest = tail;
        } else if let Some(tail) = rest.strip_prefix('x') {
            ids.push(2003);
            rest = tail;
        } else {
            let digits = rest.len() - rest.trim_start_matches(|c: char| c.is_ascii_digit()).len();
            assert!(digits > 0, "unexpected size text {text:?}");
            for group in rest.as_bytes()[..digits].chunks(3) {
                let value = group
                    .iter()
                    .fold(0, |value, digit| value * 10 + u32::from(digit - b'0'));
                ids.push(3000 + [0, 10, 110][group.len() - 1] + value);
            }
            rest = &rest[digits..];
        }
    }
    ids
}

#[cfg(feature = "mm-routing")]
impl dynamo_tokenizers::traits::Encoder for KimiSizeTextTokenizer {
    fn encode(&self, input: &str) -> anyhow::Result<Encoding> {
        Ok(Encoding::Sp(kimi_size_text_ids(input)))
    }

    fn encode_batch(&self, inputs: &[&str]) -> anyhow::Result<Vec<Encoding>> {
        inputs.iter().map(|input| self.encode(input)).collect()
    }

    fn encode_segments(
        &self,
        segments: &[dynamo_tokenizers::EncodeSegment<'_>],
    ) -> anyhow::Result<Encoding> {
        let mut ids = Vec::new();
        for segment in segments {
            if segment.allow_special {
                ids.push(match segment.text {
                    "<|media_begin|>" => 163602,
                    "<|media_content|>" => 163603,
                    "<|media_end|>" => 163604,
                    other => anyhow::bail!("unexpected control segment {other:?}"),
                });
            } else {
                ids.extend(kimi_size_text_ids(segment.text));
            }
        }
        Ok(Encoding::Sp(ids))
    }
}

#[cfg(feature = "mm-routing")]
impl dynamo_tokenizers::traits::Decoder for KimiSizeTextTokenizer {
    fn decode(
        &self,
        _token_ids: &[TokenIdType],
        _skip_special_tokens: bool,
    ) -> anyhow::Result<dynamo_tokenizers::traits::DecodeResult> {
        Ok(dynamo_tokenizers::traits::DecodeResult::Complete(
            String::new(),
        ))
    }
}

#[cfg(feature = "mm-routing")]
impl Tokenizer for KimiSizeTextTokenizer {}

#[cfg(feature = "mm-routing")]
#[test]
fn kimi_k3_routing_span_matches_the_planner_prompt_span() {
    use dynamo_multimodal::models::kimi_k3::KimiK3Processor;
    use dynamo_multimodal::processor::{MediaMetadata, MmFamilyProcessor};
    use dynamo_multimodal::registry::{ProcessorSpec, spec_from_model_dir};

    let model_dir = mm_routing::dmm::tests::kimi_k3_model_dir("kimi_k3");
    let ProcessorSpec::KimiK3(mut spec) = spec_from_model_dir(model_dir.path()).unwrap() else {
        panic!("kimi_k3 resolves to another family");
    };
    // The same token ids as KimiSizeTextTokenizer, as the crate's size table.
    spec.size_tokens = Some(
        serde_json::from_value(serde_json::json!({
            "begin": [163602, 2001, 2002],
            "by": [2003],
            "content": [163603],
            "end": [163604],
            "digits": (3000..4110).collect::<Vec<i32>>()
        }))
        .unwrap(),
    );
    let planner = KimiK3Processor::new(spec).unwrap();
    let counter = mm_routing::image::ImageRoutingProcessor::try_new(
        "/models/internal-checkpoint",
        Some("kimi_k3"),
        model_dir.path(),
    )
    .unwrap();
    let tokenizer = KimiSizeTextTokenizer;
    for (width, height) in [
        (1, 1),
        (13, 15),
        (320, 240),
        (1000, 7),
        (1920, 1080),
        (4097, 8193),
    ] {
        let layout = resolve_routing_image_prompt_layout(
            &tokenizer,
            mm_routing::image::ImagePromptKind::KimiK3,
            None,
        )
        .unwrap();
        let image = MmImageEntry {
            mm_hash: 0x1234,
            width,
            height,
        };
        let (expanded, expanded_prompt_len) = expand_mm_routing_tokens(
            &tokenizer,
            layout,
            None,
            163605,
            &[image],
            &[counter.count_tokens(width, height).unwrap()],
            &[7, 163605, 8],
        )
        .unwrap();
        let span = planner
            .num_media_tokens(&MediaMetadata::Image { width, height })
            .unwrap();
        assert_eq!(expanded_prompt_len, 2 + span, "{width}x{height}");
        assert_eq!(expanded.len(), 2 + span, "{width}x{height}");
    }
}

#[cfg(feature = "mm-routing")]
#[test]
fn kimi_k3_plain_text_encode_failure_is_routing_only() {
    let tokenizer = RoutingTestTokenizer {
        atomic_controls: true,
        fail_plain_text: true,
    };
    let layout = resolve_routing_image_prompt_layout(
        &tokenizer,
        mm_routing::image::ImagePromptKind::KimiK3,
        None,
    )
    .unwrap();
    let image = MmImageEntry {
        mm_hash: 0x1234,
        width: 320,
        height: 240,
    };

    let result = try_expand_mm_routing_tokens(
        &tokenizer,
        layout,
        None,
        163605,
        &[image],
        &[3],
        &[7, 163605, 8],
        "moonshotai/Kimi-K3",
    );

    assert!(result.is_none());
}

#[cfg(feature = "mm-routing")]
#[test]
fn image_expansion_applies_placeholders_in_request_order() {
    let tokenizer = RoutingTestTokenizer {
        atomic_controls: true,
        fail_plain_text: false,
    };
    let images = [
        MmImageEntry {
            mm_hash: 0x1234,
            width: 320,
            height: 240,
        },
        MmImageEntry {
            mm_hash: 0x5678,
            width: 640,
            height: 480,
        },
    ];
    let first_fill = dynamo_kv_hashing::multimodal::pad_value_for_mm_hash(images[0].mm_hash);
    let second_fill = dynamo_kv_hashing::multimodal::pad_value_for_mm_hash(images[1].mm_hash);

    let (expanded, prompt_len) = expand_mm_routing_tokens(
        &tokenizer,
        RoutingImagePromptLayout::RepeatedPad,
        Some(1),
        10,
        &images,
        &[2, 3],
        &[7, 10, 8, 10, 9],
    )
    .unwrap();

    assert_eq!(
        expanded,
        [
            1,
            7,
            first_fill,
            first_fill,
            8,
            second_fill,
            second_fill,
            second_fill,
            9,
        ]
    );
    assert_eq!(prompt_len, expanded.len());
}

#[cfg(feature = "mm-routing")]
#[test]
fn generate_image_routing_needs_metadata_without_chat_preprocessing() {
    let model_dir = mm_routing::dmm::tests::qwen3_vl_model_dir();
    std::fs::write(
        model_dir.path().join("config.json"),
        serde_json::json!({
            "architectures": ["Qwen3VLForConditionalGeneration"],
            "model_type": "qwen3_vl",
            "image_token_id": 151655,
            "eos_token_id": 2,
            "max_position_embeddings": 8192,
        })
        .to_string(),
    )
    .unwrap();
    let mut card = ModelDeploymentCard::load_from_disk(model_dir.path(), None).unwrap();
    let tokenizer_card = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    card.tokenizer = tokenizer_card.tokenizer;
    card.kv_cache_block_size = 16;
    card.model_type = dynamo_model_card::model_type::ModelType::Chat;
    assert!(card.prompt_formatter.is_none());
    assert!(card.chat_template_file.is_none());

    let routing = GenerateImageRouting::try_new(&card, None).unwrap().unwrap();
    let url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    let (info, hashes) = routing
        .data_url_image_routing(&[7, 151655, 8], &[url])
        .unwrap();
    assert_eq!(hashes, [OpenAIPreprocessor::hash_image_url(url)]);
    assert!(info.expanded_prompt_len > 3);
    assert_eq!(info.routing_token_ids.len() % 16, 0);

    card.tokenizer = None;
    assert!(
        GenerateImageRouting::try_new(&card, None)
            .unwrap()
            .is_none()
    );
}

#[cfg(feature = "mm-routing")]
#[test]
fn generate_image_routing_rejects_unverified_kimi_structural_spans() {
    let model_dir = mm_routing::dmm::tests::kimi_k3_model_dir("kimi_k3");
    let counter = mm_routing::image::ImageRoutingProcessor::try_new(
        "moonshotai/Kimi-K3",
        Some("kimi_k3"),
        model_dir.path(),
    )
    .unwrap();
    let routing = GenerateImageRouting {
        tokenizer: Arc::new(RoutingTestTokenizer {
            atomic_controls: true,
            fail_plain_text: false,
        }),
        counter,
        image_token_id: 163605,
        prompt_layout: RoutingImagePromptLayout::KimiK3 {
            media_begin: 163602,
            media_content: 163603,
            media_end: 163604,
        },
        context_length: 8192,
        block_size: 16,
        dimension_policy: RoutingImageDimensionPolicy::Encoded,
    };
    let url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    assert!(
        routing
            .data_url_image_routing(&[7, 163605, 8], &[url])
            .is_none(),
        "Generate must keep token-only routing without a verified worker span contract"
    );
}

#[cfg(feature = "mm-routing")]
#[test]
fn exact_image_routing_counts_and_fails_closed() {
    let model_dir = mm_routing::dmm::tests::qwen3_vl_model_dir();
    let counter = mm_routing::image::ImageRoutingProcessor::try_new(
        "Qwen/Qwen3-VL-2B-Instruct",
        Some("qwen3_vl"),
        model_dir.path(),
    )
    .unwrap();
    let mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    let mut preprocessor = match Arc::try_unwrap(OpenAIPreprocessor::new(mdc).unwrap()) {
        Ok(preprocessor) => preprocessor,
        Err(_) => panic!("test preprocessor unexpectedly shared"),
    };
    preprocessor.image_token_counter = Some(counter);
    preprocessor.routing_image_token_id = Some(10);
    preprocessor.routing_image_prompt_layout = Some(RoutingImagePromptLayout::RepeatedPad);
    preprocessor.kv_cache_block_size = 16;
    let image = [MmRoutingEntry::Image {
        mm_hash: 0x1234,
        width: 320,
        height: 240,
    }];

    assert!(
        preprocessor
            .build_mm_exact_routing_info(&image, &[7, 8], None)
            .is_none(),
        "missing placeholder must fail closed at the production boundary"
    );
    assert!(
        preprocessor
            .build_mm_exact_routing_info(&image, &[7, 10, 10, 8], None)
            .is_none(),
        "extra placeholder must fail closed at the production boundary"
    );

    let two_images = [0x1234, 0x5678].map(|mm_hash| MmRoutingEntry::Image {
        mm_hash,
        width: 1,
        height: 1,
    });
    assert!(
        preprocessor
            .build_mm_exact_routing_info(&two_images, &[7, 10, 10, 8], None)
            .is_none(),
        "chat must reject adjacent pads too"
    );
    assert!(
        preprocessor
            .build_mm_exact_routing_info(&two_images, &[7, 10, 8, 10, 9], None)
            .is_some(),
        "separated chat image pads remain supported"
    );

    let routing = GenerateImageRouting {
        tokenizer: preprocessor.tokenizer.clone(),
        counter: preprocessor.image_token_counter.take().unwrap(),
        image_token_id: 10,
        prompt_layout: RoutingImagePromptLayout::RepeatedPad,
        context_length: preprocessor.context_length as usize,
        block_size: 16,
        dimension_policy: RoutingImageDimensionPolicy::Encoded,
    };
    use base64::Engine;
    let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    let url = format!("data:image/png;base64,{png}");
    let n = routing.counter.count_tokens(1, 1).unwrap();
    let (info, mm_hashes) = routing
        .data_url_image_routing(&[7, 10, 8], &[&url])
        .expect("data URL image routing");
    let mm_hash = xxhash_rust::xxh3::xxh3_64(url.as_bytes());
    assert_eq!(mm_hashes, [mm_hash]);
    let fill = dynamo_kv_hashing::multimodal::pad_value_for_mm_hash(mm_hash);
    let mut expected = vec![7];
    expected.extend(std::iter::repeat_n(fill, n));
    expected.push(8);
    assert_eq!(info.expanded_prompt_len, expected.len());
    expected.resize(expected.len().div_ceil(16) * 16, 0);
    assert_eq!(info.routing_token_ids, expected);

    // A valid header must not hide a malformed base64 tail.
    let mut bytes = base64::engine::general_purpose::STANDARD
        .decode(png)
        .unwrap();
    bytes.resize(bytes.len() + 100_000, 0);
    let long_url = format!(
        "data:image/png;base64,{}!!!!",
        base64::engine::general_purpose::STANDARD.encode(&bytes)
    );
    assert!(
        routing
            .data_url_image_routing(&[7, 10, 8], &[&long_url])
            .is_none()
    );

    assert!(
        OpenAIPreprocessor::data_url_image_dims(
            long_url.strip_prefix("data:").unwrap(),
            RoutingImageDimensionPolicy::Encoded,
        )
        .is_err(),
        "chat image dimensions must reject a malformed base64 tail"
    );

    for (name, token_ids, url) in [
        (
            "malformed data URL",
            &[7, 10, 8][..],
            "data:image/png;base64,!!",
        ),
        ("remote URL", &[7, 10, 8], "https://example.com/a.png"),
        ("missing placeholder", &[7, 8], url.as_str()),
        ("already expanded", &[7, 10, 10, 8], url.as_str()),
    ] {
        assert!(
            routing.data_url_image_routing(token_ids, &[url]).is_none(),
            "{name}"
        );
    }
    assert!(
        routing
            .data_url_image_routing(&[7, 10, 10, 8], &[&url, &url])
            .is_none(),
        "adjacent placeholders merge into one worker image run"
    );
    assert!(
        routing
            .data_url_image_routing(&[7, 10, 8, 10, 9], &[&url, &url])
            .is_some()
    );
}

#[cfg(feature = "mm-routing")]
#[tokio::test]
async fn nemotron_exact_routing_uses_vllm_dummy_text_budget() {
    let model_dir = tempfile::tempdir().unwrap();
    std::fs::write(
        model_dir.path().join("config.json"),
        serde_json::json!({
            "architectures": [mm_routing::nemotron::MODEL_TYPE],
            "model_type": mm_routing::nemotron::MODEL_TYPE,
            "force_image_size": 512,
            "patch_size": 16,
            "downsample_ratio": 0.5,
            "img_context_token": mm_routing::nemotron::IMAGE_CONTEXT,
            "img_context_token_id": 18,
            "img_start_token": mm_routing::nemotron::IMAGE_START,
            "img_end_token": mm_routing::nemotron::IMAGE_END,
            "vision_config": {
                "args": {
                    "min_num_patches": 1024,
                    "max_num_patches": 13312
                }
            }
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        model_dir.path().join("preprocessor_config.json"),
        serde_json::json!({
            "image_processor_type": "NemotronH_Nano_Omni_Reasoning_V3ImageProcessor",
            "image_size": 512,
            "patch_size": 16,
            "downsample_ratio": 0.5
        })
        .to_string(),
    )
    .unwrap();
    let counter = mm_routing::image::ImageRoutingProcessor::try_new(
        "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8",
        Some(mm_routing::nemotron::MODEL_TYPE),
        model_dir.path(),
    )
    .unwrap();
    let image_text_prompt_len = counter
        .context_budget_text_len(
            Arc::new(RoutingTestTokenizer {
                atomic_controls: true,
                fail_plain_text: false,
            }),
            Some("before<image>middle<image>after<image>"),
            3,
        )
        .await;
    assert_eq!(image_text_prompt_len, Some(0));
    let mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    let mut preprocessor = match Arc::try_unwrap(OpenAIPreprocessor::new(mdc).unwrap()) {
        Ok(preprocessor) => preprocessor,
        Err(_) => panic!("test preprocessor unexpectedly shared"),
    };
    preprocessor.image_token_counter = Some(counter);
    preprocessor.routing_image_token_id = Some(18);
    preprocessor.routing_image_prompt_layout = Some(
        resolve_routing_image_prompt_layout(
            &RoutingTestTokenizer {
                atomic_controls: true,
                fail_plain_text: false,
            },
            mm_routing::image::ImagePromptKind::Nemotron,
            Some(18),
        )
        .unwrap(),
    );
    preprocessor.context_length = 4096;
    preprocessor.kv_cache_block_size = 16;

    let entries = [0x1234, 0x5678, 0x9abc].map(|mm_hash| MmRoutingEntry::Image {
        mm_hash,
        width: 1920,
        height: 1080,
    });
    let routing = preprocessor
        .build_mm_exact_routing_info(&entries, &[7, 18, 8, 18, 9, 18, 10], image_text_prompt_len)
        .expect("Nemotron routing info should be exact");

    // vLLM 0.28 budgets these three images to 1,323 tokens each. Each
    // image also contributes its atomic <img> and </img> delimiters.
    assert_eq!(routing.expanded_prompt_len, 4 + 3 * (1323 + 2));
    assert_eq!(routing.routing_token_ids.len(), 3984);
    assert_eq!(routing.routing_token_ids[0], 7);
    assert_eq!(routing.routing_token_ids[1], 19);
    assert_eq!(routing.routing_token_ids[1325], 20);
    assert_eq!(routing.routing_token_ids[1326], 8);
    assert!(routing.block_mm_infos.is_empty());

    assert!(
        preprocessor
            .build_mm_exact_routing_info(&entries, &[7, 18, 8, 18, 9, 18, 10], None)
            .is_none(),
        "missing rendered-text length must fail closed"
    );

    let url = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    let generate = GenerateImageRouting {
        tokenizer: preprocessor.tokenizer.clone(),
        counter: preprocessor.image_token_counter.take().unwrap(),
        image_token_id: 18,
        prompt_layout: preprocessor.routing_image_prompt_layout.unwrap(),
        context_length: 4096,
        block_size: 16,
        dimension_policy: RoutingImageDimensionPolicy::Encoded,
    };
    for text_len in [4, 4000] {
        let mut token_ids = vec![7; text_len];
        token_ids.extend([18, 8, 18, 9, 18]);
        assert!(
            generate
                .data_url_image_routing(&token_ids, &[url; 3])
                .is_none(),
            "Generate must fail closed without a verified text budget"
        );
    }
}

#[cfg(feature = "mm-routing")]
#[test]
fn mm_processor_override_is_conservative() {
    assert!(!has_mm_processor_override(None));
    assert!(!has_mm_processor_override(Some(&serde_json::Value::Null)));
    assert!(!has_mm_processor_override(Some(&serde_json::json!({}))));
    assert!(has_mm_processor_override(Some(&serde_json::json!([]))));
    assert!(has_mm_processor_override(Some(
        &serde_json::json!({"min_pixels": 64})
    )));
}

#[cfg(feature = "mm-routing")]
#[test]
fn processor_kwargs_disable_exact_mm_routing() {
    assert!(exact_mm_routing_preconditions_met(false, 1, 1, false));
    assert!(!exact_mm_routing_preconditions_met(false, 1, 1, true));
    assert!(!exact_mm_routing_preconditions_met(true, 1, 1, false));
    assert!(!exact_mm_routing_preconditions_met(false, 0, 1, false));
}

#[cfg(all(feature = "mm-routing", feature = "media-ffmpeg"))]
#[test]
fn decoded_video_hash_requires_exact_routing_eligibility() {
    assert!(should_hash_decoded_video(true, false, false, true));
    assert!(!should_hash_decoded_video(false, false, false, true));
    assert!(!should_hash_decoded_video(true, true, false, true));
    assert!(!should_hash_decoded_video(true, false, true, true));
    assert!(!should_hash_decoded_video(true, false, false, false));
}

#[cfg(all(
    feature = "mm-routing",
    feature = "media-ffmpeg",
    feature = "testing-nixl"
))]
#[tokio::test]
async fn adjacent_videos_reach_media_loader_with_hashing_disabled() {
    let video_bytes = include_bytes!("../../llm/tests/data/media/240p_10.mp4");
    let mut server = mockito::Server::new_async().await;
    let video_mock = server
        .mock("GET", "/video.mp4")
        .with_status(200)
        .with_header("content-type", "video/mp4")
        .with_body(&video_bytes[..])
        .expect(2)
        .create_async()
        .await;

    let mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    let mut preprocessor = Arc::try_unwrap(OpenAIPreprocessor::new(mdc).unwrap())
        .unwrap_or_else(|_| panic!("test preprocessor unexpectedly shared"));
    let media_decoder: MediaDecoder = serde_json::from_value(serde_json::json!({
        "video": {"num_frames": 2}
    }))
    .unwrap();
    let media_fetcher = dynamo_model_card::media_config::MediaFetcher {
        allow_direct_ip: true,
        allow_direct_port: true,
        allow_private_ips: true,
        ..Default::default()
    };
    preprocessor.media_loader = Some(
        MediaLoader::new(media_decoder, Some(media_fetcher))
            .expect("test media loader must initialize"),
    );
    preprocessor.video_routing_processor = Some(mm_routing::VideoRoutingProcessor::test_stub());

    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "video_url",
                    "video_url": {"url": format!("{}/video.mp4", server.url())}
                },
                {
                    "type": "video_url",
                    "video_url": {"url": format!("{}/video.mp4", server.url())}
                }
            ]
        }],
        "max_tokens": 1
    }))
    .unwrap();
    let mut builder = PreprocessedRequest::builder();
    builder
        .model("test-model".to_string())
        .token_ids(Vec::new())
        .stop_conditions(Default::default())
        .sampling_options(Default::default())
        .output_options(Default::default());

    let (routing_entries, _) = preprocessor
        .gather_multi_modal_data_with_image_tokens(&request, &mut builder, None, &[])
        .await
        .unwrap();
    let preprocessed = builder.build().unwrap();
    let videos = preprocessed
        .multi_modal_data
        .as_ref()
        .and_then(|media| media.get("video_url"))
        .expect("both decoded videos must be forwarded");

    assert_eq!(videos.len(), 2);
    for video in videos {
        let MultimodalData::Decoded(descriptor) = video else {
            panic!("video must reach the media loader and be decoded");
        };
        assert!(
            descriptor.content_hash_key().is_none(),
            "adjacent videos must reach the media loader with hashing disabled"
        );
    }
    assert!(routing_entries.is_empty());
    assert!(preprocessed.mm_routing_info.is_none());
    video_mock.assert_async().await;
}

#[test]
fn replace_reserved_media_slot_preserves_alignment_and_returns_errors() {
    let mut map = HashMap::from([(
        "image_url".to_string(),
        vec![
            url_entry("http://x/a.png"),
            MultimodalData::UuidOnly("cached-b".to_string()),
            url_entry("http://x/c.png"),
        ],
    )]);

    OpenAIPreprocessor::replace_reserved_media_slot(
        &mut map,
        "image_url",
        2,
        MultimodalData::RawUrl("decoded-c".to_string()),
    )
    .unwrap();

    let images = &map["image_url"];
    assert!(matches!(images[0], MultimodalData::Url(_)));
    assert!(matches!(
        &images[1],
        MultimodalData::UuidOnly(uuid) if uuid == "cached-b"
    ));
    assert!(matches!(
        &images[2],
        MultimodalData::RawUrl(value) if value == "decoded-c"
    ));

    let error = OpenAIPreprocessor::replace_reserved_media_slot(
        &mut map,
        "image_url",
        3,
        MultimodalData::RawUrl("out-of-range".to_string()),
    )
    .expect_err("an out-of-range reserved slot must return an error");
    assert!(error.to_string().contains("image_url[3]"));
}

fn test_llm_metrics_annotation() -> LLMMetricAnnotation {
    LLMMetricAnnotation {
        input_tokens: 10,
        output_tokens: 20,
        chunk_tokens: 3,
        cached_tokens: Some(4),
        image_tokens: Some(512),
        prefill_worker_id: Some(1),
        prefill_dp_rank: Some(2),
        prefill_worker_type: Some("prefill".to_string()),
        decode_worker_id: Some(3),
        decode_dp_rank: Some(4),
        decode_worker_type: Some("decode".to_string()),
        tokenize_latency: Some(std::time::Duration::from_millis(5)),
        detokenize_total_latency: Some(std::time::Duration::from_micros(50)),
        detokenize_count: Some(6),
        ..Default::default()
    }
}

#[test]
fn llm_metrics_from_annotation_recognizes_both_metric_event_tags() {
    // Both the per-chunk `llm_metrics` event and the payload-only `payload_usage`
    // event carry the serialized LLMMetricAnnotation as their comment and must
    // be observed by the metrics collector.
    let base = test_llm_metrics_annotation()
        .to_annotation::<()>()
        .expect("metrics annotation serializes");
    for tag in [ANNOTATION_LLM_METRICS, ANNOTATION_PAYLOAD_USAGE] {
        let tagged = Annotated::<()> {
            id: None,
            data: None,
            event: Some(tag.to_string()),
            comment: base.comment.clone(),
            error: None,
        };
        let metrics = LLMMetricAnnotation::from_annotation(&tagged)
            .expect("metrics annotation parses")
            .unwrap_or_else(|| panic!("metrics recognized for tag {tag}"));
        assert_eq!(metrics.input_tokens, 10);
        assert_eq!(metrics.output_tokens, 20);
        assert_eq!(metrics.image_tokens, Some(512));
        assert_eq!(metrics.detokenize_count, Some(6));
    }
}

#[test]
fn llm_metrics_from_annotation_ignores_untagged_and_other_events() {
    // No event → not metrics (per-chunk metrics are event-tagged again).
    let untagged = Annotated::<()> {
        id: None,
        data: None,
        event: None,
        comment: Some(vec!["{\"input_tokens\":1}".to_string()]),
        error: None,
    };
    assert!(
        LLMMetricAnnotation::from_annotation(&untagged)
            .expect("untagged chunk is not an error")
            .is_none()
    );

    // A different event tag → not metrics.
    let other = Annotated::<()> {
        id: None,
        data: None,
        event: Some(ANNOTATION_TOKEN_IDS.to_string()),
        comment: None,
        error: None,
    };
    assert!(
        LLMMetricAnnotation::from_annotation(&other)
            .expect("other event is not an error")
            .is_none()
    );
}

#[test]
fn runtime_lora_preprocessor_preserves_wire_identity_and_constraints() {
    let card = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    let mut preprocessor = Arc::try_unwrap(OpenAIPreprocessor::new(card).unwrap())
        .unwrap_or_else(|_| panic!("unshared test preprocessor"));
    preprocessor.envelope.lora_name = Some("preloaded".to_string());
    let source = "provider-value?token=private";
    let selection = dynamo_lora::runtime::resolve_runtime_lora_model(
        &format!("base|{source}"),
        &dynamo_lora::runtime::RuntimeLoraConfig { enabled: true },
        |_| false,
        |_| Some("base".to_string()),
        || unreachable!(),
    )
    .unwrap()
    .unwrap();
    for with_nvext in [false, true] {
        let mut value = serde_json::json!({"model": selection.requested_model, "messages": [{"role": "user", "content": "hello"}]});
        if with_nvext {
            value["nvext"] = serde_json::json!({"routing_constraints": {"required_taints": ["caller"], "preferred_taints": {"zone-a": 0.5}}});
        }
        let request: NvCreateChatCompletionRequest = serde_json::from_value(value).unwrap();
        let output = preprocessor
            .builder_with_lora(&request, Some("override".to_string()), Some(&selection))
            .unwrap()
            .token_ids(vec![1])
            .build()
            .unwrap();
        assert_eq!(output.model, "base");
        let routing = output.routing.as_ref().unwrap();
        assert_eq!(
            routing.lora_name.as_deref(),
            Some(selection.adapter_key.as_str())
        );
        assert_eq!(
            routing.runtime_lora.base_model_name.as_deref(),
            Some("base")
        );
        assert_eq!(
            routing
                .runtime_lora
                .lora_source_uri
                .as_ref()
                .unwrap()
                .as_str(),
            source
        );
        assert_eq!(
            routing.runtime_lora.lora_resolution_version,
            Some(dynamo_lora::runtime::RUNTIME_LORA_PROTOCOL_VERSION)
        );
        let constraints = routing.routing_constraints.as_ref().unwrap();
        assert!(
            constraints
                .required_taints
                .contains("dynamo.runtime-lora/v2")
        );
        assert_eq!(constraints.required_taints.contains("caller"), with_nvext);
        assert_eq!(
            constraints.preferred_taints.get("zone-a"),
            with_nvext.then_some(&0.5)
        );
        assert!(!format!("{routing:?}").contains(source));
        let wire = serde_json::to_value(&output).unwrap();
        assert_eq!(wire["routing"]["lora_source_uri"], source);
        let roundtrip: PreprocessedRequest = serde_json::from_value(wire).unwrap();
        assert_eq!(
            roundtrip
                .routing
                .unwrap()
                .runtime_lora
                .lora_source_uri
                .as_ref()
                .unwrap()
                .as_str(),
            source
        );
    }
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({"model": "base", "messages": [{"role": "user", "content": "hello"}], "nvext": {"agent_hints": {"speculative_prefill": true}}})).unwrap();
    assert!(
        preprocessor
            .builder_with_lora(&request, None, Some(&selection))
            .is_ok()
    );
}

fn runtime_lora_test_selection() -> RuntimeLoraSelection {
    dynamo_lora::runtime::resolve_runtime_lora_model(
        "base|opaque:///private?token=secret|段",
        &dynamo_lora::runtime::RuntimeLoraConfig { enabled: true },
        |_| false,
        |_| Some("base".into()),
        || unreachable!(),
    )
    .unwrap()
    .unwrap()
}

fn runtime_lora_test_output() -> BackendOutput {
    serde_json::from_value(serde_json::json!({
        "token_ids": [], "tokens": [], "text": "hello", "cum_log_probs": null,
        "log_probs": null, "top_logprobs": null, "finish_reason": "stop", "index": 0
    }))
    .unwrap()
}

#[tokio::test]
async fn runtime_lora_postprocessing_projects_errors_before_finish_metadata() {
    let selection = runtime_lora_test_selection();
    let mut context = PipelineContext::new(());
    context.insert(RUNTIME_LORA_CONTEXT_KEY, selection.clone());
    let metadata = dynamo_telemetry::request_trace::SharedFinishReasonMetadata::default();
    let mut output = runtime_lora_test_output();
    output.finish_reason = Some(dynamo_frontend_protocols::worker::FinishReason::Error(
        selection.requested_model.clone(),
    ));
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": selection.requested_model, "messages": [{"role":"user", "content":"hi"}]
    }))
    .unwrap();
    let responses = OpenAIPreprocessor::transform_postprocessor_stream_with_image_tokens(
        stream::iter(vec![Annotated::from_data(output)]),
        Box::new(request.response_generator("runtime-error".into())),
        context.context(),
        false,
        false,
        Some(metadata.clone()),
        MultimodalCounts::default(),
        None,
        None,
        true,
    )
    .collect::<Vec<_>>()
    .await;
    assert_eq!(responses.len(), 2);
    assert!(responses[0].is_error());
    assert!(
        !serde_json::to_string(&responses)
            .unwrap()
            .contains("secret")
    );
    assert!(!format!("{metadata:?}").contains("secret"));
}

#[tokio::test]
async fn runtime_lora_operators_preserve_requested_model_and_accept_warmup_hint() {
    struct Reply;
    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>
        for Reply
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<BackendOutput>>, Error> {
            assert_eq!(request.model, "base");
            let (_, context) = request.transfer(());
            Ok(ResponseStream::new(
                Box::pin(stream::iter(vec![Annotated::from_data(
                    runtime_lora_test_output(),
                )])),
                context.context(),
            ))
        }
    }
    let selection = runtime_lora_test_selection();
    let preprocessor = mock_llama_preprocessor();
    let chat: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": selection.requested_model, "messages": [{"role":"user", "content":"hi"}],
        "nvext": {"agent_hints":{"speculative_prefill":true}}
    }))
    .unwrap();
    let mut context = PipelineContext::new(chat);
    context.insert(RUNTIME_LORA_CONTEXT_KEY, selection.clone());
    let responses = Operator::generate(preprocessor.as_ref(), context, Arc::new(Reply))
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert!(responses.iter().any(|item| item.data.is_some()));
    for output in responses.iter().filter_map(|item| item.data.as_ref()) {
        assert_eq!(output.inner.model, selection.requested_model);
    }
    let completion: NvCreateCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": selection.requested_model, "prompt": "hi", "nvext": {"agent_hints":{"speculative_prefill":true}}
    })).unwrap();
    let mut context = PipelineContext::new(completion);
    context.insert(RUNTIME_LORA_CONTEXT_KEY, selection.clone());
    let responses = Operator::generate(preprocessor.as_ref(), context, Arc::new(Reply))
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert!(responses.iter().any(|item| item.data.is_some()));
    for output in responses.iter().filter_map(|item| item.data.as_ref()) {
        assert_eq!(output.inner.model, selection.requested_model);
    }
}

#[test]
fn special_token_requirements_are_resolved_once_per_model() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::special_token_requirements_are_resolved_once_per_model"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }
    static CREATED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    dynamo_parsers_v2::register_unified_parser("kimi_k3", |tools| {
        CREATED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        dynamo_parsers_v2::create_unified_parser_for_family("gemma4", tools)
    });
    CREATED.store(0, std::sync::atomic::Ordering::SeqCst);
    let mut card = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    card.model_type = dynamo_model_card::model_type::ModelType::Chat;
    card.runtime_config.tool_call_parser = Some("kimi_k3".into());
    let preprocessor = OpenAIPreprocessor::new(card).unwrap();
    assert_eq!(CREATED.load(std::sync::atomic::Ordering::SeqCst), 1);
    for skip in [None, Some(false), Some(true)] {
        let mut request = parser_route_test_request(ChatCompletionToolChoiceOption::Auto);
        request.common.skip_special_tokens = skip;
        for lora in [None, Some("adapter".to_string())] {
            let output = preprocessor
                .builder_with_lora(&request, lora, None)
                .unwrap()
                .token_ids(vec![])
                .build()
                .unwrap();
            assert_eq!(
                output.output_options.skip_special_tokens,
                skip.or(Some(false))
            );
            assert_eq!(CREATED.load(std::sync::atomic::Ordering::SeqCst), 1);
        }
    }
    dynamo_parsers_v2::unregister_unified_parser("kimi_k3");
}

#[test]
fn special_token_factory_failure_rejects_model_setup() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::special_token_factory_failure_rejects_model_setup"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "2")],
    ) {
        return;
    }
    dynamo_parsers_v2::register_unified_parser("kimi_k3", |_| anyhow::bail!("factory unavailable"));
    let mut card = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    card.model_type = dynamo_model_card::model_type::ModelType::Chat;
    card.runtime_config.tool_call_parser = Some("kimi_k3".into());
    let error = OpenAIPreprocessor::new(card)
        .err()
        .expect("factory failure must reject model setup");
    assert!(
        error
            .to_string()
            .contains("special-token requirements for kimi_k3")
    );
    assert!(format!("{error:#}").contains("factory unavailable"));
    dynamo_parsers_v2::unregister_unified_parser("kimi_k3");
}

/// PRE.1 — `skip_special_tokens` default. See `lib/frontend/preprocessor/PREPROCESSOR_CASES.md`.
#[test]
fn test_parser_requires_special_tokens() {
    for version in ["auto", "1", "2"] {
        if !crate::test_utils::run_isolated(
            concat!(module_path!(), "::test_parser_requires_special_tokens"),
            &[(env_llm::DYN_PARSER_VERSION, version)],
        ) {
            let version = std::env::var(env_llm::DYN_PARSER_VERSION).unwrap();
            assert_eq!(
                OpenAIPreprocessor::parser_requires_special_tokens(
                    dynamo_frontend_protocols::openai::chat_completions::unified_parser::selected_family(
                        Some("hermes"),
                        None,
                    ),
                    Some("hermes"),
                    None,
                )
                .unwrap(),
                version != "1",
                "Hermes special-token requirement for DYN_PARSER_VERSION={version}"
            );
            return;
        }
    }
    let cases: &[(Option<&str>, Option<&str>, bool, &str)] = &[
        (
            Some("gemma4"),
            None,
            true,
            "gemma4 tool-call only → required",
        ),
        (
            None,
            Some("gemma4"),
            true,
            "gemma4 reasoning only → required",
        ),
        (
            Some("gemma-4"),
            None,
            true,
            "gemma-4 hyphen alias (tool) → required",
        ),
        (
            None,
            Some("gemma-4"),
            true,
            "gemma-4 hyphen alias (reasoning) → required",
        ),
        (
            Some("gemma4"),
            Some("gemma4"),
            true,
            "gemma4 paired → required",
        ),
        (
            Some("llama3_json"),
            None,
            false,
            "llama3_json (legacy JSON parser) → not required",
        ),
        (
            Some("harmony"),
            None,
            true,
            "harmony tool-call only → required",
        ),
        (
            None,
            Some("gpt_oss"),
            true,
            "gpt_oss reasoning only → required",
        ),
        (
            Some("harmony"),
            Some("gpt_oss"),
            true,
            "harmony + gpt_oss paired → required",
        ),
        (
            Some("kimi_k2"),
            Some("kimi_k25"),
            true,
            "kimi_k2 + kimi_k25 paired → required \
             (tool-call markers `<|tool_calls_section_*|>` and reasoning \
              marker `</think>` are special tokens that get stripped under \
              the default skip_special_tokens=true)",
        ),
        (
            None,
            Some("kimi_k25"),
            true,
            "kimi_k25 reasoning only → required (`</think>` is special token id 163607)",
        ),
        (
            Some("kimi_k3"),
            Some("kimi_k3"),
            true,
            "kimi_k3 paired XTML parsers → required",
        ),
        (
            Some("kimi-k3"),
            Some("kimi-k3"),
            true,
            "kimi-k3 aliases → required",
        ),
        (
            None,
            Some("mistral"),
            true,
            "mistral reasoning only → required (`[THINK]` / `[/THINK]` are special tokens)",
        ),
        (
            Some("kimi_k2"),
            None,
            true,
            "kimi_k2 tool-call only → required \
             (`<|tool_calls_section_begin|>` / `<|tool_calls_section_end|>` are special)",
        ),
        (
            Some("minimax_m3"),
            Some("minimax_m3"),
            true,
            "minimax_m3 paired → required",
        ),
        (
            Some("minimax-m3-nom"),
            Some("minimax-m3"),
            true,
            "MiniMax M3 SGLang aliases → required",
        ),
        (
            Some("muse_glimmer"),
            None,
            true,
            "muse_glimmer tool-call only → required \
             (`<|start|>` / `<|message|>` / `<|eom|>` / `<|eot|>` are special)",
        ),
        (
            None,
            Some("muse_glimmer"),
            true,
            "muse_glimmer reasoning-name only → required",
        ),
        (
            Some("muse"),
            None,
            true,
            "muse (SGLang's registered name, tool) → required",
        ),
        (None, None, false, "no parsers → not required"),
    ];
    for (tool, reasoning, expected, desc) in cases {
        assert_eq!(
            OpenAIPreprocessor::parser_requires_special_tokens(
                dynamo_frontend_protocols::openai::chat_completions::unified_parser::selected_family(
                    *tool, *reasoning,
                ),
                *tool,
                *reasoning,
            )
            .unwrap(),
            *expected,
            "FAILED: {desc}",
        );
    }
}

/// Guard: a caller forcing `skip_special_tokens=true` while a
/// special-token-dependent parser is active strips the markers before
/// parsing → silent empty tool_calls / leaked markup. Only that exact
/// combination should trip the warning condition.
#[test]
fn test_special_tokens_will_be_stripped() {
    for skip in [None, Some(false), Some(true)] {
        for required in [false, true] {
            assert_eq!(
                OpenAIPreprocessor::special_tokens_will_be_stripped(skip, required),
                skip == Some(true) && required,
            );
        }
    }
}

#[test]
fn test_kimi_k3_jail_always_unwraps_xtml_response_channels() {
    let parser = "kimi_k3".to_string();
    assert!(OpenAIPreprocessor::should_apply_tool_jail(Some(&parser), None, false).unwrap());

    let alias = "kimi-k3".to_string();
    assert!(
        OpenAIPreprocessor::should_apply_tool_jail(
            Some(&alias),
            Some(&ChatCompletionToolChoiceOption::None),
            true,
        )
        .unwrap()
    );
}

/// Verifies which force-reasoning parsers use guided-output shape detection.
#[test]
fn test_reasoning_before_guided_json_parser_allowlist() {
    for parser in [
        "deepseek_r1",
        "deepseek_v3",
        "deepseek_v3_1",
        "deepseek_v3_2",
        "step3",
        "kimi_k25",
        "mistral",
        "minimax_m2",
        "nemotron_nano",
        "nemotron3",
        "nemotron_v3",
    ] {
        assert!(
            OpenAIPreprocessor::supports_reasoning_before_guided_json(Some(parser)),
            "{parser} should inspect guided output shape"
        );
    }

    assert!(
        !OpenAIPreprocessor::supports_reasoning_before_guided_json(Some("minimax_append_think")),
        "minimax_append_think must retain the guided-JSON bypass"
    );
}

/// Verifies parser-specific openers that can be confused with guided JSON.
#[test]
fn test_guided_json_reasoning_start_tokens() {
    assert_eq!(
        OpenAIPreprocessor::guided_json_reasoning_start_token(Some("mistral")),
        Some("[THINK]")
    );
    assert_eq!(
        OpenAIPreprocessor::guided_json_reasoning_start_token(Some("nemotron_v3")),
        None
    );
}

#[test]
fn test_prompt_injected_reasoning_start_by_parser() {
    let cases = [
        (
            Some("minimax_m3"),
            Some("...<mm:think>\n"),
            true,
            "MiniMax M3 starts from <mm:think>",
        ),
        (
            Some("minimax-m3"),
            Some("...</mm:think>\n"),
            false,
            "MiniMax M3 prefilled end marker means not in reasoning",
        ),
        (
            Some("minimax_m3"),
            Some("...<think>\n"),
            false,
            "MiniMax M3 must not use generic <think>",
        ),
        (
            Some("qwen3"),
            Some("...<think>\n"),
            true,
            "Qwen-style templated <think> behavior remains",
        ),
        (
            Some("nemotron_v3"),
            Some("<|im_start|>assistant\n<think>\n"),
            true,
            "Nemotron 3 enable_thinking=true pre-opens the thought",
        ),
        (
            Some("nemotron_v3"),
            Some("<|im_start|>assistant\n<think></think>"),
            false,
            "Nemotron 3 enable_thinking=false renders a closed pair",
        ),
        (
            Some("kimi_k3"),
            Some("...<|open|>think<|sep|>\n"),
            true,
            "Kimi K3 canonical XTML prompt retains legacy behavior",
        ),
        (
            Some("kimi-k3"),
            Some("...<|open|> think <|sep|>\n"),
            true,
            "Kimi K3 ignores whitespace inside the suffix",
        ),
        (
            Some("kimi-k3"),
            Some("...<|open|>\u{2003}think\t<|sep|>\n"),
            true,
            "Kimi K3 ignores Unicode whitespace inside the suffix",
        ),
        (
            Some("kimi_k3"),
            Some("think<|sep|>"),
            false,
            "Kimi K3 requires the complete suffix",
        ),
        (
            Some("kimi-k3"),
            Some("...<think>\n"),
            false,
            "Kimi K3 must not use the generic think marker",
        ),
        (
            Some("deepseek_v4"),
            Some("...<think>\n"),
            true,
            "existing <think> parser behavior remains",
        ),
        (
            None,
            Some("...<think>\n"),
            true,
            "legacy no-parser detection",
        ),
        (Some("minimax_m3"), None, false, "no prompt"),
    ];

    for (parser, prompt, expected, desc) in cases {
        assert_eq!(
            OpenAIPreprocessor::prompt_injected_reasoning_start(parser, prompt),
            expected,
            "FAILED: {desc}",
        );
    }
}

#[test]
fn nemotron_pair_resolves_prompt_prefill_and_request_thinking_control() {
    // The configured pair resolves to the Nemotron family before the prompt suffix
    // is checked, so the shared Qwen tool parser does not change the answer.
    let thinking_on = OpenAIPreprocessor::prompt_reasoning_prefill_for_parsers(
        Some("qwen3_coder"),
        Some("nemotron_v3"),
        Some("<|im_start|>assistant\n<think>\n"),
    );
    assert!(thinking_on.unified);
    assert!(thinking_on.legacy);
    let thinking_off = OpenAIPreprocessor::prompt_reasoning_prefill_for_parsers(
        Some("qwen3_coder"),
        Some("nemotron_v3"),
        Some("<|im_start|>assistant\n<think></think>"),
    );
    assert!(!thinking_off.unified);
    assert!(!thinking_off.legacy);

    let mut request = parser_route_test_request(ChatCompletionToolChoiceOption::Auto);
    assert!(!OpenAIPreprocessor::request_disables_reasoning_with_family(
        &request,
        Some("qwen3_coder"),
        Some("nemotron_v3"),
        None,
        Some("nemotron_v3"),
    ));
    request.chat_template_args = Some(
        [("enable_thinking".to_string(), serde_json::json!(false))]
            .into_iter()
            .collect(),
    );
    assert!(OpenAIPreprocessor::request_disables_reasoning_with_family(
        &request,
        Some("qwen3_coder"),
        Some("nemotron_v3"),
        None,
        Some("nemotron_v3"),
    ));
    request.chat_template_args = Some(
        [(
            "force_nonempty_content".to_string(),
            serde_json::json!(true),
        )]
        .into_iter()
        .collect(),
    );
    assert!(!OpenAIPreprocessor::request_disables_reasoning_with_family(
        &request,
        Some("qwen3_coder"),
        Some("nemotron_v3"),
        None,
        Some("nemotron_v3"),
    ));
}

#[test]
fn tool_only_unified_family_detects_its_prompt_injected_reasoning_marker() {
    let cases = [
        (
            "gemma4",
            "...<|channel>thought",
            "Gemma 4 tool-only routing uses its thought channel",
        ),
        (
            "kimi_k3",
            "...<|open|>think<|sep|>",
            "Kimi K3 tool-only routing uses its think channel",
        ),
        (
            "muse_glimmer",
            "...assistant to=self<|message|>",
            "Muse tool-only routing uses its thought message",
        ),
    ];

    for (family, prompt, description) in cases {
        assert!(
            OpenAIPreprocessor::prompt_injected_reasoning_start_for_parsers(
                Some(family),
                None,
                Some(prompt),
            ),
            "{description}"
        );
    }

    assert!(
        !OpenAIPreprocessor::prompt_injected_reasoning_start_for_parsers(
            Some("gemma4"),
            Some("qwen3"),
            Some("...<|channel>thought"),
        ),
        "mismatched parser families must keep the configured reasoning parser"
    );
}

#[test]
fn test_prompt_injected_reasoning_ended_backend_arg_by_parser() {
    let cases = [
        (
            Some("minimax_m2"),
            Some("...<think>\n"),
            Some(false),
            "MiniMax M2 needs native backend reasoning state aligned with the prompt",
        ),
        (
            Some("minimax_m3"),
            Some("...<mm:think>\n"),
            Some(false),
            "MiniMax M3 needs native backend reasoning state aligned with the prompt",
        ),
        (
            Some("kimi_k3"),
            Some("...<|open|>think<|sep|>\n"),
            Some(false),
            "Kimi K3 canonical prompt keeps its backend reasoning state",
        ),
        (
            Some("kimi-k3"),
            Some("...<|open|> think <|sep|>\n"),
            Some(false),
            "Kimi K3 spaced header keeps its backend reasoning state",
        ),
        (
            Some("deepseek_v4"),
            Some("...<think>\n"),
            None,
            "DeepSeek V4 native guided JSON must not be forced into reasoning mode",
        ),
        (
            Some("deepseek-v4"),
            Some("...<think>\n"),
            None,
            "DeepSeek V4 alias must not receive reasoning_ended=false",
        ),
        (
            Some("qwen3"),
            Some("...<think>\n"),
            None,
            "Qwen-style prompt injection is handled by Dynamo postprocessing only",
        ),
        (
            Some("minimax_m2"),
            Some("plain prompt"),
            None,
            "no injected reasoning opener means no backend state override",
        ),
    ];

    for (parser, prompt, expected, desc) in cases {
        assert_eq!(
            OpenAIPreprocessor::prompt_injected_reasoning_ended_arg(parser, prompt),
            expected,
            "FAILED: {desc}",
        );
    }
}

#[test]
fn test_backend_extra_args_preserves_nvext_and_sampling_extensions() {
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "detokenize": false,
        "allowed_token_ids": [10, 11],
        "bad_words_token_ids": [[12, 13]],
        "logprob_token_ids": [14, 15],
        "vllm_xargs": {"diffusion_max_steps": 1, "diffusion_read_only": true},
        "nvext": {
            "cache_salt": "step_7",
            "extra_fields": ["completion_token_ids"],
            "metadata_upload": {
                "url": "s3://bucket/root/rollouts"
            }
        }
    }))
    .unwrap();

    let extra_args = OpenAIPreprocessor::backend_extra_args(&request, false, None).unwrap();

    assert_eq!(extra_args["nvext"]["cache_salt"], "step_7");
    assert_eq!(
        extra_args["nvext"]["extra_fields"],
        serde_json::json!(["completion_token_ids"])
    );
    assert_eq!(
        extra_args["nvext"]["metadata_upload"],
        serde_json::json!({
            "url": "s3://bucket/root/rollouts"
        })
    );
    assert_eq!(extra_args["sampling_options"]["detokenize"], false);
    assert_eq!(
        extra_args["sampling_options"]["allowed_token_ids"],
        serde_json::json!([10, 11])
    );
    assert_eq!(
        extra_args["sampling_options"]["bad_words_token_ids"],
        serde_json::json!([[12, 13]])
    );
    assert_eq!(
        extra_args["sampling_options"]["logprob_token_ids"],
        serde_json::json!([14, 15])
    );
    assert_eq!(
        extra_args["sampling_options"]["vllm_xargs"],
        serde_json::json!({"diffusion_max_steps": 1, "diffusion_read_only": true})
    );
}

#[test]
fn metadata_upload_artifact_passes_to_backend_without_rewriting_grant() {
    let upload = serde_json::json!({
        "kind": "generation_artifact", "contents": ["moe_routes"], "mode": "object_store",
        "destination": {"kind": "presigned_http_put", "url": "https://storage.example/a%2Fb?sig=secret&x=2&x=1", "required_headers": {"X-Token": "secret"}, "expires_at": "2030-01-01T00:00:00Z", "max_bytes": 1024, "object_id": "object-1"}
    });
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model", "messages": [{"role": "user", "content": "hi"}],
        "nvext": {"metadata_upload": upload}
    }))
    .unwrap();
    let extra_args = OpenAIPreprocessor::backend_extra_args(&request, false, None).unwrap();
    assert_eq!(extra_args["nvext"]["metadata_upload"], upload);
    assert!(extra_args["nvext"].get("generation_artifact").is_none());
}

#[test]
fn capture_prompt_token_ids_is_exact_and_opt_in() {
    let requested: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "nvext": {"extra_fields": ["prompt_token_ids"]}
    }))
    .unwrap();
    let tracker = RequestTracker::new();

    OpenAIPreprocessor::capture_prompt_token_ids(&requested, Some(&tracker), &[101, 102, 103]);
    assert_eq!(tracker.prompt_token_ids(), Some(&[101u32, 102, 103][..]));

    let ordinary: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    let ordinary_tracker = RequestTracker::new();
    OpenAIPreprocessor::capture_prompt_token_ids(&ordinary, Some(&ordinary_tracker), &[201, 202]);
    assert!(ordinary_tracker.prompt_token_ids().is_none());
}

fn chat_request_with_args(
    chat_template_args: Option<HashMap<String, serde_json::Value>>,
) -> NvCreateChatCompletionRequest {
    let mut request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    request.chat_template_args = chat_template_args;
    request
}

fn runtime_config_with_default_thinking_mode(
    mode: &str,
) -> dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig {
    let mut runtime_config =
        dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig::new();
    runtime_config
        .set_engine_specific(DEFAULT_THINKING_MODE_RUNTIME_KEY, mode)
        .unwrap();
    runtime_config
}

#[test]
fn test_default_thinking_mode_disabled_adds_template_args() {
    let runtime_config = runtime_config_with_default_thinking_mode("disabled");
    let mut request = chat_request_with_args(None);

    OpenAIPreprocessor::apply_default_thinking_mode_from_runtime_config(
        &runtime_config,
        &mut request,
    );

    let args = request.chat_template_args.as_ref().unwrap();
    assert_eq!(args.get("thinking"), Some(&serde_json::json!(false)));
    assert_eq!(args.get("enable_thinking"), Some(&serde_json::json!(false)));
    assert_eq!(
        args.get("thinking_mode"),
        Some(&serde_json::json!("disabled"))
    );
}

#[test]
fn test_default_thinking_mode_enabled_adds_template_args() {
    let runtime_config = runtime_config_with_default_thinking_mode("enabled");
    let mut request = chat_request_with_args(None);

    OpenAIPreprocessor::apply_default_thinking_mode_from_runtime_config(
        &runtime_config,
        &mut request,
    );

    let args = request.chat_template_args.as_ref().unwrap();
    assert_eq!(args.get("thinking"), Some(&serde_json::json!(true)));
    assert_eq!(args.get("enable_thinking"), Some(&serde_json::json!(true)));
    assert_eq!(
        args.get("thinking_mode"),
        Some(&serde_json::json!("enabled"))
    );
}

#[test]
fn test_gemma4_default_thinking_mode_controls_reasoning_parser() {
    for (mode, expected_disabled) in [("enabled", false), ("disabled", true)] {
        let runtime_config = runtime_config_with_default_thinking_mode(mode);
        let mut request = chat_request_with_args(None);

        OpenAIPreprocessor::apply_default_thinking_mode_from_runtime_config(
            &runtime_config,
            &mut request,
        );

        for parser in ["gemma4", "gemma-4"] {
            assert_eq!(
                OpenAIPreprocessor::is_reasoning_disabled_by_request(
                    Some(parser),
                    request.chat_template_args.as_ref(),
                ),
                expected_disabled,
                "parser={parser}, default_thinking_mode={mode}",
            );
        }
    }
}

#[test]
fn test_default_thinking_mode_does_not_override_request() {
    let runtime_config = runtime_config_with_default_thinking_mode("disabled");
    let mut request = chat_request_with_args(Some(HashMap::from([(
        "thinking_mode".to_string(),
        serde_json::json!("enabled"),
    )])));

    OpenAIPreprocessor::apply_default_thinking_mode_from_runtime_config(
        &runtime_config,
        &mut request,
    );

    let args = request.chat_template_args.as_ref().unwrap();
    assert_eq!(
        args.get("thinking_mode"),
        Some(&serde_json::json!("enabled"))
    );
    assert!(!args.contains_key("thinking"));
    assert!(!args.contains_key("enable_thinking"));
}

#[test]
fn test_default_thinking_mode_precedes_parser_implicit_default() {
    let runtime_config = runtime_config_with_default_thinking_mode("disabled");
    let mut request = chat_request_with_args(None);

    OpenAIPreprocessor::apply_default_thinking_mode_from_runtime_config(
        &runtime_config,
        &mut request,
    );
    OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some("kimi_k25"), None);

    let args = request.chat_template_args.as_ref().unwrap();
    assert_eq!(args.get("thinking"), Some(&serde_json::json!(false)));
    assert_eq!(args.get("enable_thinking"), Some(&serde_json::json!(false)));
    assert_eq!(
        args.get("thinking_mode"),
        Some(&serde_json::json!("disabled"))
    );
}

#[test]
fn test_default_thinking_mode_does_not_override_reasoning_effort() {
    let runtime_config = runtime_config_with_default_thinking_mode("disabled");
    let mut request = chat_request_with_args(Some(HashMap::from([(
        "reasoning_effort".to_string(),
        serde_json::json!("high"),
    )])));

    OpenAIPreprocessor::apply_default_thinking_mode_from_runtime_config(
        &runtime_config,
        &mut request,
    );

    let args = request.chat_template_args.as_ref().unwrap();
    assert_eq!(
        args.get("reasoning_effort"),
        Some(&serde_json::json!("high"))
    );
    assert!(!args.contains_key("thinking"));
    assert!(!args.contains_key("enable_thinking"));
    assert!(!args.contains_key("thinking_mode"));
}

/// Verifies template reasoning controls are forwarded to a configured parser.
#[test]
fn test_backend_extra_args_forwards_reasoning_template_args() {
    for enable_thinking in [true, false] {
        let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {
                "enable_thinking": enable_thinking,
                "reasoning_effort": "high"
            }
        }))
        .unwrap();

        let extra_args =
            OpenAIPreprocessor::backend_extra_args(&request, true, Some(false)).unwrap();

        assert_eq!(
            extra_args["reasoning_parser_kwargs"]["chat_template_kwargs"],
            serde_json::json!({
                "enable_thinking": enable_thinking,
                "reasoning_effort": "high"
            })
        );
        assert_eq!(extra_args["reasoning_ended"], false);
    }
}

/// Verifies parser metadata is omitted when no reasoning parser is configured.
#[test]
fn test_backend_extra_args_omits_reasoning_metadata_without_configured_parser() {
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "detokenize": false,
        "chat_template_kwargs": {
            "enable_thinking": true
        }
    }))
    .unwrap();

    let extra_args = OpenAIPreprocessor::backend_extra_args(&request, false, Some(false)).unwrap();

    assert_eq!(extra_args["sampling_options"]["detokenize"], false);
    assert!(extra_args.get("reasoning_parser_kwargs").is_none());
    assert!(extra_args.get("reasoning_ended").is_none());
}

/// Verifies no parser metadata is added when template arguments are absent.
#[test]
fn test_backend_extra_args_omits_reasoning_metadata_without_template_args() {
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();

    assert!(OpenAIPreprocessor::backend_extra_args(&request, true, None).is_none());
}

#[test]
fn test_sglang_gpt_oss_structured_output_rejects_thinking_budget() {
    use dynamo_model_card::local_model::runtime_config::SGLANG_GENERATE_CAPABILITY;

    let mut mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    mdc.runtime_config.reasoning_parser = Some("gpt_oss".to_string());
    mdc.runtime_config
        .set_engine_specific(SGLANG_GENERATE_CAPABILITY, true)
        .unwrap();
    let preprocessor = OpenAIPreprocessor::new(mdc).unwrap();

    for response_format in [
        serde_json::json!({"type": "json_object"}),
        serde_json::json!({"type": "json_schema", "json_schema": {
            "name": "result", "schema": {"type": "object", "properties": {}}
        }}),
    ] {
        for budget_fields in [
            serde_json::json!({"thinking_token_budget": 32}),
            serde_json::json!({"thinking_token_budget": 0}),
            serde_json::json!({"nvext": {"max_thinking_tokens": 16}}),
            serde_json::json!({"thinking_token_budget": 0, "nvext": {"max_thinking_tokens": 16}}),
        ] {
            let mut value = serde_json::json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": response_format,
            });
            value
                .as_object_mut()
                .unwrap()
                .extend(budget_fields.as_object().unwrap().clone());
            let request: NvCreateChatCompletionRequest = serde_json::from_value(value).unwrap();
            let error = preprocessor
                .builder(&request)
                .err()
                .expect("SGLang cannot honor GPT-OSS structured output with a thinking budget");
            assert_eq!(
                error.downcast_ref::<DynamoError>().unwrap().error_type(),
                ErrorType::InvalidArgument,
            );
            assert!(error.to_string().contains("thinking_token_budget"));
        }
    }
}

#[test]
fn test_gpt_oss_thinking_budget_preserves_supported_output_paths() {
    use dynamo_model_card::local_model::runtime_config::{
        SGLANG_GENERATE_CAPABILITY, VLLM_INFERENCE_V1_GENERATE_CAPABILITY,
    };

    for (capability, budget, structured, expected_reasoning) in [
        (SGLANG_GENERATE_CAPABILITY, Some(32), false, true),
        (SGLANG_GENERATE_CAPABILITY, None, true, false),
        (VLLM_INFERENCE_V1_GENERATE_CAPABILITY, Some(0), true, true),
    ] {
        let mut mdc = ModelDeploymentCard::load_from_disk(
            "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
            None,
        )
        .unwrap();
        mdc.runtime_config.reasoning_parser = Some("gpt_oss".to_string());
        mdc.runtime_config
            .set_engine_specific(capability, true)
            .unwrap();
        let preprocessor = OpenAIPreprocessor::new(mdc).unwrap();
        let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "thinking_token_budget": budget,
            "response_format": if structured { serde_json::json!({"type": "json_object"}) } else { serde_json::Value::Null },
        })).unwrap();
        let preprocessed = preprocessor
            .builder(&request)
            .unwrap()
            .token_ids(vec![1])
            .build()
            .unwrap();
        assert_eq!(preprocessed.require_reasoning, expected_reasoning);
        assert_eq!(preprocessed.stop_conditions.max_thinking_tokens, budget);
    }
}

#[test]
fn test_request_requires_reasoning_with_thinking_budget() {
    let cases = [
        (
            serde_json::json!({"thinking_token_budget": 32}),
            Some("qwen3"),
            true,
        ),
        (
            serde_json::json!({"thinking_token_budget": 0}),
            Some("qwen3"),
            true,
        ),
        (
            serde_json::json!({"nvext": {"max_thinking_tokens": 16}}),
            Some("qwen3"),
            true,
        ),
        (serde_json::json!({}), Some("qwen3"), false),
        (
            serde_json::json!({"thinking_token_budget": 32}),
            None,
            false,
        ),
        (
            serde_json::json!({"thinking_token_budget": 32}),
            Some("gemma4"),
            false,
        ),
        (
            serde_json::json!({"thinking_token_budget": 32, "chat_template_kwargs": {"enable_thinking": true}}),
            Some("gemma4"),
            true,
        ),
        (
            serde_json::json!({"thinking_token_budget": 32, "chat_template_kwargs": {"enable_thinking": false}}),
            Some("qwen3"),
            false,
        ),
        (
            serde_json::json!({"thinking_token_budget": 32, "response_format": {"type": "json_object"}}),
            Some("qwen3"),
            true,
        ),
        (
            serde_json::json!({"response_format": {"type": "json_object"}}),
            Some("qwen3"),
            true,
        ),
        (
            serde_json::json!({"response_format": {"type": "json_object"}}),
            Some("gpt_oss"),
            false,
        ),
    ];
    for (fields, parser, expected) in cases {
        let mut value = serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}]
        });
        value
            .as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let request: NvCreateChatCompletionRequest = serde_json::from_value(value).unwrap();
        let has_budget = request
            .extract_stop_conditions()
            .unwrap()
            .max_thinking_tokens
            .is_some();
        assert_eq!(
            OpenAIPreprocessor::request_requires_reasoning(&request, parser, has_budget),
            expected,
            "parser={parser:?}, fields={fields}",
        );
    }
}

#[tokio::test]
async fn glm_generation_reasoning_follows_rendered_prompt() {
    for parser in ["glm45", "glm47"] {
        let mut preprocessor = Arc::try_unwrap(mock_llama_preprocessor()).ok().unwrap();
        preprocessor.runtime_config.reasoning_parser = Some(parser.into());
        preprocessor.tool_call_parser = Some("glm47".into());
        for (tail, reasoning_open) in [
            ("<|assistant|><think>\n", true),
            ("<|assistant|><think></think>\n", false),
        ] {
            preprocessor.formatter = test_prompt_formatter(tail);
            for control in ["enable_thinking", "thinking"] {
                for requested in [false, true] {
                    for (fields, needs_gate) in [
                        (
                            serde_json::json!({"response_format": {"type": "json_object"}}),
                            true,
                        ),
                        (
                            serde_json::json!({"response_format": {"type": "json_schema", "json_schema": {
                                "name": "answer", "schema": {"type": "object"}
                            }}}),
                            true,
                        ),
                        (serde_json::json!({"thinking_token_budget": 32}), true),
                        (
                            serde_json::json!({"tools": [{"type": "function", "function": {
                            "name": "lookup", "parameters": {"type": "object", "properties": {}}
                        }}], "tool_choice": "required"}),
                            true,
                        ),
                        (serde_json::json!({}), false),
                    ] {
                        let mut body = serde_json::json!({
                            "model": "test-model",
                            "messages": [{"role": "user", "content": "return JSON"}],
                            "chat_template_kwargs": {control: requested, "reasoning_effort": "max"},
                        });
                        body.as_object_mut()
                            .unwrap()
                            .extend(fields.as_object().unwrap().clone());
                        let mut request: NvCreateChatCompletionRequest =
                            serde_json::from_value(body).unwrap();
                        OpenAIPreprocessor::normalize_thinking_arg(
                            &mut request,
                            Some(parser),
                            Some("glm47"),
                        );
                        let (common, _, prefill) = preprocessor
                            .preprocess_request(&request, None)
                            .await
                            .unwrap();
                        let case = format!("{parser} {tail:?} {control}={requested} {fields}");
                        assert_eq!(
                            common.require_reasoning,
                            reasoning_open && needs_gate,
                            "{case}"
                        );
                        assert_eq!(prefill.unified, reasoning_open, "{case}");
                        let extra = common.extra_args.as_ref().unwrap();
                        assert_eq!(extra["reasoning_ended"], !reasoning_open, "{case}");
                        let args = &extra["reasoning_parser_kwargs"]["chat_template_kwargs"];
                        assert_eq!(args["thinking"], reasoning_open, "{case}");
                        assert_eq!(args["enable_thinking"], reasoning_open, "{case}");
                        assert_eq!(args["reasoning_effort"], "max", "{case}");
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn glm_unknown_prompt_reasoning_preserves_request_controls() {
    let mut preprocessor = Arc::try_unwrap(mock_llama_preprocessor()).ok().unwrap();
    preprocessor.runtime_config.reasoning_parser = Some("glm45".into());
    preprocessor.tool_call_parser = Some("glm47".into());
    for (tail, add_generation_prompt) in [
        ("<|assistant|>", true),
        ("<think>", false),
        ("</think>", false),
    ] {
        preprocessor.formatter = test_prompt_formatter(tail);
        for requested in [false, true] {
            let request: NvCreateChatCompletionRequest =
                serde_json::from_value(serde_json::json!({
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "return JSON"}],
                    "response_format": {"type": "json_object"},
                    "chat_template_kwargs": {"enable_thinking": requested},
                    "add_generation_prompt": add_generation_prompt,
                }))
                .unwrap();
            let (common, _, _) = preprocessor
                .preprocess_request(&request, None)
                .await
                .unwrap();
            assert_eq!(common.require_reasoning, requested, "{tail:?} {requested}");
            let extra = common.extra_args.as_ref().unwrap();
            assert!(
                extra.get("reasoning_ended").is_none(),
                "{tail:?} {requested}"
            );
            assert_eq!(
                extra["reasoning_parser_kwargs"]["chat_template_kwargs"]["enable_thinking"],
                requested
            );
        }
    }
}

/// Verifies the SGLang reasoning gate covers forced tool JSON and
/// structured assistant output while honoring per-request thinking controls.
#[test]
fn test_guided_output_requires_reasoning() {
    let request = |tool_choice: serde_json::Value, enable_thinking: Option<bool>| {
        let mut value = serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "use the tool"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "parameters": {"type": "object", "properties": {}}
                }
            }],
            "tool_choice": tool_choice
        });
        if let Some(enabled) = enable_thinking {
            value["chat_template_kwargs"] = serde_json::json!({
                "enable_thinking": enabled
            });
        }
        serde_json::from_value::<NvCreateChatCompletionRequest>(value).unwrap()
    };

    let required = request(serde_json::json!("required"), Some(true));
    assert!(OpenAIPreprocessor::guided_output_requires_reasoning(
        &required,
        Some("nemotron_v3")
    ));

    let named = request(
        serde_json::json!({
            "type": "function",
            "function": {"name": "lookup"}
        }),
        None,
    );
    assert!(OpenAIPreprocessor::guided_output_requires_reasoning(
        &named,
        Some("nemotron_v3")
    ));

    let disabled = request(serde_json::json!("required"), Some(false));
    assert!(!OpenAIPreprocessor::guided_output_requires_reasoning(
        &disabled,
        Some("nemotron_v3")
    ));
    assert!(!OpenAIPreprocessor::guided_output_requires_reasoning(
        &required, None
    ));

    let automatic = request(serde_json::json!("auto"), Some(true));
    assert!(!OpenAIPreprocessor::guided_output_requires_reasoning(
        &automatic,
        Some("nemotron_v3")
    ));

    let gemma_without_opt_in = request(serde_json::json!("required"), None);
    assert!(!OpenAIPreprocessor::guided_output_requires_reasoning(
        &gemma_without_opt_in,
        Some("gemma4")
    ));
    let gemma_with_opt_in = request(serde_json::json!("required"), Some(true));
    assert!(OpenAIPreprocessor::guided_output_requires_reasoning(
        &gemma_with_opt_in,
        Some("gemma4")
    ));

    let deepseek_default = request(serde_json::json!("required"), None);
    assert!(OpenAIPreprocessor::guided_output_requires_reasoning(
        &deepseek_default,
        Some("deepseek_v4")
    ));
    let deepseek_disabled = request(serde_json::json!("required"), Some(false));
    assert!(!OpenAIPreprocessor::guided_output_requires_reasoning(
        &deepseek_disabled,
        Some("deepseek_v4")
    ));

    let structured_request = |enable_thinking: bool| {
        serde_json::from_value::<NvCreateChatCompletionRequest>(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "return json"}],
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "result",
                    "schema": {"type": "object"}
                }
            }
        }))
        .unwrap()
    };
    let json_object_request = |enable_thinking: bool| {
        serde_json::from_value::<NvCreateChatCompletionRequest>(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "return json"}],
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
            "response_format": {"type": "json_object"}
        }))
        .unwrap()
    };
    assert!(OpenAIPreprocessor::guided_output_requires_reasoning(
        &structured_request(true),
        Some("qwen3")
    ));
    assert!(OpenAIPreprocessor::guided_output_requires_reasoning(
        &json_object_request(true),
        Some("qwen3")
    ));
    assert!(!OpenAIPreprocessor::guided_output_requires_reasoning(
        &structured_request(false),
        Some("qwen3")
    ));
    assert!(!OpenAIPreprocessor::guided_output_requires_reasoning(
        &structured_request(true),
        Some("gpt_oss")
    ));
    assert!(!OpenAIPreprocessor::guided_output_requires_reasoning(
        &json_object_request(true),
        Some("gpt_oss")
    ));
    assert!(!OpenAIPreprocessor::guided_output_requires_reasoning(
        &structured_request(false),
        Some("gpt_oss")
    ));
    assert!(OpenAIPreprocessor::guided_output_requires_reasoning(
        &request(serde_json::json!("required"), None),
        Some("gpt_oss")
    ));
}

#[cfg(feature = "mm-routing")]
#[test]
fn exact_mm_routing_rejects_backend_owned_modalities() {
    assert!(exact_mm_routing_supports_modality("image_url", false));
    assert!(exact_mm_routing_supports_modality("video_url", true));
    assert!(!exact_mm_routing_supports_modality("video_url", false));
    assert!(!exact_mm_routing_supports_modality("audio_url", true));
}

/// Verifies SGLang's effective reasoning mode for each parser family.
#[test]
fn test_sglang_effective_reasoning_enabled() {
    let cases = [
        ("qwen3", serde_json::json!({}), true),
        (
            "qwen3",
            serde_json::json!({"enable_thinking": false}),
            false,
        ),
        ("nemotron_v3", serde_json::json!({}), true),
        ("gemma4", serde_json::json!({}), false),
        ("gemma4", serde_json::json!({"enable_thinking": true}), true),
        ("deepseek_v4", serde_json::json!({}), true),
        ("deepseek_v4", serde_json::json!({"thinking": true}), true),
        (
            "deepseek_v4",
            serde_json::json!({"enable_thinking": true}),
            true,
        ),
        (
            "deepseek_v4",
            serde_json::json!({"thinking_mode": "thinking"}),
            true,
        ),
        (
            "deepseek_v4",
            serde_json::json!({"enable_thinking": false}),
            false,
        ),
        (
            "deepseek_v4",
            serde_json::json!({"thinking_mode": "chat"}),
            false,
        ),
        (
            "deepseek_v4",
            serde_json::json!({"thinking": false, "thinking_mode": "thinking"}),
            false,
        ),
        ("deepseek_v3_2", serde_json::json!({}), true),
        ("deepseek_v3_1", serde_json::json!({}), false),
        (
            "deepseek_v3_1",
            serde_json::json!({"enable_thinking": true}),
            true,
        ),
        ("kimi_k25", serde_json::json!({"thinking": false}), false),
        ("kimi_k3", serde_json::json!({}), true),
        ("kimi-k3", serde_json::json!({"thinking": false}), false),
        ("minimax_m2", serde_json::json!({}), true),
        ("minimax_m2", serde_json::json!({"thinking": false}), false),
        ("mistral", serde_json::json!({}), false),
        (
            "mistral",
            serde_json::json!({"reasoning_effort": "none"}),
            false,
        ),
        (
            "mistral",
            serde_json::json!({"reasoning_effort": "high"}),
            true,
        ),
        ("minimax_m3", serde_json::json!({}), true),
        (
            "minimax_m3",
            serde_json::json!({"thinking_mode": "disabled"}),
            false,
        ),
        ("gpt_oss", serde_json::json!({}), true),
        (
            "gpt_oss",
            serde_json::json!({"enable_thinking": true}),
            true,
        ),
        (
            "gpt_oss",
            serde_json::json!({"enable_thinking": false}),
            true,
        ),
        ("deepseek_r1", serde_json::json!({}), true),
        ("minimax_append_think", serde_json::json!({}), false),
        ("basic", serde_json::json!({}), false),
    ];

    for (parser, request_args, expected) in cases {
        let request_args = serde_json::from_value(request_args).unwrap();
        assert_eq!(
            OpenAIPreprocessor::sglang_effective_reasoning_enabled(
                Some(parser),
                Some(&request_args),
            ),
            expected,
            "parser={parser}, args={request_args:?}",
        );
    }
    assert!(!OpenAIPreprocessor::sglang_effective_reasoning_enabled(
        None, None
    ));
}

#[test]
fn test_internal_preserve_omitted_max_tokens_option() {
    assert_eq!(
        OpenAIPreprocessor::omitted_max_tokens_default(
            10,
            Some(100),
            PreprocessRequestOptions::default()
        ),
        Some(90)
    );
    assert_eq!(
        OpenAIPreprocessor::omitted_max_tokens_default(
            10,
            Some(100),
            PreprocessRequestOptions {
                preserve_omitted_max_tokens: true,
                ..Default::default()
            },
        ),
        None
    );
    assert_eq!(
        OpenAIPreprocessor::omitted_max_tokens_default(
            10,
            None,
            PreprocessRequestOptions::default()
        ),
        None
    );
    assert_eq!(
        OpenAIPreprocessor::omitted_max_tokens_default(
            10,
            Some(0),
            PreprocessRequestOptions::default()
        ),
        Some(0)
    );
}

#[test]
fn test_exact_prompt_len() {
    let images = MultimodalDataMap::from([(
        "image_url".to_string(),
        vec![MultimodalData::Url(
            url::Url::parse("https://example.com/image.png").unwrap(),
        )],
    )]);
    let videos = MultimodalDataMap::from([(
        "video_url".to_string(),
        vec![MultimodalData::Url(
            url::Url::parse("https://example.com/video.mp4").unwrap(),
        )],
    )]);
    let mixed = MultimodalDataMap::from([
        (
            "image_url".to_string(),
            vec![MultimodalData::Url(
                url::Url::parse("https://example.com/image.png").unwrap(),
            )],
        ),
        (
            "audio_url".to_string(),
            vec![MultimodalData::Url(
                url::Url::parse("https://example.com/audio.wav").unwrap(),
            )],
        ),
    ]);

    // Image-expanded length present: use it instead of placeholder tokens.
    assert_eq!(
        OpenAIPreprocessor::exact_prompt_len(Some(500), Some(&images), 12),
        Some(500)
    );
    // Expanded length 0 (serde-default / absent) with images: defer to backend.
    assert_eq!(
        OpenAIPreprocessor::exact_prompt_len(Some(0), Some(&images), 12),
        None
    );
    // No routing info but images present: defer to backend.
    assert_eq!(
        OpenAIPreprocessor::exact_prompt_len(None, Some(&images), 12),
        None
    );
    // Video/audio expansion is backend-owned, including mixed requests
    // whose routing metadata expands only the image portion.
    assert_eq!(
        OpenAIPreprocessor::exact_prompt_len(None, Some(&videos), 12),
        None
    );
    assert_eq!(
        OpenAIPreprocessor::exact_prompt_len(Some(500), Some(&mixed), 12),
        None
    );
    // Text-only: use the token count.
    assert_eq!(
        OpenAIPreprocessor::exact_prompt_len(None, None, 12),
        Some(12)
    );
    // Expanded length 0 without media: fall back to the token count.
    assert_eq!(
        OpenAIPreprocessor::exact_prompt_len(Some(0), None, 12),
        Some(12)
    );
}

fn token_budget(
    combined_limit: u32,
    reject_prompt_overflow: bool,
    reject_total_overflow: bool,
) -> TokenBudget {
    TokenBudget {
        combined_limit,
        reject_prompt_overflow,
        reject_total_overflow,
    }
}

#[test]
fn test_requested_token_budget_policy_matrix() {
    let cases = [
        // Exact combined limit is accepted.
        (3, Some(7), true, true, false),
        // One token beyond the combined limit is rejected.
        (3, Some(8), true, true, true),
        // A full prompt leaves no room for generation.
        (10, None, true, true, true),
        // Each rejection dimension can be delegated independently.
        (3, Some(8), true, false, false),
        (10, Some(8), false, true, false),
    ];

    for (prompt_len, max_tokens, reject_prompt_overflow, reject_total_overflow, should_reject) in
        cases
    {
        let budget = token_budget(10, reject_prompt_overflow, reject_total_overflow);
        assert_eq!(
            OpenAIPreprocessor::validate_requested_token_budget(
                prompt_len,
                max_tokens,
                Some(&budget),
            )
            .is_err(),
            should_reject,
        );
    }
}

#[test]
fn upstream_elapsed_in_the_context_starts_the_tracker_from_it() {
    use dynamo_frontend_protocols::nvext::UPSTREAM_ELAPSED_CONTEXT_KEY;
    use std::time::Duration;

    let mut context = PipelineContext::new(());
    let untouched = RequestTracker::new();
    RequestScope::from_context(&context).apply_upstream_elapsed(Some(&untouched));
    assert!(untouched.elapsed_since_arrival() < Duration::from_secs(1));

    context.insert(UPSTREAM_ELAPSED_CONTEXT_KEY, Duration::from_secs(40));
    let tracker = RequestTracker::new();
    RequestScope::from_context(&context).apply_upstream_elapsed(Some(&tracker));
    assert!(tracker.elapsed_since_arrival() >= Duration::from_secs(40));
    RequestScope::from_context(&context).apply_upstream_elapsed(None);
}

#[test]
fn attach_agent_context_forwards_opaque_headers() {
    let agent_context = AgentContext {
        session_id: "codex-thread".to_string(),
        parent_session_id: None,
        session_final: None,
        agent_headers: std::collections::BTreeMap::from([(
            "x-claude-code-future".into(),
            vec!["unknown".into(), "second".into()],
        )])
        .into(),
        input_trigger: None,
    };
    let mut context = PipelineContext::new(());
    context.insert(AGENT_CONTEXT_CONTEXT_KEY, agent_context.clone());
    let mut request = preprocessed_budget_request(None);

    RequestScope::from_context(&context).complete_request(&mut request);

    assert_eq!(request.agent_context.as_ref(), Some(&agent_context));
    let wire = serde_json::to_value(&request).unwrap();
    assert_eq!(
        wire["agent_context"]["agent_headers"]["x-claude-code-future"],
        serde_json::json!(["unknown", "second"])
    );
    let restored: AgentContext = serde_json::from_value(wire["agent_context"].clone()).unwrap();
    assert_eq!(restored, agent_context);
    assert!(std::sync::Arc::ptr_eq(
        &request.agent_context.as_ref().unwrap().agent_headers,
        &agent_context.agent_headers
    ));
}

#[test]
fn request_scope_keeps_affinity_separate_from_agent_context() {
    use dynamo_frontend_protocols::nvext::{SESSION_AFFINITY_CONTEXT_KEY, SessionAffinityId};

    let agent_context = AgentContext {
        session_id: "agent-session".to_string(),
        parent_session_id: Some("agent-parent".to_string()),
        session_final: None,
        agent_headers: Default::default(),
        input_trigger: None,
    };
    let mut context = PipelineContext::new(());
    context.insert(AGENT_CONTEXT_CONTEXT_KEY, agent_context.clone());
    context.insert(
        SESSION_AFFINITY_CONTEXT_KEY,
        SessionAffinityId::new("routing-session"),
    );
    let mut request = preprocessed_budget_request(None);

    RequestScope::from_context(&context).complete_request(&mut request);

    assert_eq!(request.agent_context.as_ref(), Some(&agent_context));
    assert_eq!(
        request.image_cache_scope.as_deref(),
        Some("routing-session")
    );
    let wire = serde_json::to_value(&request).unwrap();
    assert_eq!(wire["agent_context"]["session_id"], "agent-session");
    assert_eq!(wire["image_cache_scope"], "routing-session");

    let mut affinity_only_context = PipelineContext::new(());
    affinity_only_context.insert(
        SESSION_AFFINITY_CONTEXT_KEY,
        SessionAffinityId::new("routing-only"),
    );
    let mut affinity_only_request = preprocessed_budget_request(None);
    RequestScope::from_context(&affinity_only_context).complete_request(&mut affinity_only_request);
    assert!(affinity_only_request.agent_context.is_none());
    assert_eq!(
        affinity_only_request.image_cache_scope.as_deref(),
        Some("routing-only")
    );
}

#[test]
fn test_preprocessed_completion_budget_validation_and_deferral() {
    let text_request = preprocessed_budget_request(Some(8));
    let reject = token_budget(10, true, true);
    assert!(
        OpenAIPreprocessor::validate_preprocessed_token_budget(&text_request, Some(&reject))
            .is_err()
    );

    let defer_total = token_budget(10, true, false);
    assert_eq!(
        OpenAIPreprocessor::validate_preprocessed_token_budget(&text_request, Some(&defer_total),)
            .unwrap(),
        Some(3)
    );

    // Prompt embeddings do not expose their sequence length as token_ids.
    let mut embeddings_request = text_request.clone();
    embeddings_request.prompt_embeds = Some("opaque-tensor".to_string());
    assert_eq!(
        OpenAIPreprocessor::validate_preprocessed_token_budget(&embeddings_request, Some(&reject),)
            .unwrap(),
        None
    );
}

struct UnreachableBackend;

#[async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>
    for UnreachableBackend
{
    async fn generate(
        &self,
        _request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<BackendOutput>>, Error> {
        panic!("request must be rejected before backend dispatch")
    }
}

#[tokio::test]
async fn beam_reasoning_off_is_rejected_before_backend_dispatch() {
    let mut mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    mdc.model_type = dynamo_model_card::model_type::ModelType::Chat;
    mdc.runtime_config.tool_call_parser = Some("beam".to_string());
    mdc.runtime_config.reasoning_parser = Some("beam".to_string());
    let preprocessor = OpenAIPreprocessor::new(mdc).unwrap();

    for extra in [
        serde_json::json!({"chat_template_kwargs": {"enable_thinking": false}}),
        serde_json::json!({"chat_template_kwargs": {"thinking": false}}),
        serde_json::json!({"chat_template_args": {"thinking": false}}),
        serde_json::json!({"chat_template_kwargs": {"thinking_mode": "disabled"}}),
        serde_json::json!({"thinking": {"type": "disabled"}}),
        serde_json::json!({"reasoning_effort": "none"}),
        serde_json::json!({"chat_template_kwargs": {"reasoning_effort": "none"}}),
    ] {
        for streaming in [false, true] {
            let mut body = serde_json::json!({
                "model": "test-model", "messages": [{"role": "user", "content": "hi"}],
                "stream": streaming
            });
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let mut request: NvCreateChatCompletionRequest = serde_json::from_value(body).unwrap();
            request.normalize_reasoning_template_args().unwrap();
            let error = match Operator::generate(
                preprocessor.as_ref(),
                PipelineContext::new(request),
                Arc::new(UnreachableBackend),
            )
            .await
            {
                Ok(_) => panic!("reasoning-off request must fail before dispatch"),
                Err(error) => error,
            };
            let error = error.downcast_ref::<DynamoError>().unwrap();
            assert!(matches!(
                dynamo_error::http::http_action_for_error(error),
                dynamo_error::http::ClientErrorAction::Respond {
                    status: axum::http::StatusCode::BAD_REQUEST,
                    ..
                }
            ));
            let message = error.public_message().unwrap();
            assert!(
                message.contains("The selected model does not support disabling reasoning"),
                "{message}"
            );
            assert!(message.contains("Remove"));
        }
    }
}

#[tokio::test]
async fn test_completion_operator_rejects_token_budget_overflow() {
    let mut mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    mdc.runtime_config.context_length = Some(100);
    mdc.runtime_config
        .set_engine_specific(TOKEN_BUDGET_RUNTIME_KEY, token_budget(10, true, true))
        .unwrap();
    let preprocessor = OpenAIPreprocessor::new(mdc).unwrap();

    let request = NvCreateCompletionRequest {
        inner: dynamo_protocols::types::CreateCompletionRequest {
            model: "test-model".to_string(),
            prompt: dynamo_protocols::types::Prompt::IntegerArray(vec![1, 2, 3]),
            max_tokens: Some(8),
            ..Default::default()
        },
        common: Default::default(),
        nvext: None,
        metadata: None,
        return_tokens_as_token_ids: None,
        no_stop_trim: None,
        unsupported_fields: Default::default(),
    };
    let next: Arc<
        dyn AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>,
    > = Arc::new(UnreachableBackend);

    let result =
        Operator::generate(preprocessor.as_ref(), PipelineContext::new(request), next).await;
    let Err(err) = result else {
        panic!("over-budget completion should fail admission");
    };
    let dynamo_err = err
        .downcast_ref::<DynamoError>()
        .expect("error should preserve the DynamoError type");
    assert_eq!(dynamo_err.error_type(), ErrorType::InvalidArgument);
}

#[tokio::test]
async fn test_completion_operator_rejects_out_of_range_token_prompt() {
    let mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    let preprocessor = OpenAIPreprocessor::new(mdc).unwrap();
    // The card's vocab_size is 128256.
    let request: NvCreateCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "prompt": [1, 128256]
    }))
    .unwrap();
    let next: Arc<
        dyn AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>,
    > = Arc::new(UnreachableBackend);

    let result =
        Operator::generate(preprocessor.as_ref(), PipelineContext::new(request), next).await;
    let Err(err) = result else {
        panic!("an out-of-range token prompt should fail before dispatch");
    };
    let dynamo_err = err
        .downcast_ref::<DynamoError>()
        .expect("error should preserve the DynamoError type");
    assert_eq!(dynamo_err.error_type(), ErrorType::InvalidArgument);
}

/// `/v1/completions` forwards an omitted or `null` `max_tokens` as `None`,
/// even when a token budget is published, so the backend applies its default.
#[tokio::test]
async fn test_completion_operator_forwards_omitted_max_tokens_as_none() {
    let mut mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    mdc.runtime_config.context_length = Some(100);
    mdc.runtime_config
        .set_engine_specific(TOKEN_BUDGET_RUNTIME_KEY, token_budget(100, true, true))
        .unwrap();
    let preprocessor = OpenAIPreprocessor::new(mdc).unwrap();

    for body in [
        serde_json::json!({"model": "test-model", "prompt": [1, 2, 3], "max_tokens": null}),
        serde_json::json!({"model": "test-model", "prompt": [1, 2, 3]}),
    ] {
        let request: NvCreateCompletionRequest = serde_json::from_value(body.clone()).unwrap();
        let capture = Arc::new(PromptRecordingBackend::default());
        let next: Arc<
            dyn AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>,
        > = capture.clone();

        let result =
            Operator::generate(preprocessor.as_ref(), PipelineContext::new(request), next).await;
        assert!(result.is_err(), "capture backend always fails: {body}");
        let dispatched = capture
            .requests
            .lock()
            .unwrap()
            .pop()
            .unwrap_or_else(|| panic!("request was not dispatched: {body}"));
        assert_eq!(
            dispatched.stop_conditions.max_tokens, None,
            "request: {body}"
        );
        assert_eq!(
            dispatched.extra_args.unwrap()["request_type"],
            "completions"
        );
    }
}

#[tokio::test]
async fn chat_operator_rejects_invalid_legacy_jail_request_before_dispatch() {
    let mut mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    // llama3_json has no unified family, so it still takes the legacy jail.
    mdc.runtime_config.tool_call_parser = Some("llama3_json".to_string());
    let preprocessor = OpenAIPreprocessor::new(mdc).unwrap();
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "What is the weather?"}],
        "n": 2,
        "max_tokens": 4,
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": {"type": "object", "properties": {}}
            }
        }],
        "tool_choice": "auto",
        "nvext": {"extra_fields": ["engine_data"]}
    }))
    .unwrap();
    let next: Arc<
        dyn AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>,
    > = Arc::new(UnreachableBackend);

    let result =
        Operator::generate(preprocessor.as_ref(), PipelineContext::new(request), next).await;
    let Err(err) = result else {
        panic!("invalid legacy-jail request should fail admission");
    };
    let dynamo_err = err
        .downcast_ref::<DynamoError>()
        .expect("error should preserve the DynamoError type");
    assert_eq!(dynamo_err.error_type(), ErrorType::InvalidArgument);
    assert!(dynamo_err.to_string().contains("legacy tool-call parsing"));
}

/// Replies with one chunk that finishes with `stop`. Leaves a classifier handle on the
/// request's tracker as the router does at dispatch, and replaces it while the reply
/// streams as a retry's dispatch does.
struct RepliesWith {
    text: &'static str,
    classifier_progress: dynamo_admission::host::RequestProgressUpdater,
}

#[async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>
    for RepliesWith
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<BackendOutput>>, Error> {
        let (request, context) = request.transfer(());
        let tracker = request.tracker.clone().unwrap();
        tracker.set_classifier_progress(dynamo_admission::host::request_progress(0).1);
        let classifier_progress = self.classifier_progress.clone();
        let output = BackendOutput {
            token_ids: vec![],
            tokens: vec![],
            text: Some(self.text.to_string()),
            cum_log_probs: None,
            log_probs: None,
            top_logprobs: None,
            finish_reason: Some(dynamo_frontend_protocols::worker::FinishReason::Stop),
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
        Ok(ResponseStream::new(
            Box::pin(stream::once(async move {
                tracker.set_classifier_progress(classifier_progress);
                Annotated::from_data(output)
            })),
            context.context(),
        ))
    }
}

#[tokio::test]
async fn chat_operator_reports_reply_end_after_tool_parsing() {
    let mut mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    mdc.runtime_config.tool_call_parser = Some("hermes".to_string());
    let preprocessor = OpenAIPreprocessor::new(mdc).unwrap();
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "What is the weather?"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": {"type": "object", "properties": {}}
            }
        }],
        "tool_choice": "auto",
    }))
    .unwrap();
    for (text, tool_call) in [
        (
            r#"<tool_call>{"name": "get_weather", "arguments": {}}</tool_call>"#,
            true,
        ),
        ("The weather is clear.", false),
    ] {
        let (progress, classifier_progress) = dynamo_admission::host::request_progress(0);
        let next: Arc<
            dyn AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>,
        > = Arc::new(RepliesWith {
            text,
            classifier_progress,
        });

        let mut stream = Operator::generate(
            preprocessor.as_ref(),
            PipelineContext::new(request.clone()),
            next,
        )
        .await
        .unwrap();
        while stream.next().await.is_some() {}

        // The worker reports stop in both cases. The parser turns the tool reply into ToolCalls.
        assert_eq!(progress.reply_tool_call(), Some(tool_call));
        assert_eq!(progress.reply_single_choice_stop(), Some(!tool_call));
    }
}

/// Records dispatched requests, then fails before any output.
#[derive(Default)]
struct PromptRecordingBackend {
    requests: std::sync::Mutex<Vec<PreprocessedRequest>>,
    embedding_prompt_lengths: std::sync::Mutex<Vec<usize>>,
}

#[async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>
    for PromptRecordingBackend
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<BackendOutput>>, Error> {
        self.requests.lock().unwrap().push(request.into_parts().0);
        anyhow::bail!("stop before any output")
    }
}

#[async_trait]
impl
    AsyncEngine<
        SingleIn<PreprocessedEmbeddingRequest>,
        ManyOut<Annotated<EmbeddingsEngineOutput>>,
        Error,
    > for PromptRecordingBackend
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedEmbeddingRequest>,
    ) -> Result<ManyOut<Annotated<EmbeddingsEngineOutput>>, Error> {
        self.embedding_prompt_lengths
            .lock()
            .unwrap()
            .extend(request.token_ids.iter().map(Vec::len));
        anyhow::bail!("stop before any output")
    }
}

#[tokio::test]
async fn embedding_operator_reports_batched_input_tokens_before_output() {
    let mut mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    mdc.model_type = dynamo_model_card::model_type::ModelType::Embedding;
    let preprocessor = OpenAIPreprocessor::new_for_embeddings(mdc).unwrap();
    let request: NvCreateEmbeddingRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model", "input": [[1, 2, 3], [4, 5]],
    }))
    .unwrap();
    let metrics = Arc::new(dynamo_metrics::request::Metrics::new());
    let inflight = metrics.clone().create_inflight_guard(
        "test-model",
        dynamo_metrics::request::Endpoint::Embeddings,
        false,
        "",
    );
    let mut context = PipelineContext::new(request);
    request_metrics::attach(inflight.request_metrics(), &mut context);
    let backend = Arc::new(PromptRecordingBackend::default());
    let Err(error) = Operator::generate(preprocessor.as_ref(), context, backend.clone()).await
    else {
        panic!("the recording backend must stop before producing output");
    };
    assert_eq!(error.to_string(), "stop before any output");
    assert_eq!(*backend.embedding_prompt_lengths.lock().unwrap(), [3, 2]);
    assert_eq!(awaiting_first_token_input_tokens(&metrics), 5);
    drop(inflight);
    assert_eq!(awaiting_first_token_input_tokens(&metrics), 0);
}

fn awaiting_first_token_input_tokens(metrics: &dynamo_metrics::request::Metrics) -> u64 {
    let view = dynamo_metrics::load::ModelLoadView {
        name: "test-model".to_string(),
        is_ready: true,
        aliases: Vec::new(),
    };
    metrics.frontend_load(0, true, vec![view]).models[0]
        .gauges
        .awaiting_first_token_input_tokens
}

fn mock_llama_preprocessor() -> Arc<OpenAIPreprocessor> {
    let mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    OpenAIPreprocessor::new(mdc).unwrap()
}

#[tokio::test]
async fn chat_operator_reports_prompt_tokens_before_first_output() {
    let preprocessor = mock_llama_preprocessor();
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "What is the weather?"}],
    }))
    .unwrap();
    let metrics = Arc::new(dynamo_metrics::request::Metrics::new());
    let inflight = metrics.clone().create_inflight_guard(
        "test-model",
        dynamo_metrics::request::Endpoint::ChatCompletions,
        false,
        "",
    );
    let mut context = PipelineContext::new(request);
    request_metrics::attach(inflight.request_metrics(), &mut context);
    let backend = Arc::new(PromptRecordingBackend::default());

    let result = Operator::generate(preprocessor.as_ref(), context, backend.clone()).await;

    assert!(result.is_err());
    let dispatched = backend.requests.lock().unwrap();
    assert_eq!(dispatched.len(), 1);
    assert!(!dispatched[0].token_ids.is_empty());
    assert!(
        dispatched[0]
            .extra_args
            .as_ref()
            .and_then(|args| args.get("request_type"))
            .is_none()
    );
    assert_eq!(
        awaiting_first_token_input_tokens(&metrics),
        dispatched[0].token_ids.len() as u64
    );
}

fn test_prompt_formatter(template: &str) -> Arc<dyn OAIPromptFormatter> {
    let template: dynamo_renderer::ChatTemplate = serde_json::from_value(serde_json::json!({
        "chat_template": template
    }))
    .unwrap();
    match dynamo_renderer::PromptFormatter::from_parts(
        template,
        dynamo_renderer::ContextMixins::default(),
        false,
    )
    .unwrap()
    {
        dynamo_renderer::PromptFormatter::OAI(formatter) => formatter,
    }
}

#[test]
fn audio_urls_and_input_audio_render_as_placeholders() {
    let mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    let tokenizer = mdc.tokenizer().unwrap();
    let formatter = test_prompt_formatter(
        "{% for m in messages %}{% for part in m.content %}{{ part.type }};{% endfor %}{% endfor %}",
    );
    let preprocessor = OpenAIPreprocessor::new_with_parts(mdc, formatter, tokenizer).unwrap();
    let audio_url = serde_json::json!({
        "type": "audio_url", "audio_url": {"url": "https://example.com/audio.wav"}
    });
    for (messages, expected) in [
        (
            serde_json::json!([{"role": "user", "content": [audio_url.clone()]}]),
            "audio;",
        ),
        (
            serde_json::json!([{
                "role": "tool", "tool_call_id": "call-1", "content": [audio_url.clone()]
            }]),
            "audio;",
        ),
        (
            serde_json::json!([{"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}},
                audio_url
            ]}]),
            "audio;audio;",
        ),
    ] {
        let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model", "messages": messages
        }))
        .unwrap();
        let rendered = preprocessor.apply_template(&request).unwrap().unwrap();
        assert_eq!(rendered.as_str(), expected);
    }
}

// MiniMax M2 disabled thinking through the renderer adapter: prompt rendering
// and preprocessing. The synthetic template spells out the stock generation
// block independently of the renderer's matcher.

const MINIMAX_OPEN_TAIL: &str = "]~b]ai\n<think>\n";
const MINIMAX_CLOSED_TAIL: &str = "]~b]ai\n<think>\n</think>\n";

const MINIMAX_M2_STYLE_TEMPLATE: &str = r"<minimax:tool_call>
{%- for message in messages -%}
{{- message.content ~ '\n' }}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- ']~b]ai' ~ '\n' ~ '<think>' ~ '\n' }}
{%- endif -%}";

fn minimax_m2_test_preprocessor() -> OpenAIPreprocessor {
    let mut mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    mdc.runtime_config.reasoning_parser = Some("minimax_m2".to_string());
    mdc.runtime_config.tool_call_parser = Some("minimax_m2".to_string());
    let mut preprocessor = Arc::try_unwrap(OpenAIPreprocessor::new(mdc).unwrap())
        .unwrap_or_else(|_| panic!("test preprocessor unexpectedly shared"));
    preprocessor.formatter = test_prompt_formatter(MINIMAX_M2_STYLE_TEMPLATE);
    preprocessor
}

fn minimax_m2_named_choice() -> serde_json::Value {
    serde_json::json!({"type": "function", "function": {"name": "calculate"}})
}

fn minimax_m2_request(
    chat_template_kwargs: serde_json::Value,
    tool_choice: Option<serde_json::Value>,
) -> NvCreateChatCompletionRequest {
    let mut request = serde_json::json!({
        "model": "MiniMaxAI/MiniMax-M2.7",
        "messages": [{"role": "user", "content": "Use the calculator tool for 937 * 18 + 42."}],
        "max_tokens": 128,
        "chat_template_kwargs": chat_template_kwargs,
        "tools": [{"type": "function", "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression.",
            "parameters": {"type": "object", "properties": {
                "expression": {"type": "string"}
            }, "required": ["expression"]}
        }}]
    });
    if let Some(choice) = tool_choice {
        request["tool_choice"] = choice;
    }
    serde_json::from_value(request).unwrap()
}

#[tokio::test]
async fn minimax_m2_disabled_thinking_closes_prompt_and_forwards_no_override() {
    let preprocessor = minimax_m2_test_preprocessor();
    let choices = [Some(minimax_m2_named_choice()), None];
    for args in [
        serde_json::json!({"thinking": false}),
        serde_json::json!({"enable_thinking": false}),
        serde_json::json!({"thinking_mode": "chat"}),
    ] {
        for choice in &choices {
            let mut request = minimax_m2_request(args.clone(), choice.clone());
            OpenAIPreprocessor::normalize_thinking_arg(
                &mut request,
                Some("minimax_m2"),
                Some("minimax_m2"),
            );

            let prompt = preprocessor.apply_template(&request).unwrap().unwrap();
            assert!(
                prompt.as_str().ends_with(MINIMAX_CLOSED_TAIL),
                "{args}/{choice:?}: disabled thinking must close the empty block: {:?}",
                prompt.as_str()
            );

            let (mut prepared, _, injected) = preprocessor
                .preprocess_request(&request, None)
                .await
                .unwrap();
            assert!(!injected.unified, "{args}/{choice:?}");
            assert!(
                prepared
                    .extra_args
                    .as_ref()
                    .and_then(|args| args.get("reasoning_ended"))
                    .is_none(),
                "{args}/{choice:?}: closed prompts do not forward reasoning_ended"
            );
            assert!(OpenAIPreprocessor::is_reasoning_disabled_by_request(
                Some("minimax_m2"),
                request.chat_template_args.as_ref(),
            ));

            let forced = choice.is_some();
            let constraint = preprocessor
                .apply_tool_choice_guided_decoding(&request, &mut prepared, injected.unified)
                .unwrap();
            let guided_json = prepared
                .sampling_options
                .guided_decoding
                .as_ref()
                .and_then(|g| g.json.as_ref());
            assert_eq!(
                guided_json.is_some(),
                forced,
                "{args}/{choice:?}: forced choices install JSON guidance ({constraint:?})"
            );
        }
    }
}

#[tokio::test]
async fn minimax_m2_default_and_enabled_thinking_keep_open_prompt() {
    let preprocessor = minimax_m2_test_preprocessor();
    for args in [
        serde_json::json!({}),
        serde_json::json!({"thinking": true}),
        serde_json::json!({"enable_thinking": true}),
    ] {
        let request = minimax_m2_request(args.clone(), Some(minimax_m2_named_choice()));
        let prompt = preprocessor.apply_template(&request).unwrap().unwrap();
        assert!(
            prompt.as_str().ends_with(MINIMAX_OPEN_TAIL),
            "{args}: {:?}",
            prompt.as_str()
        );
        assert!(!prompt.as_str().contains("</think>"));

        let (prepared, _, injected) = preprocessor
            .preprocess_request(&request, None)
            .await
            .unwrap();
        assert!(injected.unified, "{args}");
        assert_eq!(
            prepared.extra_args.as_ref().unwrap()["reasoning_ended"],
            false,
            "{args}: opened prompts keep forwarding reasoning_ended=false"
        );
        assert!(!OpenAIPreprocessor::is_reasoning_disabled_by_request(
            Some("minimax_m2"),
            request.chat_template_args.as_ref(),
        ));
    }
}

fn assistant_only_request() -> NvCreateChatCompletionRequest {
    serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "assistant", "content": "prefill"}]
    }))
    .unwrap()
}

const REQUIRES_USER_TEMPLATE: &str = "\
    {% set ns = namespace(has_user=false) %}\
    {% for message in messages %}\
        {% if message['role'] == 'user' %}{% set ns.has_user = true %}{% endif %}\
    {% endfor %}\
    {% if not ns.has_user %}{{ raise_exception('No user query found in messages.') }}{% endif %}\
    {{ messages[0]['content'] }}";

const REQUIRES_LEADING_SYSTEM_TEMPLATE: &str = "\
    {%- for message in messages -%}\
        {%- if message['role'] == 'system' and not loop.first -%}\
            {{- raise_exception('System message must be at the beginning.') -}}\
        {%- endif -%}\
        {{- message['role'] }}:{{ message['content'] }}\n\
    {%- endfor -%}";

fn render_through_preprocessor(
    formatter: &dyn OAIPromptFormatter,
    request: &dyn OAIChatLikeRequest,
) -> Result<RenderedPrompt> {
    formatter
        .render_prompt(request)
        .map_err(OpenAIPreprocessor::map_prompt_render_error)
}

#[test]
fn test_assistant_only_request_accepted_when_template_accepts_it() {
    let formatter = test_prompt_formatter(
        "{% for message in messages %}{{ message['role'] }}:{{ message['content'] }}{% endfor %}",
    );

    let rendered =
        render_through_preprocessor(formatter.as_ref(), &assistant_only_request()).unwrap();

    assert_eq!(rendered.as_str(), "assistant:prefill");
}

#[test]
fn test_assistant_only_template_error_is_invalid_argument() {
    let formatter = test_prompt_formatter(REQUIRES_USER_TEMPLATE);

    let error = render_through_preprocessor(formatter.as_ref(), &assistant_only_request())
        .context("Failed to apply prompt template")
        .unwrap_err();
    let dynamo_error = error
        .chain()
        .find_map(|cause| cause.downcast_ref::<DynamoError>())
        .expect("template render error should be classified as a DynamoError");

    assert_eq!(dynamo_error.error_type(), ErrorType::InvalidArgument);
    assert!(
        dynamo_error
            .message()
            .contains("No user query found in messages.")
    );
}

#[test]
fn test_restrictive_template_accepts_request_with_user_message() {
    let formatter = test_prompt_formatter(REQUIRES_USER_TEMPLATE);
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}]
    }))
    .unwrap();

    let rendered = render_through_preprocessor(formatter.as_ref(), &request).unwrap();

    assert_eq!(rendered.as_str(), "hello");
}

#[test]
fn test_nonleading_system_message_normalized_for_strict_template() {
    let formatter = test_prompt_formatter(REQUIRES_LEADING_SYSTEM_TEMPLATE);
    let anthropic_request: dynamo_frontend_protocols::anthropic::AnthropicCreateMessageRequest =
        serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "max_tokens": 100,
            "system": "You are Claude Code.",
            "messages": [
                {"role": "user", "content": "Run make test."},
                {"role": "system", "content": "Available agent types and skills."}
            ],
            "tools": [{
                "name": "Bash",
                "description": "Run a shell command",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"}
                    },
                    "required": ["command"]
                }
            }]
        }))
        .unwrap();
    let request: NvCreateChatCompletionRequest = anthropic_request.try_into().unwrap();

    let rendered = render_through_preprocessor(formatter.as_ref(), &request).unwrap();

    assert_eq!(
        rendered.as_str(),
        "system:You are Claude Code.\
         user:Run make test.\
         user:Available agent types and skills."
    );
}

#[test]
fn continue_final_message_leaves_last_assistant_open_on_llama_template() {
    let mut mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    mdc.set_name("test-model");
    let preprocessor = OpenAIPreprocessor::new(mdc).unwrap();

    let default_request: NvCreateChatCompletionRequest =
        serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "Continue this sentence"},
                {"role": "assistant", "content": "LLM-Native Interaction"}
            ]
        }))
        .unwrap();
    let continue_request: NvCreateChatCompletionRequest =
        serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "Continue this sentence"},
                {"role": "assistant", "content": "LLM-Native Interaction"}
            ],
            "add_generation_prompt": false,
            "continue_final_message": true
        }))
        .unwrap();

    let default_prompt = preprocessor
        .apply_template(&default_request)
        .unwrap()
        .unwrap();
    let continue_prompt = preprocessor
        .apply_template(&continue_request)
        .unwrap()
        .unwrap();

    assert!(
        default_prompt
            .as_str()
            .ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"),
        "default render should start a new assistant turn, got {:?}",
        default_prompt.as_str()
    );
    assert!(
        continue_prompt.as_str().ends_with("LLM-Native Interaction"),
        "continue_final_message should leave the last assistant open, got {:?}",
        continue_prompt.as_str()
    );
    assert!(
        !continue_prompt.as_str().contains(
            "LLM-Native Interaction<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
        ),
        "continue_final_message must not close the last assistant and start a new turn, got {:?}",
        continue_prompt.as_str()
    );
}

#[test]
fn should_add_generation_prompt_defaults_true_and_continue_forces_false() {
    use dynamo_renderer::OAIChatLikeRequest;

    let unset: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    assert!(unset.should_add_generation_prompt());

    let explicit_false: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "add_generation_prompt": false
    }))
    .unwrap();
    assert!(!explicit_false.should_add_generation_prompt());

    let continue_with_false: NvCreateChatCompletionRequest =
        serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "partial"}
            ],
            "add_generation_prompt": false,
            "continue_final_message": true
        }))
        .unwrap();
    assert!(!continue_with_false.should_add_generation_prompt());
}

/// Qwen-style templates close every turn, including the last assistant. Truncate
/// after render is what actually leaves the prefix open; Llama's mock template
/// already omits the last eot when `add_generation_prompt` is false.
const QWEN_STYLE_TEMPLATE: &str = "\
{%- for message in messages -%}\
{%- if message.role == 'user' -%}{{ '<|im_start|>user\n' + message.content + '<|im_end|>\n' }}\
{%- elif message.role == 'assistant' -%}{{ '<|im_start|>assistant\n' + message.content + '<|im_end|>\n' }}\
{%- endif -%}\
{%- endfor -%}\
{%- if add_generation_prompt -%}{{ '<|im_start|>assistant\n' }}{%- endif -%}";

fn continue_request() -> NvCreateChatCompletionRequest {
    serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "Continue this sentence"},
            {"role": "assistant", "content": "LLM-Native Interaction"}
        ],
        "add_generation_prompt": false,
        "continue_final_message": true
    }))
    .unwrap()
}

#[test]
fn normalized_args_request_preserves_render_transformations() {
    use crate::prompt::CONTINUE_FINAL_MESSAGE_TAG;

    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "assistant", "content": "prefix", "tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "lookup", "arguments": "{\"query\":\"hello\"}"}
        }]}]
    }))
    .unwrap();
    let normalized = NormalizedArgsRequest {
        named_tool: None,
        inner: &request,
        normalize_tool_call_args: true,
        continue_final_message: true,
        final_message_start_tag: None,
        rendering: None,
    };
    assert!(request.typed_messages().is_some());
    assert!(normalized.typed_messages().is_none());

    let messages = serde_json::to_value(normalized.messages()).unwrap();
    assert_eq!(
        messages[0]["tool_calls"][0]["function"]["arguments"],
        serde_json::json!({"query": "hello"})
    );
    assert_eq!(
        messages[0]["content"],
        format!("prefix{CONTINUE_FINAL_MESSAGE_TAG}")
    );
    // Keep string arguments in the template so only the adapter can perform
    // this conversion; the renderer's own argument normalization is bypassed.
    let formatter = test_prompt_formatter(
        "{% for m in messages %}{% for call in m.tool_calls %}{% if call.function.arguments is string %}RAW{% else %}{{ call.function.arguments.query }}{% endif %}{% endfor %}{{ m.content }}{% endfor %}",
    );
    let rendered = formatter.render_prompt(&normalized).unwrap();
    assert_eq!(
        rendered.as_str(),
        format!("helloprefix{CONTINUE_FINAL_MESSAGE_TAG}")
    );
    assert_eq!(
        apply_continue_final_message(rendered).unwrap().as_str(),
        "helloprefix"
    );
}

fn render_with_continue_final_message(
    formatter: &dyn OAIPromptFormatter,
    request: &NvCreateChatCompletionRequest,
) -> RenderedPrompt {
    use dynamo_frontend_protocols::openai::common_ext::CommonExtProvider;

    let continue_final = request.get_continue_final_message() == Some(true);
    let rendered = if continue_final {
        formatter
            .render_prompt(&NormalizedArgsRequest {
                named_tool: None,
                inner: request,
                normalize_tool_call_args: false,
                continue_final_message: true,
                final_message_start_tag: None,
                rendering: None,
            })
            .unwrap()
    } else {
        formatter.render_prompt(request).unwrap()
    };
    if continue_final {
        apply_continue_final_message(rendered).unwrap()
    } else {
        rendered
    }
}

#[test]
fn continue_final_message_strips_qwen_style_closing_tokens() {
    let formatter = test_prompt_formatter(QWEN_STYLE_TEMPLATE);
    let default_request: NvCreateChatCompletionRequest =
        serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [
                {"role": "user", "content": "Continue this sentence"},
                {"role": "assistant", "content": "LLM-Native Interaction"}
            ]
        }))
        .unwrap();
    let closed_only: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "Continue this sentence"},
            {"role": "assistant", "content": "LLM-Native Interaction"}
        ],
        "add_generation_prompt": false
    }))
    .unwrap();

    let default_prompt = render_with_continue_final_message(formatter.as_ref(), &default_request);
    let closed_prompt = render_with_continue_final_message(formatter.as_ref(), &closed_only);
    let continue_prompt =
        render_with_continue_final_message(formatter.as_ref(), &continue_request());

    assert!(
        default_prompt.as_str().ends_with("<|im_start|>assistant\n"),
        "default Qwen render should start a new assistant turn, got {:?}",
        default_prompt.as_str()
    );
    assert!(
        closed_prompt
            .as_str()
            .ends_with("LLM-Native Interaction<|im_end|>\n"),
        "add_generation_prompt=false alone must still close the last assistant, got {:?}",
        closed_prompt.as_str()
    );
    assert_eq!(
        continue_prompt.as_str(),
        "<|im_start|>user\nContinue this sentence<|im_end|>\n<|im_start|>assistant\nLLM-Native Interaction"
    );
}

/// Raw turns `same / previous / same`; the template uppercases the last
/// turn to `SAME`. Searching rendered text for `same` would cut at the
/// first copy. The HuggingFace marker must keep the full conversation.
#[test]
fn continue_final_message_marker_survives_rewritten_final_turn() {
    const TEMPLATE: &str = "\
{%- for message in messages -%}\
{%- if loop.last -%}{{ message.content | upper }}|{%- else -%}{{ message.content }}|{%- endif -%}\
{%- endfor -%}closed";
    let formatter = test_prompt_formatter(TEMPLATE);
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [
            {"role": "user", "content": "same"},
            {"role": "user", "content": "previous"},
            {"role": "assistant", "content": "same"}
        ],
        "add_generation_prompt": false,
        "continue_final_message": true
    }))
    .unwrap();

    let prompt = render_with_continue_final_message(formatter.as_ref(), &request);
    assert_eq!(prompt.as_str(), "same|previous|SAME");
    assert!(
        !prompt.as_str().contains("CONTINUE_FINAL_MESSAGE_TAG"),
        "marker must be stripped from the prompt sent to the model, got {:?}",
        prompt.as_str()
    );
}

#[test]
fn test_kimi_thinking_normalization_keeps_template_and_gates_in_sync() {
    let template: dynamo_renderer::ChatTemplate = serde_json::from_value(serde_json::json!({
        "chat_template": "{% if thinking == true and enable_thinking == true %}<think>{% elif thinking == false and enable_thinking == false %}<chat>{% else %}<mismatch>{% endif %}"
    }))
    .unwrap();
    let formatter = dynamo_renderer::PromptFormatter::from_parts(
        template,
        dynamo_renderer::ContextMixins::default(),
        false,
    )
    .unwrap();
    let cases = [
        (serde_json::json!(true), true, "true"),
        (serde_json::json!("true"), true, "string true"),
        (serde_json::json!("TRUE"), true, "uppercase true"),
        (serde_json::json!("1"), true, "string one"),
        (serde_json::json!("yes"), true, "yes"),
        (serde_json::json!("on"), true, "on"),
        (serde_json::json!(1), true, "one"),
        (serde_json::json!(false), false, "false"),
        (serde_json::json!("false"), false, "string false"),
        (serde_json::json!("no"), false, "no"),
        (serde_json::json!("off"), false, "off"),
        (serde_json::json!(0), false, "zero"),
    ];

    let assert_case = |key: Option<&str>,
                       value: Option<&serde_json::Value>,
                       expected,
                       description| {
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(serde_json::json!({
                "messages": [{"role": "user", "content": "hello"}],
                "model": "moonshotai/Kimi-K2.5-Instruct"
            }))
            .unwrap();
        if let (Some(key), Some(value)) = (key, value) {
            request.chat_template_args = Some(std::collections::HashMap::from([(
                key.to_string(),
                value.clone(),
            )]));
        }

        OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some("kimi_k25"), None);
        let args = request.chat_template_args.as_ref();
        assert_eq!(
            dynamo_renderer::thinking_bool_from_args(args),
            Some(expected),
            "renderer helper mismatch for {description}"
        );
        assert_eq!(
            OpenAIPreprocessor::sglang_effective_reasoning_enabled(Some("kimi_k25"), args),
            expected,
            "SGLang gate mismatch for {description}"
        );
        assert_eq!(
            !OpenAIPreprocessor::is_reasoning_disabled_by_request(Some("kimi_k25"), args,),
            expected,
            "postprocessor gate mismatch for {description}"
        );

        let rendered = match &formatter {
            dynamo_renderer::PromptFormatter::OAI(formatter) => formatter.render(&request).unwrap(),
        };
        assert_eq!(
            rendered,
            if expected { "<think>" } else { "<chat>" },
            "rendered prompt mismatch for {description}"
        );
    };

    for key in ["thinking", "enable_thinking"] {
        for (value, expected, description) in &cases {
            assert_case(Some(key), Some(value), *expected, *description);
        }
    }
    assert_case(None, None, true, "omitted Kimi default");

    for parser in ["kimi_k3", "kimi-k3"] {
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(serde_json::json!({
                "messages": [{"role": "user", "content": "hello"}],
                "model": "moonshotai/Kimi-K3"
            }))
            .unwrap();
        OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some(parser), None);
        assert_eq!(
            dynamo_renderer::thinking_bool_from_args(request.chat_template_args.as_ref()),
            Some(true),
            "{parser} should default to thinking mode",
        );
    }

    let mut conflicting_request: NvCreateChatCompletionRequest =
        serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": "hello"}],
            "model": "moonshotai/Kimi-K2.5-Instruct",
            "chat_template_kwargs": {
                "thinking": "true",
                "enable_thinking": false
            }
        }))
        .unwrap();
    OpenAIPreprocessor::normalize_thinking_arg(&mut conflicting_request, Some("kimi_k25"), None);
    let args = conflicting_request.chat_template_args.as_ref().unwrap();
    assert_eq!(args.get("thinking"), Some(&serde_json::Value::Bool(true)));
    assert_eq!(
        args.get("enable_thinking"),
        Some(&serde_json::Value::Bool(true))
    );
    let rendered = match &formatter {
        dynamo_renderer::PromptFormatter::OAI(formatter) => {
            formatter.render(&conflicting_request).unwrap()
        }
    };
    assert_eq!(rendered, "<think>");
}

#[test]
fn test_named_kimi_k3_normalizes_every_reasoning_consumer_to_disabled() {
    for parser in ["kimi_k3", "kimi-k3"] {
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(serde_json::json!({
                "messages": [{"role": "user", "content": "Weather in Berlin?"}],
                "model": "moonshotai/Kimi-K3",
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}}
                        }
                    }
                }],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "get_weather"}
                },
                "reasoning_effort": "high",
                "chat_template_args": {
                    "thinking": true,
                    "enable_thinking": true
                }
            }))
            .unwrap();

        request.normalize_reasoning_template_args().unwrap();
        OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some(parser), None);
        OpenAIPreprocessor::normalize_kimi_k3_named_tool_choice(&mut request, Some(parser));

        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(args.get("thinking"), Some(&serde_json::Value::Bool(false)));
        assert_eq!(
            args.get("enable_thinking"),
            Some(&serde_json::Value::Bool(false))
        );
        assert_eq!(
            args.get("reasoning_effort"),
            Some(&serde_json::Value::String("high".to_string())),
            "the public effort value is preserved while the named-call exception disables thinking"
        );
        assert!(OpenAIPreprocessor::is_reasoning_disabled_by_request(
            Some(parser),
            Some(args)
        ));
    }
}

#[test]
fn test_named_kimi_k3_override_is_scoped_to_k3_tool_parser() {
    let request_json = serde_json::json!({
        "messages": [{"role": "user", "content": "Weather?"}],
        "model": "test",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object"}
            }
        }],
        "tool_choice": {
            "type": "function",
            "function": {"name": "get_weather"}
        },
        "chat_template_args": {"thinking": true}
    });

    for parser in [None, Some("hermes"), Some("kimi_k2")] {
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(request_json.clone()).unwrap();
        OpenAIPreprocessor::normalize_kimi_k3_named_tool_choice(&mut request, parser);
        assert_eq!(
            dynamo_renderer::thinking_bool_from_args(request.chat_template_args.as_ref()),
            Some(true),
            "parser {parser:?} must retain its existing policy"
        );
    }
}

fn minimax_m3_request(body: serde_json::Value) -> NvCreateChatCompletionRequest {
    let mut base = serde_json::json!({
        "model": "MiniMaxAI/MiniMax-M3",
        "messages": [{"role": "user", "content": "hi"}],
    });
    let base_obj = base.as_object_mut().unwrap();
    for (k, v) in body.as_object().unwrap() {
        base_obj.insert(k.clone(), v.clone());
    }
    serde_json::from_value(base).unwrap()
}

#[test]
fn test_normalize_thinking_arg_m3_defaults_disabled_for_json_schema() {
    for parser in ["minimax_m3", "minimax-m3"] {
        let mut request = minimax_m3_request(serde_json::json!({
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "s", "schema": {"type": "object"}}
            }
        }));
        OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some(parser), None);
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(
            args.get("thinking_mode"),
            Some(&serde_json::json!("disabled"))
        );
        assert_eq!(args.get("thinking"), Some(&serde_json::json!(false)));
        assert_eq!(args.get("enable_thinking"), Some(&serde_json::json!(false)));
    }
}

#[test]
fn test_normalize_thinking_arg_m3_defaults_disabled_for_tool_choice_required() {
    let mut request = minimax_m3_request(serde_json::json!({
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        "tool_choice": "required"
    }));
    OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some("minimax_m3"), None);
    let args = request.chat_template_args.as_ref().unwrap();
    assert_eq!(
        args.get("thinking_mode"),
        Some(&serde_json::json!("disabled"))
    );
}

#[test]
fn test_normalize_thinking_arg_m3_defaults_disabled_for_named_tool_choice() {
    let mut request = minimax_m3_request(serde_json::json!({
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        "tool_choice": {"type": "function", "function": {"name": "f"}}
    }));
    OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some("minimax_m3"), None);
    let args = request.chat_template_args.as_ref().unwrap();
    assert_eq!(
        args.get("thinking_mode"),
        Some(&serde_json::json!("disabled"))
    );
}

#[test]
fn test_normalize_thinking_arg_m3_tool_call_only_deployment_gets_default() {
    // Tool-call-only M3 deployments still render the M3 template.
    // Guided-output requests therefore still need "adaptive" overridden.
    for tool_call_parser in [
        "minimax_m3",
        "minimax-m3",
        "minimax_m3_nom",
        "minimax-m3-nom",
    ] {
        let mut request = minimax_m3_request(serde_json::json!({
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
            "tool_choice": "required"
        }));
        OpenAIPreprocessor::normalize_thinking_arg(&mut request, None, Some(tool_call_parser));
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(
            args.get("thinking_mode"),
            Some(&serde_json::json!("disabled")),
            "tool_call_parser={tool_call_parser:?} + tool_choice=required with no reasoning parser must still default thinking_mode=disabled"
        );
    }
}

#[test]
fn test_normalize_thinking_arg_m3_preserves_client_adaptive() {
    let mut request = minimax_m3_request(serde_json::json!({
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "s", "schema": {"type": "object"}}
        },
        "chat_template_kwargs": {"thinking_mode": "adaptive"}
    }));
    OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some("minimax_m3"), None);
    let args = request.chat_template_args.as_ref().unwrap();
    assert_eq!(
        args.get("thinking_mode"),
        Some(&serde_json::json!("adaptive"))
    );
    assert!(!args.contains_key("thinking"));
    assert!(!args.contains_key("enable_thinking"));
}

#[test]
fn test_normalize_thinking_arg_m3_bridges_thinking_bool_to_mode() {
    let mut request = minimax_m3_request(serde_json::json!({
        "chat_template_kwargs": {"thinking": true}
    }));
    OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some("minimax_m3"), None);
    let args = request.chat_template_args.as_ref().unwrap();
    assert_eq!(args.get("thinking"), Some(&serde_json::json!(true)));
    assert_eq!(args.get("enable_thinking"), Some(&serde_json::json!(true)));
    assert_eq!(
        args.get("thinking_mode"),
        Some(&serde_json::json!("enabled"))
    );
}

#[test]
fn test_normalize_thinking_arg_m3_bridges_enable_thinking_to_mode() {
    let mut request = minimax_m3_request(serde_json::json!({
        "chat_template_kwargs": {"enable_thinking": false}
    }));
    OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some("minimax_m3"), None);
    let args = request.chat_template_args.as_ref().unwrap();
    assert_eq!(args.get("thinking"), Some(&serde_json::json!(false)));
    assert_eq!(args.get("enable_thinking"), Some(&serde_json::json!(false)));
    assert_eq!(
        args.get("thinking_mode"),
        Some(&serde_json::json!("disabled"))
    );
}

#[test]
fn test_normalize_thinking_arg_thinking_mode_enabled_is_thinking_on() {
    // `thinking_mode` strings must bypass `is_truthy`, which would map
    // "enabled" to false. M3 inputs are canonicalized to exact values.
    for value in ["enabled", "ENABLED", "Enabled"] {
        let mut request = minimax_m3_request(serde_json::json!({
            "chat_template_kwargs": {"thinking_mode": value}
        }));
        OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some("minimax_m3"), None);
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(
            args.get("thinking"),
            Some(&serde_json::json!(true)),
            "thinking_mode={value:?} must map to thinking=true"
        );
        assert_eq!(args.get("enable_thinking"), Some(&serde_json::json!(true)));
        assert_eq!(
            args.get("thinking_mode"),
            Some(&serde_json::json!("enabled"))
        );
    }
}

#[test]
fn test_normalize_thinking_arg_thinking_mode_disabled_is_thinking_off() {
    for value in ["disabled", "DISABLED"] {
        let mut request = minimax_m3_request(serde_json::json!({
            "chat_template_kwargs": {"thinking_mode": value}
        }));
        OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some("minimax_m3"), None);
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(args.get("thinking"), Some(&serde_json::json!(false)));
        assert_eq!(args.get("enable_thinking"), Some(&serde_json::json!(false)));
        assert_eq!(
            args.get("thinking_mode"),
            Some(&serde_json::json!("disabled"))
        );
    }
}

#[test]
fn test_normalize_thinking_arg_m3_canonicalizes_non_canonical_thinking_mode() {
    // M3 only treats exact "disabled" as off.
    // Canonicalize falsy aliases so `thinking=false` and the template gate agree.
    for value in [
        serde_json::json!(false),
        serde_json::json!(0),
        serde_json::json!("false"),
        serde_json::json!("no"),
        serde_json::json!("off"),
    ] {
        let mut request = minimax_m3_request(serde_json::json!({
            "chat_template_kwargs": {"thinking_mode": value.clone()}
        }));
        OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some("minimax_m3"), None);
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(
            args.get("thinking_mode"),
            Some(&serde_json::json!("disabled")),
            "input={value} must canonicalize to \"disabled\""
        );
        assert_eq!(args.get("thinking"), Some(&serde_json::json!(false)));
        assert_eq!(args.get("enable_thinking"), Some(&serde_json::json!(false)));
    }

    // Truthy non-canonical values must canonicalize to "enabled".
    for value in [
        serde_json::json!(true),
        serde_json::json!(1),
        serde_json::json!("true"),
        serde_json::json!("yes"),
        serde_json::json!("on"),
    ] {
        let mut request = minimax_m3_request(serde_json::json!({
            "chat_template_kwargs": {"thinking_mode": value.clone()}
        }));
        OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some("minimax_m3"), None);
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(
            args.get("thinking_mode"),
            Some(&serde_json::json!("enabled")),
            "input={value} must canonicalize to \"enabled\""
        );
        assert_eq!(args.get("thinking"), Some(&serde_json::json!(true)));
        assert_eq!(args.get("enable_thinking"), Some(&serde_json::json!(true)));
    }
}

#[test]
fn test_normalize_thinking_arg_deepseek_thinking_mode_words_preserved() {
    // DeepSeek V3.1 uses `thinking_mode` values "chat" and "thinking".
    // Preserve them verbatim without writing boolean aliases.
    for value in ["thinking", "chat"] {
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(serde_json::json!({
                "model": "deepseek/DeepSeek-V3.1",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"thinking_mode": value}
            }))
            .unwrap();
        OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some("deepseek_v3_1"), None);
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(
            args.get("thinking_mode").and_then(|v| v.as_str()),
            Some(value),
            "DeepSeek {value:?} must survive verbatim"
        );
        assert!(
            !args.contains_key("thinking"),
            "no boolean coercion for DeepSeek {value:?}"
        );
        assert!(!args.contains_key("enable_thinking"));
    }
}

#[test]
fn test_normalize_thinking_arg_thinking_mode_not_written_for_non_m3_parsers() {
    // Only M3-family templates use the "enabled"/"disabled" vocabulary.
    // Other parsers may treat an injected value as out-of-vocabulary.
    for parser in [
        "deepseek_v3_1",
        "deepseek_v3_2",
        "minimax_m2",
        "qwen3",
        "kimi_k25",
        "kimi_k3",
    ] {
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(serde_json::json!({
                "model": "test",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"thinking": true}
            }))
            .unwrap();
        OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some(parser), None);
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(args.get("thinking"), Some(&serde_json::json!(true)));
        assert_eq!(args.get("enable_thinking"), Some(&serde_json::json!(true)));
        assert!(
            !args.contains_key("thinking_mode"),
            "parser {parser:?} must not receive an injected thinking_mode value"
        );
    }
}

#[test]
fn test_normalize_thinking_arg_kimi_or_else_does_not_write_thinking_mode() {
    // Kimi parsers synthesize `Some(true)` with no client input.
    // Write boolean aliases only; Kimi does not read `thinking_mode`.
    for parser in ["kimi_k25", "kimi_k3", "kimi-k3"] {
        let mut request: NvCreateChatCompletionRequest =
            serde_json::from_value(serde_json::json!({
                "model": "test",
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .unwrap();
        OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some(parser), None);
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(args.get("thinking"), Some(&serde_json::json!(true)));
        assert!(!args.contains_key("thinking_mode"));
    }
}

#[test]
fn test_normalize_thinking_arg_m3_leaves_plain_chat_untouched() {
    let mut request = minimax_m3_request(serde_json::json!({}));
    OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some("minimax_m3"), None);
    assert!(request.chat_template_args.is_none());
}

#[test]
fn test_normalize_thinking_arg_non_m3_adaptive_is_no_op() {
    // Preserve non-M3 `thinking_mode: "adaptive"` verbatim by leaving
    // normalization as `None`.
    let mut request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test",
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"thinking_mode": "adaptive"}
    }))
    .unwrap();
    OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some("qwen3"), None);
    let args = request.chat_template_args.as_ref().unwrap();
    assert_eq!(
        args.get("thinking_mode"),
        Some(&serde_json::json!("adaptive"))
    );
    assert!(!args.contains_key("thinking"));
    assert!(!args.contains_key("enable_thinking"));
}

#[test]
fn test_normalize_thinking_arg_operator_default_forces_m3_constrained_disabled() {
    // Runtime defaults are operator policy, not client intent. When the
    // client sends no thinking control, constrained M3 requests force
    // "disabled" even if the operator default is "enabled" — otherwise
    // the deployment default silently propagates a mode M3 cannot honor
    // with a constrained decoder attached.
    let runtime_config = runtime_config_with_default_thinking_mode("enabled");
    let mut request = minimax_m3_request(serde_json::json!({
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "s", "schema": {"type": "object"}}
        }
    }));
    let original_args = request.chat_template_args.clone();
    assert!(OpenAIPreprocessor::request_disables_reasoning_with_family(
        &request,
        None,
        Some("minimax_m3"),
        Some("enabled"),
        Some("minimax_m3"),
    ));
    assert_eq!(request.chat_template_args, original_args);
    let thinking_control_from_client =
        OpenAIPreprocessor::request_has_client_thinking_control(&request);
    assert!(
        !thinking_control_from_client,
        "no chat_template_kwargs → not client intent"
    );
    OpenAIPreprocessor::apply_default_thinking_mode_from_runtime_config(
        &runtime_config,
        &mut request,
    );
    OpenAIPreprocessor::normalize_thinking_arg_with_source(
        &mut request,
        Some("minimax_m3"),
        None,
        thinking_control_from_client,
    );
    let args = request.chat_template_args.as_ref().unwrap();
    assert_eq!(
        args.get("thinking_mode"),
        Some(&serde_json::json!("disabled"))
    );
    assert_eq!(args.get("thinking"), Some(&serde_json::json!(false)));
    assert_eq!(args.get("enable_thinking"), Some(&serde_json::json!(false)));
}

#[test]
fn test_normalize_thinking_arg_m3_preserves_explicit_thinking_for_constrained() {
    // Explicit client thinking intent is respected for constrained M3
    // requests. The runtime attempts the combination even though the
    // template's adaptive/enabled path is known to conflict with the
    // constrained decoder — this is the client's opt-in, and returning
    // possibly-degraded content is preferred to a hard reject at the
    // API boundary (which would break provider-compatibility probes
    // that expect the request to be attempted).
    for (body, expected_mode, desc) in [
        (
            serde_json::json!({
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "s", "schema": {"type": "object"}}
                },
                "chat_template_kwargs": {"thinking_mode": "enabled"}
            }),
            "enabled",
            "json_schema + explicit thinking_mode=enabled",
        ),
        (
            serde_json::json!({
                "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
                "tool_choice": "required",
                "chat_template_kwargs": {"thinking_mode": "adaptive"}
            }),
            "adaptive",
            "required tool + explicit thinking_mode=adaptive",
        ),
        (
            serde_json::json!({
                "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
                "tool_choice": {"type": "function", "function": {"name": "f"}},
                "chat_template_kwargs": {"thinking": true}
            }),
            "enabled",
            "named tool + explicit thinking=true",
        ),
    ] {
        let mut request = minimax_m3_request(body);
        assert!(!OpenAIPreprocessor::request_disables_reasoning_with_family(
            &request,
            None,
            Some("minimax_m3"),
            Some("disabled"),
            Some("minimax_m3"),
        ));
        let thinking_control_from_client =
            OpenAIPreprocessor::request_has_client_thinking_control(&request);
        assert!(
            thinking_control_from_client,
            "{desc} must be classified as client thinking intent"
        );
        OpenAIPreprocessor::normalize_thinking_arg_with_source(
            &mut request,
            Some("minimax_m3"),
            None,
            thinking_control_from_client,
        );
        let args = request.chat_template_args.as_ref().unwrap();
        assert_eq!(
            args.get("thinking_mode"),
            Some(&serde_json::json!(expected_mode)),
            "{desc} must preserve explicit client thinking"
        );
    }
}

/// Top-level `guided_*` requests and the bytes a grammar-constrained
/// backend emits for them from token 0.
fn minimax_m3_explicit_guided_cases() -> Vec<(&'static str, serde_json::Value, &'static str)> {
    vec![
        (
            "guided_json",
            serde_json::json!({"guided_json": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
                "required": ["city", "country"]
            }}),
            r#"{"city":"Paris","country":"France"}"#,
        ),
        (
            "guided_regex",
            serde_json::json!({"guided_regex": "Paris|London"}),
            "Paris",
        ),
        (
            "guided_choice",
            serde_json::json!({"guided_choice": ["Paris", "London"]}),
            "Paris",
        ),
        (
            "guided_grammar",
            serde_json::json!({"guided_grammar": "root ::= \"Paris\" | \"London\""}),
            "Paris",
        ),
    ]
}

#[test]
fn test_normalize_thinking_arg_m3_defaults_disabled_for_explicit_guided_decoding() {
    // Top-level `guided_*` installs the same backend grammar as a structured
    // `response_format`, so M3 must render it with thinking disabled too.
    for (reasoning_parser, tool_call_parser) in [
        (Some("minimax_m3"), None),
        (Some("minimax-m3"), None),
        (None, Some("minimax_m3")),
        (Some("minimax_m3"), Some("minimax_m3")),
    ] {
        for (field, body, _) in minimax_m3_explicit_guided_cases() {
            let mut request = minimax_m3_request(body);
            let desc = format!("{field} with {reasoning_parser:?}/{tool_call_parser:?}");
            assert!(
                OpenAIPreprocessor::has_minimax_m3_constrained_generation(&request),
                "{desc} is constrained generation"
            );
            if reasoning_parser.is_some() {
                assert!(
                    OpenAIPreprocessor::request_disables_reasoning_with_family(
                        &request,
                        tool_call_parser,
                        reasoning_parser,
                        None,
                        None,
                    ),
                    "{desc} must not run the reasoning parser"
                );
            }
            OpenAIPreprocessor::normalize_thinking_arg(
                &mut request,
                reasoning_parser,
                tool_call_parser,
            );
            let args = request.chat_template_args.as_ref();
            assert_eq!(
                args.and_then(|args| args.get("thinking_mode")),
                Some(&serde_json::json!("disabled")),
                "{desc} must render the M3 template with thinking disabled"
            );
            assert_eq!(
                args.and_then(|args| args.get("thinking")),
                Some(&serde_json::json!(false))
            );
            assert_eq!(
                args.and_then(|args| args.get("enable_thinking")),
                Some(&serde_json::json!(false))
            );
        }
    }
}

#[test]
fn test_normalize_thinking_arg_m3_explicit_guided_decoding_scope() {
    // Fields that install no grammar leave plain M3 chat untouched.
    for body in [
        serde_json::json!({"guided_choice": []}),
        serde_json::json!({"guided_decoding_backend": "xgrammar"}),
        serde_json::json!({"guided_whitespace_pattern": "[ ]?"}),
    ] {
        let mut request = minimax_m3_request(body.clone());
        assert!(
            !OpenAIPreprocessor::has_minimax_m3_constrained_generation(&request),
            "{body} installs no grammar"
        );
        OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some("minimax_m3"), None);
        assert!(request.chat_template_args.is_none(), "{body}");
    }

    // Explicit client thinking still wins, as it does for `response_format`.
    for (field, mut body, _) in minimax_m3_explicit_guided_cases() {
        body.as_object_mut().unwrap().insert(
            "chat_template_kwargs".to_string(),
            serde_json::json!({"thinking_mode": "enabled"}),
        );
        let mut request = minimax_m3_request(body);
        OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some("minimax_m3"), None);
        assert_eq!(
            request
                .chat_template_args
                .as_ref()
                .and_then(|args| args.get("thinking_mode")),
            Some(&serde_json::json!("enabled")),
            "{field} + explicit thinking_mode=enabled must keep client intent"
        );
    }

    // Non-M3 parsers keep their existing policy for `guided_*`.
    for parser in ["qwen3", "minimax_m2", "deepseek_v3_1", "glm45"] {
        let mut request = minimax_m3_request(serde_json::json!({
            "guided_json": {"type": "object"}
        }));
        OpenAIPreprocessor::normalize_thinking_arg(&mut request, Some(parser), None);
        assert!(
            request.chat_template_args.is_none(),
            "parser {parser:?} must not receive M3 thinking defaults"
        );
    }
}

/// Which kind of MiniMax M3 chat template rendered the generation prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MiniMaxM3Template {
    /// Renders `thinking_mode`, as the MiniMax M3 chat template does.
    RendersThinkingMode,
    /// Does not render `thinking_mode`: every generation prompt ends at
    /// the bare assistant header, whatever the request asked for.
    IgnoresThinkingMode,
    /// A custom template that opens reasoning regardless of request controls.
    AlwaysOpensReasoning,
}

/// The generation-prompt tail (the `add_generation_prompt` block) of a
/// MiniMax M3 chat template. One that renders `thinking_mode` prefills
/// `</mm:think>` only for an exact `thinking_mode == "disabled"` and
/// `<mm:think>` only for an exact `"enabled"`; `"adaptive"`, any other
/// value, or an undefined mode adds no prefix. One that does not render
/// `thinking_mode` never adds a prefix.
fn minimax_m3_generation_prompt_tail(
    template: MiniMaxM3Template,
    chat_template_args: Option<&std::collections::HashMap<String, serde_json::Value>>,
) -> &'static str {
    if template == MiniMaxM3Template::IgnoresThinkingMode {
        return "]~b]ai\n";
    }
    if template == MiniMaxM3Template::AlwaysOpensReasoning {
        return "]~b]ai\n<mm:think>";
    }
    match chat_template_args
        .and_then(|args| args.get("thinking_mode"))
        .and_then(serde_json::Value::as_str)
    {
        Some("disabled") => "]~b]ai\n</mm:think>",
        Some("enabled") => "]~b]ai\n<mm:think>",
        _ => "]~b]ai\n",
    }
}

struct MiniMaxM3RoundTrip {
    /// The parsing stream's output chunks, before aggregation.
    chunks: Vec<NvCreateChatCompletionStreamResponse>,
    /// `(content, reasoning_content)` after non-streaming aggregation.
    message: (String, String),
    /// Names of the tool calls after non-streaming aggregation.
    tool_calls: Vec<String>,
}

/// How the backend ends an M3 stream after its content chunks.
#[derive(Clone, Copy)]
enum MiniMaxM3StreamEnd {
    /// A terminal chunk with `finish_reason: "stop"`.
    Stop,
    /// A terminal chunk with `finish_reason: "length"`, as when
    /// `max_tokens` cuts the generation off.
    Length,
    /// Nothing more: every `finish_reason` stays null, as when the
    /// generation is aborted or truncated.
    NoFinishReason,
    /// A usage-only chunk (no choices), and no `finish_reason`.
    UsageOnlyNoFinishReason,
    /// A backend error, and no `finish_reason`.
    Error,
}

/// The reasoning-control steps `generate` applies before rendering the
/// prompt: the HTTP boundary's normalization, the deployment default, and
/// the parser-specific thinking defaults.
fn minimax_m3_normalize_thinking(
    preprocessor: &OpenAIPreprocessor,
    request: &mut NvCreateChatCompletionRequest,
) {
    request.normalize_reasoning_template_args().unwrap();
    let thinking_control_from_client =
        OpenAIPreprocessor::request_has_client_thinking_control(request);
    preprocessor.apply_default_thinking_mode(request);
    OpenAIPreprocessor::normalize_thinking_arg_with_source(
        request,
        preprocessor.runtime_config.reasoning_parser.as_deref(),
        preprocessor.tool_call_parser.as_deref(),
        thinking_control_from_client,
    );
}

/// [`minimax_m3_parsing_stream_output_on`] with a template that renders
/// `thinking_mode`.
async fn minimax_m3_parsing_stream_output(
    body: serde_json::Value,
    backend_chunks: &[&str],
    end: MiniMaxM3StreamEnd,
) -> Vec<Annotated<NvCreateChatCompletionStreamResponse>> {
    minimax_m3_parsing_stream_output_on(
        MiniMaxM3Template::RendersThinkingMode,
        body,
        backend_chunks,
        end,
    )
    .await
}

/// Run an M3 request through the frontend steps `generate` applies around
/// the backend: the HTTP boundary's reasoning-control normalization, the
/// thinking defaults, prompt-prefill detection on the generation prompt
/// `template` renders, then the response parsing stream. The backend
/// sends one content chunk per element of `backend_chunks`, then ends as
/// `end` says.
async fn minimax_m3_parsing_stream_output_on(
    template: MiniMaxM3Template,
    body: serde_json::Value,
    backend_chunks: &[&str],
    end: MiniMaxM3StreamEnd,
) -> Vec<Annotated<NvCreateChatCompletionStreamResponse>> {
    let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct");
    let mut card = ModelDeploymentCard::load_from_disk(model_path, None).unwrap();
    card.runtime_config.reasoning_parser = Some("minimax_m3".to_string());
    card.runtime_config.tool_call_parser = Some("minimax_m3".to_string());
    let preprocessor = OpenAIPreprocessor::new(card).unwrap();

    let mut request = minimax_m3_request(body);
    minimax_m3_normalize_thinking(&preprocessor, &mut request);
    let prefill = OpenAIPreprocessor::prompt_reasoning_prefill_for_parsers(
        Some("minimax_m3"),
        Some("minimax_m3"),
        Some(minimax_m3_generation_prompt_tail(
            template,
            request.chat_template_args.as_ref(),
        )),
    );

    let chunk = |choices: serde_json::Value| {
        serde_json::json!({"id": "test", "object": "chat.completion.chunk",
            "created": 0, "model": "test", "choices": choices})
    };
    let mut backend = backend_chunks
        .iter()
        .enumerate()
        .map(|(i, text)| {
            let delta = if i == 0 {
                serde_json::json!({"role": "assistant", "content": text})
            } else {
                serde_json::json!({"content": text})
            };
            chunk(serde_json::json!([{"index": 0, "delta": delta, "finish_reason": null}]))
        })
        .collect::<Vec<_>>();
    match end {
        MiniMaxM3StreamEnd::Stop => backend.push(chunk(
            serde_json::json!([{"index": 0, "delta": {}, "finish_reason": "stop"}]),
        )),
        MiniMaxM3StreamEnd::Length => backend.push(chunk(
            serde_json::json!([{"index": 0, "delta": {}, "finish_reason": "length"}]),
        )),
        MiniMaxM3StreamEnd::UsageOnlyNoFinishReason => {
            let mut usage = chunk(serde_json::json!([]));
            usage["usage"] = serde_json::json!(
                {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
            );
            backend.push(usage);
        }
        MiniMaxM3StreamEnd::NoFinishReason | MiniMaxM3StreamEnd::Error => {}
    }
    let mut backend = backend
        .into_iter()
        .map(|chunk| {
            Annotated::from_data(
                serde_json::from_value::<NvCreateChatCompletionStreamResponse>(chunk).unwrap(),
            )
        })
        .collect::<Vec<_>>();
    if matches!(end, MiniMaxM3StreamEnd::Error) {
        backend.push(Annotated::from_error("backend failed"));
    }
    preprocessor
        .postprocessor_parsing_stream(stream::iter(backend), &request, prefill, false)
        .unwrap()
        .collect()
        .await
}

/// [`minimax_m3_round_trip_on`] with a template that renders
/// `thinking_mode`.
async fn minimax_m3_round_trip(
    body: serde_json::Value,
    backend_chunks: &[&str],
    end: MiniMaxM3StreamEnd,
) -> MiniMaxM3RoundTrip {
    minimax_m3_round_trip_on(
        MiniMaxM3Template::RendersThinkingMode,
        body,
        backend_chunks,
        end,
    )
    .await
}

/// [`minimax_m3_parsing_stream_output_on`], then non-streaming aggregation.
async fn minimax_m3_round_trip_on(
    template: MiniMaxM3Template,
    body: serde_json::Value,
    backend_chunks: &[&str],
    end: MiniMaxM3StreamEnd,
) -> MiniMaxM3RoundTrip {
    let output = minimax_m3_parsing_stream_output_on(template, body, backend_chunks, end).await;
    let chunks = output
        .iter()
        .filter_map(|annotated| annotated.data.clone())
        .collect();
    let response =
        dynamo_frontend_protocols::openai::chat_completions::aggregator::DeltaAggregator::apply(
            stream::iter(output),
            dynamo_frontend_protocols::openai::ParsingOptions::default(),
        )
        .await
        .unwrap();
    let message = &response.inner.choices[0].message;
    let content = match message.content.as_ref() {
        Some(ChatCompletionMessageContent::Text(text)) => text.clone(),
        Some(ChatCompletionMessageContent::Parts(_)) => panic!("unexpected content parts"),
        None => String::new(),
    };
    let tool_calls = message
        .tool_calls
        .iter()
        .flatten()
        .map(|call| call.function.name.clone())
        .collect();
    MiniMaxM3RoundTrip {
        chunks,
        message: (
            content,
            message.reasoning_content.clone().unwrap_or_default(),
        ),
        tool_calls,
    }
}

fn minimax_m3_uses_unified_parser() -> bool {
    dynamo_frontend_protocols::openai::chat_completions::unified_parser::selected_family(
        Some("minimax_m3"),
        Some("minimax_m3"),
    )
    .is_some()
}

/// `(content, reasoning_content, finish_reason set)` for the first choice
/// of each chunk that carries one.
fn minimax_m3_chunk_placement(
    chunks: &[NvCreateChatCompletionStreamResponse],
) -> Vec<(String, String, bool)> {
    chunks
        .iter()
        .filter(|chunk| !chunk.inner.choices.is_empty())
        .map(|chunk| {
            let choice = &chunk.inner.choices[0];
            let content = match choice.delta.content.as_ref() {
                Some(ChatCompletionMessageContent::Text(text)) => text.clone(),
                _ => String::new(),
            };
            let reasoning = choice.delta.reasoning_content.clone().unwrap_or_default();
            (content, reasoning, choice.finish_reason.is_some())
        })
        .collect()
}

/// The model output as one backend chunk, and as 2-byte chunks so every
/// marker and JSON boundary also arrives split.
fn minimax_m3_backend_chunkings(model_output: &str) -> Vec<(&'static str, Vec<&str>)> {
    assert!(model_output.is_ascii());
    let pieces = model_output
        .as_bytes()
        .chunks(2)
        .map(|piece| std::str::from_utf8(piece).unwrap())
        .collect();
    vec![("whole", vec![model_output]), ("2-byte", pieces)]
}

/// Run every `(label, body, model_output, expected)` row under both
/// chunkings, ending each stream as `end` says, and return each row whose
/// `(content, reasoning_content)` differs from `expected`, with what it
/// produced, so one run reports every failing row.
async fn minimax_m3_mismatched_rows(
    rows: Vec<(String, serde_json::Value, &str, (&str, &str))>,
    end: MiniMaxM3StreamEnd,
) -> Vec<(String, (String, String))> {
    minimax_m3_mismatched_rows_on(MiniMaxM3Template::RendersThinkingMode, rows, end).await
}

/// [`minimax_m3_mismatched_rows`] with generation prompts from `template`.
async fn minimax_m3_mismatched_rows_on(
    template: MiniMaxM3Template,
    rows: Vec<(String, serde_json::Value, &str, (&str, &str))>,
    end: MiniMaxM3StreamEnd,
) -> Vec<(String, (String, String))> {
    let mut mismatched = Vec::new();
    for (label, body, model_output, (content, reasoning)) in rows {
        for (chunking, chunks) in minimax_m3_backend_chunkings(model_output) {
            let actual = minimax_m3_round_trip_on(template, body.clone(), &chunks, end)
                .await
                .message;
            if actual != (content.to_string(), reasoning.to_string()) {
                mismatched.push((format!("{label} [{chunking}]"), actual));
            }
        }
    }
    mismatched
}

/// `response_format` and every top-level `guided_*` form, with the bytes a
/// backend whose grammar applies from token 0 emits for each.
fn minimax_m3_constrained_output_cases() -> Vec<(&'static str, serde_json::Value, &'static str)> {
    let mut cases = vec![(
        "response_format",
        serde_json::json!({"response_format": {
            "type": "json_schema",
            "json_schema": {"name": "s", "schema": {"type": "object"}}
        }}),
        r#"{"city":"Paris","country":"France"}"#,
    )];
    cases.extend(minimax_m3_explicit_guided_cases());
    cases
}

/// Every way a client can set thinking, keyed by a label. "no thinking
/// control" sends none, so the constrained default applies.
fn minimax_m3_thinking_controls() -> Vec<(&'static str, serde_json::Value)> {
    vec![
        ("no thinking control", serde_json::json!({})),
        (
            "thinking_mode=disabled",
            serde_json::json!({"chat_template_kwargs": {"thinking_mode": "disabled"}}),
        ),
        (
            "thinking_mode=adaptive",
            serde_json::json!({"chat_template_kwargs": {"thinking_mode": "adaptive"}}),
        ),
        (
            "thinking={type:adaptive}",
            serde_json::json!({"thinking": {"type": "adaptive"}}),
        ),
        (
            "thinking_mode=enabled",
            serde_json::json!({"chat_template_kwargs": {"thinking_mode": "enabled"}}),
        ),
        (
            "reasoning_effort=high",
            serde_json::json!({"reasoning_effort": "high"}),
        ),
    ]
}

fn minimax_m3_merge_body(
    mut body: serde_json::Value,
    extra: &serde_json::Value,
) -> serde_json::Value {
    let object = body.as_object_mut().unwrap();
    for (key, value) in extra.as_object().unwrap() {
        object.insert(key.clone(), value.clone());
    }
    body
}

#[tokio::test]
async fn test_minimax_m3_explicit_guidance_keeps_prompt_seeded_reasoning() {
    // Each child has its own cached parser-version selection.
    if ["auto", "1", "2"].into_iter().all(|version| {
        crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::test_minimax_m3_explicit_guidance_keeps_prompt_seeded_reasoning"
            ),
            &[(
                dynamo_runtime::config::environment_names::llm::DYN_PARSER_VERSION,
                version,
            )],
        )
    }) {
        return;
    }
    for (field, guidance, answer) in minimax_m3_explicit_guided_cases() {
        for (template, mode) in [
            (MiniMaxM3Template::RendersThinkingMode, "enabled"),
            (MiniMaxM3Template::AlwaysOpensReasoning, "disabled"),
        ] {
            let body = minimax_m3_merge_body(
                guidance.clone(),
                &serde_json::json!({
                    "chat_template_kwargs": {"thinking_mode": mode}
                }),
            );
            let trip = minimax_m3_round_trip_on(
                template,
                body.clone(),
                &["Plan.", "</mm", ":think>", answer],
                MiniMaxM3StreamEnd::Stop,
            )
            .await;
            assert_eq!(
                minimax_m3_chunk_placement(&trip.chunks).first(),
                Some(&(String::new(), "Plan.".to_string(), false)),
                "{field} {template:?}: reasoning must stream before its closer",
            );
            assert_eq!(trip.message, (answer.to_string(), "Plan.".to_string()));
            assert_eq!(minimax_m3_streamed_text(&trip.chunks), trip.message);
            let mut options = dynamo_frontend_protocols::openai::ParsingOptions::new(
                Some("minimax_m3".into()),
                Some("minimax_m3".into()),
            );
            options.reasoning_disabled = mode == "disabled";
            let response = dynamo_frontend_protocols::openai::chat_completions::aggregator::DeltaAggregator::apply_for_selected_unified_parser(
                stream::iter(trip.chunks.into_iter().map(Annotated::from_data)), options,
            ).await.unwrap();
            assert_eq!(
                response.inner.choices[0]
                    .message
                    .reasoning_content
                    .as_deref(),
                Some("Plan.")
            );
            assert_eq!(
                response.inner.choices[0].message.content,
                Some(ChatCompletionMessageContent::Text(answer.to_string()))
            );
            for thought in ["Plan.", "[plan]", "[plan]</mm:th"] {
                for end in [
                    MiniMaxM3StreamEnd::Length,
                    MiniMaxM3StreamEnd::NoFinishReason,
                ] {
                    for (chunking, chunks) in minimax_m3_backend_chunkings(thought) {
                        let trip =
                            minimax_m3_round_trip_on(template, body.clone(), &chunks, end).await;
                        assert_eq!(
                            trip.message,
                            (String::new(), thought.to_string()),
                            "{field} {template:?} {thought:?} {chunking}: truncated reasoning"
                        );
                        assert_eq!(minimax_m3_streamed_text(&trip.chunks), trip.message);
                    }
                }
            }
            let bracketed = format!("[plan]</mm:think>{answer}");
            for (chunking, chunks) in minimax_m3_backend_chunkings(&bracketed) {
                let trip = minimax_m3_round_trip_on(
                    template,
                    body.clone(),
                    &chunks,
                    MiniMaxM3StreamEnd::Stop,
                )
                .await;
                assert_eq!(
                    trip.message,
                    (answer.to_string(), "[plan]".to_string()),
                    "{field} {template:?} {chunking}"
                );
                assert_eq!(minimax_m3_streamed_text(&trip.chunks), trip.message);
            }
            let output = minimax_m3_parsing_stream_output_on(
                template,
                body,
                &["Plan.", "</mm:th"],
                MiniMaxM3StreamEnd::Error,
            )
            .await;
            assert!(output.last().is_some_and(|item| item.is_error()));
            let chunks = output
                .iter()
                .filter_map(|item| item.data.clone())
                .collect::<Vec<_>>();
            assert_eq!(
                minimax_m3_streamed_text(&chunks),
                (String::new(), "Plan.".to_string())
            );
            assert!(
                chunks
                    .iter()
                    .flat_map(|chunk| &chunk.inner.choices)
                    .all(|choice| choice.finish_reason.is_none())
            );
            assert!(
                dynamo_frontend_protocols::openai::chat_completions::aggregator::DeltaAggregator::apply(
                    stream::iter(output),
                    dynamo_frontend_protocols::openai::ParsingOptions::default(),
                )
                .await
                .is_err()
            );
        }
    }
}

#[tokio::test]
async fn test_minimax_m3_unopened_guidance_preserves_stream_placement() {
    if ["auto", "1", "2"].into_iter().all(|version| {
        crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::test_minimax_m3_unopened_guidance_preserves_stream_placement"
            ),
            &[(
                dynamo_runtime::config::environment_names::llm::DYN_PARSER_VERSION,
                version,
            )],
        )
    }) {
        return;
    }
    for template in [
        MiniMaxM3Template::RendersThinkingMode,
        MiniMaxM3Template::IgnoresThinkingMode,
    ] {
        for adaptive in [false, true] {
            let mut body = serde_json::json!({"guided_regex": "Paris|London"});
            if adaptive {
                body["chat_template_kwargs"] = serde_json::json!({"thinking_mode": "adaptive"});
            }
            let trip =
                minimax_m3_round_trip_on(template, body, &["Par", "is"], MiniMaxM3StreamEnd::Stop)
                    .await;
            let expected = if adaptive && !minimax_m3_uses_unified_parser() {
                vec![
                    (String::new(), String::new(), false),
                    (String::new(), String::new(), false),
                    ("Paris".into(), String::new(), true),
                ]
            } else {
                vec![
                    ("Par".into(), String::new(), false),
                    ("is".into(), String::new(), false),
                    (String::new(), String::new(), true),
                ]
            };
            assert_eq!(
                minimax_m3_chunk_placement(&trip.chunks),
                expected,
                "{template:?} adaptive={adaptive}"
            );
            assert_eq!(trip.message, ("Paris".into(), String::new()));
        }
        let trip = minimax_m3_round_trip_on(
            template,
            serde_json::json!({"guided_regex": "Paris|London", "chat_template_kwargs": {"thinking_mode": "adaptive"}}),
            &["<mm:think>Plan.", "</mm:think>", "Paris"],
            MiniMaxM3StreamEnd::Stop,
        ).await;
        assert_eq!(trip.message, ("Paris".into(), "Plan.".into()));
        assert_eq!(minimax_m3_streamed_text(&trip.chunks), trip.message);
        assert_eq!(
            minimax_m3_chunk_placement(&trip.chunks).first(),
            Some(&(String::new(), "Plan.".into(), false))
        );
    }
}

#[tokio::test]
async fn test_minimax_m3_think_markers_in_grammar_need_adaptive() {
    // The parser version is process-global; run with the default (no DYN_PARSER_VERSION).
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::test_minimax_m3_think_markers_in_grammar_need_adaptive"
        ),
        &[],
    ) {
        return;
    }
    // A grammar that itself contains `<mm:think>...</mm:think>` gets the
    // constrained default too: with no thinking control it renders thinking
    // disabled, so the generated block stays verbatim in content. Sending
    // `thinking_mode: "adaptive"` keeps the reasoning split.
    let body = serde_json::json!({"guided_regex": "<mm:think>[^<]+</mm:think>(Paris|London)"});
    let model_output = "<mm:think>It's France.</mm:think>Paris";
    let rows = vec![
        (
            "no thinking control".to_string(),
            body.clone(),
            model_output,
            (model_output, ""),
        ),
        (
            "thinking_mode=adaptive".to_string(),
            minimax_m3_merge_body(
                body.clone(),
                &serde_json::json!({"chat_template_kwargs": {"thinking_mode": "adaptive"}}),
            ),
            model_output,
            ("Paris", "It's France."),
        ),
        (
            "thinking={type:adaptive}".to_string(),
            minimax_m3_merge_body(body, &serde_json::json!({"thinking": {"type": "adaptive"}})),
            model_output,
            ("Paris", "It's France."),
        ),
    ];
    assert_eq!(
        minimax_m3_mismatched_rows(rows, MiniMaxM3StreamEnd::Stop).await,
        Vec::<(String, (String, String))>::new(),
        "rows whose (content, reasoning_content) differed"
    );
}

#[tokio::test]
async fn test_minimax_m3_adaptive_turn_without_markers_is_content() {
    // The parser version is process-global; run with the default (no DYN_PARSER_VERSION).
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::test_minimax_m3_adaptive_turn_without_markers_is_content"
        ),
        &[],
    ) {
        return;
    }
    // Plain M3 chat (no constraint, no thinking control) renders adaptive.
    // The parser holds marker-free text until a boundary or EOF decides
    // it, so EOF must decide it rather than drop it.
    let plain = serde_json::json!({});
    let rows = vec![
        (
            "no marker".to_string(),
            plain.clone(),
            "Hello there",
            ("Hello there", ""),
        ),
        (
            "think block".to_string(),
            plain.clone(),
            "<mm:think>hmm</mm:think>Hello",
            ("Hello", "hmm"),
        ),
        (
            "answer ends in a marker-prefix byte".to_string(),
            plain.clone(),
            "<mm:think>hmm</mm:think>1 <",
            ("1 <", "hmm"),
        ),
        (
            "truncated inside reasoning".to_string(),
            plain,
            "<mm:think>hmm</mm:th",
            ("", "hmm</mm:th"),
        ),
    ];
    assert_eq!(
        minimax_m3_mismatched_rows(rows, MiniMaxM3StreamEnd::Stop).await,
        Vec::<(String, (String, String))>::new(),
        "rows whose (content, reasoning_content) was wrong"
    );
}

/// Turns whose last bytes the M3 parser still holds when the backend stops
/// sending: each top-level `guided_*` form under an adaptive prompt, and
/// plain adaptive chat with no marker, with an answer ending in a
/// marker-prefix byte, and with reasoning truncated inside its close marker.
fn minimax_m3_held_text_rows() -> Vec<(
    String,
    serde_json::Value,
    &'static str,
    (&'static str, &'static str),
)> {
    let adaptive = serde_json::json!({"chat_template_kwargs": {"thinking_mode": "adaptive"}});
    let mut rows: Vec<_> = minimax_m3_explicit_guided_cases()
        .into_iter()
        .map(|(field, body, output)| {
            (
                format!("{field} + thinking_mode=adaptive"),
                minimax_m3_merge_body(body, &adaptive),
                output,
                (output, ""),
            )
        })
        .collect();
    let plain = serde_json::json!({});
    rows.extend([
        (
            "plain, no marker".to_string(),
            plain.clone(),
            "Hello there",
            ("Hello there", ""),
        ),
        (
            "plain, answer ends in a marker-prefix byte".to_string(),
            plain.clone(),
            "<mm:think>hmm</mm:think>1 <",
            ("1 <", "hmm"),
        ),
        (
            "plain, truncated inside reasoning".to_string(),
            plain,
            "<mm:think>hmm</mm:th",
            ("", "hmm</mm:th"),
        ),
    ]);
    rows
}

#[tokio::test]
async fn test_minimax_m3_stream_without_finish_reason_delivers_held_text() {
    // The parser version is process-global; run with the default (no DYN_PARSER_VERSION).
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::test_minimax_m3_stream_without_finish_reason_delivers_held_text"
        ),
        &[],
    ) {
        return;
    }
    // An aborted or truncated generation ends with every `finish_reason`
    // null. What the parser still holds is decided at end of stream, as it
    // is on a terminal chunk, instead of being dropped with the parser.
    assert_eq!(
        minimax_m3_mismatched_rows(
            minimax_m3_held_text_rows(),
            MiniMaxM3StreamEnd::NoFinishReason
        )
        .await,
        Vec::<(String, (String, String))>::new(),
        "rows whose (content, reasoning_content) was wrong without a finish_reason"
    );

    // Text arrives once, without inventing a finish_reason. V1 flushes at
    // EOF, while v2 has already delivered both adaptive answer fragments.
    let regex = minimax_m3_merge_body(
        serde_json::json!({"guided_regex": "Paris|London"}),
        &serde_json::json!({"chat_template_kwargs": {"thinking_mode": "adaptive"}}),
    );
    let placed = minimax_m3_chunk_placement(
        &minimax_m3_round_trip(regex, &["Par", "is"], MiniMaxM3StreamEnd::NoFinishReason)
            .await
            .chunks,
    );
    assert_eq!(
        placed,
        if minimax_m3_uses_unified_parser() {
            vec![
                ("Par".to_string(), String::new(), false),
                ("is".to_string(), String::new(), false),
            ]
        } else {
            vec![
                (String::new(), String::new(), false),
                (String::new(), String::new(), false),
                ("Paris".to_string(), String::new(), false),
            ]
        },
        "guided_regex + adaptive without a finish_reason: placement per chunk"
    );
}

#[tokio::test]
async fn test_minimax_m3_terminal_finalize_is_not_repeated_at_end_of_stream() {
    // The parser version is process-global; run with the default (no DYN_PARSER_VERSION).
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::test_minimax_m3_terminal_finalize_is_not_repeated_at_end_of_stream"
        ),
        &[],
    ) {
        return;
    }
    // A parser finalized on its terminal chunk is finished: the end of
    // stream that follows must not emit its text a second time.
    for (label, body, model_output, (content, reasoning)) in minimax_m3_held_text_rows() {
        for (chunking, backend_chunks) in minimax_m3_backend_chunkings(model_output) {
            let desc = format!("{label} [{chunking}]");
            let round_trip =
                minimax_m3_round_trip(body.clone(), &backend_chunks, MiniMaxM3StreamEnd::Stop)
                    .await;
            let placed = minimax_m3_chunk_placement(&round_trip.chunks);
            assert!(
                placed.last().is_some_and(|(_, _, finished)| *finished)
                    && placed.iter().filter(|(_, _, finished)| *finished).count() == 1,
                "{desc}: no chunk may follow the terminal chunk: {placed:?}"
            );
            let streamed = placed.iter().fold(
                (String::new(), String::new()),
                |(all_content, all_reasoning), (delta_content, delta_reasoning, _)| {
                    (all_content + delta_content, all_reasoning + delta_reasoning)
                },
            );
            assert_eq!(
                streamed,
                (content.to_string(), reasoning.to_string()),
                "{desc}: streamed text"
            );
            assert_eq!(round_trip.message, streamed, "{desc}: aggregated text");
        }
    }
}

#[tokio::test]
async fn test_minimax_m3_backend_error_drops_held_text() {
    // The parser version is process-global; run with the default (no DYN_PARSER_VERSION).
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::test_minimax_m3_backend_error_drops_held_text"
        ),
        &[],
    ) {
        return;
    }
    // An error is terminal, so text the parser still holds is dropped
    // rather than emitted after the error as if it were the answer. These
    // rows hold their whole output until the parser is finalized.
    let rows = minimax_m3_held_text_rows()
        .into_iter()
        .filter(|(_, _, model_output, _)| !model_output.contains("<mm:think>"));
    for (label, body, model_output, _) in rows {
        for (chunking, backend_chunks) in minimax_m3_backend_chunkings(model_output) {
            let desc = format!("{label} [{chunking}]");
            let output = minimax_m3_parsing_stream_output(
                body.clone(),
                &backend_chunks,
                MiniMaxM3StreamEnd::Error,
            )
            .await;
            assert!(
                output.last().is_some_and(|item| item.is_error()),
                "{desc}: the error must reach the client last"
            );
            let placed = minimax_m3_chunk_placement(
                &output
                    .iter()
                    .filter_map(|item| item.data.clone())
                    .collect::<Vec<_>>(),
            );
            if minimax_m3_uses_unified_parser() {
                assert!(
                    placed
                        .iter()
                        .all(|(_, reasoning, finished)| reasoning.is_empty() && !finished),
                    "{desc}: no reasoning or successful finish before the error: {placed:?}"
                );
                assert_eq!(
                    placed
                        .iter()
                        .map(|(content, _, _)| content.as_str())
                        .collect::<String>(),
                    model_output,
                    "{desc}: adaptive text is delivered before the backend error"
                );
            } else {
                assert!(
                    placed
                        .iter()
                        .all(|(content, reasoning, _)| content.is_empty() && reasoning.is_empty()),
                    "{desc}: held text must be dropped: {placed:?}"
                );
            }
        }
    }
}

#[tokio::test]
async fn test_minimax_m3_usage_only_chunk_is_not_the_flush_envelope() {
    // The parser version is process-global; run with the default (no DYN_PARSER_VERSION).
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::test_minimax_m3_usage_only_chunk_is_not_the_flush_envelope"
        ),
        &[],
    ) {
        return;
    }
    // A usage-only chunk has no choice to carry the held text, so the
    // end-of-stream flush rides a copy of an earlier chunk that had one,
    // and the usage chunk, held until the stream ends, still comes last.
    assert_eq!(
        minimax_m3_mismatched_rows(
            minimax_m3_held_text_rows(),
            MiniMaxM3StreamEnd::UsageOnlyNoFinishReason
        )
        .await,
        Vec::<(String, (String, String))>::new(),
        "rows whose (content, reasoning_content) was wrong after a usage-only chunk"
    );

    let regex = minimax_m3_merge_body(
        serde_json::json!({"guided_regex": "Paris|London"}),
        &serde_json::json!({"chat_template_kwargs": {"thinking_mode": "adaptive"}}),
    );
    let chunks = minimax_m3_round_trip(
        regex,
        &["Par", "is"],
        MiniMaxM3StreamEnd::UsageOnlyNoFinishReason,
    )
    .await
    .chunks;
    let (usage, before_usage) = chunks.split_last().expect("the usage chunk");
    assert!(
        usage.inner.choices.is_empty() && usage.inner.usage.is_some(),
        "the usage chunk must come last: {chunks:?}"
    );
    let flushed = before_usage.last().expect("the last content chunk");
    assert_eq!(flushed.inner.choices.len(), 1);
    assert!(
        matches!(
            &flushed.inner.choices[0].delta.content,
            Some(ChatCompletionMessageContent::Text(text))
                if text == if minimax_m3_uses_unified_parser() { "is" } else { "Paris" }
        ),
        "the held text must be flushed: {flushed:?}"
    );
    assert!(
        flushed.inner.choices[0].delta.role.is_none()
            && flushed.inner.choices[0].finish_reason.is_none(),
        "the flushed chunk must not copy the envelope's role or finish_reason: {flushed:?}"
    );
    assert!(
        flushed.inner.usage.is_none(),
        "the flushed chunk must not repeat usage"
    );
    assert_eq!(
        chunks
            .iter()
            .filter(|chunk| chunk.inner.usage.is_some())
            .count(),
        1,
        "usage must be reported once"
    );
}

#[tokio::test]
async fn test_minimax_m3_end_of_stream_flush_skips_finished_choices() {
    fn chunk(choices: serde_json::Value) -> Annotated<NvCreateChatCompletionStreamResponse> {
        Annotated::from_data(
            serde_json::from_value(serde_json::json!({"id": "test",
                "object": "chat.completion.chunk", "created": 0, "model": "test",
                "choices": choices}))
            .unwrap(),
        )
    }
    /// `(index, content, finish_reason set)` per choice, chunk by chunk.
    async fn placement(
        backend: Vec<Annotated<NvCreateChatCompletionStreamResponse>>,
    ) -> Vec<Vec<(u32, String, bool)>> {
        OpenAIPreprocessor::parse_reasoning_content_from_stream(
            stream::iter(backend),
            "minimax_m3".to_string(),
            false,
        )
        .filter_map(|item| async move { item.data })
        .map(|data| {
            data.inner
                .choices
                .iter()
                .map(|choice| {
                    let content = match choice.delta.content.as_ref() {
                        Some(ChatCompletionMessageContent::Text(text)) => text.clone(),
                        _ => String::new(),
                    };
                    (choice.index, content, choice.finish_reason.is_some())
                })
                .collect()
        })
        .collect()
        .await
    }
    let world = chunk(serde_json::json!(
        [{"index": 1, "delta": {"content": "World"}, "finish_reason": null}]
    ));
    let hello = chunk(serde_json::json!(
        [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": null}]
    ));
    let stop = chunk(serde_json::json!(
        [{"index": 0, "delta": {}, "finish_reason": "stop"}]
    ));

    // Choice 0 finished on its terminal chunk, so the end-of-stream flush
    // carries only choice 1.
    assert_eq!(
        placement(vec![world.clone(), hello.clone(), stop]).await,
        vec![
            vec![(1, String::new(), false)],
            vec![(0, String::new(), false)],
            vec![(0, "Hello".to_string(), true)],
            vec![(1, "World".to_string(), false)],
        ]
    );

    // With neither finished, one flush chunk carries both, in index order.
    assert_eq!(
        placement(vec![world, hello]).await,
        vec![
            vec![(1, String::new(), false)],
            vec![(0, String::new(), false)],
            vec![
                (0, "Hello".to_string(), false),
                (1, "World".to_string(), false)
            ],
        ]
    );
}

/// Every client control that normalizes to MiniMax M3
/// `thinking_mode: "disabled"`.
fn minimax_m3_disabled_thinking_controls() -> Vec<(&'static str, serde_json::Value)> {
    vec![
        (
            "thinking_mode=disabled",
            serde_json::json!({"chat_template_kwargs": {"thinking_mode": "disabled"}}),
        ),
        (
            "enable_thinking=false",
            serde_json::json!({"chat_template_kwargs": {"enable_thinking": false}}),
        ),
        (
            "thinking={type:disabled}",
            serde_json::json!({"thinking": {"type": "disabled"}}),
        ),
        (
            "reasoning_effort=none",
            serde_json::json!({"reasoning_effort": "none"}),
        ),
    ]
}

fn minimax_m3_weather_tools() -> serde_json::Value {
    serde_json::json!([{"type": "function", "function": {
        "name": "get_weather",
        "description": "Get weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]}
    }}])
}

/// A MiniMax M3 tool call for `get_weather(city="Paris")`.
const MINIMAX_M3_WEATHER_CALL: &str = "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">]<]minimax[>[<city>Paris]<]minimax[>[</city>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>";

/// Request forms without a grammar, where the model writes free text.
fn minimax_m3_free_text_forms() -> Vec<(&'static str, serde_json::Value)> {
    vec![
        ("plain", serde_json::json!({})),
        (
            "tool_choice=auto",
            serde_json::json!({"tools": minimax_m3_weather_tools(), "tool_choice": "auto"}),
        ),
    ]
}

/// Free-text outputs a model may write after a generation prompt that
/// leaves thinking open: `(label, model output, expected (content,
/// reasoning_content))`.
fn minimax_m3_open_prompt_outputs()
-> Vec<(&'static str, &'static str, (&'static str, &'static str))> {
    vec![
        (
            "think block",
            "<mm:think>Let me think.</mm:think>Hello there",
            ("Hello there", "Let me think."),
        ),
        (
            "closer first",
            "</mm:think>Hello there",
            ("Hello there", ""),
        ),
        ("bare answer", "Hello there", ("Hello there", "")),
    ]
}

/// `(content, reasoning_content)` concatenated over the streamed chunks.
fn minimax_m3_streamed_text(chunks: &[NvCreateChatCompletionStreamResponse]) -> (String, String) {
    minimax_m3_chunk_placement(chunks).into_iter().fold(
        (String::new(), String::new()),
        |(content, reasoning), (delta_content, delta_reasoning, _)| {
            (content + &delta_content, reasoning + &delta_reasoning)
        },
    )
}

#[tokio::test]
async fn test_minimax_m3_disabled_thinking_parses_reasoning_the_prompt_left_open() {
    // The parser version is process-global; run with the default (no DYN_PARSER_VERSION).
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::test_minimax_m3_disabled_thinking_parses_reasoning_the_prompt_left_open"
        ),
        &[],
    ) {
        return;
    }
    // A chat template that does not render `thinking_mode` gives a
    // thinking-disabled request the same open generation prompt as an
    // adaptive one, so the model may still think. Whatever it writes,
    // think markup must stay out of `content`, streamed and aggregated.
    let mut controls = minimax_m3_disabled_thinking_controls();
    controls.extend(
        minimax_m3_thinking_controls()
            .into_iter()
            .filter(|(control, _)| *control != "thinking_mode=disabled"),
    );
    let mut mismatched = Vec::new();
    for (control, control_body) in &controls {
        for (form, form_body) in minimax_m3_free_text_forms() {
            let body = minimax_m3_merge_body(form_body, control_body);
            for (output_label, model_output, (content, reasoning)) in
                minimax_m3_open_prompt_outputs()
            {
                let expected = (content.to_string(), reasoning.to_string());
                for (chunking, chunks) in minimax_m3_backend_chunkings(model_output) {
                    let trip = minimax_m3_round_trip_on(
                        MiniMaxM3Template::IgnoresThinkingMode,
                        body.clone(),
                        &chunks,
                        MiniMaxM3StreamEnd::Stop,
                    )
                    .await;
                    let streamed = minimax_m3_streamed_text(&trip.chunks);
                    if streamed != expected
                        || trip.message != expected
                        || !trip.tool_calls.is_empty()
                    {
                        mismatched.push((
                            format!("{form} + {control}: {output_label} [{chunking}]"),
                            streamed,
                            trip.message,
                        ));
                    }
                }
            }
        }
    }
    assert_eq!(
        mismatched,
        Vec::<(String, (String, String), (String, String))>::new(),
        "rows whose (content, reasoning_content) was wrong: (row, streamed, aggregated)"
    );

    // With `tool_choice=auto`, a call after a think block, after a bare
    // closer, or on its own is parsed, and no marker reaches `content`.
    let tools = serde_json::json!({"tools": minimax_m3_weather_tools(), "tool_choice": "auto"});
    let think_then_call = format!("<mm:think>Let me think.</mm:think>{MINIMAX_M3_WEATHER_CALL}");
    let closer_then_call = format!("</mm:think>{MINIMAX_M3_WEATHER_CALL}");
    let mut mismatched = Vec::new();
    for (control, control_body) in &controls {
        let body = minimax_m3_merge_body(tools.clone(), control_body);
        for (output_label, model_output, reasoning) in [
            (
                "think block + call",
                think_then_call.as_str(),
                "Let me think.",
            ),
            ("closer first + call", closer_then_call.as_str(), ""),
            ("bare call", MINIMAX_M3_WEATHER_CALL, ""),
        ] {
            let expected = (
                (String::new(), reasoning.to_string()),
                vec!["get_weather".to_string()],
            );
            for (chunking, chunks) in minimax_m3_backend_chunkings(model_output) {
                let trip = minimax_m3_round_trip_on(
                    MiniMaxM3Template::IgnoresThinkingMode,
                    body.clone(),
                    &chunks,
                    MiniMaxM3StreamEnd::Stop,
                )
                .await;
                let streamed = minimax_m3_streamed_text(&trip.chunks);
                if (streamed.clone(), trip.tool_calls.clone()) != expected
                    || (trip.message.clone(), trip.tool_calls.clone()) != expected
                {
                    mismatched.push((
                        format!("{control}: {output_label} [{chunking}]"),
                        streamed,
                        trip.message,
                        trip.tool_calls,
                    ));
                }
            }
        }
    }
    assert_eq!(
        mismatched,
        Vec::<(String, (String, String), (String, String), Vec<String>)>::new(),
        "tool_choice=auto rows: (row, streamed, aggregated, tool calls)"
    );
}

#[tokio::test]
async fn test_minimax_m3_grammar_output_is_content_when_the_prompt_left_thinking_open() {
    // The parser version is process-global; run with the default (no DYN_PARSER_VERSION).
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::test_minimax_m3_grammar_output_is_content_when_the_prompt_left_thinking_open"
        ),
        &[],
    ) {
        return;
    }
    // A grammar owns the output from token 0, so a thinking-disabled
    // request still skips the parser when the prompt left thinking open:
    // the output is `content`, under every thinking control.
    let mut controls = minimax_m3_disabled_thinking_controls();
    controls.extend(
        minimax_m3_thinking_controls()
            .into_iter()
            .filter(|(control, _)| *control != "thinking_mode=disabled"),
    );
    let mut rows = Vec::new();
    for (control, control_body) in &controls {
        for (field, body, model_output) in minimax_m3_constrained_output_cases() {
            rows.push((
                format!("{field} + {control}"),
                minimax_m3_merge_body(body, control_body),
                model_output,
                (model_output, ""),
            ));
        }
    }
    // With no thinking control the constrained default disables
    // thinking, so a think block the grammar itself generates stays
    // verbatim in `content`, as under a template that renders the mode.
    let marker_grammar =
        serde_json::json!({"guided_regex": "<mm:think>[^<]+</mm:think>(Paris|London)"});
    let marker_output = "<mm:think>It's France.</mm:think>Paris";
    rows.push((
        "think markers in the grammar + no thinking control".to_string(),
        marker_grammar,
        marker_output,
        (marker_output, ""),
    ));
    assert_eq!(
        minimax_m3_mismatched_rows_on(
            MiniMaxM3Template::IgnoresThinkingMode,
            rows,
            MiniMaxM3StreamEnd::Stop
        )
        .await,
        Vec::<(String, (String, String))>::new(),
        "rows whose (content, reasoning_content) was not (model output, \"\")"
    );

    // The parser stays off, so the answer streams as it arrives.
    for (control, control_body) in minimax_m3_disabled_thinking_controls() {
        let body = minimax_m3_merge_body(
            serde_json::json!({"guided_regex": "Paris|London"}),
            &control_body,
        );
        let trip = minimax_m3_round_trip_on(
            MiniMaxM3Template::IgnoresThinkingMode,
            body,
            &["Par", "is"],
            MiniMaxM3StreamEnd::Stop,
        )
        .await;
        assert_eq!(
            minimax_m3_chunk_placement(&trip.chunks),
            vec![
                ("Par".to_string(), String::new(), false),
                ("is".to_string(), String::new(), false),
                (String::new(), String::new(), true),
            ],
            "guided_regex + {control}: placement per chunk"
        );
    }

    // A forced `tool_choice` grammar emits the call as JSON from token 0:
    // with thinking disabled (explicitly, or by the constrained default)
    // the parser stays off, so the call streams before the terminal chunk,
    // with nothing in `content` or `reasoning_content`.
    let mut forced_controls = minimax_m3_disabled_thinking_controls();
    forced_controls.push(("no thinking control", serde_json::json!({})));
    let mut mismatched = Vec::new();
    for (choice, tool_choice, model_output) in [
        (
            "tool_choice=required",
            serde_json::json!("required"),
            r#"[{"name":"get_weather","parameters":{"city":"Paris"}}]"#,
        ),
        (
            "tool_choice=named",
            serde_json::json!({"type": "function", "function": {"name": "get_weather"}}),
            r#"{"city":"Paris"}"#,
        ),
    ] {
        for (control, control_body) in &forced_controls {
            let body = minimax_m3_merge_body(
                serde_json::json!({
                    "tools": minimax_m3_weather_tools(),
                    "tool_choice": tool_choice.clone(),
                }),
                control_body,
            );
            for (chunking, chunks) in minimax_m3_backend_chunkings(model_output) {
                let trip = minimax_m3_round_trip_on(
                    MiniMaxM3Template::IgnoresThinkingMode,
                    body.clone(),
                    &chunks,
                    MiniMaxM3StreamEnd::Stop,
                )
                .await;
                let streamed = minimax_m3_streamed_text(&trip.chunks);
                let call_before_the_end = trip.chunks.iter().any(|chunk| {
                    chunk.inner.choices.first().is_some_and(|choice| {
                        choice.finish_reason.is_none()
                            && choice
                                .delta
                                .tool_calls
                                .as_ref()
                                .is_some_and(|calls| !calls.is_empty())
                    })
                });
                let empty = (String::new(), String::new());
                if streamed != empty
                    || trip.message != empty
                    || trip.tool_calls != ["get_weather"]
                    || !call_before_the_end
                {
                    mismatched.push((
                        format!("{choice} + {control} [{chunking}]"),
                        streamed,
                        trip.message,
                        trip.tool_calls,
                        call_before_the_end,
                    ));
                }
            }
        }
    }
    assert_eq!(
        mismatched,
        Vec::<(
            String,
            (String, String),
            (String, String),
            Vec<String>,
            bool
        )>::new(),
        "forced tool_choice rows: (row, streamed, aggregated, tool calls, call before the terminal chunk)"
    );
}

#[tokio::test]
async fn test_minimax_m3_disabled_thinking_skips_the_parser_when_the_prompt_closed_it() {
    // The parser version is process-global; run with the default (no DYN_PARSER_VERSION).
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::test_minimax_m3_disabled_thinking_skips_the_parser_when_the_prompt_closed_it"
        ),
        &[],
    ) {
        return;
    }
    // A template that renders `thinking_mode` closes reasoning with
    // `</mm:think>` for a thinking-disabled request, so the parser stays
    // off as before and the answer streams as it arrives. Where the
    // prompt left thinking open, the v1 parser holds marker-free text
    // until the end of the turn shows it was not reasoning; v2 streams
    // it as it arrives.
    let streams_as_it_arrives = vec![
        ("Hello".to_string(), String::new(), false),
        (" there".to_string(), String::new(), false),
        (String::new(), String::new(), true),
    ];
    let held_until_the_end = vec![
        (String::new(), String::new(), false),
        (String::new(), String::new(), false),
        ("Hello there".to_string(), String::new(), true),
    ];
    for (control, control_body) in minimax_m3_disabled_thinking_controls() {
        for (form, form_body) in minimax_m3_free_text_forms() {
            let body = minimax_m3_merge_body(form_body, &control_body);
            for (template, expected) in [
                (
                    MiniMaxM3Template::RendersThinkingMode,
                    &streams_as_it_arrives,
                ),
                (
                    MiniMaxM3Template::IgnoresThinkingMode,
                    if minimax_m3_uses_unified_parser() {
                        &streams_as_it_arrives
                    } else {
                        &held_until_the_end
                    },
                ),
            ] {
                let trip = minimax_m3_round_trip_on(
                    template,
                    body.clone(),
                    &["Hello", " there"],
                    MiniMaxM3StreamEnd::Stop,
                )
                .await;
                assert_eq!(
                    &minimax_m3_chunk_placement(&trip.chunks),
                    expected,
                    "{form} + {control}, {template:?}: placement per chunk"
                );
                assert_eq!(
                    trip.message,
                    ("Hello there".to_string(), String::new()),
                    "{form} + {control}, {template:?}"
                );
            }
        }
    }
}

/// A minimal MiniMax M3-shaped chat template whose generation prompt ends
/// as [`minimax_m3_generation_prompt_tail`] says for `template`.
fn minimax_m3_style_template(template: MiniMaxM3Template) -> String {
    let thinking_prefix = match template {
        MiniMaxM3Template::RendersThinkingMode => {
            "{%- if thinking_mode is defined and thinking_mode == 'disabled' -%}{{- '</mm:think>' -}}\
             {%- elif thinking_mode is defined and thinking_mode == 'enabled' -%}{{- '<mm:think>' -}}{%- endif -%}"
        }
        MiniMaxM3Template::IgnoresThinkingMode => "",
        MiniMaxM3Template::AlwaysOpensReasoning => "{{- '<mm:think>' -}}",
    };
    format!(
        "{{%- for message in messages -%}}{{{{- ']~b]' ~ ('ai' if message.role == 'assistant' else message.role) ~ '\\n' ~ message.content ~ '[e~[\\n' -}}}}{{%- endfor -%}}\
         {{%- if add_generation_prompt -%}}{{{{- ']~b]ai\\n' -}}}}{thinking_prefix}{{%- endif -%}}"
    )
}

/// A preprocessor whose card renders [`minimax_m3_style_template`] with
/// `parser` as both its reasoning and tool-call parser.
fn minimax_m3_style_template_preprocessor(
    template: MiniMaxM3Template,
    parser: &str,
) -> OpenAIPreprocessor {
    let mut card = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    card.runtime_config.reasoning_parser = Some(parser.to_string());
    card.runtime_config.tool_call_parser = Some(parser.to_string());
    let mut preprocessor = Arc::try_unwrap(OpenAIPreprocessor::new(card).unwrap())
        .unwrap_or_else(|_| panic!("test preprocessor unexpectedly shared"));
    preprocessor.formatter = test_prompt_formatter(&minimax_m3_style_template(template));
    preprocessor
}

#[tokio::test]
async fn test_minimax_m3_explicit_guidance_defers_grammar_only_for_prompt_opened_reasoning() {
    for parser in [Some("minimax_m3"), Some("minimax-m3"), None] {
        for (template, generation_prompt) in [
            (MiniMaxM3Template::RendersThinkingMode, true),
            (MiniMaxM3Template::RendersThinkingMode, false),
            (MiniMaxM3Template::IgnoresThinkingMode, true),
            (MiniMaxM3Template::AlwaysOpensReasoning, true),
        ] {
            let mut preprocessor =
                minimax_m3_style_template_preprocessor(template, parser.unwrap_or("minimax_m3"));
            preprocessor.runtime_config.reasoning_parser = parser.map(str::to_string);
            for mode in ["enabled", "disabled", "adaptive"] {
                for (field, guidance, _) in minimax_m3_explicit_guided_cases() {
                    let mut request = minimax_m3_request(minimax_m3_merge_body(
                        guidance,
                        &serde_json::json!({
                            "chat_template_kwargs": {"thinking_mode": mode},
                            "add_generation_prompt": generation_prompt,
                        }),
                    ));
                    minimax_m3_normalize_thinking(&preprocessor, &mut request);
                    let prompt = preprocessor.apply_template(&request).unwrap().unwrap();
                    let (prepared, _, prefill) = preprocessor
                        .preprocess_request(&request, None)
                        .await
                        .unwrap();
                    let expected_open = generation_prompt
                        && match template {
                            MiniMaxM3Template::RendersThinkingMode => mode == "enabled",
                            MiniMaxM3Template::IgnoresThinkingMode => false,
                            MiniMaxM3Template::AlwaysOpensReasoning => true,
                        };
                    let expected = parser.is_some() && expected_open;
                    assert_eq!(
                        prepared.require_reasoning, expected,
                        "{field} {parser:?} {template:?} {mode} generation_prompt={generation_prompt}"
                    );
                    assert_eq!(
                        prompt.as_str().trim_end().ends_with("<mm:think>"),
                        expected_open
                    );
                    assert_eq!(prefill.legacy, expected_open);
                    if expected {
                        assert_eq!(
                            prepared.extra_args.as_ref().unwrap()["reasoning_ended"],
                            false
                        );
                    }
                }
            }
        }
    }
    let preprocessor = minimax_m3_style_template_preprocessor(
        MiniMaxM3Template::RendersThinkingMode,
        "minimax_m3",
    );
    let mut request = minimax_m3_request(
        serde_json::json!({"chat_template_kwargs": {"thinking_mode": "enabled"}}),
    );
    minimax_m3_normalize_thinking(&preprocessor, &mut request);
    let (prepared, _, _) = preprocessor
        .preprocess_request(&request, None)
        .await
        .unwrap();
    assert!(
        !prepared.require_reasoning,
        "unconstrained generation needs no grammar gate"
    );
}

#[tokio::test]
async fn test_minimax_m3_reasoning_closed_by_prompt_reads_the_rendered_prompt() {
    // `reasoning_closed_by_prompt` comes from the prompt the template
    // actually rendered, which is also the tail the round-trip helpers
    // above use for each template.
    for template in [
        MiniMaxM3Template::RendersThinkingMode,
        MiniMaxM3Template::IgnoresThinkingMode,
    ] {
        let preprocessor = minimax_m3_style_template_preprocessor(template, "minimax_m3");
        for (control, control_body) in minimax_m3_disabled_thinking_controls() {
            for (form, form_body) in minimax_m3_free_text_forms() {
                let desc = format!("{template:?}, {form} + {control}");
                let mut request =
                    minimax_m3_request(minimax_m3_merge_body(form_body, &control_body));
                minimax_m3_normalize_thinking(&preprocessor, &mut request);
                assert!(
                    OpenAIPreprocessor::is_reasoning_disabled_by_request(
                        Some("minimax_m3"),
                        request.chat_template_args.as_ref(),
                    ),
                    "{desc}: the request must disable thinking"
                );
                let prompt = preprocessor.apply_template(&request).unwrap().unwrap();
                assert_eq!(
                    prompt.as_str(),
                    format!(
                        "]~b]user\nhi[e~[\n{}",
                        minimax_m3_generation_prompt_tail(
                            template,
                            request.chat_template_args.as_ref()
                        )
                    ),
                    "{desc}: rendered prompt"
                );
                let (_, _, prefill) = preprocessor
                    .preprocess_request(&request, None)
                    .await
                    .unwrap();
                assert_eq!(
                    prefill.reasoning_closed_by_prompt,
                    Some(template == MiniMaxM3Template::RendersThinkingMode),
                    "{desc}"
                );
            }
        }

        // Without a generation prompt the tail says nothing about
        // thinking, so the request decides: a continued final message ends
        // inside the assistant's text, and `add_generation_prompt: false`
        // ends after the last turn.
        for (label, body, rendered) in [
            (
                "continued final message",
                serde_json::json!({
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "Hello"}
                    ],
                    "continue_final_message": true,
                    "add_generation_prompt": false,
                }),
                "]~b]user\nhi[e~[\n]~b]ai\nHello",
            ),
            (
                "add_generation_prompt=false",
                serde_json::json!({"add_generation_prompt": false}),
                "]~b]user\nhi[e~[\n",
            ),
        ] {
            let mut body = body;
            body["chat_template_kwargs"] = serde_json::json!({"thinking_mode": "disabled"});
            let mut request = minimax_m3_request(body);
            minimax_m3_normalize_thinking(&preprocessor, &mut request);
            let prompt = preprocessor.apply_template(&request).unwrap().unwrap();
            assert_eq!(prompt.as_str(), rendered, "{template:?}: {label}");
            let (_, _, prefill) = preprocessor
                .preprocess_request(&request, None)
                .await
                .unwrap();
            assert_eq!(
                prefill.reasoning_closed_by_prompt, None,
                "{template:?}: {label}"
            );
        }
    }

    // Trailing whitespace after `</mm:think>` still closes reasoning, under
    // either M3 parser name.
    for parser in ["minimax_m3", "minimax-m3"] {
        for (tail, closed) in [
            ("]~b]ai\n</mm:think>\n\n", true),
            ("]~b]ai\n</mm:think> ", true),
            ("]~b]ai\n<mm:think>\n", false),
            ("]~b]ai\n", false),
        ] {
            let prefill = OpenAIPreprocessor::prompt_reasoning_prefill_for_parsers(
                Some(parser),
                Some(parser),
                Some(tail),
            );
            assert_eq!(
                prefill.reasoning_closed_by_prompt,
                Some(closed),
                "{parser}: {tail:?}"
            );
        }
    }

    // Other reasoning parsers never read it.
    let preprocessor =
        minimax_m3_style_template_preprocessor(MiniMaxM3Template::RendersThinkingMode, "qwen3");
    let request = minimax_m3_request(
        serde_json::json!({"chat_template_kwargs": {"thinking_mode": "disabled"}}),
    );
    let (_, _, prefill) = preprocessor
        .preprocess_request(&request, None)
        .await
        .unwrap();
    assert_eq!(prefill.reasoning_closed_by_prompt, None);
}

/// PRE.2 — Per-request reasoning gate. See `lib/frontend/preprocessor/PREPROCESSOR_CASES.md`.
#[test]
fn test_is_reasoning_disabled_by_request() {
    let thinking_true = {
        let mut m = std::collections::HashMap::new();
        m.insert("thinking".to_string(), serde_json::Value::Bool(true));
        m
    };
    let thinking_false = {
        let mut m = std::collections::HashMap::new();
        m.insert("thinking".to_string(), serde_json::Value::Bool(false));
        m
    };
    let enable_thinking_true = {
        let mut m = std::collections::HashMap::new();
        m.insert("enable_thinking".to_string(), serde_json::Value::Bool(true));
        m
    };
    let enable_thinking_false = {
        let mut m = std::collections::HashMap::new();
        m.insert(
            "enable_thinking".to_string(),
            serde_json::Value::Bool(false),
        );
        m
    };
    let force_nonempty_content_true = {
        let mut m = std::collections::HashMap::new();
        m.insert(
            "force_nonempty_content".to_string(),
            serde_json::Value::Bool(true),
        );
        m
    };
    let thinking_mode_chat = {
        let mut m = std::collections::HashMap::new();
        m.insert(
            "thinking_mode".to_string(),
            serde_json::Value::String("chat".to_string()),
        );
        m
    };
    let thinking_mode_thinking = {
        let mut m = std::collections::HashMap::new();
        m.insert(
            "thinking_mode".to_string(),
            serde_json::Value::String("thinking".to_string()),
        );
        m
    };
    let thinking_mode_disabled = {
        let mut m = std::collections::HashMap::new();
        m.insert(
            "thinking_mode".to_string(),
            serde_json::Value::String("disabled".to_string()),
        );
        m
    };
    let reasoning_effort_none = {
        let mut m = std::collections::HashMap::new();
        m.insert(
            "reasoning_effort".to_string(),
            serde_json::Value::String("none".to_string()),
        );
        m
    };
    let reasoning_effort_high = {
        let mut m = std::collections::HashMap::new();
        m.insert(
            "reasoning_effort".to_string(),
            serde_json::Value::String("high".to_string()),
        );
        m
    };
    let empty_args = std::collections::HashMap::new();

    // (parser, args, expected_disabled, description)
    let cases = [
        (
            Some("kimi_k25"),
            Some(&thinking_false),
            true,
            "kimi_k25 + thinking=false → disabled",
        ),
        (
            Some("kimi_k25"),
            Some(&thinking_true),
            false,
            "kimi_k25 + thinking=true → enabled",
        ),
        (
            Some("kimi_k25"),
            None,
            false,
            "kimi_k25 + no args → enabled",
        ),
        (
            Some("kimi_k25"),
            Some(&empty_args),
            false,
            "kimi_k25 + empty args → enabled",
        ),
        (
            Some("kimi_k3"),
            Some(&thinking_false),
            true,
            "kimi_k3 + thinking=false → disabled",
        ),
        (
            Some("kimi-k3"),
            Some(&thinking_true),
            false,
            "kimi-k3 + thinking=true → enabled",
        ),
        // deepseek_r1 uses "thinking" bool or "thinking_mode" string
        (
            Some("deepseek_r1"),
            Some(&thinking_false),
            true,
            "deepseek_r1 + thinking=false → disabled",
        ),
        (
            Some("deepseek_r1"),
            Some(&thinking_true),
            false,
            "deepseek_r1 + thinking=true → enabled",
        ),
        (
            Some("deepseek_r1"),
            Some(&thinking_mode_chat),
            true,
            "deepseek_r1 + thinking_mode=chat → disabled",
        ),
        (
            Some("deepseek_r1"),
            Some(&thinking_mode_thinking),
            false,
            "deepseek_r1 + thinking_mode=thinking → enabled",
        ),
        (
            Some("deepseek_r1"),
            None,
            false,
            "deepseek_r1 + no args → enabled",
        ),
        (
            Some("deepseek_r1"),
            Some(&empty_args),
            false,
            "deepseek_r1 + empty args → enabled",
        ),
        (
            Some("deepseek_v3"),
            None,
            true,
            "deepseek_v3 + no args → disabled",
        ),
        (
            Some("deepseek_v3"),
            Some(&thinking_true),
            false,
            "deepseek_v3 + thinking=true → enabled",
        ),
        (
            Some("deepseek_v3_1"),
            Some(&enable_thinking_true),
            false,
            "deepseek_v3_1 + enable_thinking=true → enabled",
        ),
        (
            Some("deepseek_v3_2"),
            None,
            false,
            "deepseek_v3_2 + no args → enabled",
        ),
        (
            Some("deepseek_v3_2"),
            Some(&thinking_false),
            true,
            "deepseek_v3_2 + thinking=false → disabled",
        ),
        (
            Some("minimax_m2"),
            Some(&thinking_false),
            true,
            "minimax_m2 + thinking=false → disabled",
        ),
        (
            Some("minimax_m2"),
            Some(&thinking_true),
            false,
            "minimax_m2 + thinking=true → enabled",
        ),
        (
            Some("minimax_m2"),
            None,
            false,
            "minimax_m2 + no args → enabled",
        ),
        (
            Some("basic"),
            Some(&thinking_false),
            false,
            "basic → never disabled",
        ),
        (
            None,
            Some(&thinking_false),
            false,
            "no parser → never disabled",
        ),
        // nemotron_nano uses "enable_thinking" key
        (
            Some("nemotron_nano"),
            Some(&enable_thinking_false),
            true,
            "nemotron_nano + enable_thinking=false → disabled",
        ),
        (
            Some("nemotron_nano"),
            Some(&enable_thinking_true),
            false,
            "nemotron_nano + enable_thinking=true → enabled",
        ),
        (
            Some("nemotron_nano"),
            None,
            false,
            "nemotron_nano + no args → enabled",
        ),
        (
            Some("nemotron_nano"),
            Some(&empty_args),
            false,
            "nemotron_nano + empty args → enabled",
        ),
        (
            Some("nemotron3"),
            Some(&force_nonempty_content_true),
            false,
            "nemotron3 + force_nonempty_content=true → NOT disabled (parser stays on)",
        ),
        (
            Some("nemotron_v3"),
            Some(&enable_thinking_false),
            true,
            "nemotron_v3 + enable_thinking=false → disabled",
        ),
        (
            Some("nemotron_v3"),
            Some(&force_nonempty_content_true),
            false,
            "nemotron_v3 + force_nonempty_content=true → NOT disabled (parser stays on)",
        ),
        // deepseek_v4 — same convention as deepseek_r1; verify all three aliases
        // (deepseek_v4 / deepseek-v4 / deepseekv4) plus both signal keys.
        (
            Some("deepseek_v4"),
            Some(&thinking_false),
            true,
            "deepseek_v4 + thinking=false → disabled",
        ),
        (
            Some("deepseek_v4"),
            Some(&thinking_true),
            false,
            "deepseek_v4 + thinking=true → enabled",
        ),
        (
            Some("deepseek_v4"),
            Some(&thinking_mode_chat),
            true,
            "deepseek_v4 + thinking_mode=chat → disabled",
        ),
        (
            Some("deepseek_v4"),
            Some(&thinking_mode_thinking),
            false,
            "deepseek_v4 + thinking_mode=thinking → enabled",
        ),
        (
            Some("deepseek_v4"),
            None,
            false,
            "deepseek_v4 + no args → enabled",
        ),
        (
            Some("deepseek-v4"),
            Some(&thinking_false),
            true,
            "deepseek-v4 (hyphen alias) + thinking=false → disabled",
        ),
        (
            Some("deepseekv4"),
            Some(&thinking_mode_chat),
            true,
            "deepseekv4 (joined alias) + thinking_mode=chat → disabled",
        ),
        (
            Some("deepseek_v4"),
            Some(&enable_thinking_false),
            true,
            "deepseek_v4 + enable_thinking=false → disabled (vLLM alias)",
        ),
        (
            Some("deepseek_v4"),
            Some(&enable_thinking_true),
            false,
            "deepseek_v4 + enable_thinking=true → enabled (vLLM alias)",
        ),
        (
            Some("gemma4"),
            Some(&enable_thinking_false),
            true,
            "gemma4 + enable_thinking=false → disabled",
        ),
        (
            Some("gemma4"),
            Some(&enable_thinking_true),
            false,
            "gemma4 + enable_thinking=true → enabled",
        ),
        (
            Some("gemma4"),
            None,
            true,
            "gemma4 + no args → disabled (reasoning is opt-in)",
        ),
        (
            Some("gemma-4"),
            Some(&enable_thinking_false),
            true,
            "gemma-4 (hyphen alias) + enable_thinking=false → disabled",
        ),
        (
            Some("gemma-4"),
            None,
            true,
            "gemma-4 (hyphen alias) + no args → disabled (reasoning is opt-in)",
        ),
        (Some("mistral"), None, true, "mistral + no args → disabled"),
        (
            Some("mistral"),
            Some(&reasoning_effort_none),
            true,
            "mistral + reasoning_effort=none → disabled",
        ),
        (
            Some("mistral"),
            Some(&reasoning_effort_high),
            false,
            "mistral + reasoning_effort=high → enabled",
        ),
        (
            Some("minimax_m3"),
            Some(&thinking_mode_disabled),
            true,
            "minimax_m3 + thinking_mode=disabled → disabled",
        ),
        (
            Some("minimax-m3"),
            Some(&thinking_mode_disabled),
            true,
            "minimax-m3 + thinking_mode=disabled → disabled",
        ),
        (
            Some("minimax_m3"),
            Some(&thinking_mode_thinking),
            false,
            "minimax_m3 + thinking_mode=thinking → enabled",
        ),
        (
            Some("minimax_m3"),
            None,
            false,
            "minimax_m3 + no args → enabled",
        ),
    ];

    // The disable decision no longer depends on streaming — `enable_thinking`
    // and the per-family signals decide it identically for both paths.
    for (parser, args, expected, desc) in cases {
        assert_eq!(
            OpenAIPreprocessor::is_reasoning_disabled_by_request(parser, args),
            expected,
            "FAILED: {desc}",
        );
    }

    // force_nonempty_content=true does NOT disable reasoning parsing for
    // either path: the parser stays on so reasoning is split from the answer
    // (no leak). Non-streaming additionally moves reasoning into content when
    // no content was generated (the aggregator); streaming skips that move.
    assert!(
        !OpenAIPreprocessor::is_reasoning_disabled_by_request(
            Some("nemotron3"),
            Some(&force_nonempty_content_true),
        ),
        "nemotron3 + force_nonempty_content=true → NOT disabled",
    );
    assert!(
        !OpenAIPreprocessor::is_reasoning_disabled_by_request(
            Some("nemotron_v3"),
            Some(&force_nonempty_content_true),
        ),
        "nemotron_v3 + force_nonempty_content=true → NOT disabled",
    );
    // enable_thinking=false disables entirely (user turned thinking off).
    assert!(
        OpenAIPreprocessor::is_reasoning_disabled_by_request(
            Some("nemotron3"),
            Some(&enable_thinking_false),
        ),
        "nemotron3 + enable_thinking=false → disabled",
    );

    // The force_nonempty_content=true → NOT disabled behavior is what lets a
    // reasoning-only non-streaming turn surface reasoning as content; verify
    // the aggregator half in test_move_reasoning_to_content_when_empty.
}

#[test]
fn muse_force_nonempty_stream_reports_that_it_can_defer_all_output() {
    let mut args = std::collections::HashMap::new();
    args.insert(
        "force_nonempty_content".to_string(),
        serde_json::Value::Bool(true),
    );

    assert!(OpenAIPreprocessor::stream_can_defer_all_output(
        None,
        Some("muse_glimmer"),
        Some(&args),
    ));
}

#[test]
fn gemma4_paired_parsers_force_nonempty_stream_can_defer_with_thinking_off() {
    let mut args = std::collections::HashMap::new();
    args.insert(
        "force_nonempty_content".to_string(),
        serde_json::Value::Bool(true),
    );

    // Thinking off (unset) keeps unified reasoning parsing on with the Gemma 4 tool parser.
    assert!(OpenAIPreprocessor::stream_can_defer_all_output(
        Some("gemma4"),
        Some("gemma4"),
        Some(&args),
    ));
    // Without it, thinking off disables reasoning, so nothing is deferred.
    assert!(!OpenAIPreprocessor::stream_can_defer_all_output(
        None,
        Some("gemma4"),
        Some(&args),
    ));
}

#[test]
fn minimax_m3_disabled_thinking_force_nonempty_stream_can_defer_all_output() {
    let args = |pairs: &[(&str, serde_json::Value)]| {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect::<std::collections::HashMap<_, _>>()
    };
    let force = ("force_nonempty_content", serde_json::Value::Bool(true));
    let disabled = ("thinking_mode", serde_json::json!("disabled"));

    // The HTTP layer has no rendered prompt, and a template that ignores
    // `thinking_mode` keeps the M3 parser on, so disabled still defers.
    for parser in ["minimax_m3", "minimax-m3"] {
        for template_args in [
            args(&[force.clone(), disabled.clone()]),
            args(std::slice::from_ref(&force)),
            args(&[
                force.clone(),
                ("thinking_mode", serde_json::json!("adaptive")),
            ]),
        ] {
            assert!(
                OpenAIPreprocessor::stream_can_defer_all_output(
                    None,
                    Some(parser),
                    Some(&template_args),
                ),
                "{parser} {template_args:?}",
            );
        }
        // Without force_nonempty_content nothing is held back.
        assert!(!OpenAIPreprocessor::stream_can_defer_all_output(
            None,
            Some(parser),
            Some(&args(std::slice::from_ref(&disabled))),
        ));
    }

    // Other parsers still trust the request-only gate.
    assert!(!OpenAIPreprocessor::stream_can_defer_all_output(
        None,
        Some("kimi_k25"),
        Some(&args(&[
            force.clone(),
            ("enable_thinking", serde_json::Value::Bool(false)),
        ])),
    ));
}

#[test]
fn gemma4_paired_parsers_legacy_route_defers_nothing_with_thinking_off() {
    if crate::test_utils::run_isolated(
        concat!(
            module_path!(),
            "::gemma4_paired_parsers_legacy_route_defers_nothing_with_thinking_off"
        ),
        &[(env_llm::DYN_PARSER_VERSION, "1")],
    ) {
        return;
    }
    let mut args = std::collections::HashMap::new();
    args.insert(
        "force_nonempty_content".to_string(),
        serde_json::Value::Bool(true),
    );
    // The legacy route only strips a leading empty channel, so nothing is deferred.
    assert!(!OpenAIPreprocessor::stream_can_defer_all_output(
        Some("gemma4"),
        Some("gemma4"),
        Some(&args),
    ));
}

/// Different query strings must produce different hashes. `?v=1` and
/// `?v=2` may look like cache-busters, but they could equally be a
/// content selector ("version 2 of the image"). The URL alone doesn't
/// tell us which, so we keep the hash URL-identical and let the URL be
/// the identity. For signed-URL workloads where rotation actually
/// hides a stable object, `--frontend-decoding` hashes the decoded
/// bytes instead.
#[cfg(feature = "mm-routing")]
#[test]
fn hash_image_url_distinguishes_query_strings() {
    let base = "https://cdn.example.com/img.jpg";
    let v1 = OpenAIPreprocessor::hash_image_url(&format!("{base}?v=1"));
    let v2 = OpenAIPreprocessor::hash_image_url(&format!("{base}?v=2"));
    let no_q = OpenAIPreprocessor::hash_image_url(base);
    assert_ne!(v1, v2, "different query values must hash differently");
    assert_ne!(v1, no_q, "presence of a query string must change the hash");
}

#[cfg(feature = "mm-routing")]
#[test]
fn image_dim_cache_preserves_terminal_policy_classification() {
    let terminal = ImageDimFetchFailure::from_error(invalid_argument_error(
        "media destination rejected by SSRF policy",
    ));
    let terminal = terminal.to_error();
    assert!(crate::media::is_policy_rejection(&terminal));

    let recoverable =
        ImageDimFetchFailure::from_error(anyhow::anyhow!("image header was truncated"));
    let recoverable = recoverable.to_error();
    assert!(!crate::media::is_policy_rejection(&recoverable));
}

/// The gather loop applies the workers' data: URL cap on the path that
/// passes URLs through to the backend, where no worker check runs first.
#[tokio::test]
async fn gather_rejects_data_url_over_the_size_cap() {
    let mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    let preprocessor = OpenAIPreprocessor::new(mdc).unwrap();
    assert!(preprocessor.media_loader.is_none());

    let request_with_data_url = |size: usize| -> NvCreateChatCompletionRequest {
        let prefix = "data:audio/wav;base64,";
        let url = format!("{prefix}{}", "A".repeat(size - prefix.len()));
        serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [{
                "role": "user",
                "content": [{"type": "audio_url", "audio_url": {"url": url}}]
            }]
        }))
        .unwrap()
    };

    temp_env::async_with_vars([("DYN_MM_MAX_DATA_URL_MB", Some("1"))], async {
        let limit = 1024 * 1024;
        let mut builder = PreprocessedRequest::builder();
        preprocessor
            .gather_multi_modal_data(&request_with_data_url(limit), &mut builder, None, &[])
            .await
            .expect("a data: URL at the cap is accepted");

        let mut builder = PreprocessedRequest::builder();
        let error = preprocessor
            .gather_multi_modal_data(&request_with_data_url(limit + 1), &mut builder, None, &[])
            .await
            .expect_err("a data: URL over the cap is rejected");
        let dynamo_error = error
            .downcast_ref::<DynamoError>()
            .expect("error should preserve the DynamoError type");
        assert_eq!(dynamo_error.error_type(), ErrorType::InvalidArgument);
        assert!(
            dynamo_error
                .message()
                .contains("audio_url data: URL is 1048577 bytes, exceeds the 1048576-byte limit"),
            "{}",
            dynamo_error.message()
        );
        assert!(
            dynamo_error.message().contains(
                "To raise the limit, set DYN_MM_MAX_DATA_URL_MB (in megabytes) on both \
                 the frontend and the workers."
            ),
            "{}",
            dynamo_error.message()
        );
        // The 400 body carries the same text.
        assert_eq!(dynamo_error.public_message(), Some(dynamo_error.message()));
    })
    .await;
}

/// A blocked destination on the URL-passthrough path must fail the whole
/// request. The IP literal is refused before DNS, so no socket is opened.
#[cfg(feature = "mm-routing")]
#[tokio::test]
async fn url_passthrough_policy_rejection_is_terminal() {
    // The probe's fetcher is built from the environment. The opt-in allows
    // this destination, so there would be nothing to assert.
    if std::env::var("DYN_MM_ALLOW_INTERNAL").as_deref() == Ok("1") {
        return;
    }

    let mdc = ModelDeploymentCard::load_from_disk(
        "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
        None,
    )
    .unwrap();
    let preprocessor = OpenAIPreprocessor::new(mdc).unwrap();
    assert!(preprocessor.media_loader.is_none());

    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{
            "role": "user",
            "content": [{
                "type": "image_url",
                "image_url": {
                    "url": "https://169.254.169.254/latest/meta-data/private-image.png"
                }
            }]
        }]
    }))
    .unwrap();
    let mut builder = PreprocessedRequest::builder();

    let error = preprocessor
        .gather_multi_modal_data(&request, &mut builder, None, &[])
        .await
        .expect_err("URL-passthrough must stop at the policy rejection");

    assert!(crate::media::is_policy_rejection(&error));
}

/// Object-store and file URLs are backend-owned passthrough schemes, so a
/// failed dimension probe must remain recoverable rather than become 4xx.
#[cfg(feature = "mm-routing")]
#[tokio::test]
async fn dim_fetch_declines_passthrough_schemes_without_rejecting_them() {
    for url in [
        "s3://bucket/private-image.png",
        "gs://bucket/private-image.png",
        "file:///tmp/private-image.png",
    ] {
        let error = OpenAIPreprocessor::fetch_image_dims_uncached(
            url,
            RoutingImageDimensionPolicy::Encoded,
        )
        .await
        .expect_err("a non-fetchable scheme cannot yield dimensions");
        assert!(
            !crate::media::is_policy_rejection(&error),
            "{url} must be a skippable dim-fetch failure, not a terminal 4xx: {error:#}"
        );
    }
}

#[cfg(feature = "mm-routing")]
#[test]
fn exif_dimension_policy_is_limited_to_kimi_k3_vllm_url_passthrough() {
    use dynamo_model_card::local_model::runtime_config::{
        ModelRuntimeConfig, SGLANG_GENERATE_CAPABILITY, VLLM_INFERENCE_V1_GENERATE_CAPABILITY,
    };

    let kimi_k3 = Some(RoutingImagePromptLayout::KimiK3 {
        media_begin: 1,
        media_content: 2,
        media_end: 3,
    });
    let mut runtime_config = ModelRuntimeConfig::default();
    assert_eq!(
        routing_image_dimension_policy(&runtime_config, false, kimi_k3),
        RoutingImageDimensionPolicy::Encoded
    );

    let mut sglang_config = ModelRuntimeConfig::default();
    sglang_config
        .set_engine_specific(SGLANG_GENERATE_CAPABILITY, true)
        .unwrap();
    assert_eq!(
        routing_image_dimension_policy(&sglang_config, false, kimi_k3),
        RoutingImageDimensionPolicy::Encoded
    );

    runtime_config
        .set_engine_specific(VLLM_INFERENCE_V1_GENERATE_CAPABILITY, true)
        .unwrap();
    assert_eq!(
        routing_image_dimension_policy(&runtime_config, false, kimi_k3),
        RoutingImageDimensionPolicy::ExifTransposed
    );
    assert_eq!(
        routing_image_dimension_policy(&runtime_config, true, kimi_k3),
        RoutingImageDimensionPolicy::Encoded
    );
    assert_eq!(
        routing_image_dimension_policy(
            &runtime_config,
            false,
            Some(RoutingImagePromptLayout::RepeatedPad),
        ),
        RoutingImageDimensionPolicy::Encoded
    );
}

#[cfg(all(feature = "mm-routing", feature = "media-ffmpeg"))]
#[test]
fn dual_qwen_video_contracts_disable_exact_routing() {
    let mut runtime_config = ModelRuntimeConfig::default();
    runtime_config
        .set_engine_specific(
            VLLM_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
            serde_json::json!({
                "placeholder_target": "bare_video_token",
                "resize_mode": "legacy_ceil"
            }),
        )
        .unwrap();
    runtime_config
        .set_engine_specific(
            SGLANG_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
            serde_json::json!({
                "placeholder_target": "bare_video_token",
                "resize_mode": "legacy_ceil",
                "runless_boundary_hash": "tokens_only",
                "sglang_preprocess": {
                    "image_factor": 28,
                    "video_min_pixels": 100352,
                    "video_max_pixels": 602112,
                    "video_total_pixels": 90316800,
                    "frame_factor": 2,
                    "fps": 2.0,
                    "min_frames": 4,
                    "max_frames": 768
                }
            }),
        )
        .unwrap();

    let error = resolve_qwen_video_processor_contract(&runtime_config).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("multiple Qwen video processor contracts")
    );
}

#[cfg(feature = "mm-routing")]
#[test]
fn exif_transposed_dimensions_match_vllm_image_loading() {
    use image::{ExtendedColorType, ImageEncoder, codecs::jpeg::JpegEncoder};

    // Little-endian TIFF with one orientation entry set to 6 (rotate 90°).
    let exif = vec![
        b'I', b'I', 42, 0, 8, 0, 0, 0, 1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
    ];
    let mut jpeg = Vec::new();
    let mut encoder = JpegEncoder::new(&mut jpeg);
    encoder.set_exif_metadata(exif).unwrap();
    encoder
        .encode(&[255, 0, 0, 0, 255, 0], 2, 1, ExtendedColorType::Rgb8)
        .unwrap();

    assert_eq!(
        OpenAIPreprocessor::dimensions_from_image_bytes(
            &jpeg,
            RoutingImageDimensionPolicy::Encoded,
        )
        .unwrap(),
        (2, 1)
    );
    assert_eq!(
        OpenAIPreprocessor::dimensions_from_image_bytes(
            &jpeg,
            RoutingImageDimensionPolicy::ExifTransposed,
        )
        .unwrap(),
        (1, 2)
    );
}

/// Rotating S3 / GCS / Azure SAS signatures change the URL and
/// therefore the hash. This is a known limitation of URL-passthrough
/// routing for signed-URL workloads — `--frontend-decoding` is the
/// recommended mode there because it hashes the decoded image bytes
/// regardless of how the URL was signed.
#[cfg(feature = "mm-routing")]
#[test]
fn hash_image_url_distinguishes_rotating_signatures() {
    let base = "https://bucket.s3.amazonaws.com/img.jpg";
    let a = OpenAIPreprocessor::hash_image_url(&format!(
        "{base}?X-Amz-Signature=AAA&X-Amz-Date=20260101T000000Z&X-Amz-Expires=600"
    ));
    let b = OpenAIPreprocessor::hash_image_url(&format!(
        "{base}?X-Amz-Signature=BBB&X-Amz-Date=20260101T010000Z&X-Amz-Expires=900"
    ));
    assert_ne!(
        a, b,
        "rotating presign params produce a different URL and must hash differently"
    );
}

/// Identical URLs must hash to the same value (the basic identity
/// guarantee that makes URL-passthrough routing useful at all).
#[cfg(feature = "mm-routing")]
#[test]
fn hash_image_url_is_deterministic_for_identical_urls() {
    let url = "https://cdn.example.com/img.jpg?width=256";
    assert_eq!(
        OpenAIPreprocessor::hash_image_url(url),
        OpenAIPreprocessor::hash_image_url(url),
    );
}

/// data: URIs hash the entire URI string. Same payload → same hash;
/// different payload → different hash.
#[cfg(feature = "mm-routing")]
#[test]
fn hash_image_url_data_uri_content_addressed() {
    let same = "data:image/png;base64,AAAA";
    let other = "data:image/png;base64,BBBB";
    assert_eq!(
        OpenAIPreprocessor::hash_image_url(same),
        OpenAIPreprocessor::hash_image_url(same)
    );
    assert_ne!(
        OpenAIPreprocessor::hash_image_url(same),
        OpenAIPreprocessor::hash_image_url(other),
        "different data URI payloads must hash differently"
    );
}

/// Non-HTTP / non-data schemes (s3://, gs://, file://) hash as-is.
#[cfg(feature = "mm-routing")]
#[test]
fn hash_image_url_other_schemes_passthrough() {
    let s3a = OpenAIPreprocessor::hash_image_url("s3://bucket/key?v=1");
    let s3b = OpenAIPreprocessor::hash_image_url("s3://bucket/key?v=2");
    assert_ne!(
        s3a, s3b,
        "s3:// query params identify objects and must not collide"
    );
}

#[cfg(feature = "mm-routing")]
#[test]
fn tracked_video_boundary_uses_native_metadata_only_when_needed() {
    use dynamo_kv_hashing::multimodal::pad_value_for_mm_hash;

    let video_token_id = 100;
    let mm_hash = 41;
    let video_pad = pad_value_for_mm_hash(mm_hash);
    let replacement = TrackedMmRoutingReplacement {
        mm_hash,
        target_tokens: vec![9],
        worker_tokens: vec![3, 4, 5, 6, video_token_id, video_token_id],
        routing_tokens: vec![3, 4, 5, 6, video_pad, video_pad],
    };

    let (tokens, prompt_len, infos) = apply_tracked_mm_replacements(
        None,
        &[replacement],
        &[1, 9, 2],
        4,
        Some(99),
        Some(video_token_id),
        mm_routing::KvEventMmIdentity::MmMetadata,
    )
    .unwrap();

    assert_eq!(prompt_len, 8);
    assert_eq!(&tokens[..4], &[1, 3, 4, 5]);
    assert_eq!(&tokens[4..], &[6, video_pad, video_pad, 2]);
    assert_eq!(infos[0].as_ref().unwrap().mm_objects[0].mm_hash, mm_hash);
    assert!(infos[1].is_none());
}

#[cfg(feature = "mm-routing")]
#[test]
fn tracked_video_boundary_matches_token_only_worker_contract() {
    use dynamo_kv_hashing::multimodal::pad_value_for_mm_hash;

    let video_token_id = 100;
    let mm_hash = 41;
    let video_pad = pad_value_for_mm_hash(mm_hash);
    let replacement = TrackedMmRoutingReplacement {
        mm_hash,
        target_tokens: vec![9],
        worker_tokens: vec![3, 4, 5, 6, video_token_id, video_token_id],
        routing_tokens: vec![3, 4, 5, 6, video_pad, video_pad],
    };

    let (tokens, prompt_len, infos) = apply_tracked_mm_replacements(
        None,
        &[replacement],
        &[1, 9, 2],
        4,
        Some(99),
        Some(video_token_id),
        mm_routing::KvEventMmIdentity::PadValueTokens,
    )
    .unwrap();

    assert_eq!(prompt_len, 8);
    assert_eq!(&tokens[..4], &[1, 3, 4, 5]);
    assert_eq!(&tokens[4..], &[6, video_pad, video_pad, 2]);
    assert!(infos.iter().all(Option::is_none));
}

#[cfg(feature = "mm-routing")]
#[test]
fn tracked_token_only_worker_still_validates_normalizable_blocks() {
    let video_token_id = 100;
    let replacement = TrackedMmRoutingReplacement {
        mm_hash: 41,
        target_tokens: vec![9],
        worker_tokens: vec![video_token_id, video_token_id],
        routing_tokens: vec![1, 2],
    };

    let error = apply_tracked_mm_replacements(
        None,
        &[replacement],
        &[9],
        4,
        Some(99),
        Some(video_token_id),
        mm_routing::KvEventMmIdentity::PadValueTokens,
    )
    .unwrap_err();

    assert!(
        error
            .to_string()
            .contains("frontend MM replacement differs from KV-event normalization")
    );
}

#[cfg(feature = "mm-routing")]
#[test]
fn tracked_mixed_boundary_preserves_worker_hash_fallback() {
    use dynamo_kv_hashing::multimodal::pad_value_for_mm_hash;

    let image_token_id = 99;
    let video_token_id = 100;
    let image_hash = 41;
    let video_hash = 42;
    let replacements = [
        TrackedMmRoutingReplacement {
            mm_hash: image_hash,
            target_tokens: vec![image_token_id],
            worker_tokens: vec![image_token_id, image_token_id, 7],
            routing_tokens: vec![
                pad_value_for_mm_hash(image_hash),
                pad_value_for_mm_hash(image_hash),
                7,
            ],
        },
        TrackedMmRoutingReplacement {
            mm_hash: video_hash,
            target_tokens: vec![video_token_id],
            worker_tokens: vec![8, video_token_id, video_token_id, 9],
            routing_tokens: vec![
                8,
                pad_value_for_mm_hash(video_hash),
                pad_value_for_mm_hash(video_hash),
                9,
            ],
        },
    ];

    let (tokens, prompt_len, infos) = apply_tracked_mm_replacements(
        None,
        &replacements,
        &[image_token_id, video_token_id],
        4,
        Some(image_token_id),
        Some(video_token_id),
        mm_routing::KvEventMmIdentity::MmMetadata,
    )
    .unwrap();

    assert_eq!(prompt_len, 7);
    assert_eq!(&tokens[..4], &[image_token_id, image_token_id, 7, 8]);
    assert_eq!(
        &tokens[4..],
        &[
            pad_value_for_mm_hash(video_hash),
            pad_value_for_mm_hash(video_hash),
            9,
            0
        ]
    );
    assert_eq!(
        infos[0]
            .as_ref()
            .unwrap()
            .mm_objects
            .iter()
            .map(|object| object.mm_hash)
            .collect::<Vec<_>>(),
        [image_hash, video_hash]
    );
    assert!(infos[1].is_none());
}

#[cfg(feature = "mm-routing")]
#[test]
fn tracked_mixed_token_only_boundary_preserves_canonical_pads() {
    use dynamo_kv_hashing::multimodal::pad_value_for_mm_hash;

    let image_token_id = 99;
    let video_token_id = 100;
    let image_hash = 41;
    let video_hash = 42;
    let image_pad = pad_value_for_mm_hash(image_hash);
    let video_pad = pad_value_for_mm_hash(video_hash);
    let replacements = [
        TrackedMmRoutingReplacement {
            mm_hash: image_hash,
            target_tokens: vec![image_token_id],
            worker_tokens: vec![image_token_id; 14],
            routing_tokens: vec![image_pad; 14],
        },
        TrackedMmRoutingReplacement {
            mm_hash: video_hash,
            target_tokens: vec![video_token_id],
            worker_tokens: vec![7, 8, video_token_id, video_token_id],
            routing_tokens: vec![7, 8, video_pad, video_pad],
        },
    ];

    let (tokens, prompt_len, infos) = apply_tracked_mm_replacements(
        None,
        &replacements,
        &[image_token_id, video_token_id],
        16,
        Some(image_token_id),
        Some(video_token_id),
        mm_routing::KvEventMmIdentity::PadValueTokens,
    )
    .unwrap();

    assert_eq!(prompt_len, 18);
    assert_eq!(&tokens[..14], &[image_pad; 14]);
    assert_eq!(&tokens[14..18], &[7, 8, video_pad, video_pad]);
    assert!(tokens[18..].iter().all(|token| *token == 0));
    assert!(infos.iter().all(Option::is_none));
}

#[cfg(feature = "mm-routing")]
#[test]
fn tracked_replacements_preserve_image_video_image_order() {
    use dynamo_kv_hashing::multimodal::pad_value_for_mm_hash;

    let image_token_id = 99;
    let video_token_id = 100;
    let replacement = |mm_hash, target_token| TrackedMmRoutingReplacement {
        mm_hash,
        target_tokens: vec![target_token],
        worker_tokens: vec![target_token, target_token],
        routing_tokens: vec![
            pad_value_for_mm_hash(mm_hash),
            pad_value_for_mm_hash(mm_hash),
        ],
    };
    let replacements = [
        replacement(41, image_token_id),
        replacement(42, video_token_id),
        replacement(43, image_token_id),
    ];

    let (tokens, prompt_len, infos) = apply_tracked_mm_replacements(
        None,
        &replacements,
        &[1, image_token_id, 2, video_token_id, 3, image_token_id, 4],
        16,
        Some(image_token_id),
        Some(video_token_id),
        mm_routing::KvEventMmIdentity::MmMetadata,
    )
    .unwrap();

    assert_eq!(prompt_len, 10);
    assert_eq!(
        &tokens[..prompt_len],
        &[
            1,
            pad_value_for_mm_hash(41),
            pad_value_for_mm_hash(41),
            2,
            pad_value_for_mm_hash(42),
            pad_value_for_mm_hash(42),
            3,
            pad_value_for_mm_hash(43),
            pad_value_for_mm_hash(43),
            4,
        ]
    );
    assert!(infos[0].is_none());
}

#[cfg(feature = "mm-routing")]
#[test]
fn tracked_replacements_reject_misordered_missing_and_extra_targets() {
    let replacement = |mm_hash, target| TrackedMmRoutingReplacement {
        mm_hash,
        target_tokens: vec![target],
        worker_tokens: vec![target],
        routing_tokens: vec![target],
    };
    let replacements = [replacement(41, 10), replacement(42, 20)];

    for token_ids in [&[20, 10][..], &[10][..], &[10, 20, 20][..]] {
        assert!(
            apply_tracked_mm_replacements(
                None,
                &replacements,
                token_ids,
                4,
                Some(10),
                Some(20),
                mm_routing::KvEventMmIdentity::MmMetadata,
            )
            .is_err(),
            "invalid target sequence {token_ids:?} must fail closed"
        );
    }
}

#[cfg(feature = "mm-routing")]
#[test]
fn shared_placeholder_video_matches_legacy_worker_normalization() {
    use dynamo_kv_hashing::multimodal::pad_value_for_mm_hash;

    let mm_hash = 41;
    let pad = pad_value_for_mm_hash(mm_hash);
    let replacement = TrackedMmRoutingReplacement {
        mm_hash,
        target_tokens: vec![7],
        worker_tokens: vec![100, 19, 18, 18, 20, 101, 19, 18, 20],
        routing_tokens: vec![100, 19, pad, pad, 20, 101, 19, pad, 20],
    };

    let (tokens, prompt_len, block_infos) = apply_tracked_mm_replacements(
        None,
        &[replacement],
        &[7],
        4,
        Some(18),
        None,
        mm_routing::KvEventMmIdentity::MmMetadata,
    )
    .unwrap();

    assert_eq!(prompt_len, 9);
    assert_eq!(tokens, [100, 19, pad, pad, 20, 101, 19, pad, 20, 0, 0, 0]);
    assert_eq!(block_infos.len(), 3);
    assert!(block_infos[0].is_none());
    assert!(block_infos[1].is_none());
    assert_eq!(
        block_infos[2]
            .as_ref()
            .unwrap()
            .mm_objects
            .iter()
            .map(|object| object.mm_hash)
            .collect::<Vec<_>>(),
        [mm_hash]
    );
}

#[cfg(feature = "mm-routing")]
#[test]
fn routing_bos_preserves_image_behavior_and_skips_video_only_requests() {
    assert_eq!(routing_bos_to_prepend(Some(1), true), Some(1));
    assert_eq!(routing_bos_to_prepend(None, true), None);
    assert_eq!(routing_bos_to_prepend(Some(1), false), None);
}

#[cfg(feature = "mm-routing")]
#[test]
fn consecutive_video_entries_are_not_exactly_routable() {
    let video = |mm_hash| MmRoutingEntry::Video {
        mm_hash,
        placeholder_token_id: 3,
        event_video_token_id: Some(3),
        target_tokens: vec![3],
        replacement_tokens: vec![3],
    };
    let image = MmRoutingEntry::Image {
        mm_hash: 2,
        width: 1,
        height: 1,
    };

    assert!(exact_mm_routing_entries_are_unambiguous(&[video(1)]));
    assert!(!exact_mm_routing_entries_are_unambiguous(&[
        video(1),
        video(2)
    ]));
    assert!(exact_mm_routing_entries_are_unambiguous(&[
        video(1),
        image,
        video(2)
    ]));
}
/// Retain raw metadata types so malformed contracts reach the production validator.
fn glm_json_timing_config(
    native_gate: Option<serde_json::Value>,
    request_gate: Option<serde_json::Value>,
) -> dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig {
    use dynamo_model_card::local_model::runtime_config::{
        ModelRuntimeConfig, TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY,
        TOOL_CALL_STRUCTURAL_TAG_REASONING_GATE_RUNTIME_KEY,
    };
    let mut config = ModelRuntimeConfig::new();
    config.reasoning_parser = Some("glm45".into());
    config.tool_call_parser = Some("glm47".into());
    for (key, value) in [
        (
            TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY,
            native_gate,
        ),
        (
            TOOL_CALL_STRUCTURAL_TAG_REASONING_GATE_RUNTIME_KEY,
            request_gate,
        ),
    ] {
        if let Some(value) = value {
            config.set_engine_specific(key, value).unwrap();
        }
    }
    config
}

/// Build independently releasable payload and terminal chunks for ordering checks.
fn glm_json_chunk(text: &str, terminal: bool) -> Annotated<NvCreateChatCompletionStreamResponse> {
    let mut chunk = chat_stream_chunk(0, None);
    let choice = &mut chunk.data.as_mut().unwrap().inner.choices[0];
    choice.delta.content =
        (!text.is_empty()).then(|| ChatCompletionMessageContent::Text(text.into()));
    choice.finish_reason = terminal.then_some(FinishReason::Stop);
    chunk
}

/// Workers sharing a model identity can advertise opposite grammar timing;
/// parser initialization must follow the actual decode worker.
#[tokio::test]
async fn glm_json_stream_uses_the_selected_worker_contract() {
    use dynamo_frontend_protocols::openai::GuidedToolConstraint;
    use dynamo_frontend_protocols::request_state::tracker::WORKER_TYPE_DECODE;
    use std::time::Duration;

    let native_immediate = || glm_json_timing_config(Some(serde_json::json!(false)), None);
    let native_deferred = || glm_json_timing_config(Some(serde_json::json!(true)), None);
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "return JSON"}],
        "stream": true,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": false},
    }))
    .unwrap();
    enum Selection {
        Config(Box<dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig>),
        MissingWorker,
        MissingId,
        MissingTracker,
        ClosedWatch,
    }
    use Selection::*;
    let with_config = |config| Config(Box::new(config));
    // Each case specifies the actual worker contract, require_reasoning, and
    // whether JSON may arrive before the reasoning boundary or terminal chunk.
    let cases = [
        (
            "selected native immediate",
            with_config(native_immediate()),
            true,
            true,
        ),
        (
            "selected native deferred",
            with_config(native_deferred()),
            true,
            false,
        ),
        ("selected worker absent", MissingWorker, true, false),
        (
            "selected metadata absent",
            with_config(glm_json_timing_config(None, None)),
            true,
            false,
        ),
        (
            "selected metadata malformed",
            with_config(glm_json_timing_config(
                Some(serde_json::json!("false")),
                None,
            )),
            true,
            false,
        ),
        (
            "selected contracts conflict",
            with_config(glm_json_timing_config(
                Some(serde_json::json!(false)),
                Some(serde_json::json!(true)),
            )),
            false,
            false,
        ),
        ("watch closed", ClosedWatch, true, false),
        ("worker id missing", MissingId, true, false),
        ("tracker missing", MissingTracker, true, false),
        (
            "SGLang gate without reasoning",
            with_config(glm_json_timing_config(None, Some(serde_json::json!(true)))),
            false,
            true,
        ),
        (
            "SGLang gate with reasoning",
            with_config(glm_json_timing_config(None, Some(serde_json::json!(true)))),
            true,
            false,
        ),
        (
            "SGLang immediate",
            with_config(glm_json_timing_config(None, Some(serde_json::json!(false)))),
            true,
            true,
        ),
    ];
    for (name, selection, require_reasoning, immediate) in cases {
        let closed = matches!(&selection, ClosedWatch);
        let has_tracker = !matches!(&selection, MissingTracker);
        let record_worker = !matches!(&selection, MissingId | MissingTracker);
        let selected = match selection {
            Config(config) => Some(*config),
            MissingWorker => None,
            _ => Some(native_immediate()),
        };
        let mut preprocessor = Arc::try_unwrap(mock_llama_preprocessor()).ok().unwrap();
        // The representative model card deliberately advertises the opposite
        // timing, so using it for a discovered worker breaks either expectation.
        preprocessor.runtime_config = if immediate {
            native_deferred()
        } else {
            native_immediate()
        };
        preprocessor.tool_call_parser = Some("glm47".into());
        let mut configs = HashMap::from([(7, preprocessor.runtime_config.clone())]);
        if let Some(config) = selected {
            configs.insert(42, config);
        }
        let (watch_tx, watch_rx) = tokio::sync::watch::channel(configs);
        let _watch_tx = (!closed).then_some(watch_tx);
        preprocessor.runtime_configs = Some(watch_rx);
        let tracker = has_tracker.then(|| Arc::new(RequestTracker::new()));
        let upstream_tracker = tracker.clone();
        let (tx, rx) = futures::channel::mpsc::unbounded();
        let input = rx.inspect(
            move |chunk: &Annotated<NvCreateChatCompletionStreamResponse>| {
                let has_content = chunk.data.as_ref().is_some_and(|data| {
                    data.inner
                        .choices
                        .iter()
                        .any(|choice| choice.delta.content.is_some())
                });
                if record_worker
                    && has_content
                    && let Some(tracker) = &upstream_tracker
                {
                    tracker.record_worker(42, None, WORKER_TYPE_DECODE);
                }
            },
        );
        let output = preprocessor
            .postprocessor_parsing_stream_with_constraint(
                input,
                &request,
                true.into(),
                GuidedToolConstraint::None,
                ToolProcessingRoute::Unified("glm47"),
                ResponseGrammarContext {
                    require_reasoning,
                    tracker,
                },
            )
            .unwrap();
        tokio::pin!(output);
        let mut observed = Vec::new();
        // The worker is still unknown while processing this role-only chunk.
        let mut role = chat_stream_chunk(0, Some(Role::Assistant));
        role.data.as_mut().unwrap().inner.choices[0].delta.content = None;
        tx.unbounded_send(role).unwrap();
        let prefix = if immediate {
            r#"{"answer":"hello"}"#
        } else {
            r#"{"plan":"check"}"#
        };
        tx.unbounded_send(glm_json_chunk(prefix, false)).unwrap();
        if immediate {
            tokio::time::timeout(Duration::from_secs(1), async {
                while gpt_oss_stream_text(&observed).0 != prefix {
                    let chunk = output.next().await.expect("input remains open");
                    if let Some(data) = &chunk.data {
                        assert!(
                            data.inner
                                .choices
                                .iter()
                                .all(|choice| choice.finish_reason.is_none()),
                            "{name}"
                        );
                    }
                    observed.push(chunk);
                    let (content, reasoning) = gpt_oss_stream_text(&observed);
                    assert!(prefix.starts_with(&content), "{name}: {content:?}");
                    assert!(reasoning.is_empty(), "{name}: {reasoning:?}");
                }
            })
            .await
            .unwrap_or_else(|_| panic!("{name}: JSON must arrive before the terminal chunk"));
        } else {
            let pending = tokio::time::timeout(Duration::from_millis(50), async {
                loop {
                    observed.push(output.next().await.expect("input remains open"));
                    assert!(
                        gpt_oss_stream_text(&observed).0.is_empty(),
                        "{name}: private JSON leaked before </think>"
                    );
                }
            })
            .await;
            assert!(pending.is_err(), "{name}: input must remain open");
            tx.unbounded_send(glm_json_chunk(r#"</think>{"answer":"hello"}"#, false))
                .unwrap();
        }
        tx.unbounded_send(glm_json_chunk("", true)).unwrap();
        drop(tx);
        observed.extend(
            tokio::time::timeout(Duration::from_secs(1), output.collect::<Vec<_>>())
                .await
                .expect("stream finishes after EOF"),
        );
        assert_eq!(
            gpt_oss_stream_text(&observed),
            (
                r#"{"answer":"hello"}"#.into(),
                if immediate {
                    String::new()
                } else {
                    prefix.into()
                }
            ),
            "{name}"
        );
        assert_eq!(
            observed
                .iter()
                .filter_map(|chunk| chunk.data.as_ref())
                .flat_map(|data| &data.inner.choices)
                .filter_map(|choice| choice.finish_reason)
                .collect::<Vec<_>>(),
            vec![FinishReason::Stop],
            "{name}"
        );
    }
}

/// Prompt-prefilled reasoning can coexist with a disabled native gate when
/// only a tool selector is configured; use the final preprocessing decision.
#[tokio::test]
async fn glm_tool_only_json_uses_the_preprocessed_sglang_gate() {
    use dynamo_frontend_protocols::openai::GuidedToolConstraint;
    let mut preprocessor = Arc::try_unwrap(mock_llama_preprocessor()).ok().unwrap();
    preprocessor.runtime_config = glm_json_timing_config(None, Some(serde_json::json!(true)));
    preprocessor.runtime_config.reasoning_parser = None;
    preprocessor.tool_call_parser = Some("glm47".into());
    preprocessor.formatter = test_prompt_formatter("<|assistant|><think>\n");
    let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "return JSON"}],
        "stream": true,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": false},
    }))
    .unwrap();
    let (common, _, prefill) = preprocessor
        .preprocess_request(&request, None)
        .await
        .unwrap();
    assert!(prefill.unified, "the rendered GLM reasoning prefix is open");
    assert!(
        !common.require_reasoning,
        "no native reasoning parser is configured"
    );
    let (tx, rx) = futures::channel::mpsc::unbounded();
    let output = preprocessor
        .postprocessor_parsing_stream_with_constraint(
            rx,
            &request,
            prefill,
            GuidedToolConstraint::None,
            ToolProcessingRoute::Unified("glm47"),
            ResponseGrammarContext {
                require_reasoning: common.require_reasoning,
                tracker: None,
            },
        )
        .unwrap();
    tokio::pin!(output);
    let answer = r#"{"answer":"hello"}"#;
    tx.unbounded_send(glm_json_chunk(answer, false)).unwrap();
    let mut observed = Vec::new();
    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        while gpt_oss_stream_text(&observed).0 != answer {
            observed.push(output.next().await.expect("input remains open"));
            assert!(gpt_oss_stream_text(&observed).1.is_empty());
        }
    })
    .await
    .expect("the actual preprocessed gate must allow early JSON");
    tx.unbounded_send(glm_json_chunk("", true)).unwrap();
    drop(tx);
    observed.extend(
        tokio::time::timeout(
            std::time::Duration::from_secs(1),
            output.collect::<Vec<_>>(),
        )
        .await
        .unwrap(),
    );
    assert_eq!(
        gpt_oss_stream_text(&observed),
        (answer.into(), String::new())
    );
}

/// Selecting a grammar policy must neither hold metadata behind the first
/// token nor expose queued content after a backend error.
#[tokio::test]
async fn glm_json_stream_forwards_leading_metadata_and_stops_at_errors() {
    use dynamo_frontend_protocols::openai::GuidedToolConstraint;
    use std::time::Duration;
    for after_content in [false, true] {
        let mut preprocessor = Arc::try_unwrap(mock_llama_preprocessor()).ok().unwrap();
        preprocessor.runtime_config = glm_json_timing_config(Some(serde_json::json!(false)), None);
        preprocessor.tool_call_parser = Some("glm47".into());
        let request = serde_json::from_value(serde_json::json!({
            "model": "test-model", "messages": [{"role": "user", "content": "JSON"}],
            "response_format": {"type": "json_object"}, "stream": true
        }))
        .unwrap();
        let (tx, rx) = futures::channel::mpsc::unbounded();
        let output = preprocessor
            .postprocessor_parsing_stream_with_constraint(
                rx,
                &request,
                true.into(),
                GuidedToolConstraint::None,
                ToolProcessingRoute::Unified("glm47"),
                ResponseGrammarContext {
                    require_reasoning: true,
                    tracker: None,
                },
            )
            .unwrap();
        tokio::pin!(output);
        let mut role = chat_stream_chunk(0, Some(Role::Assistant));
        role.data.as_mut().unwrap().inner.choices[0].delta.content = None;
        tx.unbounded_send(role).unwrap();
        let role = tokio::time::timeout(Duration::from_secs(1), output.next())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            role.data.unwrap().inner.choices[0].delta.role,
            Some(Role::Assistant)
        );
        tx.unbounded_send(Annotated::from_annotation("test", &42).unwrap())
            .unwrap();
        let annotation = tokio::time::timeout(Duration::from_secs(1), output.next())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(annotation.event.as_deref(), Some("test"));
        if after_content {
            tx.unbounded_send(glm_json_chunk("{}", false)).unwrap();
            let chunk = tokio::time::timeout(Duration::from_secs(1), output.next())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(gpt_oss_stream_text(&[chunk]).0, "{}");
        }
        tx.unbounded_send(Annotated::from_error("worker failed"))
            .unwrap();
        tx.unbounded_send(glm_json_chunk("must not escape", false))
            .unwrap();
        let error = tokio::time::timeout(Duration::from_secs(1), output.next())
            .await
            .unwrap()
            .unwrap();
        assert!(error.is_error());
        assert!(
            tokio::time::timeout(Duration::from_secs(1), output.next())
                .await
                .unwrap()
                .is_none()
        );
    }
}

/// A tool parser can hold a possible call opener past the chunk that
/// carries the matched stop, then release it with the finish reason.
#[tokio::test]
async fn test_stream_stop_sequence_survives_tool_parser_split() {
    use crate::OpenAIPreprocessor;
    use dynamo_frontend_protocols::anthropic::stream_converter::{
        AnthropicStreamConverter,
        test_fixtures::{sse_values, text_chunk},
    };
    use dynamo_model_card::model_card::ModelDeploymentCard;
    use dynamo_runtime::protocols::annotated::Annotated;
    use futures::StreamExt;

    let request: dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest =
        serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "tools": [{"type": "function", "function": {"name": "calculate"}}]
        }))
        .unwrap();
    for parser in ["hermes", "glm47"] {
        for text in ["hello<", "hello<tool"] {
            let mut card = ModelDeploymentCard::load_from_disk(
                "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
                None,
            )
            .unwrap();
            card.runtime_config.tool_call_parser = Some(parser.to_string());
            let mut terminal = text_chunk(text);
            terminal.inner.choices[0].finish_reason = Some(FinishReason::Stop);
            terminal.nvext = Some(serde_json::json!({"stop_reason": "</answer>"}));
            let parsed: Vec<_> = OpenAIPreprocessor::new(card)
                .unwrap()
                .postprocessor_parsing_stream(
                    futures::stream::iter([Annotated::from_data(terminal)]),
                    &request,
                    false,
                    false,
                )
                .unwrap()
                .filter_map(|chunk| async move { chunk.data })
                .collect()
                .await;

            let mut converter = AnthropicStreamConverter::new("test-model".into(), 0);
            let mut events = converter.emit_start_events();
            for chunk in &parsed {
                converter.append_chunk_events(chunk, &mut events);
            }
            converter.append_end_events(&mut events);
            let values = sse_values(events).await;
            let streamed: String = values
                .iter()
                .filter_map(|event| event["delta"]["text"].as_str())
                .collect();
            assert_eq!(streamed, text, "{parser}");
            let terminal = values
                .iter()
                .find(|event| event["type"] == "message_delta")
                .unwrap();
            assert_eq!(
                terminal["delta"]["stop_reason"], "stop_sequence",
                "{parser}: {text}"
            );
            assert_eq!(
                terminal["delta"]["stop_sequence"], "</answer>",
                "{parser}: {text}"
            );
        }
    }
}

#[test]
fn named_tool_rendering_policy_matches_the_production_preprocessor() {
    use crate::OpenAIPreprocessor;
    use dynamo_frontend_protocols::openai::responses::test_fixtures::{
        TEMPLATE, formatter, namespace, request,
    };
    use dynamo_model_card::model_card::ModelDeploymentCard;
    use serde_json::json;
    let mut tools = namespace(true);
    tools
        .as_array_mut()
        .unwrap()
        .push(json!({"type":"function","name":"other","parameters":{"type":"object"}}));
    for parser in [None, Some("muse_spark_open")] {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct");
        let mut mdc = ModelDeploymentCard::load_from_disk(path, None).unwrap();
        mdc.runtime_config.tool_call_parser = parser.map(str::to_owned);
        let mut response = request(tools.clone(), json!("Read a file."));
        response.inner.tool_choice =
            Some(serde_json::from_value(json!({"type":"function","name":"fs.read"})).unwrap());
        let mut chat: NvCreateChatCompletionRequest = response.try_into().unwrap();
        chat.normalize_responses_tools(true).unwrap();
        let python = chat
            .python_chat_processor_request_json(mdc.runtime_config.configured_parsers())
            .unwrap();
        let spark = parser.is_some();
        assert_eq!(
            python["responses_native_tools"]["render_named_tool_eagerly"],
            spark
        );
        let tokenizer = mdc.tokenizer().unwrap();
        let preprocessor =
            OpenAIPreprocessor::new_with_parts(mdc, formatter(TEMPLATE), tokenizer).unwrap();
        let prompt = preprocessor.apply_template(&chat).unwrap().unwrap();
        assert_eq!(prompt.as_str().contains("\"path\""), spark);
        assert_eq!(prompt.as_str().contains("\"name\": \"other\""), !spark);
    }
}
