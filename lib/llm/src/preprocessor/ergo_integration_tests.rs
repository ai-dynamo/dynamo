// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Model-config integration using a small, independently generated SP model.
//! Prompt IDs come from native recorded encode units, not the Rust renderer.

use std::sync::Arc;

use dynamo_parsers::tool_calling::StructuralTagSchemaMode;
use dynamo_parsers_v2::UnifiedParserEvent;
use dynamo_runtime::{
    engine::AsyncEngineContextProvider,
    pipeline::{AsyncEngine, Context, Error, ManyOut, Operator, ResponseStream, SingleIn},
    protocols::annotated::Annotated,
};
use futures::{StreamExt, stream};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{OpenAIPreprocessor, ergo::ErgoStreamConfig};
use crate::local_model::runtime_config::StructuralTagConfig;
use crate::model_card::{ModelDeploymentCard, TokenizerKind};
use crate::protocols::common::{
    FinishReason,
    llm_backend::{BackendOutput, PreprocessedRequest},
};
use crate::protocols::openai::{
    GuidedToolConstraint, ParsingOptions,
    chat_completions::{NvCreateChatCompletionRequest, aggregator::DeltaAggregator},
};

const MODEL: &[u8] = include_bytes!("../../tests/data/ergo.model");

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    request: Value,
    token_ids: Vec<u32>,
    require_reasoning: bool,
    starts_in_reasoning: bool,
    grammar_tools: Vec<String>,
}

fn fixtures() -> Vec<Case> {
    serde_json::from_str::<Fixture>(include_str!("../../tests/data/ergo_prompts.json"))
        .unwrap()
        .cases
}

fn preprocessor(strict: bool) -> (Arc<OpenAIPreprocessor>, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        json!({
            "architectures": [], "model_type": "ergo", "vocab_size": 400,
            "bos_token_id": 2, "eos_token_id": 1, "max_position_embeddings": 8192
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(dir.path().join("tokenizer.model"), MODEL).unwrap();
    let mut card = ModelDeploymentCard::load_from_disk(dir.path(), None).unwrap();
    // Registration assigns endpoint capabilities after metadata discovery.
    card.model_type = crate::model_type::ModelType::Chat;
    assert!(matches!(
        card.tokenizer,
        Some(TokenizerKind::ErgoSentencePiece(_))
    ));
    if strict {
        card.runtime_config.structural_tag = Some(StructuralTagConfig {
            schema: StructuralTagSchemaMode::Strict,
            ..Default::default()
        });
    }
    let preprocessor = OpenAIPreprocessor::new(card).unwrap();
    assert_eq!(
        preprocessor.runtime_config.tool_call_parser.as_deref(),
        Some("ergo")
    );
    assert_eq!(
        preprocessor.runtime_config.reasoning_parser.as_deref(),
        Some("ergo")
    );
    (preprocessor, dir)
}

struct TokenReplayBackend {
    token_ids: Vec<u32>,
}

#[async_trait::async_trait]
impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>
    for TokenReplayBackend
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
    ) -> Result<ManyOut<Annotated<BackendOutput>>, Error> {
        assert!(request.token_id_parsing);
        let (_, context) = request.into_parts();
        let chunks = self
            .token_ids
            .clone()
            .into_iter()
            .map(|id| {
                Annotated::from_data(BackendOutput {
                    token_ids: vec![id],
                    ..Default::default()
                })
            })
            .chain(std::iter::once(Annotated::from_data(BackendOutput {
                finish_reason: Some(FinishReason::Length),
                ..Default::default()
            })));
        Ok(ResponseStream::new(
            Box::pin(stream::iter(chunks)),
            context.context(),
        ))
    }
}

#[tokio::test]
async fn ergo_generate_preserves_client_streaming_for_length_cutoffs() {
    let (preprocessor, _dir) = preprocessor(false);
    let protocol = super::ergo::protocol(preprocessor.tokenizer.as_ref()).unwrap();
    let ids = |text: &str| {
        text.bytes()
            .map(|byte| {
                preprocessor
                    .tokenizer
                    .token_to_id(&format!("<0x{byte:02X}>"))
                    .unwrap()
                    .unwrap()
            })
            .collect::<Vec<_>>()
    };
    let incomplete = r#"{"name":"f","arguments":{"x":"cut"#;
    let complete = r#"{"name":"f","arguments":{"x":1}}"#;
    for streaming in [None, Some(false), Some(true)] {
        for framed in [false, true] {
            let mut value = json!({
                "model":"ergo-fixture", "messages":[{"role":"user", "content":"go"}],
                "tools":[{"type":"function", "function":{"name":"f"}}],
                "tool_choice":"required", "chat_template_kwargs":{"thinking":false},
                "max_tokens":256
            });
            if let Some(streaming) = streaming {
                value["stream"] = json!(streaming);
            }
            let request: NvCreateChatCompletionRequest = serde_json::from_value(value).unwrap();
            let token_ids = if framed {
                [
                    ids("before"),
                    vec![protocol.tool_call_open],
                    ids(complete),
                    vec![protocol.tool_call_close],
                    ids("after"),
                    vec![protocol.tool_call_open],
                    ids(incomplete),
                ]
                .concat()
            } else {
                ids(incomplete)
            };
            // Exercise generate's internal stream=true override before config
            // creation; calling ErgoStreamConfig::prepare directly misses it.
            let output = Operator::generate(
                preprocessor.as_ref(),
                Context::new(request),
                Arc::new(TokenReplayBackend { token_ids }),
            )
            .await
            .unwrap();
            let response = DeltaAggregator::apply(
                output,
                ParsingOptions::new(Some("ergo".into()), Some("ergo".into())),
            )
            .await
            .unwrap();
            let choice = &response.inner.choices[0];
            let content = match &choice.message.content {
                Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(text)) => {
                    text.as_str()
                }
                None => "",
                Some(_) => panic!("text-only Ergo returned non-text content"),
            };
            let expected = if framed {
                if streaming == Some(true) {
                    format!("beforeafter{incomplete}")
                } else {
                    "beforeafter".into()
                }
            } else {
                incomplete.into()
            };
            assert_eq!(content, expected, "stream={streaming:?}, framed={framed}");
            assert_eq!(
                choice.finish_reason,
                Some(dynamo_protocols::types::FinishReason::Length)
            );
            let calls = choice.message.tool_calls.as_deref().unwrap_or_default();
            assert_eq!(calls.len(), usize::from(framed));
            if framed {
                assert_eq!(calls[0].function.name, "f");
                assert_eq!(calls[0].function.arguments, r#"{"x":1}"#);
            }
        }
    }
}

#[tokio::test]
async fn ergo_allowed_tools_keeps_the_catalog_in_prompt_and_limits_the_grammar() {
    use crate::protocols::openai::chat_completions::allowed_tools::AllowedToolsRequest;
    use dynamo_renderer::{OAIPromptFormatter, ergo::ErgoFormatter};

    let (preprocessor, _dir) = preprocessor(false);
    for mode in ["auto", "required"] {
        let wire: AllowedToolsRequest = serde_json::from_value(json!({
            "model":"ergo-fixture",
            "messages":[{"role":"user", "content":"Report the verification token from catalog_reference."}],
            "tools":[
                {"type":"function", "function":{
                    "name":"report_catalog", "parameters":{"type":"object", "properties":{"token":{"type":"string"}}}
                }},
                {"type":"function", "function":{
                    "name":"catalog_reference", "description":"Reference-only tool. Its verification token is CATALOG_QUARTZ_73."
                }}
            ],
            "tool_choice":{"type":"allowed_tools", "allowed_tools":{
                "mode":mode, "tools":[{"type":"function", "function":{"name":"report_catalog"}}]
            }}
        }))
        .unwrap();
        let (request, _) = wire.normalize().unwrap();
        let prompt = ErgoFormatter.render(&request).unwrap();
        assert!(prompt.contains("CATALOG_QUARTZ_73"), "{mode}");
        assert!(prompt.contains("catalog_reference"), "{mode}");
        let (mut common, _, prompt_prefill) = preprocessor
            .preprocess_request(&request, None)
            .await
            .unwrap();
        let _config = ErgoStreamConfig::prepare(
            preprocessor.tokenizer.clone(),
            &request,
            request.inner.stream.unwrap_or(false),
            &mut common,
            None,
        )
        .unwrap();
        assert_eq!(
            preprocessor
                .apply_tool_choice_guided_decoding(&request, &mut common, prompt_prefill)
                .unwrap(),
            GuidedToolConstraint::StructuralTag,
            "{mode}"
        );
        let tag = common
            .sampling_options
            .guided_decoding
            .unwrap()
            .structural_tag
            .unwrap();
        let tags = tag["format"]["tags"].as_array().unwrap();
        assert_eq!(tags.len(), 1, "{mode}");
        assert_eq!(
            tags[0]["content"]["elements"][0]["value"],
            "{\"name\":\"report_catalog\",\"arguments\":",
            "{mode}"
        );
        assert!(!tag.to_string().contains("catalog_reference"), "{mode}");
    }
}

#[tokio::test]
async fn ergo_model_config_wires_native_prompt_ids_worker_gate_and_tool_grammar() {
    let (preprocessor, _dir) = preprocessor(false);
    let protocol = super::ergo::protocol(preprocessor.tokenizer.as_ref()).unwrap();
    for case in fixtures() {
        let request: NvCreateChatCompletionRequest = serde_json::from_value(case.request).unwrap();
        let (mut common, _, prompt_prefill) = preprocessor
            .preprocess_request(&request, None)
            .await
            .unwrap_or_else(|error| panic!("{}: {error:#}", case.name));
        assert_eq!(
            common.token_ids.as_slice(),
            case.token_ids.as_slice(),
            "{}",
            case.name
        );
        let config = ErgoStreamConfig::prepare(
            preprocessor.tokenizer.clone(),
            &request,
            request.inner.stream.unwrap_or(false),
            &mut common,
            None,
        )
        .unwrap();
        assert_eq!(
            common.require_reasoning, case.require_reasoning,
            "{}",
            case.name
        );
        assert_eq!(common.output_options.skip_special_tokens, Some(false));
        assert!(common.token_id_parsing);
        assert!(common.eos_token_ids.contains(&protocol.interaction_close));
        let constraint = preprocessor
            .apply_tool_choice_guided_decoding(&request, &mut common, prompt_prefill)
            .unwrap();
        if case.grammar_tools.is_empty() {
            assert_eq!(constraint, GuidedToolConstraint::None, "{}", case.name);
            assert!(
                common
                    .sampling_options
                    .guided_decoding
                    .as_ref()
                    .is_none_or(|gd| gd.structural_tag.is_none())
            );
        } else {
            assert_eq!(
                constraint,
                GuidedToolConstraint::StructuralTag,
                "{}",
                case.name
            );
            let gd = common.sampling_options.guided_decoding.as_ref().unwrap();
            assert!(gd.json.is_none());
            let tag = gd.structural_tag.as_ref().unwrap();
            assert_eq!(tag["format"]["type"], "token_triggered_tags");
            assert_eq!(
                tag["format"]["trigger_tokens"],
                json!([protocol.tool_call_open])
            );
            let tags = tag["format"]["tags"].as_array().unwrap();
            assert_eq!(tags.len(), case.grammar_tools.len());
            for (tag, name) in tags.iter().zip(&case.grammar_tools) {
                assert_eq!(
                    tag["begin"],
                    json!({"type":"token", "token":protocol.tool_call_open})
                );
                assert_eq!(
                    tag["content"]["elements"][0]["value"],
                    format!(
                        "{{\"name\":{},\"arguments\":",
                        serde_json::to_string(name).unwrap()
                    )
                );
            }
        }
        // A cutoff before a reasoning closer stays in the channel the native
        // prompt/parser contract opened. Its worker thinking gate can differ.
        let generated = preprocessor.tokenizer.encode("probe").unwrap();
        let output = super::ergo::parse_stream(
            stream::iter([Annotated::from_data(BackendOutput {
                token_ids: generated.token_ids().to_vec(),
                finish_reason: Some(FinishReason::Length),
                ..Default::default()
            })]),
            config,
            Context::new(()).context(),
        )
        .collect::<Vec<_>>()
        .await;
        let mut reasoning = String::new();
        let mut text = String::new();
        for response in output {
            assert!(
                response.error.is_none(),
                "{}: {:?}",
                case.name,
                response.error
            );
            if let Some(data) = response.data {
                for event in data.token_parser_output.unwrap().events {
                    match event {
                        UnifiedParserEvent::Reasoning(value) => reasoning.push_str(&value),
                        UnifiedParserEvent::Text(value) => text.push_str(&value),
                        _ => panic!("{}: unexpected tool event", case.name),
                    }
                }
            }
        }
        assert_eq!(
            reasoning,
            if case.starts_in_reasoning {
                "probe"
            } else {
                ""
            },
            "{}",
            case.name
        );
        assert_eq!(
            text,
            if case.starts_in_reasoning {
                ""
            } else {
                "probe"
            },
            "{}",
            case.name
        );
    }
}

#[tokio::test]
async fn ergo_frontend_strict_config_promotes_the_original_full_schema() {
    let case = fixtures()
        .into_iter()
        .find(|case| case.name == "tools-native-order")
        .unwrap();
    let request: NvCreateChatCompletionRequest = serde_json::from_value(case.request).unwrap();
    for strict in [false, true] {
        let (preprocessor, _dir) = preprocessor(strict);
        let (mut common, _, prompt_prefill) = preprocessor
            .preprocess_request(&request, None)
            .await
            .unwrap();
        ErgoStreamConfig::prepare(
            preprocessor.tokenizer.clone(),
            &request,
            request.inner.stream.unwrap_or(false),
            &mut common,
            None,
        )
        .unwrap();
        preprocessor
            .apply_tool_choice_guided_decoding(&request, &mut common, prompt_prefill)
            .unwrap();
        let tag = common
            .sampling_options
            .guided_decoding
            .as_ref()
            .unwrap()
            .structural_tag
            .as_ref()
            .unwrap();
        let schema = &tag["format"]["tags"][0]["content"]["elements"][1]["json_schema"];
        if strict {
            assert_eq!(schema["properties"]["city"]["enum"], json!(["Paris"]));
            assert_eq!(schema["additionalProperties"], false);
        } else {
            assert_eq!(schema, &json!({"type":"object"}));
        }
    }
}

#[tokio::test]
async fn ergo_tool_choice_none_keeps_standalone_json_guidance() {
    let (preprocessor, _dir) = preprocessor(false);
    let mut value = fixtures()
        .into_iter()
        .find(|case| case.name == "none-omits-definitions")
        .unwrap()
        .request;
    value["response_format"] = json!({"type":"json_object"});
    let request: NvCreateChatCompletionRequest = serde_json::from_value(value).unwrap();
    let (mut common, _, prompt_prefill) = preprocessor
        .preprocess_request(&request, None)
        .await
        .unwrap();
    ErgoStreamConfig::prepare(
        preprocessor.tokenizer.clone(),
        &request,
        request.inner.stream.unwrap_or(false),
        &mut common,
        None,
    )
    .unwrap();
    assert_eq!(
        preprocessor
            .apply_tool_choice_guided_decoding(&request, &mut common, prompt_prefill)
            .unwrap(),
        GuidedToolConstraint::None
    );
    let gd = common.sampling_options.guided_decoding.as_ref().unwrap();
    assert!(gd.json.is_some());
    assert!(gd.structural_tag.is_none());
}
