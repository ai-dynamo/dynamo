// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request policy for Ergo's token-triggered tool grammar.
//!
//! The worker's native reasoner activates this suffix after reasoning. Tool
//! strictness chooses the argument schema; automatic tool calls still need the
//! grammar when no tool declares strictness.

use anyhow::{Result, bail};
use dynamo_model_card::local_model::runtime_config::{
    ModelRuntimeConfig, StructuralTagConfig, StructuralTagReasoningBoundary,
    StructuralTagSchemaMode as ConfigSchemaMode,
};
use dynamo_parsers_v2::structural_tag::{
    StructuralTagContext, StructuralTagOptions, StructuralTagSchemaMode, StructuralTagToolChoice,
    ergo::build_ergo_structural_tag_with_options,
};
use dynamo_parsers_v2::unified::ergo::ErgoProtocol;
use dynamo_protocols::types::{ChatCompletionTool, ChatCompletionToolChoiceOption, ResponseFormat};
use serde_json::Value;

use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest;

pub(super) fn validate_runtime_config(
    runtime_config: &ModelRuntimeConfig,
    configured_boundary: StructuralTagReasoningBoundary,
) -> Result<super::ResolvedReasoningBoundary> {
    // Ergo is model-bound and deliberately has no generic V2 builder. Its
    // native suffix always leaves reasoning to the worker's CONTROL gate.
    anyhow::ensure!(
        runtime_config.reasoning_parser.as_deref()
            == Some(dynamo_model_card::parser_family::ERGO_UNIFIED_FAMILY),
        "Ergo structural tags require the native ergo reasoning parser"
    );
    anyhow::ensure!(
        configured_boundary != StructuralTagReasoningBoundary::StructuralTag,
        "Ergo structural tags require backend-owned reasoning; use reasoning_boundary=auto or backend"
    );
    if let Some(config) = runtime_config.structural_tag.as_ref() {
        anyhow::ensure!(
            !config.allow_tool_calls_with_structured_output,
            "Ergo does not support structural_tag.allow_tool_calls_with_structured_output"
        );
        anyhow::ensure!(
            config.exclude_special_tokens != Some(false),
            "Ergo requires structural_tag.exclude_special_tokens to be true or omitted"
        );
    }
    Ok(super::ResolvedReasoningBoundary::Backend)
}

/// Build from validated effective OpenAI tools, preserving omitted `strict`.
pub(crate) fn tool_grammar(
    request: &NvCreateChatCompletionRequest,
    tools: &[ChatCompletionTool],
    protocol: &ErgoProtocol,
    special_ids: &[u32],
    config: &StructuralTagConfig,
) -> Result<Option<Value>> {
    let choice = request
        .inner
        .tool_choice
        .as_ref()
        .unwrap_or(&ChatCompletionToolChoiceOption::Auto);
    let tool_choice = match choice {
        ChatCompletionToolChoiceOption::None => StructuralTagToolChoice::None,
        ChatCompletionToolChoiceOption::Auto => StructuralTagToolChoice::Auto,
        ChatCompletionToolChoiceOption::Required => StructuralTagToolChoice::Required,
        ChatCompletionToolChoiceOption::Named(named) => {
            StructuralTagToolChoice::Named(&named.function.name)
        }
    };
    let calls_allowed = !tools.is_empty() && !matches!(tool_choice, StructuralTagToolChoice::None);
    if calls_allowed {
        if request
            .inner
            .response_format
            .as_ref()
            .is_some_and(|format| !matches!(format, ResponseFormat::Text))
        {
            bail!("Ergo tool calls combined with a non-text response_format are not supported");
        }
        if crate::tool_choice::has_explicit_guided_decoding(request) {
            bail!("Ergo tool calls combined with explicit guided decoding are not supported");
        }
    }
    let tools: Vec<_> = tools
        .iter()
        .map(|tool| dynamo_parsers_v2::Tool {
            name: tool.function.name.clone(),
            description: tool.function.description.clone(),
            parameters: tool.function.parameters.clone().unwrap_or(Value::Null),
            strict: tool.function.strict,
        })
        .collect();
    build_ergo_structural_tag_with_options(
        protocol,
        special_ids,
        &StructuralTagContext {
            tool_choice,
            tools: &tools,
            parallel_tool_calls: request.inner.parallel_tool_calls,
            schema_mode: if config.schema == ConfigSchemaMode::Strict {
                StructuralTagSchemaMode::Strict
            } else {
                StructuralTagSchemaMode::Auto
            },
            structured_output_schema: None,
            // Native ReasonerGrammarBackend owns this boundary, including on
            // assistant continuations whose parser starts outside reasoning.
            starts_in_reasoning: false,
        },
        &StructuralTagOptions {
            tool_arguments_any_order: config.tool_arguments_any_order,
            ..Default::default()
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn protocol() -> ErgoProtocol {
        ErgoProtocol {
            interaction_open: 7,
            interaction_close: 248,
            reasoning_open: 8,
            reasoning_close: 9,
            tool_call_open: 10,
            tool_call_close: 11,
            eos: 1,
        }
    }

    fn request(extra: Value) -> NvCreateChatCompletionRequest {
        let mut value = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "test"}],
            "tools": [
                {"type": "function", "function": {"name": "first", "parameters": {
                    "type": "object", "properties": {"city": {"type": "string"}},
                    "required": ["city"], "additionalProperties": false
                }}},
                {"type": "function", "function": {"name": "second", "parameters": {
                    "type": "object", "properties": {"n": {"type": "integer"}},
                    "required": ["n"], "additionalProperties": false
                }, "strict": true}}
            ]
        });
        value
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        serde_json::from_value(value).unwrap()
    }

    fn build(request: &NvCreateChatCompletionRequest, strict: bool) -> Result<Option<Value>> {
        build_with_config(
            request,
            &StructuralTagConfig {
                schema: if strict {
                    ConfigSchemaMode::Strict
                } else {
                    ConfigSchemaMode::Auto
                },
                ..Default::default()
            },
        )
    }

    fn build_with_config(
        request: &NvCreateChatCompletionRequest,
        config: &StructuralTagConfig,
    ) -> Result<Option<Value>> {
        let tools = request.validated_effective_tools()?;
        tool_grammar(
            request,
            tools.as_ref(),
            &protocol(),
            &[1, 7, 8, 9, 10, 11, 248, 255],
            config,
        )
    }

    #[test]
    fn auto_installs_native_token_grammar_without_promoting_omitted_strict() {
        let tag = build(&request(json!({})), false).unwrap().unwrap();
        let format = &tag["format"];
        assert_eq!(format["type"], "token_triggered_tags");
        assert_eq!(format["trigger_tokens"], json!([10]));
        assert_eq!(format["at_least_one"], false);
        assert_eq!(format["exclude_tokens"], json!([7, 8, 9, 11, 255]));
        let tags = format["tags"].as_array().unwrap();
        assert_eq!(tags.len(), 2);
        assert_eq!(tags[0]["begin"], json!({"type": "token", "token": 10}));
        assert_eq!(
            tags[0]["content"]["elements"][1]["json_schema"],
            json!({"type": "object"})
        );
        assert_eq!(
            tags[1]["content"]["elements"][1]["json_schema"]["properties"]["n"]["type"],
            "integer"
        );
    }

    #[test]
    fn named_choice_filters_definitions_and_preserves_count_policy() {
        for parallel in [None, Some(false), Some(true)] {
            let mut value = json!({
                "tool_choice": {"type": "function", "function": {"name": "first"}}
            });
            if let Some(parallel) = parallel {
                value["parallel_tool_calls"] = json!(parallel);
            }
            let tag = build(&request(value), false).unwrap().unwrap();
            assert_eq!(tag["format"]["tags"].as_array().unwrap().len(), 1);
            assert_eq!(
                tag["format"]["tags"][0]["content"]["elements"][0]["value"],
                "{\"name\":\"first\",\"arguments\":"
            );
            assert_eq!(tag["format"]["at_least_one"], true);
            assert_eq!(
                tag["format"]["stop_after_first"], true,
                "parallel={parallel:?}"
            );
        }
    }

    #[test]
    fn explicit_strict_mode_enforces_omitted_tool_strictness() {
        let tag = build(&request(json!({})), true).unwrap().unwrap();
        assert_eq!(
            tag["format"]["tags"][0]["content"]["elements"][1]["json_schema"]["required"],
            json!(["city"])
        );
    }

    #[test]
    fn argument_order_follows_the_shared_runtime_option() {
        for config in [
            StructuralTagConfig::default(),
            StructuralTagConfig {
                tool_arguments_any_order: false,
                ..Default::default()
            },
            StructuralTagConfig {
                tool_arguments_any_order: true,
                ..Default::default()
            },
        ] {
            let tag = build_with_config(&request(json!({})), &config)
                .unwrap()
                .unwrap();
            for tool in tag["format"]["tags"].as_array().unwrap() {
                assert_eq!(
                    tool["content"]["elements"][1]["any_order"],
                    config.tool_arguments_any_order
                );
            }
            // Ordering must not promote an omitted per-tool strictness flag.
            assert_eq!(
                tag["format"]["tags"][0]["content"]["elements"][1]["json_schema"],
                json!({"type": "object"})
            );
            assert_eq!(
                tag["format"]["tags"][1]["content"]["elements"][1]["json_schema"]["required"],
                json!(["n"])
            );
        }
    }

    #[test]
    fn enforced_finite_argument_schemas_keep_only_valid_objects() {
        for (tool_strict, config_strict) in [(Some(true), false), (None, true)] {
            let request = request(json!({
                "tools": [{"type": "function", "function": {
                    "name": "first", "strict": tool_strict,
                    "parameters": {
                        "type": "object", "additionalProperties": false,
                        "enum": ["Paris", {}, {"unexpected": true}]
                    }
                }}]
            }));
            let tag = build(&request, config_strict).unwrap().unwrap();
            assert_eq!(
                tag["format"]["tags"][0]["content"]["elements"][1]["json_schema"],
                json!({"type": "object", "enum": [{}]})
            );
        }
    }

    #[test]
    fn unrepresentable_enforced_arguments_fail_instead_of_installing_a_fallback() {
        let request = request(json!({
            "tools": [{"type": "function", "function": {
                "name": "first", "strict": true,
                "parameters": {"type": "object", "additionalProperties": false, "enum": ["Paris"]}
            }}]
        }));
        let error = build(&request, false).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("invalid Ergo arguments for tool \"first\""),
            "{error:#}"
        );
        assert!(format!("{error:#}").contains("no valid object values"));
    }

    #[test]
    fn disabled_or_absent_tools_preserve_standalone_json_response_constraints() {
        for extra in [
            json!({"tool_choice": "none", "response_format": {"type": "json_object"}}),
            json!({"tools": null, "response_format": {"type": "json_object"}}),
        ] {
            assert_eq!(build(&request(extra), false).unwrap(), None);
        }
    }

    #[test]
    fn active_tools_reject_competing_output_constraints() {
        for extra in [
            json!({"response_format": {"type": "json_object"}}),
            json!({"guided_regex": ".*"}),
        ] {
            assert!(build(&request(extra), false).is_err());
        }
    }
}
