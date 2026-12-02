// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP Service for Dynamo LLM
//!
//! The primary purpose of this crate is to service the dynamo-llm protocols via OpenAI compatible HTTP endpoints. This component
//! is meant to be a gateway/ingress into the Dynamo LLM Distributed Runtime.
//!
//! In order to create a common pattern, the HttpService forwards the incoming OAI Chat Request or OAI Completion Request to the
//! to a model-specific engines.  The engines can be attached and detached dynamically using the [`ModelManager`](dynamo_discovery::ModelManager).
//!
//! Note: All requests, whether the client requests `stream=true` or `stream=false`, are propagated downstream as `stream=true`.
//! This enables use to handle only 1 pattern of request-response in the downstream services. Non-streaming user requests are
//! aggregated by the HttpService and returned as a single response.
//!
//! TODO(): Add support for model-specific metadata and status. Status will allow us to return a 503 when the model is supposed
//! to be ready, but there is a problem with the model.
//!
//! The [`service_v2::HttpService`] can be further extended to host any [`axum::Router`] using the [`service_v2::HttpServiceConfigBuilder`].

mod anthropic;
mod batch_proxy;
mod decision_lifecycle;
mod image_edits;
mod image_omission;
pub mod metadata;
mod openai;
mod transcriptions;

pub mod busy_threshold;
pub mod disconnect;
pub(crate) mod error;
pub mod format_generate;
pub mod frontend_extension;

pub mod health;
pub mod metrics;
pub mod openapi_docs;
pub mod realtime;
pub mod response_headers;
pub mod router_policy;
pub mod service_v2;
pub mod systemone;
#[cfg(test)]
mod unified_replay_tests;
mod worker_metrics;

pub use axum;
pub use frontend_extension::{
    FrontendExtensionContext, FrontendRouteExtension, FrontendRouteSet,
    validate_extension_route_method, validate_extension_route_path,
};

use dynamo_frontend_protocols::openai::{
    ParsingOptions,
    chat_completions::{NvCreateChatCompletionRequest, is_thinking_control_key},
};
use dynamo_model_card::frontend_config::ChatTemplateDefaults;
use dynamo_preprocessor::OpenAIPreprocessor;

use dynamo_protocols::types::ChatCompletionToolChoiceOption;
use dynamo_runtime::error::DynamoError;

/// Apply the request-level tool-call gates shared by the HTTP protocol handlers.
fn apply_request_tool_call_parsing_options(
    mut parsing_options: ParsingOptions,
    request: &NvCreateChatCompletionRequest,
) -> Result<ParsingOptions, DynamoError> {
    let unified_family =
        dynamo_frontend_protocols::openai::chat_completions::unified_parser::selected_batch_family(
            parsing_options.tool_call_parser.as_deref(),
            parsing_options.reasoning_parser.as_deref(),
        );
    parsing_options.reasoning_disabled = OpenAIPreprocessor::request_disables_reasoning_with_family(
        request,
        parsing_options.tool_call_parser.as_deref(),
        parsing_options.reasoning_parser.as_deref(),
        parsing_options.default_thinking_mode.as_deref(),
        unified_family,
    );
    parsing_options.structured_response =
        OpenAIPreprocessor::has_structured_response_format(request);
    parsing_options.tool_choice = request.inner.tool_choice.clone();
    let tool_call_parsing_enabled = OpenAIPreprocessor::tool_call_parsing_enabled(request);
    let tool_choice = request
        .inner
        .tool_choice
        .as_ref()
        .unwrap_or(&ChatCompletionToolChoiceOption::Auto);
    let converted_tool_choice = dynamo_preprocessor::tool_choice::convert_tool_choice(tool_choice);
    let effective_tools = dynamo_preprocessor::tool_choice::effective_tools(&request.inner)?;
    let converted_tools = dynamo_preprocessor::tool_choice::convert_tools(effective_tools.as_ref());
    let structural_tag_config = parsing_options.structural_tag.as_ref();
    let has_structured_output = request
        .inner
        .response_format
        .as_ref()
        .is_some_and(|format| !matches!(format, dynamo_protocols::types::ResponseFormat::Text));
    let mut uses_structural_tag = dynamo_preprocessor::structural_tag::structural_tag_decision(
        (
            parsing_options.tool_call_parser.as_deref(),
            parsing_options.reasoning_parser.as_deref(),
        ),
        &converted_tool_choice,
        &converted_tools,
        request.inner.parallel_tool_calls,
        structural_tag_config,
        has_structured_output,
        parsing_options.exclude_tools_when_tool_choice_none,
    )?
    .is_required();
    let is_forced_tool_choice = matches!(
        tool_choice,
        ChatCompletionToolChoiceOption::Required | ChatCompletionToolChoiceOption::Named(_)
    );
    if !uses_structural_tag
        && !is_forced_tool_choice
        && has_structured_output
        && !dynamo_preprocessor::tool_choice::has_explicit_guided_decoding(request)
        && let Some((parser_name, _)) =
            dynamo_preprocessor::structural_tag::SelectedStructuralTagBuilder::for_unified_parser(
                parsing_options.tool_call_parser.as_deref(),
                parsing_options.reasoning_parser.as_deref(),
            )
    {
        let reasoning_boundary = if parsing_options.backend_defers_structured_output_reasoning {
            dynamo_preprocessor::structural_tag::ResolvedReasoningBoundary::Backend
        } else {
            dynamo_preprocessor::structural_tag::ResolvedReasoningBoundary::StructuralTag
        };
        if dynamo_preprocessor::tool_choice::uses_standalone_structured_output_tag(
            parser_name,
            !parsing_options.reasoning_disabled,
            reasoning_boundary,
            structural_tag_config.is_some(),
        ) {
            uses_structural_tag = true;
        }
    }
    let guided_tool_constraint =
        dynamo_preprocessor::tool_choice::guided_tool_constraint_with_effective_tools(
            request,
            parsing_options.tool_call_parser.as_deref(),
            parsing_options.reasoning_parser.as_deref(),
            unified_family,
            uses_structural_tag,
            effective_tools.as_ref(),
        )?;
    Ok(parsing_options
        .with_guided_tool_constraint(guided_tool_constraint)
        .with_tool_call_parsing_enabled(tool_call_parsing_enabled)
        .with_tools(converted_tools))
}

/// Layer the frontend's default chat template kwargs under the request's own. The chat
/// handlers call this before they resolve thinking controls, so every later reader sees
/// the merged request.
pub fn apply_chat_template_defaults(
    defaults: &ChatTemplateDefaults,
    request: &mut NvCreateChatCompletionRequest,
) {
    let Some(defaults) = defaults.default_chat_template_kwargs() else {
        return;
    };
    // As in vLLM `merge_kwargs`: a null or "auto" request value leaves the key unset.
    if let Some(args) = request.chat_template_args.as_mut() {
        args.retain(|_, value| !(value.is_null() || value.as_str() == Some("auto")));
    }
    // The thinking keys are dialects of one control, so a request control in any
    // dialect replaces all of them.
    let request_controls_thinking = request.thinking.is_some()
        || request.inner.reasoning_effort.is_some()
        || request
            .chat_template_args
            .as_ref()
            .is_some_and(|args| args.keys().any(|key| is_thinking_control_key(key)));
    let mut defaults = defaults
        .iter()
        .filter(|(key, _)| !(request_controls_thinking && is_thinking_control_key(key)))
        .peekable();
    if defaults.peek().is_none() {
        return;
    }
    let args = request
        .chat_template_args
        .get_or_insert_with(Default::default);
    for (key, value) in defaults {
        args.entry(key.clone()).or_insert_with(|| value.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_frontend_protocols::openai::GuidedToolConstraint;
    use serde_json::{Value, json};

    #[test]
    fn raw_batch_reasoning_policy_respects_deployment_default_and_client_override() {
        // Reasoning selector only: the Gemma 4 tool-call parser keeps reasoning on.
        let mut options = ParsingOptions::new(None, Some("gemma4".to_string()));
        options.default_thinking_mode = Some("enabled".to_string());
        assert!(
            !apply_request_tool_call_parsing_options(options.clone(), &request(json!("auto")))
                .unwrap()
                .reasoning_disabled
        );
        let mut disabled = request(json!("auto"));
        disabled.thinking = Some(json!(false));
        assert!(
            apply_request_tool_call_parsing_options(options, &disabled)
                .unwrap()
                .reasoning_disabled
        );
    }

    #[test]
    fn frontend_thinking_default_reaches_reasoning_policy() {
        // Kimi K2.5 reasons unless the request or a default turns thinking off.
        let options = ParsingOptions::new(None, Some("kimi_k25".to_string()));
        let reasoning_disabled = |defaults: &ChatTemplateDefaults, kwargs: Value| {
            let mut req = request(json!("auto"));
            req.chat_template_args = serde_json::from_value(kwargs).unwrap();
            apply_chat_template_defaults(defaults, &mut req);
            req.normalize_reasoning_template_args().unwrap();
            apply_request_tool_call_parsing_options(options.clone(), &req)
                .unwrap()
                .reasoning_disabled
        };
        let mut defaults = ChatTemplateDefaults::default();
        assert!(!reasoning_disabled(&defaults, Value::Null));
        defaults.set_default_chat_template_kwargs(
            json!({"enable_thinking": false}).as_object().cloned(),
        );
        assert!(reasoning_disabled(&defaults, Value::Null));
        for unset in [Value::Null, json!("auto")] {
            assert!(reasoning_disabled(
                &defaults,
                json!({"enable_thinking": unset})
            ));
            assert!(reasoning_disabled(
                &defaults,
                json!({"reasoning_effort": unset})
            ));
        }
        assert!(!reasoning_disabled(
            &defaults,
            json!({"enable_thinking": true})
        ));
    }

    #[test]
    fn muse_auto_batch_reasoning_policy_honors_disabled_request() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::muse_auto_batch_reasoning_policy_honors_disabled_request"
            ),
            &[(
                dynamo_runtime::config::environment_names::llm::DYN_PARSER_VERSION,
                "auto",
            )],
        ) {
            return;
        }

        let mut req = request(json!("auto"));
        req.chat_template_args = Some(std::collections::HashMap::from([(
            "thinking".to_string(),
            json!(false),
        )]));
        let result = apply_request_tool_call_parsing_options(
            ParsingOptions::new(Some("muse_glimmer".to_string()), None),
            &req,
        )
        .unwrap();

        assert!(result.reasoning_disabled);
    }

    #[test]
    fn structured_response_schema_roots_reconstruct_response_policy() {
        for kind in ["object", "array", "string", "number", "boolean", "null"] {
            let req: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                "model":"test", "messages":[{"role":"user", "content":"answer"}],
                "response_format":{"type":"json_schema", "json_schema":{"name":"answer", "schema":{"type":kind}}}
            })).unwrap();
            let result = apply_request_tool_call_parsing_options(
                ParsingOptions::new(Some("qwen3".into()), Some("qwen3".into())),
                &req,
            )
            .unwrap();
            assert!(result.structured_response, "{kind}");
            assert_eq!(
                result.guided_tool_constraint,
                GuidedToolConstraint::None,
                "{kind}"
            );
        }
    }

    #[test]
    fn unified_request_controls_use_canonical_family_for_each_selector_shape() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::unified_request_controls_use_canonical_family_for_each_selector_shape"
            ),
            &[(
                dynamo_runtime::config::environment_names::llm::DYN_PARSER_VERSION,
                "2",
            )],
        ) {
            return;
        }
        for selector in dynamo_model_card::parser_family::FAMILY_NAMES.iter() {
            let family = dynamo_model_card::parser_family::canonical_family(selector).unwrap();
            for (tool, reasoning) in [
                (Some(*selector), None),
                (None, Some(*selector)),
                (Some(*selector), Some(*selector)),
            ] {
                for thinking in [None, Some(false), Some(true)] {
                    let mut req = request(json!("auto"));
                    req.thinking = thinking.map(|value| json!(value));
                    req.normalize_reasoning_template_args().unwrap();
                    let options =
                        ParsingOptions::new(tool.map(str::to_owned), reasoning.map(str::to_owned));
                    let result = apply_request_tool_call_parsing_options(options, &req).unwrap();
                    assert_eq!(
                        result.reasoning_disabled,
                        match family {
                            "gpt_oss" => false,
                            "glm47" => false,
                            "beam" => false,
                            // Kept on with the Gemma 4 tool-call parser.
                            "gemma4" => thinking != Some(true) && tool.is_none(),
                            // Spark's template has no reasoning-off mode; keep parsing
                            // its private channel even when thinking=false is requested.
                            "muse_spark" => false,
                            "mistral_4" => false,
                            _ => thinking == Some(false),
                        },
                        "{selector} {tool:?} {reasoning:?} {thinking:?}"
                    );
                }
            }
        }
    }

    // A non-streaming forced choice on the Unified mistral_4 family must re-read
    // the aggregated native output, not hand it to the guided-JSON reader.
    #[tokio::test]
    async fn unified_mistral_forced_choices_batch_native_calls() {
        use dynamo_frontend_protocols::openai::chat_completions::aggregator::DeltaAggregator;
        use dynamo_runtime::protocols::annotated::Annotated;
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::unified_mistral_forced_choices_batch_native_calls"
            ),
            &[],
        ) {
            return;
        }
        let raw =
            r#"[THINK]need the weather[/THINK][TOOL_CALLS]get_weather[ARGS]{"location":"Paris"}"#;
        let options = apply_request_tool_call_parsing_options(
            ParsingOptions::new(Some("mistral".into()), Some("mistral".into())),
            &request(json!({"type": "function", "function": {"name": "get_weather"}})),
        )
        .unwrap();
        assert_eq!(options.guided_tool_constraint, GuidedToolConstraint::None);
        let chunk = serde_json::from_value(json!({"id":"test", "object":"chat.completion.chunk",
            "created":0, "model":"test", "choices":[{"index":0,
            "delta":{"content":raw}, "finish_reason":"stop"}]}))
        .unwrap();

        let result = DeltaAggregator::apply(
            futures::stream::iter([Annotated::from_data(chunk)]),
            options,
        )
        .await
        .unwrap();

        let choice = &result.inner.choices[0];
        assert_eq!(
            choice.message.reasoning_content.as_deref(),
            Some("need the weather")
        );
        let calls = choice.message.tool_calls.as_ref().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].function.arguments).unwrap(),
            json!({"location": "Paris"})
        );
    }

    #[test]
    fn unified_deepseek_retains_renderer_chat_and_thinking_modes() {
        for family in ["deepseek_v4", "deepseek-v4", "deepseek_v41"] {
            for mode in ["chat", "thinking"] {
                let mut req = request(json!("auto"));
                req.chat_template_args = Some(std::collections::HashMap::from([(
                    "thinking_mode".to_owned(),
                    json!(mode),
                )]));
                let options = ParsingOptions::new(Some(family.into()), Some(family.into()));
                let result = apply_request_tool_call_parsing_options(options, &req).unwrap();
                assert_eq!(result.reasoning_disabled, mode == "chat", "{family} {mode}");
            }
        }
    }

    fn request(tool_choice: Value) -> NvCreateChatCompletionRequest {
        let value = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "test"}],
            "tool_choice": tool_choice,
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"]
                    }
                }
            }]
        });
        serde_json::from_value(value).expect("request must deserialize")
    }

    fn dynamic_request(tool_choice: Option<Value>) -> NvCreateChatCompletionRequest {
        let mut value = json!({
            "model": "test-model",
            "messages": [
                {
                    "role": "system",
                    "content": "",
                    "tools": [{
                        "name": "lookup",
                        "parameters": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"],
                            "additionalProperties": false
                        },
                        "strict": true
                    }]
                },
                {"role": "user", "content": "test"}
            ]
        });
        if let Some(tool_choice) = tool_choice {
            value["tool_choice"] = tool_choice;
        }
        serde_json::from_value(value).expect("dynamic request must deserialize")
    }

    #[test]
    fn kimi_k3_dynamic_tools_enable_response_parsing_without_a_top_level_sentinel() {
        let parsing_options = ParsingOptions {
            tool_call_parser: Some("kimi_k3".to_string()),
            ..Default::default()
        };
        let result =
            apply_request_tool_call_parsing_options(parsing_options, &dynamic_request(None))
                .expect("dynamic tools must configure parsing");

        assert!(!result.suppress_tool_calls);
        assert_eq!(result.tools.len(), 1);
        assert_eq!(result.tools[0].name, "lookup");
        assert_eq!(result.tools[0].strict, Some(true));
    }

    #[test]
    fn kimi_k3_named_dynamic_tool_uses_structural_tag_policy() {
        let parsing_options = ParsingOptions {
            tool_call_parser: Some("kimi_k3".to_string()),
            ..Default::default()
        };
        let result = apply_request_tool_call_parsing_options(
            parsing_options,
            &dynamic_request(Some(
                json!({"type": "function", "function": {"name": "lookup"}}),
            )),
        )
        .expect("named dynamic tool choice must configure parsing");

        assert!(!result.suppress_tool_calls);
        assert_eq!(
            result.guided_tool_constraint,
            GuidedToolConstraint::StructuralTag
        );
        assert_eq!(result.tools.len(), 1);
        assert_eq!(result.tools[0].name, "lookup");
    }

    #[test]
    fn dynamic_tools_with_tool_choice_none_still_suppress_calls() {
        let parsing_options = ParsingOptions {
            tool_call_parser: Some("kimi_k3".to_string()),
            ..Default::default()
        };
        let result = apply_request_tool_call_parsing_options(
            parsing_options,
            &dynamic_request(Some(json!("none"))),
        )
        .expect("tool_choice none must remain valid");

        assert!(result.suppress_tool_calls);
        assert_eq!(result.guided_tool_constraint, GuidedToolConstraint::None);
        assert_eq!(
            result.tools.len(),
            1,
            "declarations remain available to parsers"
        );
    }

    // A Kimi K2 pair with a forced/named tool_choice must resolve to the real
    // structural-tag decision computed by the single shared owner,
    // `structural_tag::structural_tag_decision`, not to a second, independently
    // reconstructed decision. `apply_tool_choice_structural_tag` is the in-process
    // preprocessing owner that consults the same shared function; this HTTP-layer
    // helper must agree with it, including when the parser registry does or does not
    // actually have a builder for the parser (see `structural_tag_decision`'s own
    // doc comment for why eligibility and registry-availability are bundled into one
    // value rather than checked independently).
    #[test]
    fn kimi_k2_required_resolves_to_the_real_structural_tag_decision() {
        let parsing_options = ParsingOptions {
            tool_call_parser: Some("kimi_k2".to_string()),
            ..Default::default()
        };
        let result =
            apply_request_tool_call_parsing_options(parsing_options, &request(json!("required")))
                .expect("kimi_k2 + required must resolve a constraint");
        assert_eq!(
            result.guided_tool_constraint,
            GuidedToolConstraint::StructuralTag,
            "kimi_k2 + required must retain its native structural tag when mode is off"
        );
    }

    #[test]
    fn kimi_k2_named_resolves_to_the_real_structural_tag_decision() {
        let parsing_options = ParsingOptions {
            tool_call_parser: Some("kimi_k2".to_string()),
            ..Default::default()
        };
        let named = json!({"type": "function", "function": {"name": "get_weather"}});
        let result = apply_request_tool_call_parsing_options(parsing_options, &request(named))
            .expect("kimi_k2 + named must resolve a constraint");
        assert_eq!(
            result.guided_tool_constraint,
            GuidedToolConstraint::StructuralTag,
            "kimi_k2 + a named tool choice must retain its native structural tag when mode is off"
        );
    }

    // Non-structural-tag parsers must be unaffected by this fix: they still get a
    // reconstructed JSON-schema constraint for a forced tool_choice.
    #[test]
    fn non_structural_tag_parser_still_gets_guided_json_required() {
        let parsing_options = ParsingOptions {
            tool_call_parser: Some("hermes".to_string()),
            ..Default::default()
        };
        let result =
            apply_request_tool_call_parsing_options(parsing_options, &request(json!("required")))
                .expect("hermes + required must resolve a constraint");
        assert_eq!(
            result.guided_tool_constraint,
            GuidedToolConstraint::GuidedJsonRequired
        );
    }

    // The registry-builder gap this test suite exists to close: a non-Kimi parser
    // (qwen3_coder, which the parser registry does register a structural-tag builder
    // for) with a forced tool_choice must still resolve to `StructuralTag` once the
    // operator has configured structural tags — matching the real preprocessing
    // path, not the narrower Kimi-only reconstruction this helper used before
    // this fix.
    #[test]
    fn operator_enabled_mode_resolves_structural_tag_for_a_non_kimi_parser() {
        let parsing_options = ParsingOptions {
            tool_call_parser: Some("qwen3_coder".to_string()),
            structural_tag: Some(Default::default()),
            ..Default::default()
        };
        let result =
            apply_request_tool_call_parsing_options(parsing_options, &request(json!("required")))
                .expect("qwen3_coder + required must resolve a constraint");
        assert_eq!(
            result.guided_tool_constraint,
            GuidedToolConstraint::StructuralTag,
            "an operator-configured structural tag must apply to any registry-supported \
             parser, not only the Kimi-intrinsic case"
        );
    }

    #[test]
    fn harmony_v1_ignores_advertised_structural_tags_when_reconstructing_tool_constraints() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::harmony_v1_ignores_advertised_structural_tags_when_reconstructing_tool_constraints"
            ),
            &[(
                dynamo_runtime::config::environment_names::llm::DYN_PARSER_VERSION,
                "1",
            )],
        ) {
            return;
        }
        for parser in ["harmony", "gpt_oss"] {
            for (choice, expected) in [
                (json!("auto"), GuidedToolConstraint::None),
                (json!("none"), GuidedToolConstraint::None),
                (json!("required"), GuidedToolConstraint::GuidedJsonRequired),
                (
                    json!({"type":"function","function":{"name":"get_weather"}}),
                    GuidedToolConstraint::GuidedJsonNamed {
                        tool_name: "get_weather".to_string(),
                    },
                ),
            ] {
                let options = ParsingOptions {
                    tool_call_parser: Some(parser.to_string()),
                    structural_tag: Some(Default::default()),
                    ..Default::default()
                };
                let result =
                    apply_request_tool_call_parsing_options(options, &request(choice)).unwrap();
                assert_eq!(result.guided_tool_constraint, expected, "{parser}");
            }
        }
    }

    #[test]
    fn gpt_oss_v2_reconstructs_required_parallel_arrays_separately_from_native_calls() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::gpt_oss_v2_reconstructs_required_parallel_arrays_separately_from_native_calls"
            ),
            &[(
                dynamo_runtime::config::environment_names::llm::DYN_PARSER_VERSION,
                "2",
            )],
        ) {
            return;
        }
        for parser in ["harmony", "gpt_oss"] {
            for (choice, parallel, expected) in [
                (
                    json!("required"),
                    None,
                    GuidedToolConstraint::GuidedJsonRequired,
                ),
                (
                    json!("required"),
                    Some(true),
                    GuidedToolConstraint::GuidedJsonRequired,
                ),
                (
                    json!("required"),
                    Some(false),
                    GuidedToolConstraint::StructuralTag,
                ),
                (
                    json!("auto"),
                    Some(true),
                    GuidedToolConstraint::StructuralTag,
                ),
                (
                    json!({"type":"function","function":{"name":"get_weather"}}),
                    None,
                    GuidedToolConstraint::StructuralTag,
                ),
            ] {
                let options = ParsingOptions {
                    tool_call_parser: Some(parser.to_string()),
                    structural_tag: Some(dynamo_model_card::local_model::runtime_config::StructuralTagConfig {
                        scope: dynamo_model_card::local_model::runtime_config::StructuralTagScope::Always,
                        ..Default::default()
                    }),
                    ..Default::default()
                };
                let mut request = request(choice);
                request.inner.parallel_tool_calls = parallel;
                let result = apply_request_tool_call_parsing_options(options, &request).unwrap();
                assert_eq!(
                    result.guided_tool_constraint, expected,
                    "{parser} {parallel:?}"
                );
            }
        }
    }

    // The low-level ParsingOptions default remains conservative. Regular
    // workers explicitly publish the deployment-facing On/Always policy;
    // native sidecars without an operator configuration retain optional tags OFF.
    #[test]
    fn parsing_options_default_mode_off_does_not_resolve_structural_tag() {
        let parsing_options = ParsingOptions {
            tool_call_parser: Some("qwen3_coder".to_string()),
            ..Default::default()
        };
        let result =
            apply_request_tool_call_parsing_options(parsing_options, &request(json!("required")))
                .expect("qwen3_coder + required (mode off) must resolve a constraint");
        assert_ne!(
            result.guided_tool_constraint,
            GuidedToolConstraint::StructuralTag
        );
    }

    #[test]
    fn kimi_k3_standalone_response_format_reconstructs_structural_tag_on_non_gating_backend() {
        let req: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "answer"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {"type": "object", "properties": {"a": {"type": "integer"}}}
                }
            }
        }))
        .expect("request must deserialize");

        let non_gating = ParsingOptions {
            tool_call_parser: Some("kimi_k3".to_string()),
            reasoning_parser: Some("kimi_k3".to_string()),
            structural_tag: Some(Default::default()),
            backend_defers_structured_output_reasoning: false,
            ..Default::default()
        };
        let result = apply_request_tool_call_parsing_options(non_gating, &req).unwrap();
        assert!(result.suppress_tool_calls);
        assert!(result.structured_response);
        assert_eq!(
            result.guided_tool_constraint,
            GuidedToolConstraint::StructuralTag
        );
        assert!(result.guided_tool_constraint.frames_structured_answer());

        let tags_disabled = ParsingOptions {
            tool_call_parser: Some("kimi_k3".to_string()),
            reasoning_parser: Some("kimi_k3".to_string()),
            structural_tag: None,
            backend_defers_structured_output_reasoning: false,
            ..Default::default()
        };
        let result = apply_request_tool_call_parsing_options(tags_disabled, &req).unwrap();
        assert_eq!(result.guided_tool_constraint, GuidedToolConstraint::None);

        let gating = ParsingOptions {
            tool_call_parser: Some("kimi_k3".to_string()),
            reasoning_parser: Some("kimi_k3".to_string()),
            structural_tag: Some(Default::default()),
            backend_defers_structured_output_reasoning: true,
            ..Default::default()
        };
        let result = apply_request_tool_call_parsing_options(gating, &req).unwrap();
        assert_eq!(result.guided_tool_constraint, GuidedToolConstraint::None);

        let mut no_think_req = req.clone();
        no_think_req.chat_template_args = Some(
            [("thinking".to_string(), json!(false))]
                .into_iter()
                .collect(),
        );
        let non_gating = ParsingOptions {
            tool_call_parser: Some("kimi_k3".to_string()),
            reasoning_parser: Some("kimi_k3".to_string()),
            structural_tag: Some(Default::default()),
            backend_defers_structured_output_reasoning: false,
            ..Default::default()
        };
        let result = apply_request_tool_call_parsing_options(non_gating, &no_think_req).unwrap();
        assert!(result.reasoning_disabled);
        assert_eq!(result.guided_tool_constraint, GuidedToolConstraint::None);
    }

    #[test]
    fn tools_with_structured_output_are_classified_as_structural_tag() {
        let mut request = request(json!("auto"));
        request.inner.response_format = Some(
            serde_json::from_value(json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "response",
                    "schema": {"type": "object"}
                }
            }))
            .expect("response_format must deserialize"),
        );
        let config = dynamo_model_card::local_model::runtime_config::StructuralTagConfig {
            allow_tool_calls_with_structured_output: true,
            ..Default::default()
        };
        let parsing_options = ParsingOptions {
            tool_call_parser: Some("qwen3_coder".to_string()),
            structural_tag: Some(config),
            ..Default::default()
        };

        let result = apply_request_tool_call_parsing_options(parsing_options, &request)
            .expect("tools with structured output must resolve a constraint");

        assert_eq!(
            result.guided_tool_constraint,
            GuidedToolConstraint::StructuralTag
        );
    }

    // `tool_choice: none` must never leave the client able to observe a tool call or
    // a tool-call finish reason, regardless of the operator's structural-tag policy or
    // exclusion setting. The real preprocessing path may install a ban tag at
    // generation time for `none` (which is a request-time generation constraint on
    // the engine, tracked separately from this field), but that must not surface as
    // a guided-tool-output-parsing constraint here: `with_tool_call_parsing_enabled`
    // (called unconditionally by this function, below) always suppresses tool-call
    // output and resets `guided_tool_constraint` to `None` whenever tool-call parsing
    // is disabled, which `tool_choice: none` always is. Covering both the ban-enabled
    // and default-exclusion configurations proves this safety invariant holds either
    // way, not just in the configuration that happens not to trigger the ban path.
    #[test]
    fn tool_choice_none_never_exposes_tool_calls_regardless_of_ban_tag_configuration() {
        for exclude_tools_when_tool_choice_none in [true, false] {
            let parsing_options = ParsingOptions {
                tool_call_parser: Some("qwen3_coder".to_string()),
                structural_tag: Some(Default::default()),
                exclude_tools_when_tool_choice_none,
                ..Default::default()
            };
            let result =
                apply_request_tool_call_parsing_options(parsing_options, &request(json!("none")))
                    .expect("tool_choice=none must resolve a constraint");
            assert_eq!(
                result.guided_tool_constraint,
                GuidedToolConstraint::None,
                "tool_choice=none must never report a guided-tool-output constraint \
                 (exclude_tools_when_tool_choice_none={exclude_tools_when_tool_choice_none})"
            );
            assert!(
                result.suppress_tool_calls,
                "tool_choice=none must suppress tool calls \
                 (exclude_tools_when_tool_choice_none={exclude_tools_when_tool_choice_none})"
            );
        }
    }

    // `guided_tool_constraint` must validate the forced choice against the real
    // `tools` list via `get_json_schema_from_tools` (the same function
    // `apply_tool_choice_guided_decoding` calls at request-preprocessing time)
    // instead of unconditionally installing a JSON-schema constraint. A
    // `tool_choice: "required"` request with an empty `tools` list has nothing to
    // constrain against and must be rejected, not silently resolved to
    // `GuidedJsonRequired`.
    #[test]
    fn required_tool_choice_with_empty_tools_is_rejected() {
        let value = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "test"}],
            "tool_choice": "required",
            "tools": []
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(value).expect("request must deserialize");
        let parsing_options = ParsingOptions {
            tool_call_parser: Some("hermes".to_string()),
            ..Default::default()
        };
        let result = apply_request_tool_call_parsing_options(parsing_options, &request);
        assert!(
            result.is_err(),
            "tool_choice=required with no tools must not resolve to a bogus GuidedJsonRequired"
        );
    }

    // A named tool_choice that references a tool absent from `tools` is equally
    // unvalidatable and must also be rejected rather than resolved to a
    // constraint for a tool the request never declared.
    #[test]
    fn named_tool_choice_for_absent_tool_is_rejected() {
        let value = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "test"}],
            "tool_choice": {"type": "function", "function": {"name": "does_not_exist"}},
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"]
                    }
                }
            }]
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(value).expect("request must deserialize");
        let parsing_options = ParsingOptions {
            tool_call_parser: Some("hermes".to_string()),
            ..Default::default()
        };
        let result = apply_request_tool_call_parsing_options(parsing_options, &request);
        assert!(
            result.is_err(),
            "a named tool_choice for a tool absent from `tools` must not resolve to a \
             bogus constraint"
        );
    }

    // Regression for the CodeRabbit finding on PR #12576 (review comment 3836534587,
    // filed against this file): `structural_tag_decision` returned `Required`
    // without checking `tools`, so `guided_tool_constraint` skipped
    // `get_json_schema_from_tools` entirely for the STRUCTURAL-TAG branch (it
    // short-circuits to `Ok(StructuralTag)` whenever `uses_structural_tag` is true,
    // without building or validating anything). The two `hermes` tests above only
    // ever exercised the non-structural-tag JSON-schema fallback, which already
    // validated correctly — they never covered the actual bug. Kimi K2 is the
    // structural-tag-intrinsic parser, so this reproduces the real gap.
    #[test]
    fn kimi_k2_required_with_empty_tools_is_rejected() {
        let value = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "test"}],
            "tool_choice": "required",
            "tools": []
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(value).expect("request must deserialize");
        let parsing_options = ParsingOptions {
            tool_call_parser: Some("kimi_k2".to_string()),
            ..Default::default()
        };
        let result = apply_request_tool_call_parsing_options(parsing_options, &request);
        assert!(
            result.is_err(),
            "kimi_k2 + required with no tools must not resolve to StructuralTag"
        );
    }

    #[test]
    fn kimi_k2_named_tool_choice_for_absent_tool_is_rejected() {
        let value = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "test"}],
            "tool_choice": {"type": "function", "function": {"name": "does_not_exist"}},
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"]
                    }
                }
            }]
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(value).expect("request must deserialize");
        let parsing_options = ParsingOptions {
            tool_call_parser: Some("kimi_k2".to_string()),
            ..Default::default()
        };
        let result = apply_request_tool_call_parsing_options(parsing_options, &request);
        assert!(
            result.is_err(),
            "kimi_k2 + a named tool_choice for a tool absent from `tools` must not \
             resolve to StructuralTag"
        );
    }

    #[test]
    fn kimi_k3_named_tool_choice_for_absent_tool_is_rejected() {
        let value = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "test"}],
            "tool_choice": {"type": "function", "function": {"name": "does_not_exist"}},
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"]
                    }
                }
            }]
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(value).expect("request must deserialize");
        let parsing_options = ParsingOptions {
            tool_call_parser: Some("kimi_k3".to_string()),
            ..Default::default()
        };
        let result = apply_request_tool_call_parsing_options(parsing_options, &request);
        assert!(
            result.is_err(),
            "kimi_k3 + a named tool_choice for a tool absent from `tools` must not \
             resolve to StructuralTag"
        );
    }

    #[test]
    fn kimi_k3_required_with_empty_tools_is_rejected() {
        let value = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "test"}],
            "tool_choice": "required",
            "tools": []
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(value).expect("request must deserialize");
        let parsing_options = ParsingOptions {
            tool_call_parser: Some("kimi_k3".to_string()),
            ..Default::default()
        };
        let result = apply_request_tool_call_parsing_options(parsing_options, &request);
        assert!(
            result.is_err(),
            "kimi_k3 + required with no tools must be rejected before the XTML path"
        );
    }

    // Same gap, operator-enabled path: qwen3_coder only gets a structural tag when
    // structural tags are configured (it is not Kimi-intrinsic). Confirms the fix isn't
    // narrowly scoped to the two Kimi-intrinsic parsers.
    #[test]
    fn operator_enabled_qwen3_coder_required_with_empty_tools_is_rejected() {
        let value = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "test"}],
            "tool_choice": "required",
            "tools": []
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(value).expect("request must deserialize");
        let parsing_options = ParsingOptions {
            tool_call_parser: Some("qwen3_coder".to_string()),
            structural_tag: Some(Default::default()),
            ..Default::default()
        };
        let result = apply_request_tool_call_parsing_options(parsing_options, &request);
        assert!(
            result.is_err(),
            "operator-enabled qwen3_coder + required with no tools must not resolve \
             to StructuralTag"
        );
    }

    #[test]
    fn operator_enabled_qwen3_coder_named_tool_choice_for_absent_tool_is_rejected() {
        let value = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "test"}],
            "tool_choice": {"type": "function", "function": {"name": "does_not_exist"}},
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"]
                    }
                }
            }]
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(value).expect("request must deserialize");
        let parsing_options = ParsingOptions {
            tool_call_parser: Some("qwen3_coder".to_string()),
            structural_tag: Some(Default::default()),
            ..Default::default()
        };
        let result = apply_request_tool_call_parsing_options(parsing_options, &request);
        assert!(
            result.is_err(),
            "operator-enabled qwen3_coder + a named tool_choice for a tool absent from \
             `tools` must not resolve to StructuralTag"
        );
    }
}

/// Handler contract advertised by a route, independent of its configured URL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpenApiRouteKind {
    ChatCompletions,
    Completions,
    Embeddings,
    Responses,
    Decisions,
    SystemOne,
}

/// Documentation for a route, with optional handler-specific schema metadata.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RouteDoc {
    method: axum::http::Method,
    path: String,
    openapi_kind: Option<OpenApiRouteKind>,
}

impl std::fmt::Display for RouteDoc {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{} {}", self.method, self.path)
    }
}

impl RouteDoc {
    /// Describe a method/path without inferring a handler contract from its URL.
    pub fn new<T: Into<String>>(method: axum::http::Method, path: T) -> Self {
        RouteDoc {
            method,
            path: path.into(),
            openapi_kind: None,
        }
    }

    /// Associate this route with its handler contract, including at custom paths.
    /// Only POST operations currently consume this metadata.
    pub fn with_openapi_kind(mut self, kind: OpenApiRouteKind) -> Self {
        self.openapi_kind = Some(kind);
        self
    }

    /// Return the handler contract, if the registering router supplied one.
    pub fn openapi_kind(&self) -> Option<OpenApiRouteKind> {
        self.openapi_kind
    }

    /// Return the registered HTTP method.
    pub fn method(&self) -> &axum::http::Method {
        &self.method
    }

    /// Return the registered URL path, including any operator override.
    pub fn path(&self) -> &str {
        &self.path
    }
}

#[cfg(test)]
mod chat_template_defaults_tests {
    use super::*;

    fn template_defaults(kwargs: serde_json::Value) -> ChatTemplateDefaults {
        let mut defaults = ChatTemplateDefaults::default();
        defaults.set_default_chat_template_kwargs(kwargs.as_object().cloned());
        defaults
    }

    fn request(extra: serde_json::Value) -> NvCreateChatCompletionRequest {
        let mut body = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
        });
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        serde_json::from_value(body).unwrap()
    }

    #[test]
    fn chat_template_defaults_layers_defaults_under_request_kwargs() {
        let defaults = template_defaults(
            serde_json::json!({"clear_thinking": false, "preserve_thinking": true}),
        );
        let mut req = request(serde_json::json!({
            "chat_template_kwargs": {"preserve_thinking": false}
        }));
        apply_chat_template_defaults(&defaults, &mut req);
        assert_eq!(
            serde_json::to_value(req.chat_template_args).unwrap(),
            serde_json::json!({"clear_thinking": false, "preserve_thinking": false})
        );

        let mut req = request(serde_json::json!({}));
        apply_chat_template_defaults(&ChatTemplateDefaults::default(), &mut req);
        assert!(req.chat_template_args.is_none());
    }

    #[test]
    fn chat_template_defaults_thinking_defaults_yield_to_request_thinking_controls() {
        let defaults = template_defaults(
            serde_json::json!({"enable_thinking": false, "clear_thinking": false}),
        );

        let mut req = request(serde_json::json!({}));
        apply_chat_template_defaults(&defaults, &mut req);
        req.normalize_reasoning_template_args().unwrap();
        let args = req.chat_template_args.unwrap();
        assert_eq!(args.get("enable_thinking"), Some(&serde_json::json!(false)));
        assert_eq!(args.get("thinking"), Some(&serde_json::json!(false)));

        let mut req = request(serde_json::json!({"reasoning_effort": "high"}));
        apply_chat_template_defaults(&defaults, &mut req);
        req.normalize_reasoning_template_args().unwrap();
        let args = req.chat_template_args.unwrap();
        assert_eq!(args.get("enable_thinking"), Some(&serde_json::json!(true)));
        assert_eq!(args.get("clear_thinking"), Some(&serde_json::json!(false)));
    }

    #[test]
    fn chat_template_defaults_treats_null_and_auto_request_values_as_unset() {
        let defaults = template_defaults(
            serde_json::json!({"enable_thinking": false, "clear_thinking": false}),
        );
        for unset in [serde_json::Value::Null, serde_json::json!("auto")] {
            let mut req = request(serde_json::json!({
                "chat_template_kwargs": {"enable_thinking": unset, "reasoning_effort": unset, "x": unset}
            }));
            apply_chat_template_defaults(&defaults, &mut req);
            assert_eq!(
                serde_json::to_value(req.chat_template_args).unwrap(),
                serde_json::json!({"enable_thinking": false, "clear_thinking": false})
            );
        }

        let mut req = request(serde_json::json!({
            "chat_template_kwargs": {"enable_thinking": true}
        }));
        apply_chat_template_defaults(&defaults, &mut req);
        assert_eq!(
            serde_json::to_value(req.chat_template_args).unwrap(),
            serde_json::json!({"enable_thinking": true, "clear_thinking": false})
        );

        let mut req = request(serde_json::json!({
            "chat_template_kwargs": {"enable_thinking": null}
        }));
        apply_chat_template_defaults(&ChatTemplateDefaults::default(), &mut req);
        assert_eq!(
            serde_json::to_value(req.chat_template_args).unwrap(),
            serde_json::json!({"enable_thinking": null})
        );
    }
}
