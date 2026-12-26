// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prompt formatting (lib/frontend/preprocessor side).
//!
//! The reusable chat-template / prompt-formatting engine lives in the
//! standalone, runtime-free [`dynamo_renderer`] crate. This module holds only the
//! lib/preprocessor-local glue that can't live there:
//!   * keeps media-IO config off the rendering trait via [`MediaRequestExt`]
//!     (so `dynamo_renderer` need not depend on the media module),
//!   * adapts a [`ModelDeploymentCard`] into a [`PromptFormatter`]
//!     ([`prompt_formatter_from_mdc`]).
//!
//! Everything else imports from `dynamo_renderer` directly.

use std::sync::LazyLock;

use anyhow::{Context, Result};
use dynamo_runtime::config::{environment_names::llm as env_llm, parse_bool_opt};
use dynamo_runtime::error::{DynamoError, ErrorType};

use dynamo_renderer::model::{
    ChatTemplateFile, FormatterKind, FormatterSelection, load_hf_template,
};
use dynamo_renderer::{
    ChatTemplateContentFormat, ContextMixins, MediaPlaceholders, PromptFormatter,
};

use dynamo_frontend_protocols::openai::{
    chat_completions::NvCreateChatCompletionRequest, completions::NvCreateCompletionRequest,
};
use dynamo_frontend_protocols::unified::UnifiedRequest;
use dynamo_model_card::model_card::{
    ModelDeploymentCard, PromptFormatterArtifact, TekkenMetadata, TokenizerKind,
};

pub use dynamo_frontend_protocols::openai::responses::is_kimi_k3_prompt_hint;
pub(crate) use dynamo_frontend_protocols::openai::responses::{
    PromptToolHistory, ToolResultIndices,
};

/// lib/preprocessor-local extension carrying multimodal media-IO config. Kept off
/// [`dynamo_renderer::OAIChatLikeRequest`] so `dynamo_renderer` stays free of the media module;
/// the multimodal preprocessing path bounds on `OAIChatLikeRequest + MediaRequestExt`.
///
/// Opaque JSON: the frontend only interprets it when it owns decoding, so options
/// belonging to the worker pass through untouched.
pub trait MediaRequestExt {
    fn media_io_kwargs(&self) -> Option<&serde_json::Value>;
}

fn escaped_tool_text_buffer(size: Option<usize>) -> Result<String> {
    let allocation_error = || {
        DynamoError::builder()
            .error_type(ErrorType::Internal)
            .message("Could not reserve memory for escaped tool output")
            .build()
    };
    let mut buffer = String::new();
    buffer
        .try_reserve_exact(size.ok_or_else(allocation_error)?)
        .map_err(|_| allocation_error())?;
    Ok(buffer)
}

/// Encode binary NULs only in tool result text. In affected strings, quote existing
/// backslashes too, so an actual NUL and the characters `\u0000` remain distinguishable.
pub(super) fn escape_tool_output_nuls(messages: &mut serde_json::Value) -> Result<bool> {
    use serde_json::Value;

    fn escape(text: &mut String) -> Result<bool> {
        if !text.contains('\0') {
            return Ok(false);
        }

        let size = text.bytes().try_fold(text.len(), |size, byte| {
            size.checked_add(match byte {
                0 => 5,
                b'\\' => 1,
                _ => 0,
            })
        });
        let mut printable = escaped_tool_text_buffer(size)?;
        let mut start = 0;
        for (at, matched) in text.match_indices(['\\', '\0']) {
            printable.push_str(&text[start..at]);
            printable.push_str(if matched == "\\" { r"\\" } else { r"\u0000" });
            start = at + 1;
        }
        printable.push_str(&text[start..]);
        *text = printable;
        Ok(true)
    }

    let Some(messages) = messages.as_array_mut() else {
        return Ok(false);
    };
    let mut changed = false;
    for message in messages {
        if message["role"] != "tool" {
            continue;
        }
        match message.get_mut("content") {
            Some(Value::String(text)) => changed |= escape(text)?,
            Some(Value::Array(parts)) => {
                for part in parts {
                    if part["type"] == "text"
                        && let Some(Value::String(text)) = part.get_mut("text")
                    {
                        changed |= escape(text)?;
                    }
                }
            }
            _ => {}
        }
    }
    Ok(changed)
}

/// Object-only renderers (`glm47` or `tool_call_arguments_format: json_object`)
/// cannot render non-object arguments. Reject them before the renderer's
/// normalization substitutes `{}` for arrays or scalars. Errors name the
/// offending field path so clients can locate a bad call in long histories.
///
/// The borrowed variant walks typed messages and parses only the argument
/// strings, so request hot paths don't materialize the full chat history.
pub(crate) fn validate_object_only_tool_call_arguments_typed(
    messages: &[dynamo_protocols::types::ChatCompletionRequestMessage],
) -> Result<()> {
    use dynamo_protocols::types::ChatCompletionRequestMessage;
    for (message_index, message) in messages.iter().enumerate() {
        let ChatCompletionRequestMessage::Assistant(assistant) = message else {
            continue;
        };
        let Some(tool_calls) = &assistant.tool_calls else {
            continue;
        };
        for (tool_call_index, tool_call) in tool_calls.iter().enumerate() {
            let field = format!(
                "`messages[{message_index}].tool_calls[{tool_call_index}].function.arguments`"
            );
            validate_object_only_tool_call_argument_str(&field, &tool_call.function.arguments)?;
        }
    }
    Ok(())
}

/// Fallback for request types without typed messages.
pub(crate) fn validate_object_only_tool_call_arguments(
    messages_json: &serde_json::Value,
) -> Result<()> {
    let Some(messages) = messages_json.as_array() else {
        return Ok(());
    };
    for (message_index, message) in messages.iter().enumerate() {
        let Some(tool_calls) = message.get("tool_calls").and_then(|v| v.as_array()) else {
            continue;
        };
        for (tool_call_index, tc) in tool_calls.iter().enumerate() {
            let Some(args_str) = tc.pointer("/function/arguments").and_then(|v| v.as_str()) else {
                continue;
            };
            let field = format!(
                "`messages[{message_index}].tool_calls[{tool_call_index}].function.arguments`"
            );
            validate_object_only_tool_call_argument_str(&field, args_str)?;
        }
    }
    Ok(())
}

fn validate_object_only_tool_call_argument_str(field: &str, args_str: &str) -> Result<()> {
    if args_str.trim().is_empty() {
        return Ok(());
    }
    let parsed: serde_json::Value = serde_json::from_str(args_str)
        .map_err(|error| anyhow::anyhow!("{field} must be a valid JSON object string: {error}"))?;
    if !parsed.is_object() {
        anyhow::bail!("{field} must be a valid JSON object string");
    }
    Ok(())
}

impl MediaRequestExt for NvCreateChatCompletionRequest {
    fn media_io_kwargs(&self) -> Option<&serde_json::Value> {
        self.media_io_kwargs.as_ref()
    }
}

impl MediaRequestExt for NvCreateCompletionRequest {
    fn media_io_kwargs(&self) -> Option<&serde_json::Value> {
        None
    }
}

impl MediaRequestExt for UnifiedRequest {
    fn media_io_kwargs(&self) -> Option<&serde_json::Value> {
        self.inner.media_io_kwargs.as_ref()
    }
}

/// Process-wide Jinja control-token handling. Enabled unless explicitly
/// disabled. Read when the first prompt formatter is built.
static REQUEST_CONTROL_TOKENS_AS_TEXT: LazyLock<bool> = LazyLock::new(|| {
    std::env::var(env_llm::DYN_REQUEST_CONTROL_TOKENS_AS_TEXT)
        .ok()
        .as_deref()
        .and_then(parse_bool_opt)
        .unwrap_or(true)
});

/// Audio placeholder for models whose stock chat template renders `content`
/// only as a string, keyed by `config.json` `model_type`. The value is what
/// vLLM's `get_placeholder_str` returns for the model; `{n}` is the clip's
/// 1-based index in the conversation. Without it, the template's `+` fails on
/// an audio-plus-text content list.
fn audio_placeholder_for(model_type: &str) -> Option<&'static str> {
    match model_type {
        "qwen2_audio" => Some("Audio {n}: <|audio_bos|><|AUDIO|><|audio_eos|>"),
        _ => None,
    }
}

/// Build a [`PromptFormatter`] from a [`ModelDeploymentCard`].
///
/// Mistral checkpoints with a `tekken.json` tokenizer, and model families whose
/// HF repos ship no Jinja `chat_template`, get a native Rust formatter;
/// everything else loads the
/// HF `tokenizer_config.json` template (and any separate chat-template file)
/// and builds via [`PromptFormatter::from_parts_with_content_format`].
pub fn prompt_formatter_from_mdc(mdc: &ModelDeploymentCard) -> Result<PromptFormatter> {
    prompt_formatter_from_mdc_with(mdc, *REQUEST_CONTROL_TOKENS_AS_TEXT)
}

/// [`prompt_formatter_from_mdc`] with `DYN_REQUEST_CONTROL_TOKENS_AS_TEXT` given, not read.
pub(crate) fn prompt_formatter_from_mdc_with(
    mdc: &ModelDeploymentCard,
    request_control_tokens_as_text: bool,
) -> Result<PromptFormatter> {
    prompt_formatter_with_history_from_mdc_with(mdc, request_control_tokens_as_text)
        .map(|(formatter, _)| formatter)
}

pub(super) fn prompt_formatter_with_history_from_mdc(
    mdc: &ModelDeploymentCard,
) -> Result<(PromptFormatter, PromptToolHistory)> {
    prompt_formatter_with_history_from_mdc_with(mdc, *REQUEST_CONTROL_TOKENS_AS_TEXT)
}

fn prompt_formatter_with_history_from_mdc_with(
    mdc: &ModelDeploymentCard,
    request_control_tokens_as_text: bool,
) -> Result<(PromptFormatter, PromptToolHistory)> {
    // Keep model-card eligibility and verification here. The renderer only
    // needs version/settings, not the tokenizer or its deployment card.
    let tekken = mdc
        .tokenizer
        .as_ref()
        .and_then(TokenizerKind::tekken_file)
        .map(TekkenMetadata::from_checked_file)
        .transpose()?;
    let model_type = if tekken.is_none() {
        mdc.model_info
            .as_ref()
            .and_then(|info| info.get_model_info().ok())
            .map(|info| info.model_type())
    } else {
        None
    };

    let mut selection = FormatterSelection::default();
    selection.model_type = model_type.as_deref();
    selection.display_name = &mdc.display_name;
    selection.exclude_tools_when_tool_choice_none =
        mdc.runtime_config.exclude_tools_when_tool_choice_none;
    if let Some(metadata) = &tekken {
        selection.tekken = Some((
            metadata
                .version()
                .context("tekken.json has no numeric version")?,
            metadata.model_settings_builder(),
        ));
    }
    let load_hf = || {
        let artifact = mdc
            .prompt_formatter
            .as_ref()
            .context("MDC does not contain a prompt formatter")?;
        let PromptFormatterArtifact::HfTokenizerConfigJson(config) = artifact else {
            anyhow::bail!("prompt_formatter should not have type HfChatTemplate*");
        };
        let config = config.path().with_context(|| {
            format!(
                "HfTokenizerConfigJson for {} is a URL, cannot load",
                mdc.display_name
            )
        })?;
        let tokenizer = match &mdc.tokenizer {
            Some(TokenizerKind::HfTokenizerJson(file)) => file.path(),
            _ => None,
        };
        let standalone = match mdc.chat_template_file.as_ref() {
            Some(PromptFormatterArtifact::HfChatTemplateJinja { file, .. }) => Some((
                file,
                "HfChatTemplateJinja",
                ChatTemplateFile::Jinja as fn(_) -> _,
            )),
            Some(PromptFormatterArtifact::HfChatTemplateJson { file, .. }) => Some((
                file,
                "HfChatTemplateJson",
                ChatTemplateFile::Json as fn(_) -> _,
            )),
            _ => None,
        };
        let standalone = standalone
            .map(|(file, kind, wrap)| -> Result<_> {
                let path = file.path().with_context(|| {
                    format!("{kind} for {} is a URL, cannot load", mdc.display_name)
                })?;
                Ok(wrap(path.to_owned()))
            })
            .transpose()?;
        let template = load_hf_template(config, tokenizer, standalone.as_ref())?
            .with_request_control_tokens_as_text(request_control_tokens_as_text);
        let context = mdc
            .prompt_context
            .as_ref()
            .map_or_else(ContextMixins::default, |mixins| ContextMixins::new(mixins));
        Ok((template, context))
    };
    // Custom and standalone templates keep their own content handling.
    let audio_placeholder = model_type
        .as_deref()
        .map(str::to_lowercase)
        .as_deref()
        .and_then(audio_placeholder_for);
    let (formatter, kind) =
        if let (None, Some(audio)) = (mdc.chat_template_file.as_ref(), audio_placeholder) {
            let (template, context) = load_hf()?;
            let content_format = ChatTemplateContentFormat::String(MediaPlaceholders {
                audio: audio.to_string(),
                ..Default::default()
            });
            (
                PromptFormatter::from_parts_with_content_format(
                    template,
                    context,
                    mdc.runtime_config.exclude_tools_when_tool_choice_none,
                    content_format,
                )?,
                FormatterKind::HuggingFace,
            )
        } else {
            selection.select(load_hf)?
        };
    let history = if kind == FormatterKind::KimiK3 {
        PromptToolHistory::Positional
    } else {
        PromptToolHistory::AsProvided
    };
    Ok((formatter, history))
}

#[cfg(test)]
mod tests {

    #[test]
    fn tool_text_allocation_failures_are_internal() {
        use anyhow::Context;
        use dynamo_error::http::{
            ClientErrorAction, find_canonical_error_in_chain, http_action_for_error,
        };

        for size in [None, Some(usize::MAX)] {
            let error = super::escaped_tool_text_buffer(size)
                .context("Failed to apply prompt template")
                .unwrap_err();
            let error = find_canonical_error_in_chain(error.as_ref()).unwrap();
            assert!(error.public_message().is_none());
            assert!(matches!(
                http_action_for_error(error),
                ClientErrorAction::Respond { status, public_message: "Internal server error" }
                    if status.as_u16() == 500
            ));
        }
    }

    #[test]
    fn chat_allowed_tools_renders_catalog_and_constrains_generation_to_subset() {
        use dynamo_frontend_protocols::openai::{
            chat_completions::allowed_tools::AllowedToolsRequest, tools::get_json_schema_from_tools,
        };
        use dynamo_renderer::{ChatTemplate, ContextMixins, PromptFormatter};
        use serde_json::json;

        let template: ChatTemplate = serde_json::from_value(json!({
            "chat_template": "{% for tool in tools %}{{ tool.function.name }} {% endfor %}"
        }))
        .unwrap();
        let PromptFormatter::OAI(formatter) =
            PromptFormatter::from_parts(template, ContextMixins::new(&[]), true).unwrap();
        let wire: AllowedToolsRequest = serde_json::from_value(json!({
            "model": "test",
            "messages": [{"role": "user", "content": "Look it up"}],
            "tools": [
                {"type": "function", "function": {"name": "lookup"}},
                {"type": "function", "function": {"name": "delete"}}
            ],
            "tool_choice": {"type": "allowed_tools", "allowed_tools": {
                "mode": "required", "tools": [{"type": "function", "function": {"name": "lookup"}}]
            }}
        }))
        .unwrap();
        let (request, _) = wire.normalize().unwrap();
        assert_eq!(formatter.render(&request).unwrap().trim(), "lookup delete");
        let schema = get_json_schema_from_tools(
            request.inner.tool_choice.as_ref(),
            request.inner.tools.as_deref(),
            None,
        )
        .unwrap()
        .unwrap();
        let alternatives = schema["items"]["anyOf"].as_array().unwrap();
        assert_eq!(alternatives.len(), 1);
        assert_eq!(
            alternatives[0]["properties"]["name"]["enum"],
            json!(["lookup"])
        );
    }

    #[test]
    fn chat_tool_deferral_reaches_prompt_and_python_request() {
        use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest;
        use dynamo_renderer::{ChatTemplate, ContextMixins, PromptFormatter};
        use serde_json::json;

        let template =
            include_str!("../../protocols/tests/data/muse_spark_open_deferred_tools.jinja");
        let config: ChatTemplate =
            serde_json::from_value(json!({"chat_template": template})).unwrap();
        let PromptFormatter::OAI(formatter) =
            PromptFormatter::from_parts(config, ContextMixins::new(&[]), true).unwrap();

        for stream in [false, true] {
            for nested in [false, true] {
                let mut tool = json!({"type": "function", "function": {
                    "name": "lookup", "description": "Find support tickets",
                    "parameters": {"type": "object", "properties": {
                        "deferred_query": {"type": "string"}
                    }}
                }});
                if nested {
                    tool["function"]["defer_loading"] = json!(true);
                } else {
                    tool["defer_loading"] = json!(true);
                }
                let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                    "model": "muse_spark_open", "stream": stream,
                    "messages": [{"role": "user", "content": "Find a ticket"}],
                    "tools": [tool]
                }))
                .unwrap();
                assert!(request.responses_tools.is_none());
                let rendered = formatter.render(&request).unwrap();
                assert!(rendered.contains("[deferred: use tool_search to load full schema]"));
                assert!(!rendered.contains("deferred_query"), "{rendered}");
                let wire = serde_json::to_value(request).unwrap();
                assert_eq!(wire["tools"][0]["function"]["defer_loading"], json!(true));
            }
        }
    }

    #[test]
    fn object_only_tool_call_arguments_reject_non_objects() {
        let messages = |args: &str| {
            serde_json::json!([{
                "role": "assistant",
                "tool_calls": [{"function": {"name": "f", "arguments": args}}]
            }])
        };

        for args in [r#"{"a": 1}"#, "", "   \n"] {
            super::validate_object_only_tool_call_arguments(&messages(args)).unwrap();
        }
        for args in [
            "[1, 2, 3]",
            "42",
            r#""raw""#,
            "true",
            "null",
            "not-valid-json{",
        ] {
            let error = super::validate_object_only_tool_call_arguments(&messages(args))
                .expect_err("expected rejection");
            assert!(
                error
                    .to_string()
                    .contains("messages[0].tool_calls[0].function.arguments"),
                "expected field path for {args:?}: {error}"
            );
        }
    }

    #[test]
    fn object_only_tool_call_arguments_typed_matches_tree_validation() {
        use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest;
        use dynamo_renderer::OAIChatLikeRequest;

        for (args, expect_ok) in [
            (r#"{"a": 1}"#, true),
            ("", true),
            ("   \n", true),
            ("[1, 2, 3]", false),
            ("42", false),
            (r#""raw""#, false),
            ("true", false),
            ("null", false),
            ("not-valid-json{", false),
        ] {
            let request: NvCreateChatCompletionRequest =
                serde_json::from_value(serde_json::json!({
                    "model": "test-model",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "tool_calls": [{
                            "id": "c1", "type": "function",
                            "function": {"name": "f", "arguments": args}
                        }]}
                    ]
                }))
                .unwrap();
            let typed = request.typed_messages().unwrap();
            let result = super::validate_object_only_tool_call_arguments_typed(typed);
            assert_eq!(result.is_ok(), expect_ok, "args {args:?}: {result:?}");
            if !expect_ok {
                let error = result.unwrap_err();
                assert!(
                    error
                        .to_string()
                        .contains("messages[1].tool_calls[0].function.arguments"),
                    "expected field path for {args:?}: {error}"
                );
            }
        }
    }

    #[test]
    fn hf_jinja_supports_developer_role_and_compact_sorted_tojson() {
        use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest;
        use dynamo_renderer::{ChatTemplate, ContextMixins, PromptFormatter};

        let template_json = serde_json::json!({
            "chat_template": concat!(
                "{%- for m in messages -%}",
                "{%- if m.role == \"system\" -%}<|message_system|>{{ m.content }}<|end_message|>",
                "{%- elif m.role == \"user\" -%}<|message_user|>{{ m.content }}<|end_message|>",
                "{%- else -%}{{ raise_exception(\"Unknown message role: \" + m.role) }}",
                "{%- endif -%}",
                "{%- endfor -%}",
                "{%- if tools -%}",
                "<|tools|>{{ tools | tojson(sort_keys=true, separators=(\",\", \":\")) }}",
                "{%- endif -%}"
            )
        });
        let config: ChatTemplate = serde_json::from_value(template_json).unwrap();
        let PromptFormatter::OAI(formatter) =
            PromptFormatter::from_parts(config, ContextMixins::default(), false).unwrap();

        let request: NvCreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "thinkingmachines/Inkling-2-Mini",
            "messages": [
                {"role": "developer", "content": "Follow schema."},
                {"role": "user", "content": "Hi"}
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Find item",
                    "parameters": {"type": "object", "properties": {}}
                }
            }]
        }))
        .unwrap();

        let rendered = formatter.render_prompt(&request).unwrap();
        assert_eq!(
            rendered.as_str(),
            concat!(
                "<|message_system|>Follow schema.<|end_message|><|message_user|>Hi<|end_message|>",
                r#"<|tools|>[{"function":{"description":"Find item","name":"lookup","parameters":{"properties":{},"type":"object"}},"type":"function"}]"#
            )
        );
    }
}
