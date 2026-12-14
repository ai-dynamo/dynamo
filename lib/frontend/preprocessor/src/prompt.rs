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

use dynamo_renderer::{
    ChatTemplate, ChatTemplateContentFormat, ChatTemplateValue, ContextMixins, MediaPlaceholders,
    PromptFormatter, kimi_k3_formatter_for, native_formatter_for,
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
    // Mistral checkpoints with a tekken.json tokenizer get Mistral's own renderer.
    // It builds each prompt exactly the way the mistral-common library does, which
    // is also what stock vLLM uses for these checkpoints by default.
    //
    // The public mistralai/Mistral-Large-4-1T-A52B and
    // mistralai/Mistral-Large-4-1T-A52B-NVFP4 also ship a Hugging Face
    // chat_template.jinja and tokenizer.json. We don't use them, for two reasons:
    // - The NVFP4 checkpoint has no config.json, so its card has no Hugging Face
    //   tokenizer or template to use.
    // - Their prompts can differ from mistral-common's. The template copies each
    //   tool exactly as the client sent it, while mistral-common rewrites every
    //   tool into one fixed shape, so a tool with `"strict": true`, no description,
    //   or its keys in another order gives different tokens. And tokenizer.json
    //   reads `[INST]` typed by a user as the real `[INST]` marker, while
    //   mistral-common keeps it as plain text.
    //
    // A checkpoint that has config.json can still use its template: pass it as a
    // custom chat template, and the card then skips tekken.json.
    if let Some(checked_file) = mdc.tokenizer.as_ref().and_then(TokenizerKind::tekken_file) {
        let metadata = TekkenMetadata::from_checked_file(checked_file)?;
        let version = metadata
            .version()
            .context("tekken.json has no numeric version")?;
        let formatter = dynamo_renderer::mistral::MistralFormatter::new(
            version,
            metadata.model_settings_builder(),
        )?;
        return Ok((
            PromptFormatter::OAI(std::sync::Arc::new(formatter)),
            PromptToolHistory::AsProvided,
        ));
    }
    // Prefer the authoritative `model_type` from config.json — it's set by the
    // model author and survives any `--served-model-name` rename. An empty
    // `model_type` carries no signal — normalize to `None` so the display-name
    // fallback still runs.
    let model_type_lower = mdc
        .model_info
        .as_ref()
        .and_then(|info| info.get_model_info().ok())
        .map(|info| info.model_type().to_lowercase())
        .filter(|s| !s.is_empty());
    let display_name_lower = mdc.display_name.to_lowercase();

    if let Some(formatter) = kimi_k3_formatter_for(
        &model_type_lower,
        &display_name_lower,
        mdc.runtime_config.exclude_tools_when_tool_choice_none,
    ) {
        return Ok((formatter, PromptToolHistory::Positional));
    }

    if let Some(formatter) = native_formatter_for(&model_type_lower, &display_name_lower) {
        return Ok((formatter, PromptToolHistory::AsProvided));
    }

    let formatter = match mdc
        .prompt_formatter
        .as_ref()
        .ok_or(anyhow::anyhow!("MDC does not contain a prompt formatter"))?
    {
        PromptFormatterArtifact::HfTokenizerConfigJson(checked_file) => {
            let Some(file) = checked_file.path() else {
                anyhow::bail!(
                    "HfTokenizerConfigJson for {} is a URL, cannot load",
                    mdc.display_name
                );
            };
            let contents = std::fs::read_to_string(file).with_context(|| {
                format!(
                    "prompt_formatter_from_mdc fs:read_to_string '{}'",
                    file.display()
                )
            })?;
            let mut config: ChatTemplate = serde_json::from_str(&contents).inspect_err(|err| {
                dynamo_tokenizers::log_json_err(&file.display().to_string(), &contents, err)
            })?;

            // Some HF models (e.g. DeepSeek-R1) list their chat markers only in
            // tokenizer.json, so pass its added tokens to the renderer as well.
            if let Some(TokenizerKind::HfTokenizerJson(tokenizer_file)) = &mdc.tokenizer
                && let Some(path) = tokenizer_file.path()
            {
                let tokenizer_json = std::fs::read_to_string(path)
                    .with_context(|| format!("fs:read_to_string '{}'", path.display()))?;
                config = config
                    .with_tokenizer_json(&tokenizer_json)
                    .with_context(|| format!("added_tokens in '{}'", path.display()))?;
            }
            config = config.with_request_control_tokens_as_text(request_control_tokens_as_text);

            // Some HF models (e.g. Llama-4-Maverick) store the chat template in a
            // separate file, or it may be a custom template provided via CLI flag.
            match mdc.chat_template_file.as_ref() {
                Some(PromptFormatterArtifact::HfChatTemplateJinja {
                    file: checked_file, ..
                }) => {
                    let Some(path) = checked_file.path() else {
                        anyhow::bail!(
                            "HfChatTemplateJinja for {} is a URL, cannot load",
                            mdc.display_name
                        );
                    };
                    let chat_template = std::fs::read_to_string(path)
                        .with_context(|| format!("fs:read_to_string '{}'", path.display()))?;
                    config.chat_template = Some(ChatTemplateValue(either::Left(chat_template)));
                }
                Some(PromptFormatterArtifact::HfChatTemplateJson {
                    file: checked_file, ..
                }) => {
                    let Some(path) = checked_file.path() else {
                        anyhow::bail!(
                            "HfChatTemplateJson for {} is a URL, cannot load",
                            mdc.display_name
                        );
                    };
                    let raw = std::fs::read_to_string(path)
                        .with_context(|| format!("fs:read_to_string '{}'", path.display()))?;
                    let wrapper: serde_json::Value = serde_json::from_str(&raw)
                        .with_context(|| format!("Failed to parse '{}' as JSON", path.display()))?;
                    let field = wrapper.get("chat_template").ok_or_else(|| {
                        anyhow::anyhow!(
                            "'{}' does not contain a 'chat_template' field",
                            path.display()
                        )
                    })?;
                    let value = serde_json::from_value::<ChatTemplateValue>(field.clone())
                        .with_context(|| {
                            format!(
                                "Failed to deserialize 'chat_template' in '{}'",
                                path.display()
                            )
                        })?;
                    config.chat_template = Some(value);
                }
                _ => {}
            }
            // A separate or custom template may iterate content lists itself,
            // so only the checkpoint's own template gets the `string` format.
            let content_format = match (
                mdc.chat_template_file.as_ref(),
                model_type_lower.as_deref().and_then(audio_placeholder_for),
            ) {
                (None, Some(audio)) => ChatTemplateContentFormat::String(MediaPlaceholders {
                    audio: audio.to_string(),
                    ..Default::default()
                }),
                _ => ChatTemplateContentFormat::Auto,
            };
            PromptFormatter::from_parts_with_content_format(
                config,
                mdc.prompt_context
                    .clone()
                    .map_or(ContextMixins::default(), |x| ContextMixins::new(&x)),
                mdc.runtime_config.exclude_tools_when_tool_choice_none,
                content_format,
            )
        }
        PromptFormatterArtifact::HfChatTemplateJinja { .. }
        | PromptFormatterArtifact::HfChatTemplateJson { .. } => Err(anyhow::anyhow!(
            "prompt_formatter should not have type HfChatTemplate*"
        )),
    }?;
    Ok((formatter, PromptToolHistory::AsProvided))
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
