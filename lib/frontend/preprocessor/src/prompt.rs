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
    ChatTemplate, ChatTemplateValue, ContextMixins, PromptFormatter, RenderedPrompt,
    RenderedSegment, kimi_k3_formatter_for, native_formatter_for,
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

/// Parse a JSON object string into a serde_json Map, preserving the exact
/// spelling of numbers that cannot be round-tripped through f64 without loss.
/// Numbers that survive f64 conversion unchanged are kept as `Value::Number`;
/// numbers that would be corrupted (e.g. integers with >15 significant digits)
/// are kept as `Value::String` so the original value is available to templates.
/// Returns `None` when the top-level JSON value is not an object.
fn parse_args_object(
    s: &str,
) -> anyhow::Result<Option<serde_json::Map<String, serde_json::Value>>> {
    // First pass: parse the top-level value to check it is an object.
    let top: serde_json::Value = serde_json::from_str(s)?;
    let top_obj = match top {
        serde_json::Value::Object(m) => m,
        _ => return Ok(None),
    };

    // Second pass: re-parse each entry's value via its RawValue to detect
    // numbers that serde_json would corrupt through f64.
    // We use a raw string-to-rawvalue helper to get the exact bytes.
    let mut out = serde_json::Map::with_capacity(top_obj.len());
    for (k, cooked) in top_obj {
        // For non-numbers, use the already-parsed value directly.
        if !cooked.is_number() {
            out.insert(k, cooked);
            continue;
        }
        // For numbers: find the raw token in the source string so we can
        // verify that serde_json's f64 representation matches the original.
        // We do this by re-serializing the cooked number and comparing.
        let cooked_str = cooked.to_string();
        if let Some(raw_token) = extract_value_token(s, &k) {
            let raw_trimmed = raw_token.trim();
            if raw_trimmed != cooked_str.as_str() {
                // Precision was lost (e.g. 30-digit integer → 1.23e+29).
                // Keep the original spelling as a string.
                out.insert(k, serde_json::Value::String(raw_trimmed.to_string()));
                continue;
            }
        }
        out.insert(k, cooked);
    }
    Ok(Some(out))
}

/// Extract the raw JSON token for `key` from a JSON object string `s`.
/// Returns `None` when the key is not found or parsing fails.
fn extract_value_token<'a>(s: &'a str, key: &str) -> Option<&'a str> {
    // Build the escaped key as it appears in JSON.
    let key_json = serde_json::to_string(key).ok()?;
    // Find `"key":` in the source.
    let needle = format!("{}:", key_json);
    let start = s.find(needle.as_str())?;
    let after_colon = s[start + needle.len()..].trim_start();
    // Measure the extent of the JSON token.
    let end = token_end(after_colon)?;
    let source_offset = s.len() - s[start + needle.len()..].len()
        + (after_colon.as_ptr() as usize - s[start + needle.len()..].as_ptr() as usize);
    Some(&s[source_offset..source_offset + end])
}

/// Return the byte length of the first JSON token in `s`.
fn token_end(s: &str) -> Option<usize> {
    let s = s.trim_start();
    let first = s.chars().next()?;
    match first {
        '"' => {
            let mut i = 1;
            let b = s.as_bytes();
            while i < b.len() {
                if b[i] == b'\\' {
                    i += 2;
                } else if b[i] == b'"' {
                    return Some(i + 1);
                } else {
                    i += 1;
                }
            }
            None
        }
        '{' | '[' => {
            // Skip balanced braces/brackets — good enough for flat objects.
            let (open, close) = if first == '{' {
                (b'{', b'}')
            } else {
                (b'[', b']')
            };
            let mut depth = 0i32;
            let mut in_str = false;
            let mut escape = false;
            for (i, &b) in s.as_bytes().iter().enumerate() {
                if escape {
                    escape = false;
                    continue;
                }
                if in_str {
                    if b == b'\\' {
                        escape = true;
                    } else if b == b'"' {
                        in_str = false;
                    }
                } else {
                    match b {
                        b'"' => in_str = true,
                        b if b == open => depth += 1,
                        b if b == close => {
                            depth -= 1;
                            if depth == 0 {
                                return Some(i + 1);
                            }
                        }
                        _ => {}
                    }
                }
            }
            None
        }
        _ => {
            // Number, bool, null — ends at first delimiter.
            let end = s
                .find(|c: char| c == ',' || c == '}' || c == ']' || c.is_whitespace())
                .unwrap_or(s.len());
            if end == 0 { None } else { Some(end) }
        }
    }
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

/// Parse `tool_calls[*].function.arguments` from JSON string to object before
/// handing messages to MiniJinja. Some chat templates (e.g. GLM-5.2) call
/// `.items()` on arguments and require a dict; the OpenAI wire format carries
/// arguments as a JSON string. This matches TRT-LLM's chat_utils.py behaviour.
///
/// Returns an error if any tool_call's arguments string contains invalid JSON,
/// so callers can surface a 400-style error instead of fabricating empty args.
pub(crate) fn normalize_tool_call_arguments(
    messages_json: &mut serde_json::Value,
) -> anyhow::Result<()> {
    let Some(messages) = messages_json.as_array_mut() else {
        return Ok(());
    };
    for message in messages {
        let Some(tool_calls) = message
            .get_mut("tool_calls")
            .and_then(serde_json::Value::as_array_mut)
        else {
            continue;
        };
        for tc in tool_calls.iter_mut() {
            let Some(args_str) = tc.pointer("/function/arguments").and_then(|v| v.as_str()) else {
                continue;
            };
            // Empty string is a valid no-argument call; normalise to {}.
            if args_str.is_empty() {
                if let Some(obj) = tc
                    .get_mut("function")
                    .and_then(serde_json::Value::as_object_mut)
                {
                    obj.insert(
                        "arguments".to_string(),
                        serde_json::Value::Object(serde_json::Map::new()),
                    );
                }
                continue;
            }
            let value = match parse_args_object(args_str) {
                Ok(Some(map)) => serde_json::Value::Object(map),
                Ok(None) => {
                    // Scalar or array — GLM's .items() would panic at render time.
                    tracing::warn!(
                        args_len = args_str.len(),
                        "tool_call arguments parsed to a non-object; \
                         substituting {{}} for template safety"
                    );
                    serde_json::Value::Object(serde_json::Map::new())
                }
                Err(e) => {
                    anyhow::bail!(
                        "tool_call arguments are not valid JSON (len={}): {e}",
                        args_str.len()
                    );
                }
            };
            if let Some(obj) = tc
                .get_mut("function")
                .and_then(serde_json::Value::as_object_mut)
            {
                obj.insert("arguments".to_string(), value);
            }
        }
    }
    Ok(())
}

/// Mistral chat templates reject tool-call IDs that are not exactly 9 characters.
const MISTRAL_TOOL_CALL_ID_LEN: usize = 9;

/// Shorten each `tool_calls[].id` and `tool_call_id` longer than 9 characters to
/// its last 9, as vLLM's `truncate_tool_call_ids` does. Mistral chat templates
/// raise on any other length, so the IDs Dynamo and OpenAI clients generate
/// (`call-<uuid>`, `call_<24 chars>`) would fail the turn that sends them back.
/// The same rule on both fields keeps a call and its result paired.
pub(crate) fn truncate_mistral_tool_call_ids(messages: &mut serde_json::Value) {
    fn truncate(id: &mut serde_json::Value) {
        if let serde_json::Value::String(id) = id
            && let Some((start, _)) = id.char_indices().rev().nth(MISTRAL_TOOL_CALL_ID_LEN - 1)
        {
            // `start` is the byte offset of the 9th character from the end.
            id.drain(..start);
        }
    }
    for message in messages.as_array_mut().into_iter().flatten() {
        if let Some(id) = message.get_mut("tool_call_id") {
            truncate(id);
        }
        for call in message
            .get_mut("tool_calls")
            .and_then(serde_json::Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            if let Some(id) = call.get_mut("id") {
                truncate(id);
            }
        }
    }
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

/// Build a [`PromptFormatter`] from a [`ModelDeploymentCard`].
///
/// Mistral checkpoints with a `tekken.json` tokenizer, and model families whose
/// HF repos ship no Jinja `chat_template`, get a native Rust formatter;
/// everything else loads the
/// HF `tokenizer_config.json` template (and any separate chat-template file)
/// and builds via [`PromptFormatter::from_parts`].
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
            PromptFormatter::from_parts(
                config,
                mdc.prompt_context
                    .clone()
                    .map_or(ContextMixins::default(), |x| ContextMixins::new(&x)),
                mdc.runtime_config.exclude_tools_when_tool_choice_none,
            )
        }
        PromptFormatterArtifact::HfChatTemplateJinja { .. }
        | PromptFormatterArtifact::HfChatTemplateJson { .. } => Err(anyhow::anyhow!(
            "prompt_formatter should not have type HfChatTemplate*"
        )),
    }?;
    Ok((formatter, PromptToolHistory::AsProvided))
}

const CONTINUE_FINAL_MESSAGE_NOT_FOUND: &str =
    "Unable to continue the final message because it was not found in the rendered chat template.";

/// HuggingFace `render_jinja_template` marker. Appended to last-message content
/// before render so truncation uniquely identifies the final turn even when the
/// template rewrites or repeats earlier text.
pub(crate) const CONTINUE_FINAL_MESSAGE_TAG: &str = "CONTINUE_FINAL_MESSAGE_TAG ";

pub(crate) struct FinalMessageTags {
    pub start: String,
    pub end: String,
}

impl FinalMessageTags {
    pub(crate) fn new() -> Self {
        let id = uuid::Uuid::new_v4().simple().to_string();
        Self {
            start: format!("DYNAMO_FINAL_MESSAGE_{id}_BEGIN"),
            end: format!("DYNAMO_FINAL_MESSAGE_{id}_END"),
        }
    }
}

/// Append [`CONTINUE_FINAL_MESSAGE_TAG`] to the last message's text content.
/// Array content uses the last non-empty `text` part, matching Transformers.
pub(crate) fn append_continue_final_message_tag(
    messages: &mut serde_json::Value,
    tags: Option<&FinalMessageTags>,
) -> Result<()> {
    let Some(last) = messages.as_array_mut().and_then(|arr| arr.last_mut()) else {
        anyhow::bail!(CONTINUE_FINAL_MESSAGE_NOT_FOUND);
    };
    match last.get_mut("content") {
        Some(serde_json::Value::String(text)) if !text.is_empty() => {
            if let Some(tags) = tags {
                text.insert_str(text.len() - text.trim_start().len(), &tags.start);
                text.push_str(&tags.end);
            }
            text.push_str(CONTINUE_FINAL_MESSAGE_TAG);
            Ok(())
        }
        Some(serde_json::Value::Array(parts)) => {
            if let Some(tags) = tags {
                for part in parts.iter_mut() {
                    if let Some(serde_json::Value::String(text)) = part.get_mut("text")
                        && !text.is_empty()
                    {
                        text.insert_str(text.len() - text.trim_start().len(), &tags.start);
                        break;
                    }
                }
            }
            for part in parts.iter_mut().rev() {
                if let Some(serde_json::Value::String(text)) = part.get_mut("text") {
                    if text.is_empty() {
                        continue;
                    }
                    if let Some(tags) = tags {
                        text.push_str(&tags.end);
                    }
                    text.push_str(CONTINUE_FINAL_MESSAGE_TAG);
                    return Ok(());
                }
            }
            anyhow::bail!(CONTINUE_FINAL_MESSAGE_NOT_FOUND);
        }
        _ => anyhow::bail!(CONTINUE_FINAL_MESSAGE_NOT_FOUND),
    }
}

/// HuggingFace `apply_chat_template(continue_final_message=True)`: after render,
/// drop the marker and any tokens after it so the prompt ends at the last
/// message text.
///
/// The renderer must have seen [`CONTINUE_FINAL_MESSAGE_TAG`] in the last
/// message. Searching for the raw last-message string cannot prove the match
/// belongs to the final turn (a template may rewrite or repeat earlier copies).
///
/// When the renderer returned segment boundaries (Kimi K3 XTML), keep them so
/// tokenization still uses `encode_segments` instead of flattening to plain text.
/// Missing marker, empty content, or a template that dropped the marker is an
/// invalid request rather than silently returning the closed prompt.
pub(crate) fn apply_continue_final_message(prompt: RenderedPrompt) -> Result<RenderedPrompt> {
    let rendered = prompt.as_str();
    let tag = CONTINUE_FINAL_MESSAGE_TAG;
    let tag_name = tag.trim_end();
    let Some(tag_loc) = rendered.rfind(tag_name) else {
        anyhow::bail!(CONTINUE_FINAL_MESSAGE_NOT_FOUND);
    };
    // Transformers: if the full tag (including trailing space) survived, cut
    // at the tag. If the template trimmed that space, also rstrip the prefix.
    let end = if rendered[tag_loc..].starts_with(tag) {
        tag_loc
    } else {
        rendered[..tag_loc].trim_end().len()
    };
    Ok(truncate_rendered_prompt(prompt, end))
}

/// Recover the rendered content boundary without interpreting marker-looking body data.
/// Preserve tokenization trust segments when removing the temporary render marker.
pub(crate) fn resolve_final_message_boundary(
    prompt: RenderedPrompt,
    tags: &FinalMessageTags,
    header_marker: &str,
) -> Result<(RenderedPrompt, usize)> {
    let rendered = prompt.as_str();
    let mut bodies = Vec::new();
    let mut removals = Vec::new();
    for (start, _) in rendered.match_indices(&tags.start) {
        let body_start = start + tags.start.len();
        let end = body_start
            + rendered[body_start..]
                .find(&tags.end)
                .ok_or_else(|| anyhow::anyhow!(CONTINUE_FINAL_MESSAGE_NOT_FOUND))?;
        anyhow::ensure!(
            !rendered[body_start..end].contains(&tags.start),
            "Final-message markers were reordered by the chat template"
        );
        bodies.push(start..end + tags.end.len());
        removals.push(start..body_start);
        let mut end_marker_end = end + tags.end.len();
        if rendered[end_marker_end..].starts_with(CONTINUE_FINAL_MESSAGE_TAG) {
            end_marker_end += CONTINUE_FINAL_MESSAGE_TAG.len();
        } else if rendered[end_marker_end..].starts_with(CONTINUE_FINAL_MESSAGE_TAG.trim_end()) {
            end_marker_end += CONTINUE_FINAL_MESSAGE_TAG.trim_end().len();
        }
        removals.push(end..end_marker_end);
    }
    let last_body = bodies
        .last()
        .ok_or_else(|| anyhow::anyhow!(CONTINUE_FINAL_MESSAGE_NOT_FOUND))?;
    // A template may repeat content before or within the final turn. Only controls
    // outside all marked content copies can identify its actual rendered header.
    let header_end = rendered[..last_body.start]
        .rmatch_indices(header_marker)
        .find(|(at, _)| !bodies.iter().any(|body| body.contains(at)))
        .map(|(at, _)| at + header_marker.len())
        .unwrap_or(0);
    let header_end = header_end
        - removals
            .iter()
            .filter(|range| range.end <= header_end)
            .map(|range| range.len())
            .sum::<usize>();
    removals.sort_by_key(|range| range.start);
    let remove_from = |text: &str, offset: usize| {
        let mut text = text.to_string();
        for range in removals.iter().rev() {
            let from = range.start.saturating_sub(offset).min(text.len());
            let to = range.end.saturating_sub(offset).min(text.len());
            if from < to {
                text.replace_range(from..to, "");
            }
        }
        text
    };
    let rendered = if let Some(segments) = prompt.segments() {
        let mut offset = 0;
        let segments = segments
            .iter()
            .filter_map(|segment| {
                let text = remove_from(&segment.text, offset);
                offset += segment.text.len();
                (!text.is_empty()).then_some(RenderedSegment {
                    text,
                    allow_special: segment.allow_special,
                })
            })
            .collect();
        RenderedPrompt::segmented(segments)
    } else {
        RenderedPrompt::text(remove_from(prompt.as_str(), 0))
    };
    Ok((rendered, header_end))
}

/// Truncate `prompt` to the first `end` bytes of `as_str()`, preserving
/// `RenderedSegment` trust boundaries when they are present.
fn truncate_rendered_prompt(prompt: RenderedPrompt, end: usize) -> RenderedPrompt {
    let Some(segments) = prompt.segments() else {
        return RenderedPrompt::text(prompt.as_str()[..end].to_string());
    };
    let mut out = Vec::new();
    let mut offset = 0usize;
    for seg in segments {
        let next = offset + seg.text.len();
        if next <= end {
            if !seg.text.is_empty() {
                out.push(seg.clone());
            }
            offset = next;
            if offset == end {
                break;
            }
            continue;
        }
        if offset < end {
            let keep = end - offset;
            if keep > 0 && keep <= seg.text.len() && seg.text.is_char_boundary(keep) {
                out.push(RenderedSegment {
                    text: seg.text[..keep].to_string(),
                    allow_special: seg.allow_special,
                });
            }
        }
        break;
    }
    if out.is_empty() {
        RenderedPrompt::text(String::new())
    } else {
        RenderedPrompt::segmented(out)
    }
}

#[cfg(test)]
mod tests {
    use super::normalize_tool_call_arguments;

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

    fn make_tool_call_messages(arguments: &str) -> serde_json::Value {
        serde_json::json!([{
            "role": "assistant",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": { "name": "f", "arguments": arguments }
            }]
        }])
    }

    #[test]
    fn final_message_start_removal_preserves_segments_and_repeated_content() {
        use dynamo_renderer::{RenderedPrompt, RenderedSegment};
        let tags = super::FinalMessageTags {
            start: "BEGIN".into(),
            end: "FINISH".into(),
        };
        let prompt = RenderedPrompt::segmented(vec![
            RenderedSegment {
                text: "éHEADERBE".into(),
                allow_special: true,
            },
            RenderedSegment {
                text: "GINfirstFINISHCONTINUE_FINAL_MESSAGE_TAG BEGINsecondFINISH".into(),
                allow_special: false,
            },
        ]);
        let (prompt, header_end) =
            super::resolve_final_message_boundary(prompt, &tags, "HEADER").unwrap();
        assert_eq!(header_end, "éHEADER".len());
        assert_eq!(prompt.as_str(), "éHEADERfirstsecond");
        let segments = prompt.segments().unwrap();
        assert!(segments[0].allow_special);
        assert!(!segments[1].allow_special);
        assert!(super::resolve_final_message_boundary(prompt, &tags, "HEADER").is_err());
        for malformed in ["HEADERBEGINunfinished", "HEADERBEGINBEGINnestedFINISH"] {
            assert!(
                super::resolve_final_message_boundary(
                    RenderedPrompt::text(malformed.into()),
                    &tags,
                    "HEADER"
                )
                .is_err()
            );
        }
    }

    /// Regression: large integers must survive the string→object conversion
    /// without being silently corrupted to an f64 approximation.
    /// parse_args_object detects precision loss and falls back to Value::String,
    /// so the original spelling is preserved for the MiniJinja template.
    #[test]
    fn truncate_mistral_tool_call_ids_keeps_the_last_nine_characters() {
        let mut messages = serde_json::json!([
            {"role": "assistant", "tool_calls": [
                {"id": "call-b9d3d3b7-bd16-4158-a3e8-98885787c6db"},
                {"id": "VwLkM9Fp1"},
                {"id": "short"},
                {"id": "ünïcödé-ïdéntïfïér"}
            ]},
            {"role": "tool", "tool_call_id": "call-b9d3d3b7-bd16-4158-a3e8-98885787c6db"},
            {"role": "user", "content": "no ids here"}
        ]);
        super::truncate_mistral_tool_call_ids(&mut messages);
        let ids: Vec<_> = messages[0]["tool_calls"]
            .as_array()
            .unwrap()
            .iter()
            .map(|call| call["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, ["85787c6db", "VwLkM9Fp1", "short", "déntïfïér"]);
        assert_eq!(messages[1]["tool_call_id"], "85787c6db");
    }

    #[test]
    fn normalize_preserves_large_integer() {
        let big_int = "123456789012345678901234567890";
        let mut msgs = make_tool_call_messages(&format!("{{\"id\": {big_int}}}"));
        normalize_tool_call_arguments(&mut msgs).unwrap();
        let id_slot = &msgs[0]["tool_calls"][0]["function"]["arguments"]["id"];
        // parse_args_object stores it as Value::String when f64 would lose precision.
        let preserved = id_slot
            .as_str()
            .map(|s| s.to_string())
            .unwrap_or_else(|| id_slot.to_string());
        assert_eq!(
            preserved, big_int,
            "large integer must not be corrupted by f64 round-trip"
        );
    }

    /// Empty arguments string is a valid no-argument call; must normalise to {}
    /// without emitting a warning or returning an error.
    #[test]
    fn normalize_empty_string_becomes_empty_object() {
        let mut msgs = make_tool_call_messages("");
        normalize_tool_call_arguments(&mut msgs).unwrap();
        assert_eq!(
            msgs[0]["tool_calls"][0]["function"]["arguments"],
            serde_json::json!({}),
            "empty arguments string must normalise to an empty object"
        );
    }

    /// Malformed JSON in arguments must return an error, not substitute {}.
    #[test]
    fn normalize_malformed_json_returns_error() {
        let mut msgs = make_tool_call_messages("not-valid-json{");
        let result = normalize_tool_call_arguments(&mut msgs);
        assert!(
            result.is_err(),
            "malformed arguments JSON must return Err, not substitute {{}}"
        );
    }

    /// Well-formed object arguments pass through unchanged.
    #[test]
    fn normalize_valid_object_passes_through() {
        let mut msgs = make_tool_call_messages(r#"{"city": "Paris", "unit": "celsius"}"#);
        normalize_tool_call_arguments(&mut msgs).unwrap();
        assert_eq!(
            msgs[0]["tool_calls"][0]["function"]["arguments"]["city"],
            serde_json::json!("Paris")
        );
    }

    // --- Multi-turn opt-in behaviour tests ---
    //
    // These guard the boundary between JsonString (default, GPT-OSS / Harmony
    // path) and JsonObject (GLM-5.2 path).  The normalize function is the
    // shared primitive; NormalizedArgsRequest calls it only when the model
    // opts in; other models never call it.

    /// GLM-5.2 (JsonObject mode): historical arguments must be a parsed object
    /// so the chat template can call .items() on them.
    #[test]
    fn glm52_historical_arguments_are_object() {
        let mut msgs =
            make_tool_call_messages(r#"{"location": "San Francisco", "unit": "celsius"}"#);
        normalize_tool_call_arguments(&mut msgs).unwrap();
        let args = &msgs[0]["tool_calls"][0]["function"]["arguments"];
        assert!(
            args.is_object(),
            "GLM-5.2 (JsonObject mode): arguments must be a JSON object, got: {args}"
        );
        assert_eq!(args["location"], serde_json::json!("San Francisco"));
    }

    /// GPT-OSS (JsonString mode, default): historical arguments must stay as
    /// a raw JSON string so the Harmony parser can re-emit a structured call.
    /// This test models the multi-turn scenario where the first tool call is
    /// in conversation history and the second must be parsed correctly.
    #[test]
    fn gptoss_historical_arguments_remain_string() {
        // Without normalization (JsonString default), arguments stay as-is.
        let msgs = make_tool_call_messages(r#"{"location": "San Francisco", "unit": "celsius"}"#);
        let args = &msgs[0]["tool_calls"][0]["function"]["arguments"];
        assert!(
            args.is_string(),
            "GPT-OSS (JsonString mode): arguments must remain a JSON string, got: {args}"
        );
        // The raw string is preserved for the Harmony template to handle.
        assert_eq!(
            args.as_str().unwrap(),
            r#"{"location": "San Francisco", "unit": "celsius"}"#
        );
    }

    fn continue_rendered(
        prompt: dynamo_renderer::RenderedPrompt,
    ) -> dynamo_renderer::RenderedPrompt {
        super::apply_continue_final_message(prompt).unwrap()
    }

    #[test]
    fn continue_final_message_truncates_after_last_assistant_text() {
        use dynamo_renderer::RenderedPrompt;

        let rendered = continue_rendered(RenderedPrompt::text(format!(
            "user text<|im_end|>LLM-Native Interaction{}<|im_end|><|im_start|>assistant",
            super::CONTINUE_FINAL_MESSAGE_TAG
        )));
        assert_eq!(
            rendered.as_str(),
            "user text<|im_end|>LLM-Native Interaction"
        );
    }

    #[test]
    fn continue_final_message_rstrips_when_template_trims_tag_space() {
        use dynamo_renderer::RenderedPrompt;

        // Transformers: if the template drops the marker's trailing space, also
        // rstrip the prefix (the template likely trimmed message trailing space).
        let rendered = continue_rendered(RenderedPrompt::text(format!(
            "hello world{}extra",
            super::CONTINUE_FINAL_MESSAGE_TAG.trim_end()
        )));
        assert_eq!(rendered.as_str(), "hello world");
    }

    #[test]
    fn continue_final_message_marker_survives_repeated_last_text() {
        use dynamo_renderer::RenderedPrompt;

        let rendered = continue_rendered(RenderedPrompt::text(format!(
            "LLM-Native Interaction in the user turn. LLM-Native Interaction{}<|im_end|>",
            super::CONTINUE_FINAL_MESSAGE_TAG
        )));
        assert_eq!(
            rendered.as_str(),
            "LLM-Native Interaction in the user turn. LLM-Native Interaction"
        );
    }

    #[test]
    fn continue_final_message_appends_tag_to_last_array_text_part() {
        let mut messages = serde_json::json!([{
            "role": "assistant",
            "content": [
                {"type": "text", "text": "ignored"},
                {"type": "text", "text": "Design"}
            ]
        }]);
        super::append_continue_final_message_tag(&mut messages, None).unwrap();
        assert_eq!(
            messages[0]["content"][1]["text"].as_str().unwrap(),
            format!("Design{}", super::CONTINUE_FINAL_MESSAGE_TAG)
        );
        assert_eq!(messages[0]["content"][0]["text"], "ignored");
    }

    #[test]
    fn continue_final_message_appends_tag_to_developer_array_text_part() {
        let mut messages = serde_json::json!([{
            "role": "developer",
            "content": [
                {"type": "text", "text": "ignored"},
                {"type": "text", "text": "Design"}
            ]
        }]);
        super::append_continue_final_message_tag(&mut messages, None).unwrap();
        assert_eq!(
            messages[0]["content"][1]["text"].as_str().unwrap(),
            format!("Design{}", super::CONTINUE_FINAL_MESSAGE_TAG)
        );
    }

    #[test]
    fn continue_final_message_continues_final_user_message() {
        use dynamo_renderer::RenderedPrompt;

        let rendered = continue_rendered(RenderedPrompt::text(format!(
            "hello world{}extra",
            super::CONTINUE_FINAL_MESSAGE_TAG
        )));
        assert_eq!(rendered.as_str(), "hello world");
    }

    /// Raw turns `same / previous / same`; rendered last turn is `SAME`.
    /// Searching for `same` would cut at the first copy.
    #[test]
    fn continue_final_message_marker_survives_rewritten_final_turn() {
        use dynamo_renderer::RenderedPrompt;

        let rendered = continue_rendered(RenderedPrompt::text(format!(
            "same|PREVIOUS|SAME{}|closed",
            super::CONTINUE_FINAL_MESSAGE_TAG
        )));
        assert_eq!(rendered.as_str(), "same|PREVIOUS|SAME");
    }

    /// Whitespace-only last content must not match earlier structural spaces.
    #[test]
    fn continue_final_message_whitespace_only_does_not_match_structural_spaces() {
        use dynamo_renderer::RenderedPrompt;

        let mut messages = serde_json::json!([
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "   "}
        ]);
        super::append_continue_final_message_tag(&mut messages, None).unwrap();
        assert_eq!(
            messages[1]["content"].as_str().unwrap(),
            format!("   {}", super::CONTINUE_FINAL_MESSAGE_TAG)
        );

        let rendered = continue_rendered(RenderedPrompt::text(format!(
            "hello   world   {}extra",
            super::CONTINUE_FINAL_MESSAGE_TAG
        )));
        assert_eq!(rendered.as_str(), "hello   world   ");
    }

    #[test]
    fn continue_final_message_errors_when_marker_is_missing() {
        use dynamo_renderer::RenderedPrompt;

        let err =
            super::apply_continue_final_message(RenderedPrompt::text("unchanged".to_string()))
                .unwrap_err();
        assert!(
            err.to_string()
                .contains("not found in the rendered chat template"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn continue_final_message_errors_when_final_content_is_empty() {
        let mut messages = serde_json::json!([{"role": "assistant", "content": ""}]);
        let err = super::append_continue_final_message_tag(&mut messages, None).unwrap_err();
        assert!(
            err.to_string()
                .contains("not found in the rendered chat template"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn continue_final_message_preserves_segment_boundaries() {
        use dynamo_renderer::{RenderedPrompt, RenderedSegment};

        let rendered = continue_rendered(RenderedPrompt::segmented(vec![
            RenderedSegment {
                text: "<|im_start|>assistant\n".to_string(),
                allow_special: true,
            },
            RenderedSegment {
                text: format!(
                    "LLM-Native Interaction{}",
                    super::CONTINUE_FINAL_MESSAGE_TAG
                ),
                allow_special: false,
            },
            RenderedSegment {
                text: "<|im_end|>".to_string(),
                allow_special: true,
            },
            RenderedSegment {
                text: "<|im_start|>assistant\n".to_string(),
                allow_special: true,
            },
        ]));
        assert_eq!(
            rendered.as_str(),
            "<|im_start|>assistant\nLLM-Native Interaction"
        );
        let segments = rendered
            .segments()
            .expect("Kimi-style prompts must keep segment boundaries");
        assert_eq!(segments.len(), 2);
        assert!(segments[0].allow_special);
        assert_eq!(segments[0].text, "<|im_start|>assistant\n");
        assert!(!segments[1].allow_special);
        assert_eq!(segments[1].text, "LLM-Native Interaction");
    }

    #[test]
    fn continue_final_message_truncates_inside_an_ordinary_segment() {
        use dynamo_renderer::{RenderedPrompt, RenderedSegment};

        let rendered = continue_rendered(RenderedPrompt::segmented(vec![
            RenderedSegment {
                text: "<ctrl>".to_string(),
                allow_special: true,
            },
            RenderedSegment {
                text: format!("hello world{}extra", super::CONTINUE_FINAL_MESSAGE_TAG),
                allow_special: false,
            },
        ]));
        assert_eq!(rendered.as_str(), "<ctrl>hello world");
        let segments = rendered
            .segments()
            .expect("truncated prompt stays segmented");
        assert_eq!(segments.len(), 2);
        assert!(segments[0].allow_special);
        assert_eq!(segments[1].text, "hello world");
        assert!(!segments[1].allow_special);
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
