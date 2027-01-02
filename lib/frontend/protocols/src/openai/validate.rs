// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{borrow::Cow, collections::HashMap, fmt::Display, sync::LazyLock};

use dynamo_protocols::types::{
    ChatCompletionRequestMessage, ChatCompletionTool, ChatCompletionToolChoiceOption,
    ChatCompletionToolType, CreateChatCompletionRequest, FunctionObject,
};
use dynamo_protocols::validation;

// Dynamo's server contract for protocol-defined fields. Each rule comes from one
// concrete contract: the OpenAI baseline, or vLLM where Dynamo follows vLLM.
// Re-exported here so every Dynamo caller uses the same selection.
pub use dynamo_protocols::validation::openai::{
    MAX_BEST_OF, MAX_FREQUENCY_PENALTY, MAX_LOGIT_BIAS, MAX_N, MAX_PRESENCE_PENALTY,
    MAX_TEMPERATURE, MAX_TOP_LOGPROBS, MIN_BEST_OF, MIN_FREQUENCY_PENALTY, MIN_LOGIT_BIAS, MIN_N,
    MIN_PRESENCE_PENALTY, MIN_TEMPERATURE, MIN_TOP_LOGPROBS, validate_frequency_penalty,
    validate_n, validate_presence_penalty, validate_temperature, validate_top_logprobs,
};
pub use dynamo_protocols::validation::vllm::{
    MAX_LOGPROBS, MAX_MIN_P, MAX_TOP_P, MIN_LOGPROBS, MIN_MIN_P, MIN_TOP_P_EXCLUSIVE,
    validate_completion_logprobs as validate_logprobs, validate_min_p, validate_top_p,
};

use dynamo_env_names::llm::{
    DYN_DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION, DYN_IGNORE_OPENAI_FE_UNSUPPORTED_FIELDS,
};
use dynamo_truthy::env_is_truthy;
use serde_json::Value;

/// Process-wide strict-schema policy, initialized before the HTTP service accepts requests.
pub static DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION: LazyLock<bool> =
    LazyLock::new(|| env_is_truthy(DYN_DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION));

use super::{
    common_ext::{CommonExt, CommonExtProvider, extract_guided_decoding_options},
    tools::{ToolChoiceError, validate_openai_tool_choice},
};

//
// Hyperparameter Contraints
//

/// Inclusive `temperature` bounds for [`validate_range`].
pub const TEMPERATURE_RANGE: (f32, f32) = (MIN_TEMPERATURE, MAX_TEMPERATURE);
/// Inclusive `frequency_penalty` bounds for [`validate_range`].
pub const FREQUENCY_PENALTY_RANGE: (f32, f32) = (MIN_FREQUENCY_PENALTY, MAX_FREQUENCY_PENALTY);
/// Inclusive `presence_penalty` bounds for [`validate_range`].
pub const PRESENCE_PENALTY_RANGE: (f32, f32) = (MIN_PRESENCE_PENALTY, MAX_PRESENCE_PENALTY);
/// Inclusive `min_p` bounds for [`validate_range`].
pub const MIN_P_RANGE: (f32, f32) = (MIN_MIN_P, MAX_MIN_P);
/// Inclusive `n` bounds for [`validate_range`].
pub const N_RANGE: (u8, u8) = (MIN_N, MAX_N);
/// Inclusive `best_of` bounds for [`validate_range`].
pub const BEST_OF_RANGE: (u8, u8) = (MIN_BEST_OF, MAX_BEST_OF);

/// Minimum allowed value for `length_penalty`
pub const MIN_LENGTH_PENALTY: f32 = -2.0;
/// Maximum allowed value for `length_penalty`
pub const MAX_LENGTH_PENALTY: f32 = 2.0;
/// Allowed range of values for `length_penalty`
pub const LENGTH_PENALTY_RANGE: (f32, f32) = (MIN_LENGTH_PENALTY, MAX_LENGTH_PENALTY);

/// Maximum allowed total number of choices (batch_size × n)
pub const MAX_TOTAL_CHOICES: usize = 128;

/// Maximum allowed number of stop sequences.
pub const MAX_STOP_SEQUENCES: usize = 32;
/// Maximum allowed number of tools.
pub const MAX_TOOLS: usize = 1536;
// Metadata validation constants removed - we are no longer restricting the metadata field char limits
/// Both `/v1/messages` and `/v1/responses` define a 128-character tool-name limit.
pub const MAX_FUNCTION_NAME_LENGTH: usize = 128;
/// Minimum allowed value for `repetition_penalty`
pub const MIN_REPETITION_PENALTY: f32 = 0.0;
/// Maximum allowed value for `repetition_penalty`
pub const MAX_REPETITION_PENALTY: f32 = 2.0;

//
// Shared Fields
//

/// Extra-body fields accepted for backend-specific handling.
pub const PASSTHROUGH_EXTRA_FIELDS: &[&str] = &[
    "cache_salt",
    "stop_token_ids",
    "detokenize",
    "allowed_token_ids",
    "bad_words_token_ids",
    "logprob_token_ids",
    "vllm_xargs",
];

/// `vllm_xargs` keys vLLM itself fills from dedicated request fields. Dynamo only
/// forwards router-generated `kv_transfer_params`, so clients may not set them.
const RESERVED_VLLM_XARGS_KEYS: &[&str] = &["kv_transfer_params", "ec_transfer_params"];

/// Treat null passthrough fields as omitted while preserving unknown fields for validation.
pub(super) fn deserialize_extra_fields<'de, D>(
    deserializer: D,
) -> Result<std::collections::HashMap<String, serde_json::Value>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize;

    let mut fields =
        std::collections::HashMap::<String, serde_json::Value>::deserialize(deserializer)?;
    fields
        .retain(|key, value| !value.is_null() || !PASSTHROUGH_EXTRA_FIELDS.contains(&key.as_str()));
    Ok(fields)
}

static IGNORE_OPENAI_FE_UNSUPPORTED_FIELDS: LazyLock<bool> =
    LazyLock::new(|| env_is_truthy(DYN_IGNORE_OPENAI_FE_UNSUPPORTED_FIELDS));

/// Validates that no unsupported fields are present in the request.
///
/// Fields in `PASSTHROUGH_EXTRA_FIELDS` are validated by downstream handlers.
/// Other fields may be ignored and dropped when
/// `DYN_IGNORE_OPENAI_FE_UNSUPPORTED_FIELDS` is truthy.
pub fn validate_no_unsupported_fields(
    unsupported_fields: &std::collections::HashMap<String, serde_json::Value>,
) -> Result<(), anyhow::Error> {
    validate_no_unsupported_fields_with_ignore(
        unsupported_fields,
        *IGNORE_OPENAI_FE_UNSUPPORTED_FIELDS,
    )
}

fn validate_no_unsupported_fields_with_ignore(
    unsupported_fields: &std::collections::HashMap<String, serde_json::Value>,
    ignore_unsupported_fields: bool,
) -> Result<(), anyhow::Error> {
    let unknown: Vec<_> = unsupported_fields
        .keys()
        .filter(|k| !PASSTHROUGH_EXTRA_FIELDS.contains(&k.as_str()))
        .map(|s| format!("`{}`", s))
        .collect();
    if !unknown.is_empty() && !ignore_unsupported_fields {
        anyhow::bail!("Unsupported parameter(s): {}", unknown.join(", "));
    }
    if let Some(value) = unsupported_fields.get("cache_salt")
        && !value.is_string()
    {
        anyhow::bail!("`cache_salt` must be a string");
    }
    if let Some(value) = unsupported_fields.get("stop_token_ids") {
        let token_ids: Vec<crate::types::TokenIdType> = serde_json::from_value(value.clone())
            .map_err(|_| anyhow::anyhow!("`stop_token_ids` must be an array of token IDs"))?;
        validate_stop_token_id_count(&token_ids)?;
    }
    if let Some(value) = unsupported_fields.get("detokenize")
        && !value.is_boolean()
    {
        anyhow::bail!("`detokenize` must be a boolean");
    }
    if let Some(value) = unsupported_fields.get("allowed_token_ids") {
        serde_json::from_value::<Vec<crate::types::TokenIdType>>(value.clone())
            .map_err(|_| anyhow::anyhow!("`allowed_token_ids` must be an array of token IDs"))?;
    }
    if let Some(value) = unsupported_fields.get("bad_words_token_ids") {
        serde_json::from_value::<Vec<Vec<crate::types::TokenIdType>>>(value.clone()).map_err(
            |_| anyhow::anyhow!("`bad_words_token_ids` must be an array of token ID arrays"),
        )?;
    }
    if let Some(value) = unsupported_fields.get("logprob_token_ids") {
        serde_json::from_value::<Vec<crate::types::TokenIdType>>(value.clone())
            .map_err(|_| anyhow::anyhow!("`logprob_token_ids` must be an array of token IDs"))?;
    }
    if let Some(value) = unsupported_fields.get("vllm_xargs") {
        validate_vllm_xargs(value)?;
    }
    Ok(())
}

/// Validates `vllm_xargs` against vLLM's OpenAI schema: an object whose values are
/// strings, numbers or booleans, or arrays of those.
fn validate_vllm_xargs(value: &serde_json::Value) -> Result<(), anyhow::Error> {
    fn is_scalar(value: &serde_json::Value) -> bool {
        value.is_string() || value.is_number() || value.is_boolean()
    }

    let Some(args) = value.as_object() else {
        anyhow::bail!("`vllm_xargs` must be an object");
    };
    for (key, arg) in args {
        if RESERVED_VLLM_XARGS_KEYS.contains(&key.as_str()) {
            anyhow::bail!("`vllm_xargs.{key}` is not supported");
        }
        let valid = match arg {
            serde_json::Value::Array(items) => items.iter().all(is_scalar),
            other => is_scalar(other),
        };
        if !valid {
            anyhow::bail!(
                "`vllm_xargs.{key}` must be a string, number, boolean, or an array of those"
            );
        }
    }
    Ok(())
}

/// Validates response_format for chat completions.
///
/// Dynamo currently supports translating:
/// - `{"type":"json_object"}` -> guided decoding JSON object schema
/// - `{"type":"json_schema","json_schema":{"schema": ...}}` -> guided decoding JSON schema
///
/// `{"type":"text"}` is accepted and means no structured constraint.
pub fn validate_response_format(
    response_format: &Option<dynamo_protocols::types::ResponseFormat>,
) -> Result<(), anyhow::Error> {
    use dynamo_protocols::types::ResponseFormat;

    let Some(fmt) = response_format else {
        return Ok(());
    };

    match fmt {
        ResponseFormat::Text => Ok(()),
        ResponseFormat::JsonObject => Ok(()),
        ResponseFormat::JsonSchema { json_schema } => {
            // Validate name field format
            if json_schema.name.is_empty() {
                anyhow::bail!("`response_format.json_schema.name` cannot be empty");
            }

            // Validate schema presence. `schema` is a non-optional
            // `serde_json::Value`, so an explicit `null` is the only way it
            // can still arrive empty.
            if json_schema.schema.is_null() {
                anyhow::bail!(
                    "`response_format.json_schema.schema` is required when `response_format.type` is `json_schema`"
                );
            }

            // Schema must be a JSON object — numbers, strings, arrays, and
            // booleans are not valid JSON Schema documents.
            if !json_schema.schema.is_object() {
                anyhow::bail!(
                    "`response_format.json_schema.schema` must be a JSON object, got {}",
                    match &json_schema.schema {
                        serde_json::Value::Array(_) => "array",
                        serde_json::Value::String(_) => "string",
                        serde_json::Value::Number(_) => "number",
                        serde_json::Value::Bool(_) => "boolean",
                        _ => "non-object",
                    }
                );
            }
            Ok(())
        }
    }
}

/// Reject multiple independent constraints on assistant output.
pub fn validate_response_format_conflicts(
    response_format: &Option<dynamo_protocols::types::ResponseFormat>,
    common: &CommonExt,
) -> Result<(), anyhow::Error> {
    use dynamo_protocols::types::ResponseFormat;

    let has_response_format_constraint = response_format
        .as_ref()
        .is_some_and(|format| !matches!(format, ResponseFormat::Text));
    let has_explicit_guided_decoding = common.guided_json.is_some()
        || common.guided_regex.is_some()
        || common
            .guided_choice
            .as_ref()
            .is_some_and(|choices| !choices.is_empty())
        || common.guided_grammar.is_some();

    if has_response_format_constraint && has_explicit_guided_decoding {
        anyhow::bail!(
            "`response_format` cannot be used together with `guided_json`, `guided_regex`, \
             `guided_choice`, or `guided_grammar`"
        );
    }

    Ok(())
}

/// Checks Dynamo's top_k admission rule without rewriting its disabled sentinels.
/// None and values >= -1 succeed; smaller values return a plain-text error.
pub fn validate_top_k(top_k: Option<i32>) -> Result<(), anyhow::Error> {
    match top_k {
        None => Ok(()),
        Some(k) if k >= -1 => Ok(()),
        _ => anyhow::bail!("Top_k must be null or greater than or equal to -1"),
    }
}

/// Validates mutual exclusion of temperature and top_p
pub fn validate_temperature_top_p_exclusion(
    temperature: Option<f32>,
    top_p: Option<f32>,
) -> Result<(), anyhow::Error> {
    match (temperature, top_p) {
        (Some(t), Some(p)) if t != 1.0 && p != 1.0 => {
            anyhow::bail!("Only one of temperature or top_p should be set (not both)");
        }
        _ => Ok(()),
    }
}

/// Checks Dynamo's optional repetition penalty without mutation.
/// None and typed NaN succeed; values <= 0 or > 2 return a plain-text error.
pub fn validate_repetition_penalty(repetition_penalty: Option<f32>) -> Result<(), anyhow::Error> {
    // It should be greater than 0.0 and less than equal to 2.0
    if let Some(penalty) = repetition_penalty
        && (penalty <= MIN_REPETITION_PENALTY || penalty > MAX_REPETITION_PENALTY)
    {
        anyhow::bail!(
            "Repetition penalty must be between {} and {}, got {}",
            MIN_REPETITION_PENALTY,
            MAX_REPETITION_PENALTY,
            penalty
        );
    }
    Ok(())
}

/// Checks each logit-bias entry in map order: parse its key as u32, reject a token
/// id given more than once, admit a JSON number, then narrow to f32 and check
/// [-100, 100]. None and empty maps succeed. Returns the first plain-text error
/// without mutation; invalid keys are not echoed.
pub fn validate_logit_bias(
    logit_bias: &Option<std::collections::HashMap<String, serde_json::Value>>,
) -> Result<(), anyhow::Error> {
    let logit_bias = match logit_bias {
        Some(val) => val,
        None => return Ok(()),
    };

    let mut seen_ids = std::collections::HashSet::new();
    for (token, bias_value) in logit_bias {
        let token_id = token.parse::<u32>().map_err(|_| {
            anyhow::anyhow!("Logit bias key must be a non-negative 32-bit integer token id")
        })?;

        if !seen_ids.insert(token_id) {
            anyhow::bail!("Logit bias token id {token_id} is specified more than once");
        }

        let bias = bias_value.as_f64().ok_or_else(|| {
            anyhow::anyhow!(
                "Logit bias value for token '{}' must be a number, got {:?}",
                token,
                bias_value
            )
        })? as f32;

        validation::openai::validate_logit_bias_value(bias).map_err(|error| {
            anyhow::anyhow!(
                "Logit bias for token '{}' must be between {} and {}, got {}",
                token,
                MIN_LOGIT_BIAS,
                MAX_LOGIT_BIAS,
                error.value
            )
        })?;
    }
    Ok(())
}

/// Validates total choices (batch_size × n) doesn't exceed maximum
pub fn validate_total_choices(batch_size: usize, n: u8) -> Result<(), anyhow::Error> {
    let total_choices = batch_size * (n as usize);
    if total_choices > MAX_TOTAL_CHOICES {
        anyhow::bail!(
            "Total choices (batch_size × n = {} × {} = {}) exceeds maximum of {}",
            batch_size,
            n,
            total_choices,
            MAX_TOTAL_CHOICES
        );
    }
    Ok(())
}

/// Validates n and temperature interaction
/// When n > 1, temperature must be > 0 to ensure diverse outputs
pub fn validate_n_with_temperature(
    n: Option<u8>,
    temperature: Option<f32>,
) -> Result<(), anyhow::Error> {
    if let Some(n_value) = n
        && n_value > 1
    {
        let temp = temperature.unwrap_or(1.0);
        if temp == 0.0 {
            anyhow::bail!(
                "When n > 1, temperature must be greater than 0 to ensure diverse outputs. Got n={}, temperature={}",
                n_value,
                temp
            );
        }
    }
    Ok(())
}

/// Validates model parameter
pub fn validate_model(model: &str) -> Result<(), anyhow::Error> {
    if model.trim().is_empty() {
        anyhow::bail!("Model cannot be empty");
    }
    Ok(())
}

/// Validates user parameter
pub fn validate_user(user: Option<&str>) -> Result<(), anyhow::Error> {
    if let Some(user_id) = user
        && user_id.trim().is_empty()
    {
        anyhow::bail!("User ID cannot be empty");
    }
    Ok(())
}

/// Validates stop sequences
pub fn validate_stop(stop: &Option<dynamo_protocols::types::Stop>) -> Result<(), anyhow::Error> {
    if let Some(stop_value) = stop {
        match stop_value {
            dynamo_protocols::types::Stop::String(s) => {
                if s.is_empty() {
                    anyhow::bail!("Stop sequence cannot be empty");
                }
            }
            dynamo_protocols::types::Stop::StringArray(sequences) => {
                // Treat `"stop": []` as no client-supplied stop strings, matching
                // stock vLLM and stock SGLang. OpenAI's published schema specifies
                // one to four items for the array form.
                // `get_stop()` maps the empty list to `None`.
                // OpenAI Chat Completions schema https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
                // OpenAI Completions schema https://developers.openai.com/api/reference/resources/completions/methods/create
                // Stock vLLM sampling parameters https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/sampling_params.py#L581-L584
                // Stock SGLang sampling parameters https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/sampling/sampling_params.py#L331-L352
                if sequences.is_empty() {
                    return Ok(());
                }
                if sequences.len() > MAX_STOP_SEQUENCES {
                    return Err(crate::worker::invalid_argument_error(format!(
                        "Maximum of {} stop sequences allowed, got {}",
                        MAX_STOP_SEQUENCES,
                        sequences.len()
                    )));
                }
                for (i, sequence) in sequences.iter().enumerate() {
                    if sequence.is_empty() {
                        anyhow::bail!("Stop sequence at index {} cannot be empty", i);
                    }
                }
            }
            dynamo_protocols::types::Stop::TokenIdArray(token_ids) => {
                if token_ids.is_empty() {
                    anyhow::bail!("Stop token IDs array cannot be empty");
                }
                validate_stop_token_id_count(token_ids)?;
            }
        }
    }
    Ok(())
}

/// Validates the number of stop token IDs. Request validation also applies it to the
/// combined `stop` and `stop_token_ids` list, which can exceed the limit when each list
/// alone does not.
pub fn validate_stop_token_id_count(
    token_ids: &[crate::types::TokenIdType],
) -> Result<(), anyhow::Error> {
    if token_ids.len() > MAX_STOP_SEQUENCES {
        return Err(crate::worker::invalid_argument_error(format!(
            "Maximum of {} stop token IDs allowed, got {}",
            MAX_STOP_SEQUENCES,
            token_ids.len()
        )));
    }
    Ok(())
}

//
// Chat Completion Specific
//

/// Validates messages array
pub fn validate_messages(messages: &[ChatCompletionRequestMessage]) -> Result<(), anyhow::Error> {
    if messages.is_empty() {
        anyhow::bail!("Messages array cannot be empty");
    }
    // Prior assistant tool-call messages in the request must carry arguments
    // as a JSON object string; reject bad non-empty shapes before chat-template rendering.
    // This was caught in MiniMax-M3 multi-turn tool-call tests.
    // Skipped in non-strict mode: renderers like Kimi K3 accept raw argument strings.
    if !*DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION {
        validate_tool_call_arguments_object_only(messages)?;
    }
    Ok(())
}

/// Historical tool-call `function.arguments` must be JSON object strings for
/// object-only renderers (e.g. the `glm47` parser family and
/// `tool_call_arguments_format: json_object`). Shared by the strict admission
/// preflight and the compatibility-mode renderer-aware check in the HTTP
/// handlers.
pub fn validate_tool_call_arguments_object_only(
    messages: &[ChatCompletionRequestMessage],
) -> Result<(), anyhow::Error> {
    for (message_index, message) in messages.iter().enumerate() {
        if let ChatCompletionRequestMessage::Assistant(assistant) = message
            && let Some(tool_calls) = &assistant.tool_calls
        {
            for (tool_call_index, tool_call) in tool_calls.iter().enumerate() {
                validate_json_object_string(
                    &tool_call.function.arguments,
                    format!(
                        "`messages[{message_index}].tool_calls[{tool_call_index}].function.arguments`"
                    ),
                )?;
            }
        }
    }
    Ok(())
}

/// Maximum historical tool-call argument nesting admitted for streaming
/// compatibility-mode requests on routes that JSON-parse arguments lazily.
/// Matches serde_json's default recursion limit, so nothing the merge base
/// admitted is newly rejected; the Python preprocessing decoders this guards
/// fail far deeper (~300 for `copy.deepcopy`, ~1k+ for `json.loads`).
pub const JSON_NESTING_ADMISSION_LIMIT: usize = 128;

/// Bracket-nesting depth of a JSON document, ignoring brackets inside string
/// literals. Malformed input is fine here: this guard only protects decoder
/// recursion budgets downstream, and those fail only on deeply nested input.
fn json_nesting_depth(value: &str) -> usize {
    let mut depth = 0usize;
    let mut max_depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for ch in value.chars() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '[' | '{' => {
                depth += 1;
                max_depth = max_depth.max(depth);
            }
            ']' | '}' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    max_depth
}

/// Rejects historical tool-call arguments whose JSON nesting exceeds
/// `max_depth`. Non-object and malformed strings pass: lazy Python
/// preprocessing leaves malformed strings untouched and hands parseable
/// non-objects to templates that accept them; only nesting depth blows the
/// decoder recursion budgets after a streaming HTTP 200 is committed.
pub fn validate_tool_call_arguments_nesting(
    messages: &[ChatCompletionRequestMessage],
    max_depth: usize,
) -> Result<(), anyhow::Error> {
    for (message_index, message) in messages.iter().enumerate() {
        let ChatCompletionRequestMessage::Assistant(assistant) = message else {
            continue;
        };
        let Some(tool_calls) = &assistant.tool_calls else {
            continue;
        };
        for (tool_call_index, tool_call) in tool_calls.iter().enumerate() {
            let arguments = &tool_call.function.arguments;
            if arguments.trim().is_empty() {
                continue;
            }
            if json_nesting_depth(arguments) > max_depth {
                anyhow::bail!(
                    "`messages[{message_index}].tool_calls[{tool_call_index}].function.arguments` \
                     exceeds the maximum JSON nesting depth of {max_depth}"
                );
            }
        }
    }
    Ok(())
}

fn validate_json_object_string(value: &str, field: String) -> Result<(), anyhow::Error> {
    if value.trim().is_empty() {
        return Ok(());
    }
    let parsed: serde_json::Value = serde_json::from_str(value)
        .map_err(|error| anyhow::anyhow!("{field} must be a valid JSON object string: {error}"))?;
    if !parsed.is_object() {
        anyhow::bail!("{field} must be a valid JSON object string");
    }
    Ok(())
}

/// Merges and validates request tools and tools declared in system messages.
/// An explicitly empty request list is invalid unless system messages supply tools.
pub fn validated_effective_tools(
    request: &CreateChatCompletionRequest,
) -> Result<Cow<'_, [ChatCompletionTool]>, anyhow::Error> {
    let dynamic_tools = request
        .dynamic_system_tools()
        .enumerate()
        .map(|(index, tool)| normalize_dynamic_system_tool(tool, index))
        .collect::<Result<Vec<_>, _>>()?;

    // Check the request field, not the merged slice below: an omitted `tools`
    // field also produces an empty slice and must stay valid. System-message
    // tools still make an explicit `tools: []` usable.
    if dynamic_tools.is_empty() && request.tools.as_ref().is_some_and(|tools| tools.is_empty()) {
        anyhow::bail!("tools array cannot be empty; omit the field entirely to disable tool use");
    }

    let tools = if dynamic_tools.is_empty() {
        Cow::Borrowed(request.tools.as_deref().unwrap_or_default())
    } else {
        let mut tools = request.tools.clone().unwrap_or_default();
        tools.extend(dynamic_tools);
        Cow::Owned(tools)
    };

    validate_tools(&Some(tools.as_ref()))?;
    validate_tool_definition_conflicts(
        request.tools.as_deref().unwrap_or_default(),
        request.tool_choice.as_ref(),
    )?;
    Ok(tools)
}

pub(crate) fn validate_tool_definition_conflicts(
    tools: &[ChatCompletionTool],
    choice: Option<&ChatCompletionToolChoiceOption>,
) -> anyhow::Result<()> {
    if let Some((first_index, index)) = find_tool_definition_conflict(tools, choice) {
        let name = &tools[index].function.name;
        anyhow::bail!(
            "Conflicting definitions for tool '{name}' in tools[{first_index}] and \
             tools[{index}]: parameter schemas or strict settings differ"
        );
    }
    Ok(())
}

pub(crate) fn find_tool_definition_conflict(
    tools: &[ChatCompletionTool],
    choice: Option<&ChatCompletionToolChoiceOption>,
) -> Option<(usize, usize)> {
    if tools.len() < 2 {
        return None;
    }

    let selected_name = match choice {
        Some(ChatCompletionToolChoiceOption::None) => return None,
        Some(ChatCompletionToolChoiceOption::Named(named)) => Some(named.function.name.as_str()),
        _ => None,
    };
    let mut definitions: HashMap<&str, usize> = HashMap::new();
    for (index, tool) in tools.iter().enumerate() {
        let name = tool.function.name.as_str();
        if selected_name.is_some_and(|selected| selected != name) {
            continue;
        }

        let first_index = *definitions.entry(name).or_insert(index);
        if first_index == index {
            continue;
        }
        let first = &tools[first_index].function;
        if first.parameters != tool.function.parameters || first.strict != tool.function.strict {
            return Some((first_index, index));
        }
    }
    None
}

fn normalize_dynamic_system_tool(
    tool: &Value,
    index: usize,
) -> Result<ChatCompletionTool, anyhow::Error> {
    let object = tool.as_object().ok_or_else(|| {
        anyhow::anyhow!("dynamic system tool at index {index} must be a JSON object")
    })?;
    let function = match (object.get("type"), object.get("function")) {
        (Some(Value::String(kind)), Some(Value::Object(function))) if kind == "function" => {
            function
        }
        (Some(kind), _) if kind.as_str() != Some("function") => {
            anyhow::bail!("dynamic system tool at index {index} must have type=\"function\"");
        }
        (Some(_), _) => {
            anyhow::bail!(
                "dynamic system tool at index {index} with type=\"function\" needs a function object"
            );
        }
        (None, Some(_)) => {
            anyhow::bail!(
                "dynamic system tool at index {index} with a function field needs type=\"function\""
            );
        }
        (None, None) => object,
    };

    let name = function
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!("dynamic system tool at index {index} needs a non-empty string name")
        })?;
    let description = optional_dynamic_string(function.get("description"), "description", index)?;
    let parameters = match function.get("parameters") {
        None | Some(Value::Null) => None,
        Some(parameters @ Value::Object(_)) => Some(parameters.clone()),
        Some(_) => {
            anyhow::bail!(
                "dynamic system tool at index {index} parameters must be a JSON Schema object"
            );
        }
    };
    let strict = match function.get("strict") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(strict)) => Some(*strict),
        Some(_) => {
            anyhow::bail!("dynamic system tool at index {index} strict must be a boolean");
        }
    };

    Ok(ChatCompletionTool {
        custom: None,
        r#type: ChatCompletionToolType::Function,
        defer_loading: None,
        function: FunctionObject {
            name: name.to_string(),
            description,
            parameters,
            strict,
            defer_loading: None,
        },
    })
}

fn optional_dynamic_string(
    value: Option<&Value>,
    field: &str,
    index: usize,
) -> Result<Option<String>, anyhow::Error> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.clone())),
        Some(_) => anyhow::bail!("dynamic system tool at index {index} {field} must be a string"),
    }
}

/// Validates tools array
pub fn validate_tools(
    tools: &Option<&[dynamo_protocols::types::ChatCompletionTool]>,
) -> Result<(), anyhow::Error> {
    let tools = match tools {
        Some(val) => val,
        None => return Ok(()),
    };

    if tools.len() > MAX_TOOLS {
        anyhow::bail!(
            "Maximum of {} tools are supported, got {}",
            MAX_TOOLS,
            tools.len()
        );
    }

    let skip_strict_schema_validation = *DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION;
    for (i, tool) in tools.iter().enumerate() {
        if tool.function.name.len() > MAX_FUNCTION_NAME_LENGTH {
            anyhow::bail!(
                "Function name at index {} exceeds {} character limit, got {} characters",
                i,
                MAX_FUNCTION_NAME_LENGTH,
                tool.function.name.len()
            );
        }
        if tool.function.name.trim().is_empty() {
            anyhow::bail!("Function name at index {} cannot be empty", i);
        }
        if !tool
            .function
            .name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        {
            anyhow::bail!(
                "Function at index {} has an invalid name: \"{}\". \
                 Only a-z, A-Z, 0-9, underscores, dashes, and dots are allowed.",
                i,
                tool.function.name,
            );
        }
        if let Some(parameters) = &tool.function.parameters
            && !parameters.is_object()
        {
            anyhow::bail!(
                "Function parameters at index {} for \"{}\" must be a JSON Schema object",
                i,
                tool.function.name,
            );
        }
        super::strict_schema::validate_strict_function(
            &tool.function,
            skip_strict_schema_validation,
        )?;
    }
    Ok(())
}

/// Validates that forced tool_choice requests refer to available tools.
pub fn validate_tool_choice(
    tool_choice: &Option<ChatCompletionToolChoiceOption>,
    tools: Option<&[dynamo_protocols::types::ChatCompletionTool]>,
) -> Result<(), anyhow::Error> {
    match validate_openai_tool_choice(tool_choice.as_ref(), tools) {
        Ok(()) => Ok(()),
        Err(ToolChoiceError::EmptyTools) => {
            anyhow::bail!("tool_choice is \"required\" but tools is empty")
        }
        Err(ToolChoiceError::MissingTools) => match tool_choice {
            Some(ChatCompletionToolChoiceOption::Required) => {
                anyhow::bail!("tool_choice is \"required\" but tools is empty")
            }
            Some(ChatCompletionToolChoiceOption::Named(named)) => anyhow::bail!(
                "tool named \"{}\" in tool_choice is not present in tools",
                named.function.name
            ),
            _ => Err(ToolChoiceError::MissingTools.into()),
        },
        Err(ToolChoiceError::ToolNotFound(name)) => {
            anyhow::bail!("tool named \"{name}\" in tool_choice is not present in tools")
        }
        Err(error) => Err(error.into()),
    }
}

/// Validates reasoning effort parameter
pub fn validate_reasoning_effort(
    _reasoning_effort: &Option<dynamo_protocols::types::ReasoningEffort>,
) -> Result<(), anyhow::Error> {
    // TODO ADD HERE
    // ReasoningEffort is an enum, so if it exists, it's valid by definition
    // This function is here for completeness and future validation needs
    Ok(())
}

/// Validates service tier parameter
pub fn validate_service_tier(
    _service_tier: &Option<dynamo_protocols::types::ServiceTier>,
) -> Result<(), anyhow::Error> {
    // TODO ADD HERE
    // ServiceTier is an enum, so if it exists, it's valid by definition
    // This function is here for completeness and future validation needs
    Ok(())
}

//
// Completion Specific
//

/// Validates prompt
pub fn validate_prompt(prompt: &dynamo_protocols::types::Prompt) -> Result<(), anyhow::Error> {
    match prompt {
        dynamo_protocols::types::Prompt::String(s) => {
            if s.is_empty() {
                anyhow::bail!("Prompt string cannot be empty");
            }
        }
        dynamo_protocols::types::Prompt::StringArray(arr) => {
            if arr.is_empty() {
                anyhow::bail!("Prompt string array cannot be empty");
            }
            for (i, s) in arr.iter().enumerate() {
                if s.is_empty() {
                    anyhow::bail!("Prompt string at index {} cannot be empty", i);
                }
            }
        }
        dynamo_protocols::types::Prompt::IntegerArray(arr) => {
            if arr.is_empty() {
                anyhow::bail!("Prompt integer array cannot be empty");
            }
        }
        dynamo_protocols::types::Prompt::ArrayOfIntegerArray(arr) => {
            if arr.is_empty() {
                anyhow::bail!("Prompt array of integer arrays cannot be empty");
            }
            for (i, inner_arr) in arr.iter().enumerate() {
                if inner_arr.is_empty() {
                    anyhow::bail!("Prompt integer array at index {} cannot be empty", i);
                }
            }
        }
    }
    Ok(())
}

/// Validates prompt and prompt_embeds fields together.
///
/// This function consolidates all prompt-related validation:
/// - Ensures at least one of prompt or prompt_embeds is provided
/// - If prompt_embeds is provided, validates its format (base64, size limits)
/// - If prompt_embeds is NOT provided, validates that prompt is non-empty
///
/// Format for prompt_embeds: PyTorch tensor serialized with torch.save() and base64-encoded
pub fn validate_prompt_or_embeds(
    prompt: Option<&dynamo_protocols::types::Prompt>,
    prompt_embeds: Option<&str>,
) -> Result<(), anyhow::Error> {
    // Check that at least one is provided
    if prompt.is_none() && prompt_embeds.is_none() {
        anyhow::bail!("At least one of 'prompt' or 'prompt_embeds' must be provided");
    }

    // If prompt_embeds is provided, validate it
    if let Some(embeds) = prompt_embeds {
        validate_prompt_embeds_format(embeds)?;
    } else if let Some(p) = prompt {
        // Only validate prompt content if prompt_embeds is NOT provided
        // When embeddings are present, prompt can be empty/placeholder
        validate_prompt(p)?;
    }

    Ok(())
}

/// Validates prompt_embeds format (internal helper)
/// Format: PyTorch tensor serialized with torch.save() and base64-encoded
fn validate_prompt_embeds_format(embeds: &str) -> Result<(), anyhow::Error> {
    use base64::{Engine as _, engine::general_purpose};

    // Validate base64 encoding first
    let decoded = general_purpose::STANDARD
        .decode(embeds)
        .map_err(|_| anyhow::anyhow!("prompt_embeds must be valid base64-encoded data"))?;

    // Check minimum size on decoded bytes (100 bytes)
    const MIN_SIZE: usize = 100;
    if decoded.len() < MIN_SIZE {
        anyhow::bail!(
            "prompt_embeds decoded data must be at least {MIN_SIZE} bytes, got {} bytes",
            decoded.len()
        );
    }

    // Check maximum size on decoded bytes (10MB)
    const MAX_SIZE: usize = 10 * 1024 * 1024;
    if decoded.len() > MAX_SIZE {
        anyhow::bail!(
            "prompt_embeds decoded data exceeds maximum size of 10MB, got {} bytes",
            decoded.len()
        );
    }

    Ok(())
}

/// Validates prompt_embeds field (public wrapper for standalone validation)
/// Format: PyTorch tensor serialized with torch.save() and base64-encoded
pub fn validate_prompt_embeds(prompt_embeds: Option<&str>) -> Result<(), anyhow::Error> {
    if let Some(embeds) = prompt_embeds {
        validate_prompt_embeds_format(embeds)?;
    }
    Ok(())
}

/// Checks an optional log-probability count against `max`, the serving
/// model's limit: 20 unless its workers publish their own `max_logprobs`. The
/// library rules are fixed at 20, so this check is local. `label` names the
/// field in the error (`Top_logprobs` or `Logprobs`).
pub fn validate_max_logprobs(label: &str, count: Option<u8>, max: u8) -> Result<(), anyhow::Error> {
    if let Some(count) = count
        && count > max
    {
        anyhow::bail!("{label} must be between 0 and {max}, got {count}");
    }
    Ok(())
}

/// Checks the optional OpenAI `best_of` count [0, 20], then Dynamo's local
/// `best_of >= n` rule when both are present. None succeeds. Returns the library
/// diagnostic for a range failure and a local error for the relationship.
pub fn validate_best_of(best_of: Option<u8>, n: Option<u8>) -> Result<(), anyhow::Error> {
    validation::openai::validate_best_of(best_of)?;
    if let (Some(best_of_value), Some(n_value)) = (best_of, n)
        && best_of_value < n_value
    {
        anyhow::bail!(
            "Best_of must be greater than or equal to n, got best_of={} and n={}",
            best_of_value,
            n_value
        );
    }
    Ok(())
}

/// Validates suffix parameter
pub fn validate_suffix(suffix: Option<&str>) -> Result<(), anyhow::Error> {
    if let Some(suffix_str) = suffix {
        // Suffix can be empty, but if it's very long it might cause issues
        if suffix_str.len() > 10000 {
            anyhow::bail!("Suffix is too long, maximum 10000 characters");
        }
    }
    Ok(())
}

const MAX_OUTPUT_TOKENS: u32 = 1_048_576;

/// Checks Dynamo's optional output-token limit without mutation.
/// None or 1..=1_048_576 succeeds; zero and larger values return distinct plain-text errors.
pub fn validate_max_tokens(max_tokens: Option<u32>) -> Result<(), anyhow::Error> {
    if let Some(tokens) = max_tokens
        && tokens == 0
    {
        anyhow::bail!("Max tokens must be greater than 0, got {}", tokens);
    }
    if let Some(tokens) = max_tokens
        && tokens > MAX_OUTPUT_TOKENS
    {
        anyhow::bail!(
            "Max tokens must not exceed {}, got {}",
            MAX_OUTPUT_TOKENS,
            tokens
        );
    }
    Ok(())
}

/// Checks Dynamo's optional chat completion-token limit without mutation.
/// None or 1..=1_048_576 succeeds; zero and larger values return distinct plain-text errors.
pub fn validate_max_completion_tokens(
    max_completion_tokens: Option<u32>,
) -> Result<(), anyhow::Error> {
    if let Some(tokens) = max_completion_tokens
        && tokens == 0
    {
        anyhow::bail!(
            "Max completion tokens must be greater than 0, got {}",
            tokens
        );
    }
    if let Some(tokens) = max_completion_tokens
        && tokens > MAX_OUTPUT_TOKENS
    {
        anyhow::bail!(
            "Max completion tokens must not exceed {}, got {}",
            MAX_OUTPUT_TOKENS,
            tokens
        );
    }
    Ok(())
}

//
// Helpers
//

pub fn validate_range<T>(value: Option<T>, range: &(T, T)) -> anyhow::Result<Option<T>>
where
    T: PartialOrd + Display,
{
    if value.is_none() {
        return Ok(None);
    }
    let value = value.unwrap();
    if value < range.0 || value > range.1 {
        anyhow::bail!("Value {} is out of range [{}, {}]", value, range.0, range.1);
    }
    Ok(Some(value))
}

/// A nested `chat_template` bypasses Dynamo's top-level rejection and is
/// promoted into the rendered template, so block it for every chat processor.
pub fn validate_chat_template_args(
    chat_template_args: Option<&std::collections::HashMap<String, serde_json::Value>>,
) -> Result<(), anyhow::Error> {
    if let Some(args) = chat_template_args
        && args.contains_key("chat_template")
    {
        anyhow::bail!("`chat_template` is not supported inside `chat_template_args`");
    }
    Ok(())
}

/// Rejects a request with conflicting guided-decoding options.
///
/// The conflict rule itself lives in [`crate::worker::GuidedDecodingOptions::validate`],
/// reached here through `from_optional`, so this function adds no second copy of it. What it adds is
/// the call at the request-validation boundary: every other field is checked here, where
/// a failure becomes a 400 naming the problem, while guided decoding was checked only
/// later inside `extract_sampling_options`. By that point the error is an untyped
/// `anyhow` with nothing for the HTTP layer to branch on, so a malformed request was
/// reported to the caller as `500 Internal Server Error`.
///
/// `structural_tag` has no `CommonExtProvider` getter, matching `extract_sampling_options`,
/// which also passes `None` for it.
pub fn validate_guided_decoding(request: &impl CommonExtProvider) -> Result<(), anyhow::Error> {
    extract_guided_decoding_options(request)?;
    Ok(())
}

/// vLLM `ChatCompletionRequest` (`mode="before"`): both flags true on the raw
/// payload is an error. Omitted `add_generation_prompt` finalizes to true (vLLM
/// 0.27.1 and the Python frontend), so `continue_final_message=true` requires
/// an explicit `add_generation_prompt=false`. Generic HuggingFace continuation
/// is not assistant-only; last-message role is checked at truncation time.
pub fn validate_continue_final_message(
    add_generation_prompt: Option<bool>,
    continue_final_message: Option<bool>,
) -> Result<(), anyhow::Error> {
    if continue_final_message != Some(true) {
        return Ok(());
    }
    if add_generation_prompt.unwrap_or(true) {
        anyhow::bail!(
            "Cannot set both `continue_final_message` and `add_generation_prompt` to True."
        );
    }
    Ok(())
}

/// Chat-template generation controls are meaningless on `/v1/completions`.
/// Reject them so they are not silently ignored after landing on `CommonExt`.
pub fn validate_chat_only_generation_flags(
    add_generation_prompt: Option<bool>,
    continue_final_message: Option<bool>,
) -> Result<(), anyhow::Error> {
    if add_generation_prompt.is_some() || continue_final_message.is_some() {
        anyhow::bail!(
            "`add_generation_prompt` and `continue_final_message` are only supported on /v1/chat/completions"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::json;

    use super::*;
    use crate::ValidateRequest;
    use crate::openai::completions::NvCreateCompletionRequest;

    #[test]
    fn conflicting_top_level_tool_definitions_are_rejected() {
        let first = json!({"type":"function","function":{
            "name":"lookup", "parameters":{"type":"object","properties":{},"additionalProperties":false,"required":[]}, "strict":false
        }});
        for change in [
            json!({"parameters":{"type":"object","properties":{"city":{"type":"string"}}}}),
            json!({"strict":true}),
            json!({"strict":null}),
            json!({"parameters":null}),
        ] {
            let mut second = first.clone();
            second["function"]
                .as_object_mut()
                .unwrap()
                .extend(change.as_object().unwrap().clone());
            for tools in [json!([first, second]), json!([second, first])] {
                let request: CreateChatCompletionRequest = serde_json::from_value(json!({
                    "model":"test", "messages":[{"role":"user","content":"lookup"}],
                    "tools":tools
                }))
                .unwrap();
                let error = validated_effective_tools(&request).unwrap_err().to_string();
                assert_eq!(
                    error,
                    "Conflicting definitions for tool 'lookup' in tools[0] and tools[1]: \
                     parameter schemas or strict settings differ"
                );
            }
        }
    }

    #[test]
    fn conflicting_tool_definitions_pass_when_tool_choice_is_none() {
        let request: CreateChatCompletionRequest = serde_json::from_value(json!({
            "model":"test", "messages":[{"role":"user","content":"lookup"}], "tool_choice":"none",
            "tools":[
                {"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}},
                {"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"order_id":{"type":"integer"}}}}}
            ]
        }))
        .unwrap();
        assert_eq!(validated_effective_tools(&request).unwrap().len(), 2);
    }

    #[test]
    fn repeated_top_level_tool_definitions_preserve_compatible_requests() {
        let first = json!({"type":"function","function":{
            "name":"lookup", "parameters":{"type":"object","properties":{},"additionalProperties":false,"required":[]}, "strict":false
        }});
        let mut renamed = first.clone();
        renamed["function"]["name"] = json!("other_lookup");
        let mut described = first.clone();
        described["function"]["description"] = json!("Look up a record");
        for tools in [
            json!([first, first]),
            json!([first, renamed]),
            json!([first, described]),
        ] {
            let request: CreateChatCompletionRequest = serde_json::from_value(json!({
                "model":"test", "messages":[{"role":"user","content":"lookup"}], "tools":tools
            }))
            .unwrap();
            assert_eq!(validated_effective_tools(&request).unwrap().len(), 2);
        }
    }

    #[test]
    fn top_level_tool_check_preserves_dynamic_system_declarations() {
        let request: CreateChatCompletionRequest = serde_json::from_value(json!({
            "model":"test",
            "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],
            "messages":[
                {"role":"system","tools":[{"name":"lookup","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}]},
                {"role":"user","content":"lookup"}
            ]
        })).unwrap();
        assert_eq!(validated_effective_tools(&request).unwrap().len(), 2);
    }

    #[test]
    fn custom_message_content_preserves_model_validation() {
        use crate::openai::chat_completions::NvCreateChatCompletionRequest;

        let custom = json!({"type":"custom", "kind":"sensor", "fields":{"payload":"value"}});
        for message in [
            json!({"role":"user", "content":[custom.clone()]}),
            json!({"role":"tool", "tool_call_id":"call_1", "content":[custom]}),
        ] {
            let mut request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                "model":"test", "messages":[message]
            }))
            .unwrap();
            request.validate().unwrap();
            request.inner.model.clear();
            assert!(request.validate().is_err());
        }
    }

    /// Echoing client-controlled keys can duplicate a whole request body while
    /// building HTTP errors, so oversized keys must also yield a fixed diagnostic.
    #[test]
    fn test_validate_logit_bias_keys() {
        let bias = |key: &str| Some(HashMap::from([(key.to_string(), json!(1.0))]));
        let oversized_key = "x".repeat(16 * 1024);

        for key in ["not-a-token", "-1", "", "1.5", "4294967296", &oversized_key] {
            let msg = validate_logit_bias(&bias(key)).unwrap_err().to_string();
            assert_eq!(
                msg,
                "Logit bias key must be a non-negative 32-bit integer token id"
            );
        }

        for key in ["0", "50256", "4294967295"] {
            assert!(validate_logit_bias(&bias(key)).is_ok(), "key: {key}");
        }
    }

    #[test]
    fn test_validate_logit_bias_rejects_duplicate_token_ids() {
        for second_key in ["+18", "018"] {
            let bias = Some(HashMap::from([
                ("18".to_string(), json!(-100)),
                (second_key.to_string(), json!(100)),
            ]));
            let msg = validate_logit_bias(&bias).unwrap_err().to_string();
            assert_eq!(
                msg, "Logit bias token id 18 is specified more than once",
                "second key: {second_key}"
            );
        }

        let distinct = Some(HashMap::from([
            ("18".to_string(), json!(-100)),
            ("19".to_string(), json!(100)),
        ]));
        assert!(validate_logit_bias(&distinct).is_ok());
    }

    /// A valid token ID must still reach the numeric and range checks for its
    /// bias value, rather than letting key validation mask a missing value check.
    #[test]
    fn test_validate_logit_bias_values_with_valid_key() {
        for (value, expected_error) in [
            (json!("not-a-number"), "must be a number"),
            (json!(-101.0), "must be between -100 and 100"),
            (json!(101.0), "must be between -100 and 100"),
        ] {
            let bias = Some(HashMap::from([("50256".to_string(), value)]));
            let msg = validate_logit_bias(&bias).unwrap_err().to_string();
            assert!(msg.contains("'50256'"), "unexpected error: {msg}");
            assert!(msg.contains(expected_error), "unexpected error: {msg}");
        }
    }

    fn unknown_fields() -> HashMap<String, serde_json::Value> {
        HashMap::from([("experimental_field".to_string(), json!("value"))])
    }

    fn explicit_guided_decoding_options() -> Vec<CommonExt> {
        vec![
            CommonExt {
                guided_json: Some(json!({"type": "object"})),
                ..Default::default()
            },
            CommonExt {
                guided_regex: Some("[a-z]+".to_string()),
                ..Default::default()
            },
            CommonExt {
                guided_choice: Some(vec!["yes".to_string(), "no".to_string()]),
                ..Default::default()
            },
            CommonExt {
                guided_grammar: Some("root ::= 'yes'".to_string()),
                ..Default::default()
            },
        ]
    }

    #[test]
    fn structured_response_format_rejects_explicit_guided_decoding() {
        let response_format = Some(dynamo_protocols::types::ResponseFormat::JsonObject);

        for common in explicit_guided_decoding_options() {
            let error = validate_response_format_conflicts(&response_format, &common).unwrap_err();
            assert_eq!(
                error.to_string(),
                "`response_format` cannot be used together with `guided_json`, `guided_regex`, \
                 `guided_choice`, or `guided_grammar`"
            );
        }
    }

    #[test]
    fn text_response_format_allows_explicit_guided_decoding() {
        let response_format = Some(dynamo_protocols::types::ResponseFormat::Text);

        for common in explicit_guided_decoding_options() {
            validate_response_format_conflicts(&response_format, &common).unwrap();
        }
    }

    #[test]
    fn empty_guided_choice_does_not_conflict_with_response_format() {
        let response_format = Some(dynamo_protocols::types::ResponseFormat::JsonObject);
        let common = CommonExt {
            guided_choice: Some(Vec::new()),
            ..Default::default()
        };

        validate_response_format_conflicts(&response_format, &common).unwrap();
    }

    #[test]
    fn validate_chat_template_args_rejects_nested_chat_template() {
        let args = HashMap::from([(
            "chat_template".to_string(),
            json!("{% for _ in range(10**9) %}x{% endfor %}"),
        )]);
        let err = validate_chat_template_args(Some(&args)).unwrap_err();
        assert!(err.to_string().contains("chat_template"));
    }

    #[test]
    fn validate_chat_template_args_accepts_other_keys() {
        let args = HashMap::from([("enable_thinking".to_string(), json!(false))]);
        validate_chat_template_args(Some(&args)).unwrap();
        validate_chat_template_args(None).unwrap();
    }

    #[test]
    fn validate_response_format_rejects_null_json_schema() {
        let response_format = serde_json::from_value(json!({
            "type": "json_schema",
            "json_schema": {
                "name": "test_schema",
                "schema": null
            }
        }))
        .unwrap();

        let err = validate_response_format(&Some(response_format)).unwrap_err();
        assert!(err.to_string().contains("schema` is required"));
    }

    #[test]
    fn null_passthrough_fields_are_omitted_from_chat_and_completion_requests() {
        use crate::ValidateRequest;
        use crate::nvext::request_cache_salt;
        use crate::openai::{
            OpenAIStopConditionsProvider, chat_completions::NvCreateChatCompletionRequest,
            completions::NvCreateCompletionRequest,
        };

        let mut payload = json!({"model": "test-model"});
        for field in PASSTHROUGH_EXTRA_FIELDS {
            payload[field] = serde_json::Value::Null;
        }

        let mut chat_payload = payload.clone();
        chat_payload["messages"] = json!([{"role": "user", "content": "hello"}]);
        let chat: NvCreateChatCompletionRequest = serde_json::from_value(chat_payload).unwrap();
        ValidateRequest::validate(&chat).unwrap();
        assert!(chat.unsupported_fields.is_empty());
        assert_eq!(chat.get_stop_token_ids(), None);
        assert_eq!(request_cache_salt(&chat), None);

        payload["prompt"] = json!("hello");
        let completion: NvCreateCompletionRequest = serde_json::from_value(payload).unwrap();
        ValidateRequest::validate(&completion).unwrap();
        assert!(completion.unsupported_fields.is_empty());
        assert_eq!(completion.get_stop_token_ids(), None);
        assert_eq!(request_cache_salt(&completion), None);

        let unknown_null: NvCreateChatCompletionRequest = serde_json::from_value(json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "experimental_field": null,
        }))
        .unwrap();
        assert_eq!(
            unknown_null.unsupported_fields.get("experimental_field"),
            Some(&serde_json::Value::Null)
        );
        let err = ValidateRequest::validate(&unknown_null).unwrap_err();
        assert!(err.to_string().contains("experimental_field"));
    }

    #[test]
    fn extra_field_deserialization_preserves_non_null_values() {
        #[derive(serde::Deserialize)]
        struct ExtraFields {
            #[serde(flatten, deserialize_with = "deserialize_extra_fields")]
            fields: HashMap<String, serde_json::Value>,
        }

        let fields: ExtraFields = serde_json::from_value(json!({
            "cache_salt": "tenant",
            "stop_token_ids": [],
            "detokenize": false,
            "allowed_token_ids": [1],
            "bad_words_token_ids": [[2]],
            "logprob_token_ids": [3],
            "vllm_xargs": {"flag": true},
        }))
        .unwrap();
        validate_no_unsupported_fields_with_ignore(&fields.fields, false).unwrap();
        assert_eq!(fields.fields.len(), PASSTHROUGH_EXTRA_FIELDS.len());
        assert_eq!(fields.fields["detokenize"], json!(false));
        assert_eq!(fields.fields["stop_token_ids"], json!([]));

        for (field, bad) in [
            ("cache_salt", json!(7)),
            ("stop_token_ids", json!([null])),
            ("detokenize", json!(0)),
            ("allowed_token_ids", json!([-1])),
            ("bad_words_token_ids", json!([1])),
            ("logprob_token_ids", json!(["1"])),
            ("vllm_xargs", json!([1])),
            ("experimental_field", json!({"nested": null})),
        ] {
            let fields: ExtraFields = serde_json::from_value(json!({field: bad})).unwrap();
            assert_eq!(fields.fields[field], bad);
            let err =
                validate_no_unsupported_fields_with_ignore(&fields.fields, false).unwrap_err();
            assert!(err.to_string().contains(field), "{err}");
        }
    }

    #[test]
    fn validate_no_unsupported_fields_accepts_logprob_token_ids() {
        let fields = HashMap::from([("logprob_token_ids".to_string(), json!([14, 15]))]);
        validate_no_unsupported_fields_with_ignore(&fields, false).unwrap();
    }

    #[test]
    fn validate_no_unsupported_fields_rejects_malformed_logprob_token_ids() {
        for bad in [json!(["notanint"]), json!(7), json!([[1, 2]]), json!([-1])] {
            let fields = HashMap::from([("logprob_token_ids".to_string(), bad)]);
            let err = validate_no_unsupported_fields_with_ignore(&fields, false).unwrap_err();
            assert!(err.to_string().contains("must be an array of token IDs"));
        }
    }

    #[test]
    fn validate_logprobs_matches_top_logprobs_limit() {
        validate_logprobs(Some(MAX_TOP_LOGPROBS)).unwrap();
        let err = validate_logprobs(Some(MAX_TOP_LOGPROBS + 1)).unwrap_err();
        assert!(err.to_string().contains("between 0 and 20"), "{err}");
    }

    /// The limit is the serving model's, so the check follows the maximum it
    /// is given, above or below the default, in the library rule's words.
    #[test]
    fn validate_max_logprobs_follows_the_given_maximum() {
        for max in [0, 5, MAX_TOP_LOGPROBS, 32, u8::MAX] {
            for accepted in [None, Some(0), Some(max)] {
                validate_max_logprobs("Top_logprobs", accepted, max).unwrap();
            }
        }
        assert_eq!(
            validate_max_logprobs("Top_logprobs", Some(33), 32)
                .unwrap_err()
                .to_string(),
            "Top_logprobs must be between 0 and 32, got 33"
        );
        assert_eq!(
            validate_max_logprobs("Logprobs", Some(21), MAX_LOGPROBS)
                .unwrap_err()
                .to_string(),
            validate_logprobs(Some(21)).unwrap_err().to_string()
        );
    }

    #[test]
    fn validate_no_unsupported_fields_accepts_vllm_xargs() {
        let fields = HashMap::from([(
            "vllm_xargs".to_string(),
            json!({
                "diffusion_seed_canvas": [100, 45518, 0],
                "diffusion_max_steps": 1,
                "diffusion_read_only": true,
                "temperature_scale": 0.5,
                "tag": "read",
            }),
        )]);
        validate_no_unsupported_fields_with_ignore(&fields, false).unwrap();
    }

    #[test]
    fn validate_no_unsupported_fields_rejects_malformed_vllm_xargs() {
        for (bad, message) in [
            (json!("x"), "`vllm_xargs` must be an object"),
            (json!([1]), "`vllm_xargs` must be an object"),
            (json!({"a": null}), "`vllm_xargs.a` must be"),
            (json!({"a": {"nested": 1}}), "`vllm_xargs.a` must be"),
            (json!({"a": [[1]]}), "`vllm_xargs.a` must be"),
            (
                json!({"kv_transfer_params": {"do_remote_prefill": true}}),
                "`vllm_xargs.kv_transfer_params` is not supported",
            ),
            (
                json!({"ec_transfer_params": 1}),
                "`vllm_xargs.ec_transfer_params` is not supported",
            ),
        ] {
            let fields = HashMap::from([("vllm_xargs".to_string(), bad)]);
            let err = validate_no_unsupported_fields_with_ignore(&fields, false).unwrap_err();
            assert!(err.to_string().contains(message), "{err}");
        }
    }

    #[test]
    fn validate_no_unsupported_fields_rejects_unknown_fields_by_default() {
        let err = validate_no_unsupported_fields_with_ignore(&unknown_fields(), false).unwrap_err();
        assert!(err.to_string().contains("Unsupported parameter(s)"));
    }

    #[test]
    fn validate_no_unsupported_fields_ignores_unknown_fields_when_configured() {
        validate_no_unsupported_fields_with_ignore(&unknown_fields(), true).unwrap();
    }

    #[test]
    fn validate_no_unsupported_fields_still_validates_passthrough_fields_when_ignoring_unknowns() {
        let unsupported_fields = HashMap::from([
            ("experimental_field".to_string(), json!("value")),
            ("stop_token_ids".to_string(), json!("bad")),
        ]);

        let err =
            validate_no_unsupported_fields_with_ignore(&unsupported_fields, true).unwrap_err();
        assert!(err.to_string().contains("stop_token_ids"));
    }

    #[test]
    fn validate_top_p_accepts_valid_values() {
        validate_top_p(Some(0.1)).unwrap();
        validate_top_p(Some(1.0)).unwrap();
        validate_top_p(None).unwrap();
    }

    #[test]
    fn validate_response_format_rejects_non_object_schema() {
        let fmt = serde_json::from_value(json!({
            "type": "json_schema",
            "json_schema": { "name": "test", "schema": 42 }
        }))
        .unwrap();
        let err = validate_response_format(&Some(fmt)).unwrap_err();
        assert!(err.to_string().contains("must be a JSON object"));
    }

    #[test]
    fn validate_response_format_accepts_valid_object_schema() {
        let fmt = serde_json::from_value(json!({
            "type": "json_schema",
            "json_schema": {
                "name": "test",
                "schema": { "type": "object", "properties": {} }
            }
        }))
        .unwrap();
        validate_response_format(&Some(fmt)).unwrap();
    }

    #[test]
    fn validate_stop_accepts_empty_array_as_no_stop() {
        validate_stop(&Some(dynamo_protocols::types::Stop::StringArray(vec![]))).unwrap();
        // An empty string, alone or as an element, is still rejected.
        assert!(
            validate_stop(&Some(dynamo_protocols::types::Stop::String(String::new()))).is_err()
        );
        assert!(
            validate_stop(&Some(dynamo_protocols::types::Stop::StringArray(vec![
                String::new()
            ])))
            .is_err()
        );
    }

    #[test]
    fn validate_stop_accepts_up_to_max_sequences() {
        let max_strings = Some(dynamo_protocols::types::Stop::StringArray(
            (0..MAX_STOP_SEQUENCES).map(|i| i.to_string()).collect(),
        ));
        validate_stop(&max_strings).unwrap();

        let max_token_ids = Some(dynamo_protocols::types::Stop::TokenIdArray(
            (0..MAX_STOP_SEQUENCES as u32).collect(),
        ));
        validate_stop(&max_token_ids).unwrap();
    }

    #[test]
    fn validate_stop_rejects_over_max_sequences() {
        let over_max_strings = Some(dynamo_protocols::types::Stop::StringArray(
            (0..=MAX_STOP_SEQUENCES).map(|i| i.to_string()).collect(),
        ));
        let err = validate_stop(&over_max_strings).unwrap_err();
        assert_eq!(
            err.to_string(),
            format!(
                "InvalidRequest: Maximum of {} stop sequences allowed, got {}",
                MAX_STOP_SEQUENCES,
                MAX_STOP_SEQUENCES + 1
            )
        );

        let over_max_token_ids = Some(dynamo_protocols::types::Stop::TokenIdArray(
            (0..=MAX_STOP_SEQUENCES as u32).collect(),
        ));
        let err = validate_stop(&over_max_token_ids).unwrap_err();
        assert_eq!(
            err.to_string(),
            format!(
                "InvalidRequest: Maximum of {} stop token IDs allowed, got {}",
                MAX_STOP_SEQUENCES,
                MAX_STOP_SEQUENCES + 1
            )
        );
    }

    // Dynamo's selection of protocol rules and its local wrappers. The library
    // owns its helpers' own tests; these check what Dynamo composes from them.

    /// Checks the public diagnostic and absence of a typed transport error or source chain.
    fn assert_plain_error<E: Into<anyhow::Error>>(result: Result<(), E>, expected: &str) {
        let error = result.expect_err("value must be rejected").into();
        assert_eq!(error.to_string(), expected);
        assert_eq!(error.chain().count(), 1);
        assert!(error.downcast_ref::<dynamo_error::DynamoError>().is_none());
    }

    #[test]
    fn selected_protocol_rules_keep_dynamo_diagnostics() {
        type Check = fn(Option<f32>) -> Result<(), validation::ValidationError>;
        for (check, value, expected) in [
            (
                validate_temperature as Check,
                2.125,
                "Temperature must be between 0 and 2, got 2.125",
            ),
            (
                validate_top_p as Check,
                -0.0,
                "Top_p must be between 0 and 1, got -0",
            ),
            (
                validate_frequency_penalty as Check,
                -2.125,
                "Frequency penalty must be between -2 and 2, got -2.125",
            ),
            (
                validate_presence_penalty as Check,
                f32::INFINITY,
                "Presence penalty must be between -2 and 2, got inf",
            ),
            (
                validate_min_p as Check,
                f32::NAN,
                "Min_p must be between 0 and 1, got NaN",
            ),
        ] {
            check(None).unwrap();
            check(Some(1.0)).unwrap();
            assert_plain_error(check(Some(value)), expected);
        }

        assert_plain_error(
            validate_logprobs(Some(21)),
            "Logprobs must be between 0 and 20, got 21",
        );
        assert_plain_error(
            validate_top_logprobs(Some(21)),
            "Top_logprobs must be between 0 and 20, got 21",
        );
        assert_plain_error(validate_n(Some(0)), "n must be between 1 and 128, got 0");
        assert_plain_error(
            validate_best_of(Some(21), None),
            "Best_of must be between 0 and 20, got 21",
        );
    }

    #[test]
    fn logit_bias_preserves_projection_diagnostics_and_entry_order() {
        assert_plain_error(
            validate_logit_bias(&Some(HashMap::from([("1".to_string(), json!(101.25))]))),
            "Logit bias for token '1' must be between -100 and 100, got 101.25",
        );
        // Both values round to a valid f32 boundary before range validation.
        for value in [-100.0000001, 100.0000001] {
            validate_logit_bias(&Some(HashMap::from([("+1".to_string(), json!(value))]))).unwrap();
        }
        // A finite JSON number can overflow during Dynamo's f32 conversion.
        assert_plain_error(
            validate_logit_bias(&Some(HashMap::from([("1".to_string(), json!(1e300))]))),
            "Logit bias for token '1' must be between -100 and 100, got inf",
        );
        validate_logit_bias(&Some(HashMap::new())).unwrap();

        let entries = HashMap::from([
            ("invalid".to_string(), json!("bad")),
            ("1".to_string(), json!(101.25)),
        ]);
        let expected = if entries.keys().next().unwrap() == "1" {
            "Logit bias for token '1' must be between -100 and 100, got 101.25"
        } else {
            "Logit bias key must be a non-negative 32-bit integer token id"
        };
        assert_plain_error(validate_logit_bias(&Some(entries)), expected);
    }

    #[test]
    fn local_cross_field_checks_keep_their_order() {
        let mut body =
            json!({"model": "test", "prompt": "hi", "n": 2, "temperature": 0, "best_of": 1});
        let request: NvCreateCompletionRequest = serde_json::from_value(body.clone()).unwrap();
        assert_plain_error(
            request.validate(),
            "Best_of must be greater than or equal to n, got best_of=1 and n=2",
        );
        body["best_of"] = json!(2);
        let request: NvCreateCompletionRequest = serde_json::from_value(body).unwrap();
        assert_plain_error(
            request.validate(),
            "When n > 1, temperature must be greater than 0 to ensure diverse outputs. Got n=2, temperature=0",
        );
    }

    #[test]
    fn greed_sampling_counts_as_temperature_zero_for_n() {
        use crate::openai::chat_completions::NvCreateChatCompletionRequest;

        let rejected = "When n > 1, temperature must be greater than 0 to ensure diverse outputs. Got n=2, temperature=0";
        for (extra, valid) in [
            (json!({"n": 2, "nvext": {"greed_sampling": true}}), false),
            (
                json!({"n": 2, "temperature": 0.7, "nvext": {"greed_sampling": true}}),
                false,
            ),
            (
                json!({"n": 2, "temperature": 0.7, "nvext": {"greed_sampling": false}}),
                true,
            ),
            (json!({"n": 1, "nvext": {"greed_sampling": true}}), true),
        ] {
            let mut chat =
                json!({"model": "test", "messages": [{"role": "user", "content": "hi"}]});
            let mut completion = json!({"model": "test", "prompt": "hi"});
            for (key, value) in extra.as_object().unwrap() {
                chat[key] = value.clone();
                completion[key] = value.clone();
            }
            let results = [
                serde_json::from_value::<NvCreateChatCompletionRequest>(chat)
                    .unwrap()
                    .validate(),
                serde_json::from_value::<NvCreateCompletionRequest>(completion)
                    .unwrap()
                    .validate(),
            ];
            for result in results {
                if valid {
                    result.unwrap_or_else(|e| panic!("{extra} must be valid, got: {e}"));
                } else {
                    assert_plain_error(result, rejected);
                }
            }
        }
    }

    #[test]
    fn tool_call_arguments_preflight_respects_strict_schema_switch() {
        const CHILD: &str = "DYNAMO_TOOL_ARGS_PREFLIGHT_TEST_CHILD";
        const EXPECT_ACCEPTED: &str = "DYNAMO_TOOL_ARGS_PREFLIGHT_EXPECT_ACCEPTED";

        if std::env::var_os(CHILD).is_some() {
            use crate::openai::chat_completions::NvCreateChatCompletionRequest;

            let expect_accepted: bool = std::env::var(EXPECT_ACCEPTED)
                .expect("expect accepted flag")
                .parse()
                .expect("boolean expect accepted flag");

            let cases: &[&str] = if expect_accepted {
                &["[1, 2, 3]"]
            } else {
                &[
                    "[1, 2, 3]",
                    "{invalid json}",
                    "[]",
                    "null",
                    "\"not an object\"",
                ]
            };

            for arguments in cases {
                let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                    "model": "test-model",
                    "messages": [
                        {"role": "user", "content": "weather?"},
                        {
                            "role": "assistant",
                            "tool_calls": [{
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": arguments
                                }
                            }]
                        },
                        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}
                    ],
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "parameters": {"type": "object", "properties": {}}
                        }
                    }]
                }))
                .expect("deserialize request");

                let result = ValidateRequest::validate(&request);
                if expect_accepted {
                    assert!(
                        result.is_ok(),
                        "disabled strict preflight must accept non-object tool arguments: {result:?}"
                    );
                } else {
                    let err = result
                        .expect_err("strict preflight must reject non-object tool arguments")
                        .to_string();
                    assert!(
                        err.contains("`messages[1].tool_calls[0].function.arguments`"),
                        "unexpected error for {arguments:?}: {err}"
                    );
                    assert!(
                        err.contains("valid JSON object string"),
                        "unexpected error for {arguments:?}: {err}"
                    );
                }
            }
            return;
        }

        for (expect_accepted, relax) in [("false", false), ("true", true)] {
            let mut command = crate::test_utils::isolated_command(
                "openai::validate::tests::tool_call_arguments_preflight_respects_strict_schema_switch",
            );
            command
                .env(CHILD, "1")
                .env(EXPECT_ACCEPTED, expect_accepted);
            if relax {
                command.env(DYN_DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION, "1");
            } else {
                command.env_remove(DYN_DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION);
            }
            let output = command
                .output()
                .unwrap_or_else(|e| panic!("run isolated preflight test: {e}"));
            crate::test_utils::assert_isolated_success(&output);
        }
    }

    #[test]
    fn object_only_check_rejects_non_objects_with_field_path() {
        use crate::openai::chat_completions::NvCreateChatCompletionRequest;

        let messages = |arguments: &str| {
            let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                "model": "test-model",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "tool_calls": [{
                        "id": "c1", "type": "function",
                        "function": {"name": "f", "arguments": arguments}
                    }]}
                ]
            }))
            .unwrap();
            request.inner.messages
        };

        validate_tool_call_arguments_object_only(&messages(r#"{"a": 1}"#)).unwrap();
        validate_tool_call_arguments_object_only(&messages("")).unwrap();
        let err = validate_tool_call_arguments_object_only(&messages("[1, 2, 3]")).unwrap_err();
        assert!(
            err.to_string()
                .contains("messages[1].tool_calls[0].function.arguments"),
            "{err}"
        );
    }

    #[test]
    fn nesting_check_rejects_only_overdeep_arguments() {
        use crate::openai::chat_completions::NvCreateChatCompletionRequest;

        let messages = |arguments: &str| {
            let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                "model": "test-model",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "tool_calls": [{
                        "id": "c1", "type": "function",
                        "function": {"name": "f", "arguments": arguments}
                    }]}
                ]
            }))
            .unwrap();
            request.inner.messages
        };

        let deep = "[".repeat(JSON_NESTING_ADMISSION_LIMIT + 1)
            + "1"
            + &"]".repeat(JSON_NESTING_ADMISSION_LIMIT + 1);
        let err =
            validate_tool_call_arguments_nesting(&messages(&deep), JSON_NESTING_ADMISSION_LIMIT)
                .unwrap_err();
        assert!(
            err.to_string()
                .contains("messages[1].tool_calls[0].function.arguments"),
            "{err}"
        );

        let at_limit = "[".repeat(JSON_NESTING_ADMISSION_LIMIT)
            + "1"
            + &"]".repeat(JSON_NESTING_ADMISSION_LIMIT);
        validate_tool_call_arguments_nesting(&messages(&at_limit), JSON_NESTING_ADMISSION_LIMIT)
            .unwrap();

        let brackets_in_string = "\"".to_string() + &"[".repeat(500) + "\"";
        for ok in [
            "[1, 2, 3]",
            "not-json{",
            "",
            "   ",
            brackets_in_string.as_str(),
        ] {
            validate_tool_call_arguments_nesting(&messages(ok), JSON_NESTING_ADMISSION_LIMIT)
                .unwrap();
        }
    }
}
