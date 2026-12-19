// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tool-choice guided decoding policy for OpenAI chat requests.

use std::borrow::Cow;
use std::sync::LazyLock;

use crate::mistral_grammar::CallMode;
use crate::structural_tag::{
    ResolvedReasoningBoundary, SelectedStructuralTagBuilder,
    requires_native_tool_call_format_for_model,
};
use crate::{OpenAIPreprocessor, PromptReasoningPrefill};
use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionRequest;
use dynamo_frontend_protocols::openai::chat_completions::tool_parser_v2::is_beam_parser;
use dynamo_frontend_protocols::openai::chat_completions::unified_parser;
use dynamo_frontend_protocols::openai::common_ext::CommonExtProvider;
use dynamo_frontend_protocols::openai::tools::{
    ToolChoiceGuidance, get_tool_choice_guidance_from_tools, validate_openai_tool_choice,
};
use dynamo_frontend_protocols::openai::{GuidedToolConstraint, validate};
use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;

use dynamo_parsers::tool_calling::{ToolChoice, ToolDefinition};
use dynamo_protocols::types::{
    ChatCompletionTool, ChatCompletionToolChoiceOption, CreateChatCompletionRequest, ResponseFormat,
};
use dynamo_renderer::OAIChatLikeRequest;
use dynamo_runtime::error::{DynamoError, ErrorType};
use serde_json::Value;

fn invalid_argument(message: impl Into<String>, public_message: Option<&str>) -> DynamoError {
    let mut error = DynamoError::builder()
        .error_type(ErrorType::InvalidArgument)
        .message(message);
    if let Some(public_message) = public_message {
        error = error.public_message(public_message);
    }
    error.build()
}

impl OpenAIPreprocessor {
    /// Whether this request permits model output to be interpreted as tool calls.
    ///
    /// A configured parser describes the model's wire format; it does not grant
    /// every request permission to return tool calls. Permission depends only on
    /// whether the request supplies effective tools and whether `tool_choice`
    /// forbids them. Effective tools include both the OpenAI top-level list and
    /// Kimi-style dynamic declarations carried by system messages.
    /// Assistant-output constraints apply to assistant content and do not revoke
    /// an `auto` request's ability to choose a tool call.
    pub(crate) fn tool_call_parsing_enabled(request: &NvCreateChatCompletionRequest) -> bool {
        if !request.inner.has_effective_tools() {
            return false;
        }

        match request
            .inner
            .tool_choice
            .as_ref()
            .unwrap_or(&ChatCompletionToolChoiceOption::Auto)
        {
            ChatCompletionToolChoiceOption::None => false,
            ChatCompletionToolChoiceOption::Required | ChatCompletionToolChoiceOption::Named(_) => {
                true
            }
            ChatCompletionToolChoiceOption::Auto => true,
        }
    }

    /// Apply guided decoding for OpenAI tool-choice requests.
    ///
    /// Structural tags are preferred when enabled and supported by the configured
    /// tool-call parser. When disabled or unavailable, ordinary forced choices
    /// retain the legacy JSON-schema fallback. Native marker-delimited forced
    /// formats cannot be represented by that fallback and remain on their
    /// prompt/parser best-effort path instead. Muse Spark Open forced choices
    /// install its native ATEM structural tag without operator opt-in. The Unified
    /// `mistral_4` family gets mistral-common's native-format grammar for forced
    /// choices, for `auto` with tools, and for a JSON schema on the reply, as vLLM's
    /// Mistral tool parser installs it.
    pub(super) fn apply_tool_choice_guided_decoding(
        &self,
        request: &NvCreateChatCompletionRequest,
        common_request: &mut PreprocessedRequest,
        prompt_prefill: impl Into<PromptReasoningPrefill>,
    ) -> Result<GuidedToolConstraint, DynamoError> {
        let tools = request
            .validated_effective_tools()
            .map_err(|error| invalid_argument(error.to_string(), None))?;
        let constraint = self.try_apply_tool_choice_guided_decoding(
            request,
            common_request,
            prompt_prefill.into(),
            tools.as_ref(),
        )?;
        // Beam: a forced choice, an applicable `strict` tool, or explicit single-call mode
        // promises enforcement. When preprocessing could not install a tool grammar (the
        // prompt left the final channel open, the schema is outside the grammar, explicit
        // guided decoding owns the output), the request is rejected instead of served
        // with that promise silently dropped.
        let choice = request
            .inner
            .tool_choice
            .as_ref()
            .unwrap_or(&ChatCompletionToolChoiceOption::Auto);
        let requires_enforcement = self.is_beam()
            && (matches!(
                choice,
                ChatCompletionToolChoiceOption::Required | ChatCompletionToolChoiceOption::Named(_)
            ) || (request.inner.parallel_tool_calls == Some(false)
                && !tools.is_empty()
                && !matches!(choice, ChatCompletionToolChoiceOption::None))
                || tools.iter().any(|tool| {
                    tool.function.strict == Some(true)
                        && match choice {
                            ChatCompletionToolChoiceOption::None => false,
                            ChatCompletionToolChoiceOption::Named(named) => {
                                tool.function.name == named.function.name
                            }
                            _ => true,
                        }
                }));
        if requires_enforcement && constraint == GuidedToolConstraint::None {
            // Static text, safe to show the client: it names the request shape, not internals.
            const MESSAGE: &str = "Beam cannot enforce the requested tool constraints with this schema and prompt configuration";
            return Err(invalid_argument(MESSAGE, Some(MESSAGE)));
        }
        Ok(constraint)
    }

    fn try_apply_tool_choice_guided_decoding(
        &self,
        request: &NvCreateChatCompletionRequest,
        common_request: &mut PreprocessedRequest,
        prompt_prefill: PromptReasoningPrefill,
        tools: &[ChatCompletionTool],
    ) -> Result<GuidedToolConstraint, DynamoError> {
        let tool_choice = request
            .inner
            .tool_choice
            .as_ref()
            .unwrap_or(&ChatCompletionToolChoiceOption::Auto);
        let is_forced_tool_choice = matches!(
            tool_choice,
            ChatCompletionToolChoiceOption::Required | ChatCompletionToolChoiceOption::Named(_)
        );
        let has_explicit_guided_decoding = has_explicit_guided_decoding(request);
        let has_response_format_constraint = has_response_format_constraint(request);
        let parser_tool_choice = convert_tool_choice(tool_choice);

        self.validate_structured_output_composition(request, tool_choice, tools)?;

        if is_forced_tool_choice && has_explicit_guided_decoding {
            return Err(invalid_argument(
                concat!(
                    "guided decoding cannot be used in the same request as ",
                    "tool_choice=\"required\" or a named tool_choice.",
                ),
                None,
            ));
        }

        let selected_family = unified_parser::selected_family(
            self.tool_call_parser.as_deref(),
            self.runtime_config.reasoning_parser.as_deref(),
        );
        let mandatory_tag =
            crate::structural_tag::requires_native_tag(selected_family, &parser_tool_choice);
        let mut tool_definitions = None;
        if let Some(family) = selected_family.filter(|_| mandatory_tag) {
            let definitions = tool_definitions.insert(convert_tools(tools));
            crate::structural_tag::structural_tag_decision(
                (
                    self.tool_call_parser.as_deref(),
                    self.runtime_config.reasoning_parser.as_deref(),
                ),
                &parser_tool_choice,
                definitions,
                request.inner.parallel_tool_calls,
                self.runtime_config.structural_tag.as_ref(),
                has_response_format_constraint,
                self.runtime_config.exclude_tools_when_tool_choice_none,
            )?;
            if !self.backend_enforces_structural_tags() {
                return Err(crate::structural_tag::native_tag_error(
                    &format!("'{family}'"),
                    "this model's backend does not enforce structural tags",
                ));
            }
        }

        // Beam: the parsers crate's turn grammar holds the whole turn to the response
        // template over the Harmony wire — a non-empty analysis channel, then calls
        // whose arguments keep their schema types (unheld, Beam writes integers as
        // `N.0`) or the answer — so forced choices are enforced and the response keeps
        // its reasoning. Dynamo only decides when it applies (`beam_turn_grammar_constraint`)
        // and from which channel the rendered prompt leaves open.
        let turn_builder = selected_whole_turn_builder(
            self.tool_call_parser.as_deref(),
            self.runtime_config.reasoning_parser.as_deref(),
        );
        let beam_constraint = if turn_builder.is_some() {
            beam_turn_grammar_constraint(request)
        } else {
            GuidedToolConstraint::None
        };

        // Present only when the Unified mistral_4 family serves this model. As vLLM's
        // Mistral tool parser does, a JSON schema for the reply joins the Mistral
        // grammar, so the backend sees lark for every request the grammar
        // constrains and resolves them all to one structured-output backend. A
        // forced choice may then answer with JSON instead of a call. Regex, choice,
        // grammar and whitespace-pattern constraints keep their own path.
        if let Some(grammar) = &self.mistral_tool_call_grammar
            && !has_non_json_guided_decoding(request)
            && let Some(reply_schema) = reply_json_schema(request)?
        {
            validate_openai_tool_choice(Some(tool_choice), Some(tools))
                .map_err(|error| invalid_argument(error.to_string(), None))?;
            let rendered = match mistral_call_mode(&parser_tool_choice, !tools.is_empty()) {
                Some(mode) => grammar.render(
                    mode,
                    convert_tools(tools),
                    request.inner.parallel_tool_calls.unwrap_or(true),
                    Some(&reply_schema),
                ),
                None => grammar.render_json(&reply_schema),
            };
            return install_mistral_grammar(common_request, rendered);
        }

        // Explicit guided decoding constrains assistant content and cannot be
        // composed with structural-tag tool calls.
        if !is_forced_tool_choice && has_explicit_guided_decoding {
            return Ok(GuidedToolConstraint::None);
        }

        // Beam's `response_format` is held inside the final channel behind the
        // analysis (beside the calls under automatic choice), the way the model
        // builder's serving layer derives it, instead of a bare JSON document from
        // the first token that loses the reasoning and the channel structure.
        if !is_forced_tool_choice && beam_constraint.frames_structured_answer() {
            if let Some(schema) = request.get_guided_json()
                && let Some(builder) = turn_builder
                && let Some(structural_tag) = whole_turn_structural_tag(
                    builder,
                    tools,
                    &parser_tool_choice,
                    request.inner.parallel_tool_calls,
                    prompt_prefill.beam_channel,
                    Some(&schema),
                    false,
                )?
            {
                install_structural_tag(common_request, structural_tag);
                return Ok(beam_constraint);
            }
            return Ok(GuidedToolConstraint::None);
        }

        if is_forced_tool_choice
            && has_response_format_constraint
            && let Some(gd) = common_request.sampling_options.guided_decoding.as_mut()
        {
            // OpenAI `response_format` applies to assistant content, not tool calls.
            gd.json = None;
        }

        // Beam's grammar is built here, BEFORE the generic structural-tag path, and the
        // generic path is skipped on the Beam route: the registered builder behind it
        // knows nothing about the channel the rendered prompt leaves open, so with
        // structural tags on it would install a fresh-turn grammar (analysis, then the
        // answer) for an assistant prefill that already opened the final channel
        // (`continue_final_message`), and the parser, started in `Response`, would show
        // the reasoning and its channel markup as content. `beam_turn_structural_tag`
        // builds for `prompt_prefill.beam_channel` instead; and when the operator opted
        // out of the turn grammar, nothing may reinstall one.
        if matches!(
            beam_constraint,
            GuidedToolConstraint::BeamTurnGrammar { .. }
        ) {
            if let Some(builder) = turn_builder
                && let Some(structural_tag) = whole_turn_structural_tag(
                    builder,
                    tools,
                    &parser_tool_choice,
                    request.inner.parallel_tool_calls,
                    prompt_prefill.beam_channel,
                    None,
                    mandatory_tag,
                )?
            {
                install_structural_tag(common_request, structural_tag);
                return Ok(beam_constraint);
            }
            if is_forced_tool_choice {
                tracing::debug!(
                    tool_choice = ?parser_tool_choice,
                    "Beam grammar could not hold this forced choice; using prompt/parser compatibility fallback"
                );
                return Ok(GuidedToolConstraint::None);
            }
        }

        let tool_definitions = tool_definitions.unwrap_or_else(|| convert_tools(tools));
        if !self.is_beam()
            && self.apply_tool_choice_structural_tag(
                &parser_tool_choice,
                &tool_definitions,
                request.inner.parallel_tool_calls,
                prompt_prefill.unified,
                request.inner.response_format.as_ref(),
                common_request,
            )?
        {
            return Ok(GuidedToolConstraint::StructuralTag);
        }

        // If the structural-tag layer did not compose this response format with
        // auto tool calls, it remains the sole assistant-output constraint.
        if !is_forced_tool_choice && has_response_format_constraint {
            if let Some((parser_name, builder)) = SelectedStructuralTagBuilder::for_unified_parser(
                self.tool_call_parser.as_deref(),
                self.runtime_config.reasoning_parser.as_deref(),
            ) {
                let reasoning_boundary = self
                    .effective_structural_tag_reasoning_boundary(common_request.require_reasoning);
                if uses_standalone_structured_output_tag(
                    parser_name,
                    prompt_prefill.unified,
                    reasoning_boundary,
                    self.runtime_config.structural_tag.is_some(),
                ) {
                    if reasoning_boundary == ResolvedReasoningBoundary::StructuralTag
                        && common_request.stop_conditions.max_thinking_tokens.is_some()
                        && common_request.require_reasoning
                        && self.uses_sglang_reasoning_gate()
                    {
                        return Err(invalid_argument(
                            "thinking_token_budget is not supported with structured output when structural_tag.reasoning_boundary=structural_tag on SGLang",
                            None,
                        ));
                    }
                    let schema = match request.inner.response_format.as_ref() {
                        Some(ResponseFormat::JsonSchema { json_schema }) => {
                            Cow::Borrowed(&json_schema.schema)
                        }
                        Some(ResponseFormat::JsonObject) => {
                            Cow::Owned(serde_json::json!({"type": "object"}))
                        }
                        Some(ResponseFormat::Text) | None => {
                            return Ok(GuidedToolConstraint::None);
                        }
                    };
                    if self.apply_structured_output_tag(
                        parser_name,
                        builder,
                        &schema,
                        prompt_prefill.unified,
                        common_request,
                    )? {
                        if reasoning_boundary == ResolvedReasoningBoundary::StructuralTag {
                            common_request.require_reasoning = false;
                        }
                        return Ok(GuidedToolConstraint::StructuralTag);
                    }
                }
            }
            return Ok(GuidedToolConstraint::None);
        }

        // Present only when the Unified mistral_4 family serves this model.
        if let Some(grammar) = &self.mistral_tool_call_grammar
            && let Some(mode) = mistral_call_mode(&parser_tool_choice, !tool_definitions.is_empty())
        {
            let rendered = grammar.render(
                mode,
                tool_definitions,
                request.inner.parallel_tool_calls.unwrap_or(true),
                None,
            );
            return install_mistral_grammar(common_request, rendered);
        }

        if is_forced_tool_choice
            && forced_choice_keeps_native_format(
                self.tool_call_parser.as_deref(),
                self.runtime_config.reasoning_parser.as_deref(),
                self.unified_family(),
                &parser_tool_choice,
            )
        {
            tracing::debug!(
                tool_choice = ?parser_tool_choice,
                "Structural tag was not applied and the parser uses a native tool-call format; using prompt/parser compatibility fallback"
            );
            return Ok(GuidedToolConstraint::None);
        }

        match get_tool_choice_guidance_from_tools(
            Some(tool_choice),
            Some(tools),
            request.inner.parallel_tool_calls,
        ) {
            Ok(Some(guidance)) => {
                if let ToolChoiceGuidance::Json(schema) = &guidance
                    && self.runtime_config.structural_tag.is_some()
                    && super::structural_tag::uses_gpt_oss_required_array(
                        (
                            self.tool_call_parser.as_deref(),
                            self.runtime_config.reasoning_parser.as_deref(),
                        ),
                        &parser_tool_choice,
                        request.inner.parallel_tool_calls,
                    )
                    && let Some((parser_name, builder)) =
                        SelectedStructuralTagBuilder::for_unified_parser(
                            self.tool_call_parser.as_deref(),
                            self.runtime_config.reasoning_parser.as_deref(),
                        )
                    && self.apply_structured_output_tag(
                        parser_name,
                        builder,
                        schema,
                        prompt_prefill.unified,
                        common_request,
                    )?
                {
                    // TODO: Consider GPT-OSS renderer guidance for required parallel calls.
                    // Example system prompt: "After reasoning, emit all requested independent calls as one JSON array of {name, parameters} objects."
                    // The envelope uses structural guidance, but its payload is
                    // the required-call JSON array rather than native Harmony calls.
                    return Ok(GuidedToolConstraint::GuidedJsonRequired);
                }
                let gd = common_request
                    .sampling_options
                    .guided_decoding
                    .get_or_insert_default();
                match guidance {
                    ToolChoiceGuidance::Json(schema) => gd.json = Some(schema),
                    ToolChoiceGuidance::Regex(regex) => gd.regex = Some(regex),
                }

                // Report the parser constraint implied by the installed grammar,
                // not merely the tool_choice that requested it. Both JSON and
                // regex guidance still use the guided-JSON tool-output parser.
                return Ok(installed_json_constraint(tool_choice));
            }
            Ok(None) => {}
            Err(err) => {
                return Err(invalid_argument(err.to_string(), None));
            }
        }

        // Auto/None requests can reach here when neither structural tags nor a
        // tool-choice JSON fallback were needed.
        Ok(GuidedToolConstraint::None)
    }

    fn validate_structured_output_composition(
        &self,
        request: &NvCreateChatCompletionRequest,
        tool_choice: &ChatCompletionToolChoiceOption,
        tools: &[ChatCompletionTool],
    ) -> Result<(), DynamoError> {
        let allow_tool_calls_with_structured_output = self
            .runtime_config
            .structural_tag
            .as_ref()
            .is_some_and(|config| config.allow_tool_calls_with_structured_output);

        if matches!(tool_choice, ChatCompletionToolChoiceOption::Auto)
            && !tools.is_empty()
            && allow_tool_calls_with_structured_output
        {
            validate::validate_response_format_conflicts(
                &request.inner.response_format,
                &request.common,
            )
            .map_err(|error| {
                let message = error.to_string();
                invalid_argument(&message, Some(&message))
            })?;
        }

        Ok(())
    }
}

/// Whether standalone `response_format` (`json_schema` / `json_object`, outside
/// forced tool choice and composite auto-tools+structured-output tags) must be
/// wrapped in a reasoning-aware structural tag.
pub(crate) fn uses_standalone_structured_output_tag(
    parser_name: &str,
    starts_in_reasoning: bool,
    reasoning_boundary: ResolvedReasoningBoundary,
    structural_tag_enabled: bool,
) -> bool {
    // The parser's native envelope frames JSON even when tool calls are disabled.
    if unified_parser::registration(parser_name)
        .is_some_and(|entry| entry.descriptor.guidance.frames_structured_output)
    {
        return true;
    }
    match parser_name {
        // Kimi K3 opens `<|open|>think<|sep|>` in the prompt when thinking is
        // enabled. On backends that compile structural tags without an engine-side
        // reasoning gate (such as TRT-LLM with xgrammar), a bare JSON grammar forces
        // token 0 inside the think block to `{`, suppressing reasoning and stalling
        // streaming behind `awaiting_reasoning_boundary`. Wrap it in a reasoning-aware
        // structural tag instead.
        "kimi_k3" => {
            structural_tag_enabled
                && starts_in_reasoning
                && reasoning_boundary == ResolvedReasoningBoundary::StructuralTag
        }
        _ => false,
    }
}

/// Whether top-level `guided_*` fields install a grammar; mirrors
/// `GuidedDecodingOptions::from_optional`.
pub(crate) fn has_explicit_guided_decoding(request: &NvCreateChatCompletionRequest) -> bool {
    request.common.guided_json.is_some()
        || request.common.guided_regex.is_some()
        || request
            .common
            .guided_choice
            .as_ref()
            .is_some_and(|v| !v.is_empty())
        || request.common.guided_grammar.is_some()
}

/// Constraints the Mistral grammar does not carry, as vLLM's Mistral tool
/// parser leaves them out of it: regex, choice, a grammar and a whitespace
/// pattern.
fn has_non_json_guided_decoding(request: &NvCreateChatCompletionRequest) -> bool {
    let common = &request.common;
    common.guided_regex.is_some()
        || common.guided_choice.as_ref().is_some_and(|v| !v.is_empty())
        || common.guided_grammar.is_some()
        || common.guided_whitespace_pattern.is_some()
}

/// What vLLM's Mistral tool parser constrains a `json_object` reply to.
static ANY_OBJECT_OR_ARRAY: LazyLock<Value> =
    LazyLock::new(|| serde_json::json!({"anyOf": [{"type": "object"}, {"type": "array"}]}));

/// The JSON schema a request sets for the reply, read as vLLM's Mistral tool
/// parser reads it: `guided_json` first, parsed when sent as text, then
/// `response_format`, where `json_object` allows any object or array.
fn reply_json_schema(
    request: &NvCreateChatCompletionRequest,
) -> Result<Option<Cow<'_, Value>>, DynamoError> {
    match &request.common.guided_json {
        Some(Value::String(text)) => serde_json::from_str(text)
            .map(|schema| Some(Cow::Owned(schema)))
            .map_err(|error| invalid_argument(format!("invalid guided_json: {error}"), None)),
        Some(schema) => Ok(Some(Cow::Borrowed(schema))),
        None => Ok(match request.inner.response_format.as_ref() {
            None | Some(ResponseFormat::Text) => None,
            Some(ResponseFormat::JsonObject) => Some(Cow::Borrowed(&*ANY_OBJECT_OR_ARRAY)),
            Some(ResponseFormat::JsonSchema { json_schema }) => {
                Some(Cow::Borrowed(&json_schema.schema))
            }
        }),
    }
}

/// The Mistral grammar's mode for a `tool_choice`, or `None` for `none` and for
/// `auto` without tools.
fn mistral_call_mode(tool_choice: &ToolChoice, has_tools: bool) -> Option<CallMode<'_>> {
    match tool_choice {
        ToolChoice::Named(name) => Some(CallMode::Named(name)),
        ToolChoice::Required => Some(CallMode::Required),
        ToolChoice::Auto if has_tools => Some(CallMode::Auto),
        ToolChoice::Auto | ToolChoice::None => None,
    }
}

/// Install a Mistral grammar as the request's only structured-output constraint.
fn install_mistral_grammar(
    common_request: &mut PreprocessedRequest,
    grammar: String,
) -> Result<GuidedToolConstraint, DynamoError> {
    let guided = common_request
        .sampling_options
        .guided_decoding
        .get_or_insert_default();
    // The grammar carries any reply schema, and the backend takes one
    // constraint kind per request.
    guided.json = None;
    guided.grammar = Some(grammar);
    // The grammar owns whether a thought is allowed; apply it from the first token.
    let Value::Object(extra_args) = common_request
        .extra_args
        .get_or_insert_with(|| Value::Object(Default::default()))
    else {
        return Err(DynamoError::builder()
            .error_type(ErrorType::Internal)
            .message("preprocessed extra_args must be an object")
            .build());
    };
    extra_args.insert("reasoning_ended".to_string(), Value::Bool(true));
    Ok(GuidedToolConstraint::None)
}

impl OpenAIPreprocessor {
    fn is_beam(&self) -> bool {
        is_beam_parser(
            self.tool_call_parser.as_deref(),
            self.runtime_config.reasoning_parser.as_deref(),
        )
    }

    /// Whether the Beam turn grammar holds this request's `response_format` inside the
    /// final channel behind the analysis (automatic or `none` tool choice, no explicit
    /// guided decoding, grammar enabled) instead of a bare JSON document.
    pub(crate) fn beam_frames_structured_response<R: OAIChatLikeRequest + CommonExtProvider>(
        &self,
        request: &R,
    ) -> bool {
        self.is_beam() && beam_turn_grammar_constraint(request).frames_structured_answer()
    }

    /// Whether Beam's output is a bare `response_format` document the engine's grammar
    /// owns in full, with no channel structure and so no end-of-turn marker for the
    /// parser to see. A forced choice ignores `response_format` and generates native
    /// calls; a framed `response_format` keeps the channel structure.
    pub(crate) fn beam_output_is_bare_document<R: OAIChatLikeRequest + CommonExtProvider>(
        &self,
        request: &R,
    ) -> bool {
        Self::has_structured_response_format(request)
            && !Self::has_guided_tool_choice(request)
            && !self.beam_frames_structured_response(request)
    }

    /// Whether Beam's output is bare text an explicit `guided_json` / `guided_regex` /
    /// `guided_choice` / `guided_grammar` constraint owns in full: with no
    /// `response_format` and no forced tool choice the turn grammar is skipped, so no
    /// channel framing ever arrives. The parser must read the stream as the final
    /// answer (`Response`); under `None` the bare bytes are debris between messages and
    /// are dropped (`guided_regex: "yes"` lost its `yes`).
    pub(crate) fn beam_output_is_bare_guidance<R: OAIChatLikeRequest + CommonExtProvider>(
        &self,
        request: &R,
    ) -> bool {
        self.is_beam()
            && has_explicit_guided_decoding_ext(request)
            && !Self::has_guided_tool_choice(request)
            && !Self::has_structured_response_format(request)
    }
}

/// Beam route only: a `builtin_tools` entry given as a declaration object (the legacy
/// form; the 1.0 template takes names) that the request does not also declare in
/// `tools` is added to `tools`, so the prompt, the turn grammar and the parser all see
/// one tool set. Entries that are names, or objects already declared, are left to the
/// renderer, which validates them. Returns how many tools were added.
pub fn declare_legacy_builtin_tools_for_beam(
    request: &mut NvCreateChatCompletionRequest,
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> usize {
    if !is_beam_parser(tool_call_parser, reasoning_parser) {
        return 0;
    }
    let Some(entries) = request
        .chat_template_args
        .as_ref()
        .and_then(|args| args.get("builtin_tools"))
        .and_then(serde_json::Value::as_array)
    else {
        return 0;
    };
    let mut added: Vec<ChatCompletionTool> = Vec::new();
    for entry in entries.iter().filter(|entry| entry.is_object()) {
        let declaration = if entry.get("function").is_some() {
            entry.clone()
        } else {
            serde_json::json!({"type": "function", "function": entry})
        };
        // A malformed declaration is left for the renderer's error message.
        let Ok(tool) = serde_json::from_value::<ChatCompletionTool>(declaration) else {
            continue;
        };
        let declared = request
            .inner
            .tools
            .iter()
            .flatten()
            .chain(added.iter())
            .any(|existing| existing.function.name == tool.function.name);
        if !declared {
            added.push(tool);
        }
    }
    let count = added.len();
    if count > 0 {
        request
            .inner
            .tools
            .get_or_insert_with(Vec::new)
            .extend(added);
    }
    count
}

fn install_structural_tag(
    common_request: &mut PreprocessedRequest,
    structural_tag: serde_json::Value,
) {
    let gd = common_request
        .sampling_options
        .guided_decoding
        .get_or_insert_default();
    gd.json = None;
    gd.regex = None;
    gd.structural_tag = Some(structural_tag);
}

/// The constraint the Beam turn grammar implies for a request, decided from request
/// facts alone so a reconstructing frontend reports what preprocessing installed:
/// every turn is held unless `DYN_BEAM_TURN_GRAMMAR=0` opts automatic choice out or an
/// explicit guided-decoding field constrains the answer itself; a `response_format` on
/// an unforced choice is framed inside the final channel. (A forced choice with
/// explicit guided decoding is rejected at request time.)
/// Plain `ignore_eos` requests skip the turn grammar to avoid grammar-driven early stops.
fn beam_turn_grammar_constraint<R: OAIChatLikeRequest + CommonExtProvider>(
    request: &R,
) -> GuidedToolConstraint {
    let explicit = has_explicit_guided_decoding_ext(request);
    match (
        OpenAIPreprocessor::has_guided_tool_choice(request),
        explicit,
    ) {
        (true, true) => GuidedToolConstraint::None,
        (true, false) => GuidedToolConstraint::BeamTurnGrammar {
            frames_answer: false,
        },
        (false, _) if explicit || !beam_turn_grammar_enabled() => GuidedToolConstraint::None,
        (false, _)
            if request.common_ext().and_then(|common| common.ignore_eos) == Some(true)
                && !OpenAIPreprocessor::has_structured_response_format(request)
                && (request
                    .tool_choice()
                    .is_some_and(|choice| choice.as_str() == Some("none"))
                    || !OpenAIPreprocessor::request_has_effective_tools(request)) =>
        {
            GuidedToolConstraint::None
        }
        (false, _) => GuidedToolConstraint::BeamTurnGrammar {
            frames_answer: OpenAIPreprocessor::has_structured_response_format(request),
        },
    }
}

/// Environment variable that opts a deployment out of the per-turn Beam grammar for
/// automatic tool choice (`0`, `false`, `off` or `no`). Forced tool choices keep theirs:
/// without a grammar, `required` and named choices are not enforced on Beam's wire.
pub(crate) const BEAM_TURN_GRAMMAR_ENV: &str = "DYN_BEAM_TURN_GRAMMAR";

fn beam_turn_grammar_enabled() -> bool {
    !dynamo_runtime::config::env_is_falsey(BEAM_TURN_GRAMMAR_ENV)
}

/// The Beam turn grammar from the parsers crate's family registry, built for the channel
/// the rendered prompt leaves open (`None` = the bare header slot) and, with
/// `answer_schema`, holding the answer in the final channel to that JSON schema. `None`
/// where the grammar derives nothing (see
/// `dynamo_parsers_v2::structural_tag::builders::beam`).
#[cfg(test)]
fn beam_turn_structural_tag(
    tools: &[ChatCompletionTool],
    tool_choice: &ToolChoice,
    parallel_tool_calls: Option<bool>,
    prompt_channel: Option<dynamo_parsers_v2::UnifiedParserStartingState>,
    answer_schema: Option<&serde_json::Value>,
) -> Option<serde_json::Value> {
    let builder =
        unified_parser::registration(dynamo_model_card::parser_family::BEAM_UNIFIED_FAMILY)?
            .descriptor
            .structural_tag_builder?;
    whole_turn_structural_tag(
        builder,
        tools,
        tool_choice,
        parallel_tool_calls,
        prompt_channel,
        answer_schema,
        false,
    )
    .ok()
    .flatten()
}

fn whole_turn_structural_tag(
    builder: &dynamo_parsers_v2::structural_tag::StructuralTagBuilder,
    tools: &[ChatCompletionTool],
    tool_choice: &ToolChoice,
    parallel_tool_calls: Option<bool>,
    prompt_channel: Option<dynamo_parsers_v2::UnifiedParserStartingState>,
    answer_schema: Option<&serde_json::Value>,
    mandatory_tag: bool,
) -> Result<Option<serde_json::Value>, DynamoError> {
    use dynamo_parsers_v2::UnifiedParserStartingState as State;
    use dynamo_parsers_v2::structural_tag::{
        PromptChannel, StructuralTagContext, StructuralTagSchemaMode, StructuralTagToolChoice,
    };
    let v2_tools: Vec<dynamo_parsers_v2::Tool> = tools
        .iter()
        .map(|tool| dynamo_parsers_v2::Tool {
            name: tool.function.name.clone(),
            description: None,
            parameters: tool
                .function
                .parameters
                .clone()
                .unwrap_or(serde_json::Value::Null),
            strict: tool.function.strict,
        })
        .collect();
    let context = StructuralTagContext {
        tool_choice: match tool_choice {
            ToolChoice::None => StructuralTagToolChoice::None,
            ToolChoice::Auto => StructuralTagToolChoice::Auto,
            ToolChoice::Required => StructuralTagToolChoice::Required,
            ToolChoice::Named(name) => StructuralTagToolChoice::Named(name.as_str()),
        },
        tools: &v2_tools,
        parallel_tool_calls,
        schema_mode: StructuralTagSchemaMode::Auto,
        structured_output_schema: answer_schema,
        starts_in_reasoning: false,
    };
    let channel = match prompt_channel {
        Some(State::Reasoning) => PromptChannel::OpenReasoning,
        Some(State::Response) => PromptChannel::OpenAnswer,
        Some(State::None) | None => PromptChannel::MessageStart,
    };
    match builder.build_turn(&context, channel) {
        Ok(None) if mandatory_tag => Err(invalid_argument(
            "cannot constrain native tools: the parser built no structural tag",
            None,
        )),
        Err(error) if mandatory_tag => Err(invalid_argument(
            format!("cannot constrain native tools: {error}"),
            None,
        )),
        Ok(tag) => Ok(tag),
        Err(error) => {
            tracing::warn!(%error, "Whole-turn grammar failed to build; leaving the turn unconstrained");
            Ok(None)
        }
    }
}

/// [`has_explicit_guided_decoding`] for any request type carrying the common extension
/// (the Beam turn-grammar decision runs on chat-like requests, not only the OpenAI
/// chat request); `get_guided_json` is not consulted because it also derives a schema
/// from `response_format`.
pub(super) fn has_explicit_guided_decoding_ext<R: CommonExtProvider>(request: &R) -> bool {
    request
        .common_ext()
        .is_some_and(|common| common.guided_json.is_some() || common.guided_grammar.is_some())
        || request.get_guided_regex().is_some()
        || request
            .get_guided_choice()
            .is_some_and(|choices| !choices.is_empty())
}

fn has_response_format_constraint(request: &NvCreateChatCompletionRequest) -> bool {
    request
        .inner
        .response_format
        .as_ref()
        .is_some_and(|format| !matches!(format, ResponseFormat::Text))
}

pub(crate) fn convert_tool_choice(tool_choice: &ChatCompletionToolChoiceOption) -> ToolChoice {
    match tool_choice {
        ChatCompletionToolChoiceOption::None => ToolChoice::None,
        ChatCompletionToolChoiceOption::Auto => ToolChoice::Auto,
        ChatCompletionToolChoiceOption::Required => ToolChoice::Required,
        ChatCompletionToolChoiceOption::Named(named) => {
            ToolChoice::Named(named.function.name.clone())
        }
    }
}

pub(crate) fn convert_tools(tools: &[ChatCompletionTool]) -> Vec<ToolDefinition> {
    tools
        .iter()
        .map(|tool| ToolDefinition {
            name: tool.function.name.clone(),
            parameters: tool.function.parameters.clone(),
            strict: tool.function.strict,
        })
        .collect()
}

/// Normalize and validate all tools visible to the model without rewriting the request.
///
/// Top-level OpenAI tools remain first. Kimi-style tools declared on system
/// messages follow in message order and may use either the wrapped OpenAI form
/// or Kimi's bare function-schema form. This view is used only by validation,
/// parser, and guided-decoding policy; dynamic declarations stay at their
/// original message positions for prompt rendering and KV-cache correctness.
pub(crate) fn effective_tools(
    request: &CreateChatCompletionRequest,
) -> Result<Cow<'_, [ChatCompletionTool]>, DynamoError> {
    validate::validated_effective_tools(request).map_err(|error| {
        // This validator reports client request errors, not backend diagnostics.
        let message = error.to_string();
        invalid_argument(message.clone(), Some(&message))
    })
}

pub(crate) fn effective_tool_definitions(
    request: &NvCreateChatCompletionRequest,
) -> Result<Vec<ToolDefinition>, DynamoError> {
    request
        .validated_effective_tools()
        .map(|tools| convert_tools(tools.as_ref()))
        .map_err(|error| invalid_argument(error.to_string(), None))
}

/// [`guided_tool_constraint_for_model`] with the Unified family selected from the
/// parser names alone.
#[cfg(test)]
pub(crate) fn guided_tool_constraint(
    request: &NvCreateChatCompletionRequest,
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
    uses_structural_tag: bool,
) -> Result<GuidedToolConstraint, DynamoError> {
    guided_tool_constraint_for_model(
        request,
        tool_call_parser,
        reasoning_parser,
        unified_parser::selected_family(tool_call_parser, reasoning_parser),
        uses_structural_tag,
    )
}

/// The guided-tool constraint a request implies, given what the structural-tag stage
/// already decided and the Unified family that serves the model, which setup
/// resolves with its tokenizer.
///
/// Direct postprocessor callers and remote frontends use this compatibility helper
/// when they did not run request preprocessing. The worker streaming path carries the
/// enum returned by `apply_tool_choice_guided_decoding`; topology-B aggregation may
/// reconstruct a structural-tag request as guided JSON, so its complete-output parser
/// also checks the generated wire shape.
pub(crate) fn guided_tool_constraint_for_model(
    request: &NvCreateChatCompletionRequest,
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
    unified_family: Option<&str>,
    uses_structural_tag: bool,
) -> Result<GuidedToolConstraint, DynamoError> {
    if uses_structural_tag {
        return Ok(
            registered_whole_turn_constraint(request, tool_call_parser, reasoning_parser)
                .unwrap_or(GuidedToolConstraint::StructuralTag),
        );
    }
    let tools = request
        .validated_effective_tools()
        .map_err(|error| invalid_argument(error.to_string(), None))?;
    effective_tools_constraint(
        request,
        tool_call_parser,
        reasoning_parser,
        unified_family,
        tools.as_ref(),
    )
}

/// Derive the guided-tool constraint from an effective tool set the caller has
/// already normalized and validated through [`effective_tools`].
pub(crate) fn guided_tool_constraint_with_effective_tools(
    request: &NvCreateChatCompletionRequest,
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
    unified_family: Option<&str>,
    uses_structural_tag: bool,
    tools: &[ChatCompletionTool],
) -> Result<GuidedToolConstraint, DynamoError> {
    if uses_structural_tag {
        return Ok(
            registered_whole_turn_constraint(request, tool_call_parser, reasoning_parser)
                .unwrap_or(GuidedToolConstraint::StructuralTag),
        );
    }
    effective_tools_constraint(
        request,
        tool_call_parser,
        reasoning_parser,
        unified_family,
        tools,
    )
}

fn selected_whole_turn_builder(
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> Option<&'static dynamo_parsers_v2::structural_tag::StructuralTagBuilder> {
    unified_parser::selected_family(tool_call_parser, reasoning_parser)
        .and_then(unified_parser::registration)
        .filter(|entry| {
            entry.descriptor.guidance.whole_turn
                && (tool_call_parser.is_some() || entry.descriptor.guidance.from_reasoning_selector)
        })
        .and_then(|entry| entry.descriptor.structural_tag_builder)
}

fn registered_whole_turn_constraint(
    request: &NvCreateChatCompletionRequest,
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
) -> Option<GuidedToolConstraint> {
    selected_whole_turn_builder(tool_call_parser, reasoning_parser)
        .map(|_| beam_turn_grammar_constraint(request))
}

fn effective_tools_constraint(
    request: &NvCreateChatCompletionRequest,
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
    unified_family: Option<&str>,
    tools: &[ChatCompletionTool],
) -> Result<GuidedToolConstraint, DynamoError> {
    let tool_choice = request
        .inner
        .tool_choice
        .as_ref()
        .unwrap_or(&ChatCompletionToolChoiceOption::Auto);
    validate_openai_tool_choice(Some(tool_choice), Some(tools))
        .map_err(|error| invalid_argument(error.to_string(), None))?;
    // Beam holds every turn with its grammar (`apply_tool_choice_guided_decoding`); a
    // reconstructing frontend reports the same so parsing frames the arguments and a
    // `response_format` answer the way that grammar shaped them.
    if let Some(constraint) =
        registered_whole_turn_constraint(request, tool_call_parser, reasoning_parser)
    {
        return Ok(constraint);
    }
    let is_forced_tool_choice = matches!(
        tool_choice,
        ChatCompletionToolChoiceOption::Required | ChatCompletionToolChoiceOption::Named(_)
    );
    // Only a forced choice installs a tool-level JSON schema. Auto/None leave any
    // JSON constraint to `response_format`, which governs assistant CONTENT.
    if !is_forced_tool_choice {
        return Ok(GuidedToolConstraint::None);
    }
    // Forced + explicit guided decoding is rejected at request time, so reaching here
    // with both means the request never ran.
    if has_explicit_guided_decoding(request) {
        return Ok(GuidedToolConstraint::None);
    }
    let parser_tool_choice = convert_tool_choice(tool_choice);
    // Kimi, Beam and Unified Mistral forced requests use native wire formats that
    // generic JSON guidance cannot represent. Keep this compatibility path aligned
    // with request preprocessing.
    if forced_choice_keeps_native_format(
        tool_call_parser,
        reasoning_parser,
        unified_family,
        &parser_tool_choice,
    ) {
        return Ok(GuidedToolConstraint::None);
    }
    // Validate the forced choice against the actual tools the same way
    // `apply_tool_choice_guided_decoding` does, instead of blindly installing a
    // constraint for a `tool_choice` that names a tool absent from `tools` (or an
    // empty `tools` list under `tool_choice: "required"`).
    match get_tool_choice_guidance_from_tools(
        Some(tool_choice),
        Some(tools),
        request.inner.parallel_tool_calls,
    ) {
        Ok(Some(_)) => Ok(installed_json_constraint(tool_choice)),
        Ok(None) => Ok(GuidedToolConstraint::None),
        Err(e) => Err(invalid_argument(e.to_string(), None)),
    }
}

/// Whether a forced choice keeps the model's native tool-call format instead of
/// the generic JSON-schema fallback. The selected family owns guidance when the
/// parser pair is compatible. Otherwise the tool selector owns the tool format,
/// with a reasoning-only deployment falling back to its reasoning selector.
fn forced_choice_keeps_native_format(
    tool_call_parser: Option<&str>,
    reasoning_parser: Option<&str>,
    unified_family: Option<&str>,
    tool_choice: &ToolChoice,
) -> bool {
    // TODO(parser removal): move reasoning-only kimi_k25's guided-JSON fallback
    // to frontend-crates selector guidance; the kimi_k2 alias must not remove it.
    if tool_call_parser.is_none() && reasoning_parser == Some("kimi_k25") {
        return false;
    }
    requires_native_tool_call_format_for_model(
        tool_call_parser.or(reasoning_parser),
        unified_family,
        tool_choice,
    ) || (matches!(tool_choice, ToolChoice::Required | ToolChoice::Named(_))
        && unified_family
            .and_then(unified_parser::registration)
            .is_some_and(|entry| entry.descriptor.guidance.mistral_lark))
}

/// Map a forced `tool_choice` onto the guided-JSON parser constraint for its grammar.
///
/// Only reachable once `get_tool_choice_guidance_from_tools` produced either JSON or
/// regex guidance. It returns `None` for `Auto`/`None`, so those arms are unreachable
/// in practice and report [`GuidedToolConstraint::None`] rather than guessing.
fn installed_json_constraint(tool_choice: &ChatCompletionToolChoiceOption) -> GuidedToolConstraint {
    match tool_choice {
        ChatCompletionToolChoiceOption::Named(named) => GuidedToolConstraint::GuidedJsonNamed {
            tool_name: named.function.name.clone(),
        },
        ChatCompletionToolChoiceOption::Required => GuidedToolConstraint::GuidedJsonRequired,
        ChatCompletionToolChoiceOption::Auto | ChatCompletionToolChoiceOption::None => {
            GuidedToolConstraint::None
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{path::PathBuf, sync::Arc};

    use super::*;
    use dynamo_frontend_protocols::worker::{OutputOptions, SamplingOptions, StopConditions};
    use dynamo_model_card::local_model::runtime_config::{
        LLGUIDANCE_LARK_GRAMMAR_RUNTIME_KEY, StructuralTagMode,
    };
    use dynamo_model_card::model_card::ModelDeploymentCard;
    use dynamo_protocols::types::{ChatCompletionNamedToolChoice, FunctionName};
    use dynamo_runtime::config::environment_names::llm as env_llm;
    use serde_json::{Value, json};

    fn request(extra: Value) -> NvCreateChatCompletionRequest {
        let mut value = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "test"}]
        });
        value
            .as_object_mut()
            .expect("base request is an object")
            .extend(extra.as_object().expect("extra is an object").clone());
        serde_json::from_value(value).expect("request must deserialize")
    }

    fn tools() -> Value {
        json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"]
                }
            }
        }])
    }

    fn preprocessor_for(parser: &str) -> Arc<OpenAIPreprocessor> {
        preprocessor(parser, StructuralTagMode::Off)
    }

    fn preprocessor(parser: &str, mode: StructuralTagMode) -> Arc<OpenAIPreprocessor> {
        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct");
        let mut mdc = ModelDeploymentCard::load_from_disk(model_path, None).unwrap();
        mdc.runtime_config.structural_tag = (mode == StructuralTagMode::On)
            .then(dynamo_model_card::local_model::runtime_config::StructuralTagConfig::default);
        mdc.runtime_config.tool_call_parser = Some(parser.to_string());
        OpenAIPreprocessor::new(mdc).unwrap()
    }

    fn preprocessed_request() -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("test-model".to_string())
            .token_ids(Vec::new())
            .stop_conditions(StopConditions::default())
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .build()
            .unwrap()
    }

    #[test]
    fn gpt_oss_response_format_keeps_reasoning_without_tool_call_tags() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::gpt_oss_response_format_keeps_reasoning_without_tool_call_tags"
            ),
            &[(
                dynamo_runtime::config::environment_names::llm::DYN_PARSER_VERSION,
                "2",
            )],
        ) {
            return;
        }
        fn factory(
            tools: &[dynamo_parsers_v2::Tool],
        ) -> anyhow::Result<Box<dyn dynamo_parsers_v2::UnifiedParser>> {
            dynamo_parsers_v2::create_unified_parser_for_family("gpt_oss", tools)
        }
        for (family, alias, frames_structured_output) in [
            ("framed_response_fixture", "framed_response_alias", true),
            ("plain_response_fixture", "plain_response_alias", false),
        ] {
            let mut descriptor = crate::fixture_descriptor("gpt_oss", family);
            descriptor.aliases = vec![alias.into()];
            descriptor.guidance.frames_structured_output = frames_structured_output;
            dynamo_parsers_v2::register_unified_parser_with_descriptor(descriptor, factory)
                .unwrap();
        }
        for format in [
            json!({"type":"json_object"}),
            json!({"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"]}}}),
        ] {
            for (parser, mode, choice) in [
                ("harmony", StructuralTagMode::Off, "auto"),
                ("harmony", StructuralTagMode::On, "auto"),
                ("gpt_oss", StructuralTagMode::Off, "none"),
                ("qwen3", StructuralTagMode::On, "auto"),
                ("framed_response_fixture", StructuralTagMode::Off, "none"),
                ("framed_response_alias", StructuralTagMode::Off, "none"),
                ("plain_response_fixture", StructuralTagMode::Off, "none"),
                ("plain_response_alias", StructuralTagMode::Off, "none"),
            ] {
                let preprocessor = preprocessor(parser, mode);
                let request = request(json!({"response_format":format,"tool_choice":choice}));
                let mut common = preprocessed_request();
                let schema = format
                    .pointer("/json_schema/schema")
                    .cloned()
                    .unwrap_or(json!({"type":"object"}));
                common
                    .sampling_options
                    .guided_decoding
                    .get_or_insert_default()
                    .json = Some(schema.clone());
                let constraint = preprocessor
                    .apply_tool_choice_guided_decoding(&request, &mut common, false)
                    .unwrap();
                let guided = common.sampling_options.guided_decoding.unwrap();
                if matches!(
                    parser,
                    "qwen3" | "plain_response_fixture" | "plain_response_alias"
                ) {
                    assert_eq!(constraint, GuidedToolConstraint::None);
                    assert_eq!(guided.json, Some(schema));
                    assert!(guided.structural_tag.is_none());
                } else {
                    assert_eq!(constraint, GuidedToolConstraint::StructuralTag);
                    assert!(guided.json.is_none());
                    let tag = guided.structural_tag.unwrap();
                    let encoded = tag.to_string();
                    assert!(encoded.contains("analysis"));
                    assert!(encoded.contains("final"));
                    assert!(encoded.contains(&serde_json::to_string(&schema).unwrap()));
                }
            }
        }
        let mut preprocessor = preprocessor("harmony", StructuralTagMode::Off);
        let inner = Arc::get_mut(&mut preprocessor).unwrap();
        inner.tool_call_parser = None;
        inner.runtime_config.reasoning_parser = Some("gpt_oss".into());
        let mut common = preprocessed_request();
        assert_eq!(
            preprocessor
                .apply_tool_choice_guided_decoding(
                    &request(json!({"response_format":{"type":"json_object"}})),
                    &mut common,
                    false,
                )
                .unwrap(),
            GuidedToolConstraint::StructuralTag
        );
    }

    #[test]
    fn kimi_k3_response_format_wraps_reasoning_on_non_gating_backend() {
        for format in [
            json!({"type":"json_object"}),
            json!({"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"]}}}),
        ] {
            let schema = format
                .pointer("/json_schema/schema")
                .cloned()
                .unwrap_or(json!({"type":"object"}));
            for (mode, choice) in [
                (StructuralTagMode::On, "auto"),
                (StructuralTagMode::On, "none"),
                (StructuralTagMode::Off, "auto"),
                (StructuralTagMode::Off, "none"),
            ] {
                let preprocessor = preprocessor("kimi_k3", mode);
                let request = request(json!({"response_format": format, "tool_choice": choice}));

                let mut common = preprocessed_request();
                common
                    .sampling_options
                    .guided_decoding
                    .get_or_insert_default()
                    .json = Some(schema.clone());
                let constraint = preprocessor
                    .apply_tool_choice_guided_decoding(&request, &mut common, true)
                    .unwrap();
                if mode == StructuralTagMode::On {
                    assert_eq!(constraint, GuidedToolConstraint::StructuralTag);
                    assert!(constraint.frames_structured_answer());
                    let guided = common.sampling_options.guided_decoding.unwrap();
                    assert!(guided.json.is_none());
                    let encoded = guided
                        .structural_tag
                        .expect("kimi_k3 structural_tag")
                        .to_string();
                    assert!(encoded.contains("<|close|>think<|sep|>"), "{encoded}");
                    assert!(
                        encoded.contains(&serde_json::to_string(&schema).unwrap()),
                        "{encoded}"
                    );
                } else {
                    assert_eq!(constraint, GuidedToolConstraint::None);
                    let guided = common.sampling_options.guided_decoding.unwrap();
                    assert_eq!(guided.json, Some(schema.clone()));
                    assert!(guided.structural_tag.is_none());
                }

                let mut common_no_think = preprocessed_request();
                common_no_think
                    .sampling_options
                    .guided_decoding
                    .get_or_insert_default()
                    .json = Some(schema.clone());
                let constraint = preprocessor
                    .apply_tool_choice_guided_decoding(&request, &mut common_no_think, false)
                    .unwrap();
                assert_eq!(constraint, GuidedToolConstraint::None);
                let guided = common_no_think.sampling_options.guided_decoding.unwrap();
                assert_eq!(guided.json, Some(schema.clone()));
                assert!(guided.structural_tag.is_none());
            }
        }
    }

    #[test]
    fn kimi_k3_response_format_preserves_backend_reasoning_gate() {
        use dynamo_model_card::local_model::runtime_config::{
            TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY,
            TOOL_CALL_STRUCTURAL_TAG_REASONING_GATE_RUNTIME_KEY,
        };

        let schema = json!({"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"]});
        let req = request(json!({
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema}
            }
        }));
        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct");

        let mut mdc_vllm = ModelDeploymentCard::load_from_disk(&model_path, None).unwrap();
        mdc_vllm.runtime_config.tool_call_parser = Some("kimi_k3".to_string());
        mdc_vllm.runtime_config.reasoning_parser = Some("kimi_k3".to_string());
        mdc_vllm.runtime_config.structural_tag = Some(Default::default());
        mdc_vllm
            .runtime_config
            .set_engine_specific(
                TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY,
                true,
            )
            .unwrap();
        let preprocessor_vllm = OpenAIPreprocessor::new(mdc_vllm).unwrap();
        let mut common_vllm = preprocessed_request();
        common_vllm
            .sampling_options
            .guided_decoding
            .get_or_insert_default()
            .json = Some(schema.clone());
        let constraint = preprocessor_vllm
            .apply_tool_choice_guided_decoding(&req, &mut common_vllm, true)
            .unwrap();
        assert_eq!(constraint, GuidedToolConstraint::None);
        let guided = common_vllm.sampling_options.guided_decoding.unwrap();
        assert_eq!(guided.json, Some(schema.clone()));
        assert!(guided.structural_tag.is_none());

        let mut mdc_sglang = ModelDeploymentCard::load_from_disk(&model_path, None).unwrap();
        mdc_sglang.runtime_config.tool_call_parser = Some("kimi_k3".to_string());
        mdc_sglang.runtime_config.reasoning_parser = Some("kimi_k3".to_string());
        mdc_sglang.runtime_config.structural_tag = Some(Default::default());
        mdc_sglang
            .runtime_config
            .set_engine_specific(TOOL_CALL_STRUCTURAL_TAG_REASONING_GATE_RUNTIME_KEY, true)
            .unwrap();
        let preprocessor_sglang = OpenAIPreprocessor::new(mdc_sglang).unwrap();
        let mut common_sglang = preprocessed_request();
        common_sglang.require_reasoning = true;
        common_sglang
            .sampling_options
            .guided_decoding
            .get_or_insert_default()
            .json = Some(schema.clone());
        let constraint = preprocessor_sglang
            .apply_tool_choice_guided_decoding(&req, &mut common_sglang, true)
            .unwrap();
        assert_eq!(constraint, GuidedToolConstraint::None);
        let guided = common_sglang.sampling_options.guided_decoding.unwrap();
        assert_eq!(guided.json, Some(schema));
        assert!(guided.structural_tag.is_none());
    }

    #[test]
    fn kimi_k3_response_format_rejects_sglang_thinking_budget_when_boundary_is_structural_tag() {
        use dynamo_model_card::local_model::runtime_config::{
            StructuralTagConfig, StructuralTagReasoningBoundary,
            TOOL_CALL_STRUCTURAL_TAG_REASONING_GATE_RUNTIME_KEY,
        };

        let schema = json!({"type": "object"});
        let req = request(json!({
            "response_format": {"type": "json_object"}
        }));
        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct");
        let mut mdc = ModelDeploymentCard::load_from_disk(&model_path, None).unwrap();
        mdc.runtime_config.tool_call_parser = Some("kimi_k3".to_string());
        mdc.runtime_config.reasoning_parser = Some("kimi_k3".to_string());
        mdc.runtime_config.structural_tag = Some(StructuralTagConfig {
            reasoning_boundary: StructuralTagReasoningBoundary::StructuralTag,
            ..Default::default()
        });
        mdc.runtime_config
            .set_engine_specific(TOOL_CALL_STRUCTURAL_TAG_REASONING_GATE_RUNTIME_KEY, true)
            .unwrap();
        let preprocessor = OpenAIPreprocessor::new(mdc).unwrap();

        let mut budgeted = preprocessed_request();
        budgeted.require_reasoning = true;
        budgeted.stop_conditions.max_thinking_tokens = Some(32);
        budgeted
            .sampling_options
            .guided_decoding
            .get_or_insert_default()
            .json = Some(schema.clone());
        let err = preprocessor
            .apply_tool_choice_guided_decoding(&req, &mut budgeted, true)
            .expect_err("budgeted SGLang request with structural_tag boundary must be rejected");
        assert_eq!(
            err.error_type(),
            dynamo_runtime::error::ErrorType::InvalidArgument
        );
        assert!(err.to_string().contains("thinking_token_budget"), "{err}");

        let mut unbudgeted = preprocessed_request();
        unbudgeted.require_reasoning = true;
        unbudgeted
            .sampling_options
            .guided_decoding
            .get_or_insert_default()
            .json = Some(schema);
        let constraint = preprocessor
            .apply_tool_choice_guided_decoding(&req, &mut unbudgeted, true)
            .unwrap();
        assert_eq!(constraint, GuidedToolConstraint::StructuralTag);
        assert!(!unbudgeted.require_reasoning);
    }

    #[test]
    fn gpt_oss_v2_rejects_unsupported_reasoning_effort() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::gpt_oss_v2_rejects_unsupported_reasoning_effort"
            ),
            &[(
                dynamo_runtime::config::environment_names::llm::DYN_PARSER_VERSION,
                "2",
            )],
        ) {
            return;
        }
        let preprocessor = preprocessor("harmony", StructuralTagMode::Off);
        for effort in ["none", "low", "medium", "high"] {
            let mut request = request(json!({"reasoning_effort": effort}));
            request.normalize_reasoning_template_args().unwrap();
            let result = preprocessor.builder(&request);
            if effort == "none" {
                let error = result.err().expect("unsupported effort must be rejected");
                let error = error.downcast_ref::<DynamoError>().unwrap();
                assert_eq!(error.error_type(), ErrorType::InvalidArgument);
                assert!(error.to_string().contains("GPT-OSS does not support"));
            } else {
                assert!(result.is_ok(), "{effort}: {:?}", result.err());
            }
        }
    }

    #[test]
    fn gpt_oss_required_guidance_matches_the_selected_format() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::gpt_oss_required_guidance_matches_the_selected_format"
            ),
            &[(
                dynamo_runtime::config::environment_names::llm::DYN_PARSER_VERSION,
                "2",
            )],
        ) {
            return;
        }
        for (parser, mode, parallel) in [
            ("harmony", StructuralTagMode::Off, true),
            ("harmony", StructuralTagMode::Off, false),
            ("harmony", StructuralTagMode::On, true),
            ("gpt_oss", StructuralTagMode::On, true),
            ("harmony", StructuralTagMode::On, false),
        ] {
            let preprocessor = preprocessor(parser, mode);
            let request = request(
                json!({"tools":tools(),"tool_choice":"required","parallel_tool_calls":parallel}),
            );
            let mut common = preprocessed_request();
            let constraint = preprocessor
                .apply_tool_choice_guided_decoding(&request, &mut common, false)
                .unwrap();
            let guided = common.sampling_options.guided_decoding.unwrap();
            if mode == StructuralTagMode::On {
                assert_eq!(
                    constraint,
                    if parallel {
                        GuidedToolConstraint::GuidedJsonRequired
                    } else {
                        GuidedToolConstraint::StructuralTag
                    }
                );
                assert!(guided.structural_tag.is_some());
                assert!(guided.json.is_none());
                if parallel {
                    let encoded = guided.structural_tag.unwrap().to_string();
                    assert!(encoded.contains("analysis"));
                    assert!(encoded.contains("final"));
                    assert!(encoded.contains("parameters"));
                    assert_eq!(
                        guided_tool_constraint(&request, Some(parser), None, false,).unwrap(),
                        constraint
                    );
                }
            } else {
                assert_eq!(constraint, GuidedToolConstraint::GuidedJsonRequired);
                assert!(guided.json.is_some() || guided.regex.is_some());
                assert!(guided.structural_tag.is_none());
            }
        }
    }

    #[test]
    fn overridden_gpt_oss_keeps_its_registered_mandatory_tag_policy() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::overridden_gpt_oss_keeps_its_registered_mandatory_tag_policy"
            ),
            &[(env_llm::DYN_PARSER_VERSION, "2")],
        ) {
            return;
        }
        fn factory(
            tools: &[dynamo_parsers_v2::Tool],
        ) -> anyhow::Result<Box<dyn dynamo_parsers_v2::UnifiedParser>> {
            dynamo_parsers_v2::create_unified_parser_for_family("muse_spark", tools)
        }
        let descriptor = crate::fixture_descriptor("muse_spark", "gpt_oss");
        dynamo_parsers_v2::register_unified_parser_with_descriptor(descriptor, factory).unwrap();
        let mut runtime = dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig {
            tool_call_parser: Some("gpt_oss".into()),
            ..Default::default()
        };
        runtime.set_engine_specific(dynamo_model_card::local_model::runtime_config::TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY, true).unwrap();
        assert!(
            crate::structural_tag::validate_runtime_config(&runtime)
                .unwrap_err()
                .to_string()
                .contains("grammar-owned reasoning")
        );
        for supported in [true, false] {
            let mut preprocessor = preprocessor_for("gpt_oss");
            Arc::get_mut(&mut preprocessor)
                .unwrap()
                .set_structural_tag_support(Arc::new(std::sync::atomic::AtomicBool::new(
                    supported,
                )));
            for (choice, parallel) in [
                (json!("required"), None),
                (json!("required"), Some(true)),
                (json!("required"), Some(false)),
                (
                    json!({"type":"function","function":{"name":"get_weather"}}),
                    None,
                ),
            ] {
                let mut extra = json!({"tools":tools(), "tool_choice":choice});
                if let Some(parallel) = parallel {
                    extra["parallel_tool_calls"] = json!(parallel);
                }
                let request = request(extra);
                let mut output = preprocessed_request();
                let result =
                    preprocessor.apply_tool_choice_guided_decoding(&request, &mut output, false);
                if supported {
                    assert_eq!(result.unwrap(), GuidedToolConstraint::StructuralTag);
                    assert!(installed_structural_tag(&output).is_some());
                } else {
                    assert_eq!(result.unwrap_err().error_type(), ErrorType::InvalidArgument);
                    assert!(output.sampling_options.guided_decoding.is_none());
                }
                let options = crate::parsing_options::apply_request_tool_call_parsing_options(
                    dynamo_frontend_protocols::openai::ParsingOptions {
                        tool_call_parser: Some("gpt_oss".into()),
                        ..Default::default()
                    },
                    &request,
                )
                .unwrap();
                assert_eq!(
                    options.guided_tool_constraint,
                    GuidedToolConstraint::StructuralTag
                );
            }
        }
    }

    #[test]
    fn v1_guidance_ignores_v2_startup_overrides() {
        const CHILD: &str = "DYNAMO_V1_GUIDANCE_OVERRIDE";
        const SNAPSHOT: &str = "V1_GUIDANCE_SNAPSHOT=";
        let Ok(source) = std::env::var(CHILD) else {
            for version in ["1", "auto"] {
                let mut control = None;
                for source in ["control", "muse_spark", "beam"] {
                    let output = crate::test_utils::isolated_command(
                        "tool_choice::tests::v1_guidance_ignores_v2_startup_overrides",
                    )
                    .env(CHILD, source)
                    .env(env_llm::DYN_PARSER_VERSION, version)
                    .output()
                    .unwrap();
                    crate::test_utils::assert_isolated_success(&output);
                    let stdout = String::from_utf8(output.stdout).unwrap();
                    let snapshot = stdout
                        .lines()
                        .find_map(|line| line.strip_prefix(SNAPSHOT))
                        .expect("child guidance snapshot")
                        .to_owned();
                    if let Some(control) = &control {
                        assert_eq!(&snapshot, control, "version={version}, source={source}");
                    } else {
                        control = Some(snapshot);
                    }
                }
            }
            return;
        };
        fn muse_factory(
            tools: &[dynamo_parsers_v2::Tool],
        ) -> anyhow::Result<Box<dyn dynamo_parsers_v2::UnifiedParser>> {
            dynamo_parsers_v2::create_unified_parser_for_family("muse_spark", tools)
        }
        fn beam_factory(
            tools: &[dynamo_parsers_v2::Tool],
        ) -> anyhow::Result<Box<dyn dynamo_parsers_v2::UnifiedParser>> {
            dynamo_parsers_v2::create_unified_parser_for_family("beam", tools)
        }
        if source != "control" {
            for selector in ["qwen25", "kimi_k2"] {
                let mut descriptor = crate::fixture_descriptor(&source, selector);
                descriptor.guidance.forced_tool_choice =
                    dynamo_parsers_v2::unified::ForcedToolGuidance::RequireTagForForced;
                if source == "muse_spark" {
                    descriptor.structural_tag_builder = None;
                }
                dynamo_parsers_v2::register_unified_parser_with_descriptor(
                    descriptor,
                    if source == "beam" {
                        beam_factory
                    } else {
                        muse_factory
                    },
                )
                .unwrap();
            }
        }
        let mut snapshots = Vec::new();
        let version = std::env::var(env_llm::DYN_PARSER_VERSION).unwrap();
        for selector in ["qwen25", "kimi_k2"] {
            for reasoning in [None, Some("qwen3")] {
                if version == "auto" && reasoning.is_none() {
                    continue;
                }
                for mode in [StructuralTagMode::Off, StructuralTagMode::On] {
                    let mut preprocessor = spark_preprocessor(Some(selector), reasoning);
                    let inner = Arc::get_mut(&mut preprocessor).unwrap();
                    inner.runtime_config.structural_tag = (mode == StructuralTagMode::On)
                        .then(dynamo_model_card::local_model::runtime_config::StructuralTagConfig::default);
                    for supported in [false, true] {
                        Arc::get_mut(&mut preprocessor)
                            .unwrap()
                            .set_structural_tag_support(Arc::new(
                                std::sync::atomic::AtomicBool::new(supported),
                            ));
                        for (choice, strict, parallel) in [
                            (json!("required"), false, None),
                            (
                                json!({"type":"function","function":{"name":"get_weather"}}),
                                false,
                                None,
                            ),
                            (json!("auto"), false, None),
                            (json!("auto"), true, None),
                            (json!("auto"), false, Some(false)),
                        ] {
                            let mut declared_tools = tools();
                            if strict {
                                declared_tools[0]["function"]["strict"] = json!(true);
                                declared_tools[0]["function"]["parameters"]["additionalProperties"] =
                                    json!(false);
                            }
                            let mut extra = json!({"tools":declared_tools, "tool_choice":choice});
                            if let Some(parallel) = parallel {
                                extra["parallel_tool_calls"] = json!(parallel);
                            }
                            let request = request(extra);
                            let mut output = preprocessed_request();
                            let actual = preprocessor
                                .apply_tool_choice_guided_decoding(&request, &mut output, false)
                                .unwrap();
                            let mut options =
                                dynamo_frontend_protocols::openai::ParsingOptions::new(
                                    Some(selector.into()),
                                    reasoning.map(str::to_owned),
                                );
                            options.structural_tag =
                                preprocessor.runtime_config.structural_tag.clone();
                            let reconstructed =
                                crate::parsing_options::apply_request_tool_call_parsing_options(
                                    options, &request,
                                )
                                .unwrap();
                            assert_eq!(actual, reconstructed.guided_tool_constraint);
                            let forced = choice != json!("auto");
                            let has_tag = (forced && selector == "kimi_k2")
                                || (mode == StructuralTagMode::On
                                    && (forced || strict || parallel == Some(false)));
                            assert_eq!(installed_structural_tag(&output).is_some(), has_tag);
                            if !forced && !has_tag {
                                assert_eq!(actual, GuidedToolConstraint::None);
                            }
                            snapshots.push(format!(
                                "{actual:?}:{}",
                                serde_json::to_string(&output.sampling_options.guided_decoding,)
                                    .unwrap()
                            ));
                        }
                    }
                }
            }
        }
        println!("{SNAPSHOT}{}", serde_json::to_string(&snapshots).unwrap());
    }

    #[test]
    fn builtin_hermes_keeps_structural_tags_for_strict_auto_tools() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::builtin_hermes_keeps_structural_tags_for_strict_auto_tools"
            ),
            &[(env_llm::DYN_PARSER_VERSION, "2")],
        ) {
            return;
        }
        let preprocessor = preprocessor("hermes", StructuralTagMode::On);
        let mut strict_tools = tools();
        strict_tools[0]["function"]["strict"] = json!(true);
        strict_tools[0]["function"]["parameters"]["additionalProperties"] = json!(false);
        let request = request(json!({"tools":strict_tools, "tool_choice":"auto"}));
        let mut output = preprocessed_request();
        let constraint = preprocessor
            .apply_tool_choice_guided_decoding(&request, &mut output, false)
            .unwrap();
        assert_eq!(constraint, GuidedToolConstraint::StructuralTag);
        let tag = installed_structural_tag(&output).unwrap().to_string();
        assert!(tag.contains("<tool_call>"), "{tag}");
        assert!(tag.contains("location"), "{tag}");
        let parsed = unified_parser::parse_complete_with_policy(
            "hermes",
            r#"<tool_call>{"name":"get_weather","arguments":{"location":"Paris"}}</tool_call>"#,
            &constraint,
            &convert_tools(request.inner.tools.as_deref().unwrap()),
            unified_parser::UnifiedRequestPolicy::default(),
        )
        .unwrap();
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<Value>(&parsed.tool_calls[0].function.arguments).unwrap(),
            json!({"location":"Paris"}),
        );
    }

    #[test]
    fn mandatory_whole_turn_tags_validate_selectors_backends_and_builder_results() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::mandatory_whole_turn_tags_validate_selectors_backends_and_builder_results"
            ),
            &[(env_llm::DYN_PARSER_VERSION, "2")],
        ) {
            return;
        }
        fn factory(
            tools: &[dynamo_parsers_v2::Tool],
        ) -> anyhow::Result<Box<dyn dynamo_parsers_v2::UnifiedParser>> {
            dynamo_parsers_v2::create_unified_parser_for_family("beam", tools)
        }
        for (family, from_reasoning, has_builder) in [
            ("required_turn_fixture", true, true),
            ("required_turn_no_reasoning_fixture", false, true),
            ("required_turn_no_builder_fixture", true, false),
        ] {
            let mut descriptor = crate::fixture_descriptor("beam", family);
            descriptor.guidance.forced_tool_choice =
                dynamo_parsers_v2::unified::ForcedToolGuidance::RequireTagForForced;
            descriptor.guidance.from_reasoning_selector = from_reasoning;
            if !has_builder {
                descriptor.structural_tag_builder = None;
            }
            dynamo_parsers_v2::register_unified_parser_with_descriptor(descriptor, factory)
                .unwrap();
        }
        for supported in [true, false] {
            for (family, reasoning_only, expected_problem) in [
                ("required_turn_fixture", false, None),
                ("required_turn_fixture", true, None),
                ("required_turn_no_reasoning_fixture", false, None),
                (
                    "required_turn_no_reasoning_fixture",
                    true,
                    Some("the parser does not support structural tags from the reasoning selector"),
                ),
                (
                    "required_turn_no_builder_fixture",
                    false,
                    Some("the parser has no structural-tag builder"),
                ),
            ] {
                let mut preprocessor = preprocessor_for(family);
                let inner = Arc::get_mut(&mut preprocessor).unwrap();
                inner.runtime_config.reasoning_parser = Some(family.into());
                if reasoning_only {
                    inner.tool_call_parser = None;
                    inner.runtime_config.tool_call_parser = None;
                }
                inner.set_structural_tag_support(Arc::new(std::sync::atomic::AtomicBool::new(
                    supported,
                )));
                for choice in [
                    json!("required"),
                    json!({"type":"function","function":{"name":"get_weather"}}),
                ] {
                    let request = request(json!({"tools":tools(), "tool_choice":choice}));
                    let mut output = preprocessed_request();
                    let result = preprocessor.apply_tool_choice_guided_decoding(
                        &request,
                        &mut output,
                        false,
                    );
                    if let Some(problem) = expected_problem.or((!supported)
                        .then_some("this model's backend does not enforce structural tags"))
                    {
                        let error = result.unwrap_err();
                        assert_eq!(error.error_type(), ErrorType::InvalidArgument);
                        assert!(error.to_string().contains(problem), "{error}");
                        if !supported && expected_problem.is_none() {
                            assert!(error.to_string().contains(family), "{error}");
                        }
                        assert!(output.sampling_options.guided_decoding.is_none());
                    } else {
                        assert_eq!(
                            result.unwrap(),
                            GuidedToolConstraint::BeamTurnGrammar {
                                frames_answer: false
                            }
                        );
                        assert!(installed_structural_tag(&output).is_some());
                    }
                    let options = crate::parsing_options::apply_request_tool_call_parsing_options(
                        dynamo_frontend_protocols::openai::ParsingOptions {
                            tool_call_parser: (!reasoning_only).then(|| family.into()),
                            reasoning_parser: Some(family.into()),
                            ..Default::default()
                        },
                        &request,
                    );
                    if let Some(problem) = expected_problem {
                        assert!(options.unwrap_err().to_string().contains(problem));
                    } else {
                        assert_eq!(
                            options.unwrap().guided_tool_constraint,
                            GuidedToolConstraint::BeamTurnGrammar {
                                frames_answer: false
                            }
                        );
                    }
                }
            }
        }
        for strict in [true, false] {
            let mut preprocessor = preprocessor_for("required_turn_no_reasoning_fixture");
            let inner = Arc::get_mut(&mut preprocessor).unwrap();
            inner.tool_call_parser = None;
            inner.runtime_config.tool_call_parser = None;
            inner.runtime_config.reasoning_parser =
                Some("required_turn_no_reasoning_fixture".into());
            let mut auto_tools = tools();
            auto_tools[0]["function"]["strict"] = json!(strict);
            auto_tools[0]["function"]["parameters"]["additionalProperties"] = json!(false);
            let request = request(
                json!({"tools":auto_tools, "tool_choice":"auto", "parallel_tool_calls":false}),
            );
            let mut output = preprocessed_request();
            let _ = preprocessor.apply_tool_choice_guided_decoding(&request, &mut output, false);
            assert!(installed_structural_tag(&output).is_none());
            assert_eq!(
                guided_tool_constraint(
                    &request,
                    None,
                    Some("required_turn_no_reasoning_fixture"),
                    false
                )
                .unwrap(),
                GuidedToolConstraint::None
            );
        }
        let preprocessor = preprocessor_for("required_turn_fixture");
        let mut unsupported_tools = tools();
        unsupported_tools[0]["function"]["strict"] = json!(true);
        unsupported_tools[0]["function"]["parameters"]["additionalProperties"] = json!(false);
        unsupported_tools[0]["function"]["parameters"]["properties"]["location"]["maxLength"] =
            json!(10);
        let request = request(json!({"tools":unsupported_tools, "tool_choice":"required"}));
        request
            .validated_effective_tools()
            .expect("strict schema must pass request validation");
        let mut output = preprocessed_request();
        let error = preprocessor
            .apply_tool_choice_guided_decoding(&request, &mut output, false)
            .unwrap_err();
        assert_eq!(error.error_type(), ErrorType::InvalidArgument);
        assert!(
            error
                .to_string()
                .contains("the parser built no structural tag"),
            "{error}"
        );
        assert!(output.sampling_options.guided_decoding.is_none());
    }

    #[test]
    fn tool_call_parsing_requires_tools() {
        assert!(!OpenAIPreprocessor::tool_call_parsing_enabled(&request(
            json!({})
        )));
        assert!(!OpenAIPreprocessor::tool_call_parsing_enabled(&request(
            json!({"tool_choice": "required"})
        )));
    }

    #[test]
    fn tool_call_parsing_honors_each_tool_choice() {
        for (tool_choice, expected) in [
            (json!(null), true),
            (json!("none"), false),
            (json!("auto"), true),
            (json!("required"), true),
            (
                json!({"type": "function", "function": {"name": "get_weather"}}),
                true,
            ),
        ] {
            let mut extra = json!({"tools": tools()});
            if !tool_choice.is_null() {
                extra["tool_choice"] = tool_choice;
            }
            assert_eq!(
                OpenAIPreprocessor::tool_call_parsing_enabled(&request(extra)),
                expected,
            );
        }
    }

    #[test]
    fn effective_tools_borrows_top_level_tools_without_dynamic_declarations() {
        let request = request(json!({"tools": tools()}));
        let top_level = request.inner.tools.as_deref().unwrap();

        let effective = effective_tools(&request.inner).expect("top-level tools must validate");

        assert!(matches!(&effective, Cow::Borrowed(_)));
        assert!(std::ptr::eq(effective.as_ptr(), top_level.as_ptr()));
    }

    #[test]
    fn dynamic_system_tools_enable_parsing_and_honor_tool_choice_none() {
        for (tool_choice, expected) in [(None, true), (Some(json!("none")), false)] {
            let mut extra = json!({
                "messages": [
                    {
                        "role": "system",
                        "content": "",
                        "tools": [{"name": "lookup", "parameters": {"type": "object"}}]
                    },
                    {"role": "user", "content": "look it up"}
                ]
            });
            if let Some(tool_choice) = tool_choice {
                extra["tool_choice"] = tool_choice;
            }
            assert_eq!(
                OpenAIPreprocessor::tool_call_parsing_enabled(&request(extra)),
                expected,
            );
        }
    }

    #[test]
    fn effective_tools_preserve_order_and_normalize_wrapped_and_bare_shapes() {
        let request = request(json!({
            "tools": [{
                "type": "function",
                "function": {"name": "static_tool", "parameters": {"type": "object"}}
            }],
            "messages": [
                {"role": "user", "content": "start"},
                {
                    "role": "system",
                    "content": "",
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "wrapped_dynamic",
                            "parameters": {
                                "type": "object",
                                "properties": {"x": {"type": "integer"}},
                                "required": ["x"],
                                "additionalProperties": false
                            },
                            "strict": true
                        }
                    }]
                },
                {
                    "role": "system",
                    "content": "",
                    "tools": [{
                        "name": "bare_dynamic",
                        "description": "bare form",
                        "parameters": {"type": "object", "properties": {}},
                        "strict": false,
                        "vendor_hint": "kept only in the original message"
                    }]
                },
                {"role": "user", "content": "continue"}
            ]
        }));

        let normalized = effective_tools(&request.inner).expect("dynamic tools must normalize");
        assert!(matches!(&normalized, Cow::Owned(_)));
        assert_eq!(
            normalized
                .iter()
                .map(|tool| tool.function.name.as_str())
                .collect::<Vec<_>>(),
            ["static_tool", "wrapped_dynamic", "bare_dynamic"]
        );
        assert_eq!(normalized[1].function.strict, Some(true));
        assert_eq!(normalized[2].function.strict, Some(false));
        assert_eq!(
            normalized[2].function.description.as_deref(),
            Some("bare form")
        );
        let original = serde_json::to_value(&request.inner.messages).unwrap();
        assert_eq!(
            original[2]["tools"][0]["vendor_hint"], "kept only in the original message",
            "normalization must not rewrite dynamic message declarations"
        );
    }

    #[test]
    fn effective_tools_reject_invalid_dynamic_metadata() {
        for (field, value) in [
            ("strict", json!("yes")),
            ("parameters", json!([])),
            ("description", json!(7)),
        ] {
            let mut tool = json!({"name": "lookup"});
            tool[field] = value;
            let request = request(json!({
                "messages": [
                    {"role": "system", "content": "", "tools": [tool]},
                    {"role": "user", "content": "go"}
                ]
            }));
            let error = effective_tools(&request.inner).expect_err("invalid field must fail");
            assert!(error.to_string().contains(field), "{field}: {error}");
        }

        let request = request(json!({
            "messages": [
                {"role": "system", "content": "", "tools": [{"name": "bad name"}]},
                {"role": "user", "content": "go"}
            ]
        }));
        let error = effective_tools(&request.inner).expect_err("invalid name must fail");
        assert_eq!(error.error_type(), ErrorType::InvalidArgument);
        assert!(error.to_string().contains("has an invalid name"));
    }

    #[test]
    fn assistant_constraints_do_not_revoke_auto_tool_permission() {
        let constraints = [
            json!({"response_format": {"type": "json_object"}}),
            json!({
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "event",
                        "schema": {"type": "object"}
                    }
                }
            }),
            json!({"guided_json": {"type": "object"}}),
            json!({"guided_regex": "[a-z]+"}),
            json!({"guided_choice": ["a", "b"]}),
            json!({"guided_grammar": "root ::= 'a'"}),
        ];

        for constraint in constraints {
            let mut auto = json!({"tools": tools(), "tool_choice": "auto"});
            auto.as_object_mut()
                .unwrap()
                .extend(constraint.as_object().unwrap().clone());
            assert!(OpenAIPreprocessor::tool_call_parsing_enabled(&request(
                auto
            )));

            let mut required = json!({"tools": tools(), "tool_choice": "required"});
            required
                .as_object_mut()
                .unwrap()
                .extend(constraint.as_object().unwrap().clone());
            assert!(OpenAIPreprocessor::tool_call_parsing_enabled(&request(
                required
            )));
        }
    }

    #[test]
    fn text_response_format_does_not_disable_auto_tool_parsing() {
        assert!(OpenAIPreprocessor::tool_call_parsing_enabled(&request(
            json!({
                "tools": tools(),
                "tool_choice": "auto",
                "response_format": {"type": "text"}
            })
        )));
    }

    fn named(name: &str) -> ChatCompletionToolChoiceOption {
        ChatCompletionToolChoiceOption::Named(ChatCompletionNamedToolChoice {
            r#type: dynamo_protocols::types::ChatCompletionToolType::Function,
            function: FunctionName {
                name: name.to_string(),
            },
        })
    }

    fn spark_preprocessor(
        tool_parser: Option<&str>,
        reasoning_parser: Option<&str>,
    ) -> std::sync::Arc<OpenAIPreprocessor> {
        let mut mdc = dynamo_model_card::model_card::ModelDeploymentCard::load_from_disk(
            "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
            None,
        )
        .unwrap();
        mdc.runtime_config.tool_call_parser = tool_parser.map(str::to_owned);
        mdc.runtime_config.reasoning_parser = reasoning_parser.map(str::to_owned);
        OpenAIPreprocessor::new(mdc).unwrap()
    }

    #[tokio::test]
    async fn muse_spark_open_forced_requests_keep_native_atem() {
        let preprocessor = spark_preprocessor(Some("muse_spark_open"), Some("muse_spark_open"));
        for choice in [
            json!("required"),
            serde_json::to_value(named("get_weather")).unwrap(),
        ] {
            let request = request(json!({"tools": tools(), "tool_choice": choice}));
            let (mut common, _, reasoning) = preprocessor
                .preprocess_request(&request, None)
                .await
                .unwrap();
            assert_eq!(
                preprocessor
                    .apply_tool_choice_guided_decoding(&request, &mut common, reasoning.unified)
                    .unwrap(),
                GuidedToolConstraint::StructuralTag,
                "forced choices must install native ATEM guidance"
            );
            let guidance = common.sampling_options.guided_decoding.as_ref().unwrap();
            assert!(guidance.structural_tag.is_some());
            assert!(guidance.json.is_none());
        }
    }

    #[test]
    fn muse_spark_required_constraint_is_native() {
        let request = request(json!({"tools": tools(), "tool_choice": "required"}));
        for (tool_parser, reasoning_parser) in [
            (Some("muse_spark"), None),
            (None, Some("muse_spark")),
            (Some("muse_spark"), Some("muse_spark")),
        ] {
            assert_eq!(
                guided_tool_constraint(&request, tool_parser, reasoning_parser, false).unwrap(),
                GuidedToolConstraint::None,
                "Muse Spark required output must use the native ATEM parser",
            );
        }
    }

    #[test]
    fn muse_spark_named_constraint_is_native_including_zero_arg_tools() {
        for parameters in [
            json!({"type": "object", "properties": {"location": {"type": "string"}}}),
            json!({"type": "object", "properties": {}, "additionalProperties": false}),
        ] {
            let request = request(json!({
                "tools": [{"type": "function", "function": {
                    "name": "get_weather", "parameters": parameters
                }}],
                "tool_choice": {"type": "function", "function": {"name": "get_weather"}}
            }));
            assert_eq!(
                guided_tool_constraint(&request, Some("muse_spark"), None, false).unwrap(),
                GuidedToolConstraint::None,
            );
        }
    }

    #[tokio::test]
    async fn muse_spark_forced_choices_install_native_tool_grammars() {
        let preprocessor = spark_preprocessor(Some("muse_spark"), Some("muse_spark"));
        for choice in [
            json!("required"),
            serde_json::to_value(named("get_weather")).unwrap(),
        ] {
            for parallel in [Value::Null, json!(true), json!(false)] {
                let request = request(json!({
                    "tools": tools(), "tool_choice": choice, "parallel_tool_calls": parallel
                }));
                let (mut common, _, reasoning) = preprocessor
                    .preprocess_request(&request, None)
                    .await
                    .unwrap();
                let constraint = preprocessor
                    .apply_tool_choice_guided_decoding(&request, &mut common, reasoning.unified)
                    .unwrap();
                assert!(
                    common
                        .sampling_options
                        .guided_decoding
                        .as_ref()
                        .is_some_and(|gd| gd.json.is_none()
                            && gd.regex.is_none()
                            && gd.structural_tag.is_some()),
                    "Muse Spark must generate native ATEM with structural guidance: {:?}",
                    common.sampling_options.guided_decoding,
                );
                assert_eq!(constraint, GuidedToolConstraint::StructuralTag);
                assert_eq!(
                    request.inner.tool_choice.as_ref(),
                    Some(&serde_json::from_value(choice.clone()).unwrap())
                );
            }
        }
    }

    #[tokio::test]
    async fn muse_spark_bypass_preserves_invalid_tool_choice_errors() {
        let preprocessor = spark_preprocessor(Some("muse_spark"), None);
        for extra in [
            json!({"tool_choice": "required"}),
            json!({"tools": [], "tool_choice": "required"}),
            json!({"tools": tools(), "tool_choice": {"type": "function", "function": {"name": "missing"}}}),
        ] {
            let request = request(extra);
            assert!(guided_tool_constraint(&request, Some("muse_spark"), None, false).is_err());
            let (mut common, _, reasoning) = preprocessor
                .preprocess_request(&request, None)
                .await
                .unwrap();
            assert!(
                preprocessor
                    .apply_tool_choice_guided_decoding(&request, &mut common, reasoning.unified)
                    .is_err()
            );
        }
    }

    #[tokio::test]
    async fn muse_spark_bypass_preserves_assistant_json_schema() {
        let preprocessor = spark_preprocessor(Some("muse_spark"), None);
        let schema = json!({"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]});
        for choice in [json!("auto"), json!("none")] {
            let request = request(json!({
                "tools": tools(), "tool_choice": choice,
                "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}
            }));
            let (mut common, _, reasoning) = preprocessor
                .preprocess_request(&request, None)
                .await
                .unwrap();
            assert_eq!(
                preprocessor
                    .apply_tool_choice_guided_decoding(&request, &mut common, reasoning.unified)
                    .unwrap(),
                GuidedToolConstraint::None
            );
            assert_eq!(
                common
                    .sampling_options
                    .guided_decoding
                    .as_ref()
                    .and_then(|gd| gd.json.as_ref()),
                Some(&schema)
            );
        }
    }

    #[tokio::test]
    async fn other_parsers_keep_forced_tool_guidance() {
        for parser in [None, Some("hermes"), Some("muse_glimmer")] {
            let preprocessor = spark_preprocessor(parser, None);
            for choice in [
                json!("required"),
                serde_json::to_value(named("get_weather")).unwrap(),
            ] {
                let request = request(json!({"tools": tools(), "tool_choice": choice}));
                let (mut common, _, reasoning) = preprocessor
                    .preprocess_request(&request, None)
                    .await
                    .unwrap();
                let expected =
                    installed_json_constraint(request.inner.tool_choice.as_ref().unwrap());
                assert_eq!(
                    preprocessor
                        .apply_tool_choice_guided_decoding(&request, &mut common, reasoning.unified)
                        .unwrap(),
                    expected
                );
                assert!(
                    common
                        .sampling_options
                        .guided_decoding
                        .as_ref()
                        .and_then(|gd| gd.json.as_ref())
                        .is_some()
                );
                assert_eq!(
                    guided_tool_constraint(&request, parser, None, false).unwrap(),
                    expected
                );
            }
        }
    }

    #[test]
    fn muse_spark_named_prompt_exposes_only_selected_tool() {
        let template =
            serde_json::from_value(json!({"chat_template": "{{ tools | tojson }}"})).unwrap();
        let dynamo_renderer::PromptFormatter::OAI(formatter) =
            dynamo_renderer::PromptFormatter::from_parts(template, Default::default(), false)
                .unwrap();
        let mut request = request(json!({
            "tools": [
                {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}},
                {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}
            ],
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}}
        }));
        for parser in ["muse_spark", "hermes"] {
            let mut mdc = dynamo_model_card::model_card::ModelDeploymentCard::load_from_disk(
                "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
                None,
            )
            .unwrap();
            mdc.runtime_config.tool_call_parser = Some(parser.to_owned());
            let tokenizer = mdc.tokenizer().unwrap();
            let preprocessor =
                OpenAIPreprocessor::new_with_parts(mdc, formatter.clone(), tokenizer).unwrap();
            let prompt = preprocessor.apply_template(&request).unwrap().unwrap();
            let tools: Value = serde_json::from_str(prompt.as_str()).unwrap();
            assert_eq!(
                tools.as_array().unwrap().len(),
                if parser == "muse_spark" { 1 } else { 2 }
            );
            assert_eq!(tools[0]["function"]["name"], "get_weather");
            assert_eq!(request.inner.tool_choice, Some(named("get_weather")));
            request.inner.tool_choice = Some(ChatCompletionToolChoiceOption::Required);
            let prompt = preprocessor.apply_template(&request).unwrap().unwrap();
            assert!(
                prompt.as_str().contains("get_time"),
                "required must retain the whole registry"
            );
            request.inner.tool_choice = Some(named("get_weather"));
        }
        assert_eq!(
            request.inner.tools.as_ref().unwrap().len(),
            2,
            "prompt filtering must not mutate the request registry"
        );
    }

    #[test]
    fn muse_spark_named_responses_prompt_keeps_qualified_name_and_full_schema() {
        let response: dynamo_frontend_protocols::openai::responses::NvCreateResponse = serde_json::from_value(json!({
            "model": "test-model", "input": "Get the weather",
            "tools": [{"type": "namespace", "name": "weather", "defer_loading": true, "tools": [
                {"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}},
                {"type": "function", "name": "get_time", "parameters": {"type": "object", "properties": {}}}
            ]}],
            "tool_choice": {"type": "function", "name": "weather.get_weather"}
        })).unwrap();
        let mut request: NvCreateChatCompletionRequest = response.try_into().unwrap();
        request.normalize_responses_tools(true).unwrap();
        let template = serde_json::from_value(json!({"chat_template": "{% set deferred_render_mode = deferred_render_mode | default('tool_name_and_description') %}{{ tools | tojson }}"})).unwrap();
        let dynamo_renderer::PromptFormatter::OAI(formatter) =
            dynamo_renderer::PromptFormatter::from_parts(template, Default::default(), false)
                .unwrap();
        let mut mdc = dynamo_model_card::model_card::ModelDeploymentCard::load_from_disk(
            "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
            None,
        )
        .unwrap();
        mdc.runtime_config.tool_call_parser = Some("muse_spark".to_owned());
        let tokenizer = mdc.tokenizer().unwrap();
        let preprocessor = OpenAIPreprocessor::new_with_parts(mdc, formatter, tokenizer).unwrap();
        let prompt = preprocessor.apply_template(&request).unwrap().unwrap();
        let tools: Value = serde_json::from_str(prompt.as_str()).unwrap();
        assert_eq!(tools.as_array().unwrap().len(), 1);
        assert_eq!(tools[0]["function"]["name"], "weather.get_weather");
        assert_eq!(
            tools[0]["function"]["parameters"]["required"],
            json!(["location"])
        );
        assert_eq!(request.inner.tools.as_ref().unwrap().len(), 2);
    }

    #[test]
    fn muse_spark_named_chat_prompt_renders_deferred_function_eagerly() {
        let template =
            serde_json::from_value(json!({"chat_template": "{{ tools | tojson }}"})).unwrap();
        let dynamo_renderer::PromptFormatter::OAI(formatter) =
            dynamo_renderer::PromptFormatter::from_parts(template, Default::default(), false)
                .unwrap();
        let mut mdc = dynamo_model_card::model_card::ModelDeploymentCard::load_from_disk(
            "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
            None,
        )
        .unwrap();
        mdc.runtime_config.tool_call_parser = Some("muse_spark".to_owned());
        let tokenizer = mdc.tokenizer().unwrap();
        let preprocessor = OpenAIPreprocessor::new_with_parts(mdc, formatter, tokenizer).unwrap();
        for nested in [true, false] {
            let mut tool = json!({"type": "function", "function": {
                "name": "get_weather", "parameters": {"type": "object", "properties": {}}
            }});
            if nested {
                tool["function"]["defer_loading"] = json!(true);
            } else {
                tool["defer_loading"] = json!(true);
            }
            let mut request =
                request(json!({"tools": [tool], "tool_choice": named("get_weather")}));
            let prompt = preprocessor.apply_template(&request).unwrap().unwrap();
            let tools: Value = serde_json::from_str(prompt.as_str()).unwrap();
            assert!(tools[0].get("defer_loading").is_none());
            assert!(
                tools[0]["function"].get("defer_loading").is_none(),
                "a forced function renders eagerly, as on the Responses path"
            );
            request.inner.tool_choice = Some(ChatCompletionToolChoiceOption::Auto);
            let prompt = preprocessor.apply_template(&request).unwrap().unwrap();
            let tools: Value = serde_json::from_str(prompt.as_str()).unwrap();
            assert_eq!(tools[0]["function"]["defer_loading"], json!(true));
            assert_eq!(
                request.inner.tools.as_ref().unwrap()[0]
                    .function
                    .defer_loading,
                Some(true),
                "prompt filtering must not mutate the request registry"
            );
        }
    }

    #[test]
    fn muse_spark_named_deferred_chat_prompt_includes_parameter_schema() {
        let source =
            include_str!("../../protocols/tests/data/muse_spark_open_deferred_tools.jinja");
        let template = serde_json::from_value(json!({"chat_template": source})).unwrap();
        let dynamo_renderer::PromptFormatter::OAI(formatter) =
            dynamo_renderer::PromptFormatter::from_parts(template, Default::default(), false)
                .unwrap();
        for parser in ["muse_spark", "muse_spark_open"] {
            let mut mdc = dynamo_model_card::model_card::ModelDeploymentCard::load_from_disk(
                "../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct",
                None,
            )
            .unwrap();
            mdc.runtime_config.tool_call_parser = Some(parser.to_owned());
            let tokenizer = mdc.tokenizer().unwrap();
            let preprocessor =
                OpenAIPreprocessor::new_with_parts(mdc, formatter.clone(), tokenizer).unwrap();
            for nested in [false, true] {
                let mut tool = json!({"type": "function", "function": {
                    "name": "get_weather", "parameters": {"type": "object", "properties": {
                        "forecast_location": {"type": "string", "description": "City to look up"}
                    }, "required": ["forecast_location"]}
                }});
                if nested {
                    tool["function"]["defer_loading"] = json!(true);
                } else {
                    tool["defer_loading"] = json!(true);
                }
                let mut request =
                    request(json!({"tools": [tool], "tool_choice": named("get_weather")}));
                let named_prompt = preprocessor.apply_template(&request).unwrap().unwrap();
                assert!(named_prompt.as_str().contains("forecast_location"));
                assert!(named_prompt.as_str().contains("City to look up"));
                assert!(!named_prompt.as_str().contains("[deferred:"));
                request.inner.tool_choice = Some(ChatCompletionToolChoiceOption::Auto);
                let auto_prompt = preprocessor.apply_template(&request).unwrap().unwrap();
                assert!(auto_prompt.as_str().contains("[deferred:"));
                assert!(!auto_prompt.as_str().contains("forecast_location"));
                assert_eq!(
                    request.inner.tools.as_ref().unwrap()[0]
                        .function
                        .defer_loading,
                    Some(true)
                );
            }
        }
    }

    #[test]
    fn only_structural_tag_reports_a_structural_tag() {
        assert!(GuidedToolConstraint::StructuralTag.uses_structural_tag());
        assert!(!GuidedToolConstraint::None.uses_structural_tag());
        assert!(!GuidedToolConstraint::GuidedJsonRequired.uses_structural_tag());
        assert!(
            !GuidedToolConstraint::GuidedJsonNamed {
                tool_name: "get_weather".to_string(),
            }
            .uses_structural_tag()
        );
    }

    #[test]
    fn required_reports_the_array_shape() {
        assert_eq!(
            installed_json_constraint(&ChatCompletionToolChoiceOption::Required),
            GuidedToolConstraint::GuidedJsonRequired
        );
    }

    #[test]
    fn named_carries_the_tool_name_from_the_request() {
        assert_eq!(
            installed_json_constraint(&named("get_weather")),
            GuidedToolConstraint::GuidedJsonNamed {
                tool_name: "get_weather".to_string(),
            }
        );
    }

    #[test]
    fn named_closed_zero_arg_tool_keeps_the_named_parser_constraint() {
        let request = request(json!({
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_server_time",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": false
                    }
                }
            }],
            "tool_choice": {
                "type": "function",
                "function": {"name": "get_server_time"}
            }
        }));

        assert_eq!(
            guided_tool_constraint(&request, None, None, false).expect("constraint is valid"),
            GuidedToolConstraint::GuidedJsonNamed {
                tool_name: "get_server_time".to_string(),
            }
        );
    }

    #[test]
    fn unforced_choices_install_no_tool_constraint() {
        assert_eq!(
            installed_json_constraint(&ChatCompletionToolChoiceOption::Auto),
            GuidedToolConstraint::None
        );
        assert_eq!(
            installed_json_constraint(&ChatCompletionToolChoiceOption::None),
            GuidedToolConstraint::None
        );
    }

    #[test]
    fn native_format_forced_choices_install_no_compatibility_json_constraint() {
        let requests = [
            request(json!({
                "tools": tools(),
                "tool_choice": "required"
            })),
            request(json!({
                "tools": tools(),
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "get_weather"}
                }
            })),
        ];

        for request in &requests {
            for (tool_call_parser, reasoning_parser) in [
                (Some("kimi_k2"), None),
                (None, Some("kimi_k2")),
                (Some("kimi_k3"), None),
                (None, Some("kimi-k3")),
            ] {
                assert_eq!(
                    guided_tool_constraint(request, tool_call_parser, reasoning_parser, false,)
                        .expect("native-format choice is valid"),
                    GuidedToolConstraint::None,
                );
            }
        }
    }

    #[test]
    fn kimi_k3_required_without_tools_is_rejected_before_the_xtml_return() {
        for extra in [
            json!({"tool_choice": "required"}),
            json!({"tool_choice": "required", "tools": []}),
        ] {
            let request = request(extra);
            let result = guided_tool_constraint(&request, Some("kimi_k3"), None, false);
            assert!(
                result.is_err(),
                "Kimi K3 required must reject both missing and empty tools"
            );
        }
    }

    #[test]
    fn beam_forced_choices_install_the_harmony_wire_structural_tag_and_no_json_schema() {
        // Single tool, `required`, parallel calls allowed by default: the turn grammar the
        // parsers crate derives for the same tools (asserted there against the model
        // builder's own fixtures) is what the policy installs, and nothing else.
        let first = request(json!({"tools": tools(), "tool_choice": "required"}));
        let blueprint = beam_turn_structural_tag(
            effective_tools(&first.inner).unwrap().as_ref(),
            &ToolChoice::Required,
            None,
            None,
            None,
        )
        .expect("the parsers crate derives the Beam turn grammar");
        let preprocessor = preprocessor("beam", StructuralTagMode::Off);
        let mut common_request = preprocessed_request();

        let applied = preprocessor
            .apply_tool_choice_guided_decoding(&first, &mut common_request, false)
            .unwrap();

        assert_eq!(
            applied,
            GuidedToolConstraint::BeamTurnGrammar {
                frames_answer: false
            }
        );
        let guided = common_request
            .sampling_options
            .guided_decoding
            .as_ref()
            .expect("beam forced choice installs guided decoding");
        assert!(guided.json.is_none() && guided.regex.is_none());
        assert_eq!(
            guided.structural_tag.as_ref().expect("structural tag"),
            &blueprint
        );

        // A named choice among several tools forces that tool only; `required` offers each
        // tool, and `parallel_tool_calls: false` drops the repeated-call group.
        let mut tools = tools();
        tools.as_array_mut().unwrap().push(json!({
            "type": "function",
            "function": {"name": "get-time", "parameters": {"type": "object", "properties": {}}}
        }));
        for (tool_choice, expected, unexpected) in [
            (
                json!({"type": "function", "function": {"name": "get-time"}}),
                vec!["to=get-time<"],
                vec!["to=get_weather<"],
            ),
            (
                json!("required"),
                vec!["to=get_weather<", "to=get-time<"],
                vec![],
            ),
        ] {
            let forced = request(json!({
                "tools": tools,
                "tool_choice": tool_choice,
                "parallel_tool_calls": false
            }));
            let mut common_request = preprocessed_request();
            preprocessor
                .apply_tool_choice_guided_decoding(&forced, &mut common_request, false)
                .unwrap();
            let tag = common_request
                .sampling_options
                .guided_decoding
                .as_ref()
                .and_then(|guided| guided.structural_tag.as_ref())
                .expect("structural tag")
                .to_string();
            for needle in expected {
                assert!(tag.contains(needle), "{tag}");
            }
            for needle in unexpected {
                assert!(!tag.contains(needle), "{tag}");
            }
            assert!(
                !tag.contains(
                    r#""type":"star","content":{"type":"sequence","elements":[{"type":"or""#
                ),
                "{tag}"
            );
        }
    }

    fn installed_structural_tag(common_request: &PreprocessedRequest) -> Option<&Value> {
        common_request
            .sampling_options
            .guided_decoding
            .as_ref()
            .and_then(|guided| guided.structural_tag.as_ref())
    }

    #[test]
    fn beam_ignore_eos_skips_only_the_plain_chat_turn_grammar() {
        for mode in [StructuralTagMode::Off, StructuralTagMode::On] {
            let preprocessor = preprocessor("beam", mode);
            for extra in [
                json!({}),
                json!({"tools": tools(), "tool_choice": "none"}),
                json!({"tool_choice": "auto", "response_format": {"type": "text"}}),
            ] {
                for ignore_eos in [None, Some(false), Some(true)] {
                    let mut request = request(extra.clone());
                    request.common.ignore_eos = ignore_eos;
                    let mut common_request = preprocessed_request();
                    let applied = preprocessor
                        .apply_tool_choice_guided_decoding(&request, &mut common_request, false)
                        .unwrap();
                    let expected = if ignore_eos == Some(true) {
                        GuidedToolConstraint::None
                    } else {
                        GuidedToolConstraint::BeamTurnGrammar {
                            frames_answer: false,
                        }
                    };
                    assert_eq!(applied, expected, "{mode:?} {extra} {ignore_eos:?}");
                    assert_eq!(
                        installed_structural_tag(&common_request).is_some(),
                        ignore_eos != Some(true)
                    );
                    for (parsers, selected) in [
                        ((Some("beam"), None), expected.clone()),
                        ((Some("beam"), Some("beam")), expected.clone()),
                        ((None, Some("beam")), GuidedToolConstraint::None),
                    ] {
                        assert_eq!(
                            guided_tool_constraint(&request, parsers.0, parsers.1, false).unwrap(),
                            selected,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn beam_ignore_eos_preserves_tool_and_output_constraints() {
        let preprocessor = preprocessor_for("beam");
        for extra in [
            json!({"tools": tools()}),
            json!({"messages": [
                {"role": "system", "content": "", "tools": [{"name": "lookup", "parameters": {"type": "object"}}]},
                {"role": "user", "content": "hi"}
            ]}),
            json!({"response_format": {"type": "json_object"}}),
            json!({"response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "object"}}}}),
        ] {
            let mut request = request(extra.clone());
            let mut normal = preprocessed_request();
            let expected = preprocessor
                .apply_tool_choice_guided_decoding(&request, &mut normal, false)
                .unwrap();
            assert!(installed_structural_tag(&normal).is_some(), "{extra}");
            request.common.ignore_eos = Some(true);
            let mut ignored = preprocessed_request();
            let applied = preprocessor
                .apply_tool_choice_guided_decoding(&request, &mut ignored, false)
                .unwrap();
            assert_eq!(applied, expected, "{extra}");
            assert_eq!(
                installed_structural_tag(&ignored),
                installed_structural_tag(&normal),
                "{extra}"
            );
        }
    }

    #[test]
    fn beam_automatic_choice_installs_the_turn_grammar_and_keeps_the_parser_route() {
        let preprocessor = preprocessor("beam", StructuralTagMode::Off);
        let auto = request(json!({"tools": tools()}));
        let blueprint = beam_turn_structural_tag(
            effective_tools(&auto.inner).unwrap().as_ref(),
            &ToolChoice::Auto,
            None,
            None,
            None,
        )
        .expect("the parsers crate derives the Beam turn grammar");
        let mut common_request = preprocessed_request();

        let applied = preprocessor
            .apply_tool_choice_guided_decoding(&auto, &mut common_request, false)
            .unwrap();

        assert_eq!(
            applied,
            GuidedToolConstraint::BeamTurnGrammar {
                frames_answer: false
            }
        );
        let guided = common_request
            .sampling_options
            .guided_decoding
            .as_ref()
            .expect("automatic choice installs the turn grammar");
        assert!(guided.json.is_none() && guided.regex.is_none());
        assert_eq!(
            guided.structural_tag.as_ref().expect("structural tag"),
            &blueprint
        );

        // Plain chat and `tool_choice: none` hold the reasoning, then the answer.
        let answer_only = beam_turn_structural_tag(&[], &ToolChoice::Auto, None, None, None)
            .expect("plain chat is held to analysis then the answer");
        for extra in [json!({}), json!({"tools": tools(), "tool_choice": "none"})] {
            let mut common_request = preprocessed_request();
            preprocessor
                .apply_tool_choice_guided_decoding(&request(extra), &mut common_request, false)
                .unwrap();
            assert_eq!(
                installed_structural_tag(&common_request),
                Some(&answer_only)
            );
        }

        // An explicit guided-decoding field constrains the answer instead of the turn.
        let mut constrained = request(json!({"tools": tools()}));
        constrained.common.guided_regex = Some("[a-z]+".to_string());
        let mut common_request = preprocessed_request();
        let applied = preprocessor
            .apply_tool_choice_guided_decoding(&constrained, &mut common_request, false)
            .unwrap();
        assert_eq!(applied, GuidedToolConstraint::None);
        assert!(installed_structural_tag(&common_request).is_none());

        // Other parsers see no Beam grammar.
        let hermes = preprocessor_for("hermes");
        let mut common_request = preprocessed_request();
        hermes
            .apply_tool_choice_guided_decoding(
                &request(json!({"tools": tools()})),
                &mut common_request,
                false,
            )
            .unwrap();
        assert!(installed_structural_tag(&common_request).is_none());
    }

    #[test]
    fn beam_response_format_is_held_in_the_final_channel_behind_the_analysis() {
        let preprocessor = preprocessor("beam", StructuralTagMode::Off);
        let schema = json!({
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"]
        });
        let format = json!({
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": schema}
        });

        // Automatic choice: the calls stay available beside the framed answer, and the
        // bare JSON constraint `response_format` arrived as is replaced.
        let auto = request(json!({"tools": tools(), "response_format": format}));
        assert!(preprocessor.beam_frames_structured_response(&auto));
        assert!(!preprocessor.beam_output_is_bare_document(&auto));
        let blueprint = beam_turn_structural_tag(
            effective_tools(&auto.inner).unwrap().as_ref(),
            &ToolChoice::Auto,
            None,
            None,
            Some(&schema),
        )
        .expect("the parsers crate derives the framed answer");
        let mut common_request = preprocessed_request();
        common_request
            .sampling_options
            .guided_decoding
            .get_or_insert_default()
            .json = Some(schema.clone());
        let applied = preprocessor
            .apply_tool_choice_guided_decoding(&auto, &mut common_request, false)
            .unwrap();
        assert_eq!(
            applied,
            GuidedToolConstraint::BeamTurnGrammar {
                frames_answer: true
            }
        );
        let guided = common_request
            .sampling_options
            .guided_decoding
            .as_ref()
            .expect("the framed answer is a structural tag");
        assert!(guided.json.is_none() && guided.regex.is_none());
        assert_eq!(guided.structural_tag.as_ref().expect("tag"), &blueprint);
        let tag = blueprint.to_string();
        assert!(
            tag.contains("<|channel|>final<|message|>")
                && tag.contains(r#""type":"json_schema""#)
                && tag.contains(r#""ok""#)
                && tag.contains("to=get_weather<"),
            "{tag}"
        );

        // `json_object` is any object; `tool_choice: none` and no tools frame the
        // answer only.
        for extra in [
            json!({"response_format": {"type": "json_object"}}),
            json!({
                "tools": tools(),
                "tool_choice": "none",
                "response_format": {"type": "json_object"}
            }),
        ] {
            let answer_only = request(extra);
            let mut common_request = preprocessed_request();
            let applied = preprocessor
                .apply_tool_choice_guided_decoding(&answer_only, &mut common_request, false)
                .unwrap();
            assert_eq!(
                applied,
                GuidedToolConstraint::BeamTurnGrammar {
                    frames_answer: true
                }
            );
            let tag = installed_structural_tag(&common_request)
                .expect("framed answer")
                .to_string();
            assert!(
                tag.contains(r#""json_schema":{"type":"object"}"#)
                    && !tag.contains("to=get_weather<"),
                "{tag}"
            );
        }

        // A forced choice ignores `response_format` (it governs content, not calls) and
        // still generates native calls that end on a marker.
        let forced = request(json!({
            "tools": tools(),
            "tool_choice": "required",
            "response_format": {"type": "json_object"}
        }));
        assert!(!preprocessor.beam_frames_structured_response(&forced));
        assert!(!preprocessor.beam_output_is_bare_document(&forced));
        let mut common_request = preprocessed_request();
        let applied = preprocessor
            .apply_tool_choice_guided_decoding(&forced, &mut common_request, false)
            .unwrap();
        assert_eq!(
            applied,
            GuidedToolConstraint::BeamTurnGrammar {
                frames_answer: false
            }
        );
        let tag = installed_structural_tag(&common_request)
            .expect("forced calls")
            .to_string();
        assert!(
            !tag.contains("json_schema") && tag.contains("to=get_weather<"),
            "{tag}"
        );

        // Explicit guided decoding stays a bare constraint from the first token.
        let mut explicit = request(json!({
            "tools": tools(),
            "response_format": {"type": "json_object"}
        }));
        explicit.common.guided_json = Some(schema.clone());
        assert!(!preprocessor.beam_frames_structured_response(&explicit));
        assert!(preprocessor.beam_output_is_bare_document(&explicit));
        let mut common_request = preprocessed_request();
        let applied = preprocessor
            .apply_tool_choice_guided_decoding(&explicit, &mut common_request, false)
            .unwrap();
        assert_eq!(applied, GuidedToolConstraint::None);
        assert!(installed_structural_tag(&common_request).is_none());

        // Other parsers leave `response_format` to the engine.
        let hermes = preprocessor_for("hermes");
        assert!(!hermes.beam_frames_structured_response(&auto));
        let mut common_request = preprocessed_request();
        let applied = hermes
            .apply_tool_choice_guided_decoding(&auto, &mut common_request, false)
            .unwrap();
        assert_eq!(applied, GuidedToolConstraint::None);
        assert!(installed_structural_tag(&common_request).is_none());

        // A reconstructing frontend reports what preprocessing installed.
        for (request, parsers, expected) in [
            (
                &auto,
                (Some("beam"), None),
                GuidedToolConstraint::BeamTurnGrammar {
                    frames_answer: true,
                },
            ),
            (
                &forced,
                (Some("beam"), Some("beam")),
                GuidedToolConstraint::BeamTurnGrammar {
                    frames_answer: false,
                },
            ),
            (&explicit, (None, Some("beam")), GuidedToolConstraint::None),
            (&auto, (Some("hermes"), None), GuidedToolConstraint::None),
        ] {
            assert_eq!(
                guided_tool_constraint(request, parsers.0, parsers.1, false).unwrap(),
                expected,
                "{parsers:?}"
            );
        }
    }

    #[test]
    fn beam_route_declares_legacy_builtin_declarations_as_tools() {
        let weather = json!({"type": "function", "function": {
            "name": "weather", "parameters": {"type": "object", "properties": {}}}});
        let mut beam = request(json!({"tools": [weather.clone()]}));
        beam.chat_template_args = Some(std::collections::HashMap::from([(
            "builtin_tools".to_string(),
            json!([
                "weather",
                {"name": "bash", "parameters": {"type": "object", "properties": {
                    "cmd": {"type": "string"}}}},
                {"type": "function", "function": {"name": "weather"}},
                {"type": "function", "function": {"name": "python",
                    "parameters": {"type": "object", "properties": {}}}}
            ]),
        )]));

        // Names and already-declared objects add nothing; undeclared objects join `tools`
        // in OpenAI form, once each.
        assert_eq!(
            declare_legacy_builtin_tools_for_beam(&mut beam, Some("beam"), None),
            2
        );
        let names: Vec<&str> = beam
            .inner
            .tools
            .as_ref()
            .unwrap()
            .iter()
            .map(|tool| tool.function.name.as_str())
            .collect();
        assert_eq!(names, vec!["weather", "bash", "python"]);
        assert_eq!(
            declare_legacy_builtin_tools_for_beam(&mut beam, Some("beam"), None),
            0
        );

        // Other routes do not read `builtin_tools`.
        let mut hermes = request(json!({"tools": [weather]}));
        hermes.chat_template_args = beam.chat_template_args.clone();
        assert_eq!(
            declare_legacy_builtin_tools_for_beam(&mut hermes, Some("hermes"), None),
            0
        );
        assert_eq!(hermes.inner.tools.as_ref().unwrap().len(), 1);
    }

    /// With structural tags on (the default-on deployment shape), the open final
    /// channel still gets Beam's channel-aware grammar — only the answer — not the
    /// generic builder's fresh-turn grammar, which would make the model emit an analysis
    /// channel that a parser started in `Response` shows as content.
    #[test]
    fn beam_open_final_channel_keeps_only_the_answer_with_structural_tags_on() {
        let preprocessor = preprocessor("beam", StructuralTagMode::On);
        let open_answer = PromptReasoningPrefill {
            legacy: false,
            unified: false,
            unified_starting_state: None,
            prefix: None,
            reasoning_closed_by_prompt: None,
            response: true,
            beam_channel: Some(dynamo_parsers_v2::UnifiedParserStartingState::Response),
        };
        let auto = request(json!({"tools": tools()}));
        let blueprint = beam_turn_structural_tag(
            effective_tools(&auto.inner).unwrap().as_ref(),
            &ToolChoice::Auto,
            None,
            Some(dynamo_parsers_v2::UnifiedParserStartingState::Response),
            None,
        )
        .expect("the open answer derives a grammar");

        let mut common_request = preprocessed_request();
        let applied = preprocessor
            .apply_tool_choice_guided_decoding(&auto, &mut common_request, open_answer.clone())
            .unwrap();
        assert_eq!(
            applied,
            GuidedToolConstraint::BeamTurnGrammar {
                frames_answer: false
            }
        );
        let tag = installed_structural_tag(&common_request).expect("answer rest");
        assert_eq!(tag, &blueprint);
        let text = tag.to_string();
        assert!(
            !text.contains("<|channel|>analysis<|message|>") && !text.contains("to=get_weather"),
            "{text}"
        );

        // A fresh turn under the same configuration still gets the whole turn grammar.
        let mut common_request = preprocessed_request();
        let applied = preprocessor
            .apply_tool_choice_guided_decoding(&auto, &mut common_request, false)
            .unwrap();
        assert_eq!(
            applied,
            GuidedToolConstraint::BeamTurnGrammar {
                frames_answer: false
            }
        );
        let text = installed_structural_tag(&common_request)
            .expect("turn grammar")
            .to_string();
        assert!(
            text.contains("<|channel|>analysis<|message|>") && text.contains("to=get_weather"),
            "{text}"
        );

        let mut common_request = preprocessed_request();
        let error = preprocessor
            .apply_tool_choice_guided_decoding(
                &request(json!({"tools": tools(), "tool_choice": "required"})),
                &mut common_request,
                open_answer,
            )
            .expect_err("a forced call cannot be enforced inside the final answer");
        assert!(error.to_string().contains("cannot enforce"), "{error}");
        assert!(installed_structural_tag(&common_request).is_none());
    }

    #[test]
    fn beam_open_final_channel_holds_only_the_answer_and_forces_no_call() {
        let preprocessor = preprocessor("beam", StructuralTagMode::Off);
        let open_answer = PromptReasoningPrefill {
            legacy: false,
            unified: false,
            unified_starting_state: None,
            prefix: None,
            reasoning_closed_by_prompt: None,
            response: true,
            beam_channel: Some(dynamo_parsers_v2::UnifiedParserStartingState::Response),
        };

        let mut common_request = preprocessed_request();
        preprocessor
            .apply_tool_choice_guided_decoding(
                &request(json!({"tools": tools()})),
                &mut common_request,
                open_answer.clone(),
            )
            .unwrap();
        let tag = installed_structural_tag(&common_request).expect("answer rest");
        assert_eq!(tag["format"]["elements"][0]["type"], "any_text");
        assert!(!tag.to_string().contains("to=get_weather"));

        let mut common_request = preprocessed_request();
        let error = preprocessor
            .apply_tool_choice_guided_decoding(
                &request(json!({"tools": tools(), "tool_choice": "required"})),
                &mut common_request,
                open_answer,
            )
            .expect_err("a forced call cannot be enforced inside the final answer");
        assert!(error.to_string().contains("cannot enforce"), "{error}");
        assert!(installed_structural_tag(&common_request).is_none());
    }

    #[test]
    fn beam_rejects_missing_mandatory_tool_grammar() {
        let preprocessor = preprocessor("beam", StructuralTagMode::Off);
        let name = "search";
        let named = json!({"type": "function", "function": {"name": name}});
        for (strict, choice, required) in [
            (false, json!("auto"), false),
            (false, json!("none"), false),
            (false, json!("required"), false),
            (false, named, false),
            (true, json!("auto"), true),
            (true, json!("none"), false),
        ] {
            let request = request(json!({
                "tools": [{"type": "function", "function": {
                    "name": name, "strict": strict,
                    "parameters": {"type": "object", "properties": {
                        "query": {"type": "string", "pattern": "^a+$"}
                    }, "required": ["query"], "additionalProperties": false}
                }}],
                "tool_choice": choice,
            }));
            let mut output = preprocessed_request();
            let result =
                preprocessor.apply_tool_choice_guided_decoding(&request, &mut output, false);
            assert_eq!(
                result.is_err(),
                required,
                "strict={strict}, choice={choice}"
            );
            if let Err(error) = result {
                assert!(error.to_string().contains("cannot enforce"));
            }
        }
        for (choice, with_tools, required) in [
            ("auto", true, true),
            ("none", true, false),
            ("auto", false, false),
        ] {
            let request = request(json!({
                "tools": if with_tools { tools() } else { json!(null) },
                "tool_choice": choice,
                "parallel_tool_calls": false,
                "guided_json": {"type": "object"},
            }));
            let result = preprocessor.apply_tool_choice_guided_decoding(
                &request,
                &mut preprocessed_request(),
                false,
            );
            assert_eq!(
                result.is_err(),
                required,
                "parallel=false choice={choice} tools={with_tools}"
            );
            if let Err(error) = result {
                assert!(error.to_string().contains("cannot enforce"));
            }
        }
    }

    #[test]
    fn structural_tag_off_preserves_kimi_k2_required_native_tag() {
        let request = request(json!({
            "tools": tools(),
            "tool_choice": "required"
        }));
        let preprocessor = preprocessor("kimi_k2", StructuralTagMode::Off);
        let mut common_request = preprocessed_request();

        let applied = preprocessor
            .apply_tool_choice_guided_decoding(&request, &mut common_request, false)
            .unwrap();

        assert_eq!(applied, GuidedToolConstraint::StructuralTag);
        assert!(
            common_request
                .sampling_options
                .guided_decoding
                .as_ref()
                .and_then(|guided| guided.structural_tag.as_ref())
                .is_some()
        );
    }

    #[test]
    fn structural_tag_off_preserves_kimi_k3_named_native_tag() {
        let request = request(json!({
            "tools": tools(),
            "tool_choice": {
                "type": "function",
                "function": {"name": "get_weather"}
            }
        }));
        let preprocessor = preprocessor("kimi_k3", StructuralTagMode::Off);
        let mut common_request = preprocessed_request();

        let applied = preprocessor
            .apply_tool_choice_guided_decoding(&request, &mut common_request, false)
            .unwrap();

        assert_eq!(applied, GuidedToolConstraint::StructuralTag);
        assert!(
            common_request
                .sampling_options
                .guided_decoding
                .as_ref()
                .and_then(|guided| guided.structural_tag.as_ref())
                .is_some()
        );
    }

    #[test]
    fn split_parser_pairs_keep_their_forced_tool_guidance() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::split_parser_pairs_keep_their_forced_tool_guidance"
            ),
            &[(
                dynamo_runtime::config::environment_names::llm::DYN_PARSER_VERSION,
                "2",
            )],
        ) {
            return;
        }
        for (tool, reasoning, choice, expected) in [
            (
                None,
                "kimi_k25",
                json!("required"),
                GuidedToolConstraint::GuidedJsonRequired,
            ),
            (
                None,
                "kimi_k25",
                json!({"type": "function", "function": {"name": "get_weather"}}),
                GuidedToolConstraint::GuidedJsonNamed {
                    tool_name: "get_weather".into(),
                },
            ),
            (
                None,
                "kimi_k2",
                json!("required"),
                GuidedToolConstraint::None,
            ),
            (
                None,
                "kimi_k3",
                json!({"type": "function", "function": {"name": "get_weather"}}),
                GuidedToolConstraint::None,
            ),
            (
                Some("hermes"),
                "kimi_k25",
                json!("required"),
                GuidedToolConstraint::GuidedJsonRequired,
            ),
        ] {
            let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../llm/tests/data/sample-models/mock-llama-3.1-8b-instruct");
            let mut mdc = ModelDeploymentCard::load_from_disk(model_path, None).unwrap();
            mdc.runtime_config.tool_call_parser = tool.map(str::to_owned);
            mdc.runtime_config.reasoning_parser = Some(reasoning.into());
            let preprocessor = OpenAIPreprocessor::new(mdc).unwrap();
            let request = request(json!({"tools": tools(), "tool_choice": choice}));
            let mut output = preprocessed_request();
            assert_eq!(
                preprocessor
                    .apply_tool_choice_guided_decoding(&request, &mut output, false)
                    .unwrap(),
                expected,
                "{tool:?} {reasoning}",
            );
            assert_eq!(
                guided_tool_constraint(&request, tool, Some(reasoning), false).unwrap(),
                expected
            );
            let guided = output.sampling_options.guided_decoding.as_ref();
            assert!(
                guided
                    .and_then(|guided| guided.structural_tag.as_ref())
                    .is_none()
            );
            assert_eq!(
                guided.and_then(|guided| guided.json.as_ref()).is_some(),
                expected.installs_guided_json()
            );
        }
    }

    #[test]
    fn structural_tag_off_preserves_generic_forced_tool_fallback() {
        let request = request(json!({
            "tools": tools(),
            "tool_choice": "required"
        }));
        let preprocessor = preprocessor("hermes", StructuralTagMode::Off);
        let mut common_request = preprocessed_request();

        let applied = preprocessor
            .apply_tool_choice_guided_decoding(&request, &mut common_request, false)
            .unwrap();

        assert_eq!(applied, GuidedToolConstraint::GuidedJsonRequired);
        assert!(
            common_request
                .sampling_options
                .guided_decoding
                .as_ref()
                .and_then(|guided| guided.json.as_ref())
                .is_some()
        );
    }

    #[test]
    fn minimax_m3_native_tags_and_relaxed_schema_fallback() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::minimax_m3_native_tags_and_relaxed_schema_fallback"
            ),
            &[(
                dynamo_runtime::config::environment_names::llm::DYN_PARSER_VERSION,
                "2",
            )],
        ) {
            return;
        }
        let preprocessor = preprocessor("minimax_m3", StructuralTagMode::On);
        for strict in [None, Some(true), Some(false)] {
            for named in [false, true] {
                let mut definitions = tools();
                definitions[0]["function"]["parameters"]["additionalProperties"] = json!(false);
                definitions[0]["function"]["parameters"]["properties"]["location"]["enum"] =
                    json!(["Paris", "Tokyo"]);
                if let Some(strict) = strict {
                    definitions[0]["function"]["strict"] = json!(strict);
                }
                let choice = if named {
                    json!({"type": "function", "function": {"name": "get_weather"}})
                } else {
                    json!("required")
                };
                let request = request(json!({"tools": definitions, "tool_choice": choice}));
                let mut common = preprocessed_request();
                let constraint = preprocessor
                    .apply_tool_choice_guided_decoding(&request, &mut common, false)
                    .unwrap();
                let grammar = common.sampling_options.guided_decoding.unwrap();
                if strict == Some(false) {
                    assert_eq!(
                        constraint,
                        if named {
                            GuidedToolConstraint::GuidedJsonNamed {
                                tool_name: "get_weather".into(),
                            }
                        } else {
                            GuidedToolConstraint::GuidedJsonRequired
                        }
                    );
                    assert!(grammar.json.is_some());
                    assert!(grammar.structural_tag.is_none());
                } else {
                    assert_eq!(constraint, GuidedToolConstraint::StructuralTag);
                    assert!(
                        grammar
                            .structural_tag
                            .unwrap()
                            .to_string()
                            .contains("minimax_m3_xml")
                    );
                    assert!(grammar.json.is_none());
                }
            }
        }
    }

    #[test]
    fn kimi_k3_builder_error_uses_native_fallback() {
        let request = request(json!({
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "value": {
                                "type": "string",
                                "$id": "urn:example:scoped",
                                "$defs": {
                                    "allowed": {"type": "string", "enum": ["safe"]}
                                },
                                "allOf": [{"$ref": "#/$defs/allowed"}]
                            }
                        },
                        "required": ["value"]
                    }
                }
            }],
            "tool_choice": "auto"
        }));
        let preprocessor = preprocessor("kimi_k3", StructuralTagMode::On);
        let tools = convert_tools(request.inner.tools.as_deref().unwrap());
        let ctx = dynamo_parsers::tool_calling::ToolCallFormatBuildContext {
            tool_choice: &ToolChoice::Auto,
            tools: &tools,
            parallel_tool_calls: request.inner.parallel_tool_calls,
            schema_mode: preprocessor.runtime_config.structural_tag_schema,
            starts_in_reasoning: false,
        };
        // A scoped string reference cannot be safely rendered as raw XTML.
        // Verify an actual builder error, rather than a policy skip or Ok(None).
        let error = dynamo_parsers::tool_calling::StructuralTagBuilder::KimiK3
            .build_tool_call_format(&ctx)
            .expect_err("scoped string reference must reach the builder-error fallback");
        let message = format!("{error:#}");
        assert!(
            message.contains("value") && message.contains("string"),
            "{message}"
        );

        let mut common_request = preprocessed_request();
        let applied = preprocessor
            .apply_tool_choice_guided_decoding(&request, &mut common_request, false)
            .expect("builder errors must allow the request to continue without a structural tag");

        assert_eq!(applied, GuidedToolConstraint::None);
        assert!(common_request.sampling_options.guided_decoding.is_none());
    }

    #[test]
    fn kimi_k3_forced_choices_accept_dynamic_system_tools() {
        for tool_choice in [
            json!("required"),
            json!({"type": "function", "function": {"name": "lookup"}}),
        ] {
            let request = request(json!({
                "messages": [
                    {
                        "role": "system",
                        "content": "",
                        "tools": [{"name": "lookup", "parameters": {"type": "object"}}]
                    },
                    {"role": "user", "content": "go"}
                ],
                "tool_choice": tool_choice
            }));
            assert_eq!(
                guided_tool_constraint(&request, Some("kimi_k3"), None, false)
                    .expect("dynamic forced choice must validate"),
                GuidedToolConstraint::None,
                "K3 forced choices use native XTML rather than guided JSON"
            );
        }
    }

    fn mistral_preprocessor(llguidance_lark_grammar: bool) -> Arc<OpenAIPreprocessor> {
        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../llm/tests/data/sample-models/mock-mistral-tekken");
        let mut mdc = ModelDeploymentCard::load_from_disk(model_path, None).unwrap();
        mdc.model_type = dynamo_model_card::model_type::ModelType::Chat;
        mdc.runtime_config.tool_call_parser = Some("mistral".to_string());
        mdc.runtime_config.reasoning_parser = Some("mistral".to_string());
        if llguidance_lark_grammar {
            mdc.runtime_config
                .set_engine_specific(LLGUIDANCE_LARK_GRAMMAR_RUNTIME_KEY, true)
                .unwrap();
        }
        OpenAIPreprocessor::new(mdc).unwrap()
    }

    #[test]
    fn unified_mistral_forced_choices_install_the_native_grammar() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::unified_mistral_forced_choices_install_the_native_grammar"
            ),
            &[],
        ) {
            return;
        }
        let preprocessor = mistral_preprocessor(true);
        for (tool_choice, name) in [
            (json!("required"), "/.+/"),
            (
                json!({"type": "function", "function": {"name": "get_weather"}}),
                "\"get_weather\"",
            ),
        ] {
            let request = request(json!({"tools": tools(), "tool_choice": tool_choice}));
            let mut common_request = preprocessed_request();

            let applied = preprocessor
                .apply_tool_choice_guided_decoding(&request, &mut common_request, false)
                .unwrap();

            assert_eq!(applied, GuidedToolConstraint::None);
            let guided = common_request.sampling_options.guided_decoding.unwrap();
            assert!(guided.json.is_none());
            let grammar = guided.grammar.unwrap();
            assert!(
                grammar.starts_with("start: body\nbody: think? fcalls\n")
                    && grammar.contains(&format!("(<[9]> SAFE_WS? {name} <[32]>")),
                "{grammar}"
            );
            assert_eq!(common_request.extra_args.unwrap()["reasoning_ended"], true);
            assert_eq!(
                guided_tool_constraint(&request, Some("mistral"), Some("mistral"), false).unwrap(),
                GuidedToolConstraint::None
            );
        }

        // A backend without llguidance lark grammars gets no grammar and keeps
        // native parsing instead of the JSON schema the parser cannot read.
        let request = request(json!({"tools": tools(), "tool_choice": "required"}));
        let mut common_request = preprocessed_request();
        let applied = mistral_preprocessor(false)
            .apply_tool_choice_guided_decoding(&request, &mut common_request, false)
            .unwrap();
        assert_eq!(applied, GuidedToolConstraint::None);
        assert!(common_request.sampling_options.guided_decoding.is_none());
    }

    /// vLLM's Mistral tool parser constrains `auto` with the same grammar, so call arguments
    /// stay JSON objects.
    #[test]
    fn unified_mistral_auto_with_tools_installs_the_native_grammar() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::unified_mistral_auto_with_tools_installs_the_native_grammar"
            ),
            &[],
        ) {
            return;
        }
        let preprocessor = mistral_preprocessor(true);
        for extra in [
            json!({"tools": tools(), "tool_choice": "auto"}),
            json!({"tools": tools()}),
        ] {
            let request = request(extra);
            let mut common_request = preprocessed_request();

            let applied = preprocessor
                .apply_tool_choice_guided_decoding(&request, &mut common_request, false)
                .unwrap();

            assert_eq!(applied, GuidedToolConstraint::None);
            let guided = common_request.sampling_options.guided_decoding.unwrap();
            assert!(guided.json.is_none());
            let expected = preprocessor.mistral_tool_call_grammar.unwrap().render(
                CallMode::Auto,
                convert_tools(request.inner.tools.as_deref().unwrap()),
                true,
                None,
            );
            assert_eq!(guided.grammar.unwrap(), expected);
            assert_eq!(common_request.extra_args.unwrap()["reasoning_ended"], true);
        }
    }

    /// Requests without tools or a reply schema, `none` without one, and
    /// constraints the grammar does not carry get no grammar.
    #[test]
    fn unified_mistral_leaves_unconstrained_requests_alone() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::unified_mistral_leaves_unconstrained_requests_alone"
            ),
            &[],
        ) {
            return;
        }
        let preprocessor = mistral_preprocessor(true);
        for extra in [
            json!({}),
            json!({"tools": tools(), "tool_choice": "none"}),
            json!({"tools": tools(), "guided_regex": "[a-z]+"}),
            json!({
                "tools": tools(),
                "guided_json": {"type": "object"},
                "guided_whitespace_pattern": " "
            }),
        ] {
            let request = request(extra.clone());
            let mut common_request = preprocessed_request();
            preprocessor
                .apply_tool_choice_guided_decoding(&request, &mut common_request, false)
                .unwrap();
            assert!(
                common_request
                    .sampling_options
                    .guided_decoding
                    .and_then(|guided| guided.grammar)
                    .is_none(),
                "{extra}"
            );
            assert!(common_request.extra_args.is_none(), "{extra}");
        }

        let request = request(json!({"tools": tools(), "tool_choice": "auto"}));
        let mut common_request = preprocessed_request();
        mistral_preprocessor(false)
            .apply_tool_choice_guided_decoding(&request, &mut common_request, false)
            .unwrap();
        assert!(common_request.sampling_options.guided_decoding.is_none());
    }

    /// `guided_json` as preprocessing sets it from the request's reply schema.
    fn guided_json(
        schema: &Value,
    ) -> Option<dynamo_frontend_protocols::worker::GuidedDecodingOptions> {
        dynamo_frontend_protocols::worker::GuidedDecodingOptions::from_optional(
            Some(schema.clone()),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap()
    }

    /// A JSON schema for the reply joins the Mistral grammar, as vLLM's Mistral
    /// tool parser folds it, instead of reaching the backend as a separate `guided_json`.
    #[test]
    fn unified_mistral_folds_reply_schemas_into_the_grammar() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::unified_mistral_folds_reply_schemas_into_the_grammar"
            ),
            &[],
        ) {
            return;
        }
        let preprocessor = mistral_preprocessor(true);
        let grammar = preprocessor.mistral_tool_call_grammar.unwrap();
        let event = json!({"type": "object", "properties": {"name": {"type": "string"}}});
        let schema_format = json!({
            "type": "json_schema",
            "json_schema": {"name": "event", "schema": event}
        });
        let tool_definitions = convert_tools(
            request(json!({"tools": tools()}))
                .inner
                .tools
                .as_deref()
                .unwrap(),
        );
        for (extra, expected) in [
            (
                json!({"response_format": schema_format}),
                grammar.render_json(&event),
            ),
            (
                json!({"response_format": {"type": "json_object"}}),
                grammar.render_json(&ANY_OBJECT_OR_ARRAY),
            ),
            (
                json!({"tools": tools(), "guided_json": event.to_string()}),
                grammar.render(CallMode::Auto, tool_definitions.clone(), true, Some(&event)),
            ),
            (
                json!({"tools": tools(), "tool_choice": "required", "response_format": schema_format}),
                grammar.render(
                    CallMode::Required,
                    tool_definitions.clone(),
                    true,
                    Some(&event),
                ),
            ),
            (
                json!({
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "anything", "schema": {}}
                    }
                }),
                grammar.render_json(&json!({})),
            ),
        ] {
            let request = request(extra.clone());
            let mut common_request = preprocessed_request();
            common_request.sampling_options.guided_decoding = guided_json(&event);

            let applied = preprocessor
                .apply_tool_choice_guided_decoding(&request, &mut common_request, false)
                .unwrap();

            assert_eq!(applied, GuidedToolConstraint::None, "{extra}");
            let guided = common_request.sampling_options.guided_decoding.unwrap();
            assert!(guided.json.is_none(), "{extra}");
            assert_eq!(
                guided.grammar.as_deref(),
                Some(expected.as_str()),
                "{extra}"
            );
            assert_eq!(
                common_request.extra_args.unwrap()["reasoning_ended"],
                true,
                "{extra}"
            );
        }

        // A forced choice still rejects explicit guided decoding.
        let forced = request(json!({
            "tools": tools(),
            "tool_choice": "required",
            "guided_json": event
        }));
        let error = preprocessor
            .apply_tool_choice_guided_decoding(&forced, &mut preprocessed_request(), false)
            .unwrap_err();
        assert_eq!(error.error_type(), ErrorType::InvalidArgument);

        // A whitespace pattern keeps the forced call's grammar without a reply
        // schema.
        let forced = request(json!({
            "tools": tools(),
            "tool_choice": "required",
            "guided_whitespace_pattern": " "
        }));
        let mut common_request = preprocessed_request();
        preprocessor
            .apply_tool_choice_guided_decoding(&forced, &mut common_request, false)
            .unwrap();
        assert_eq!(
            common_request
                .sampling_options
                .guided_decoding
                .unwrap()
                .grammar,
            Some(grammar.render(CallMode::Required, tool_definitions, true, None))
        );

        // A backend without llguidance lark grammars keeps the reply schema as
        // `guided_json`.
        let auto = request(json!({"tools": tools(), "response_format": schema_format}));
        let mut common_request = preprocessed_request();
        common_request.sampling_options.guided_decoding = guided_json(&event);
        mistral_preprocessor(false)
            .apply_tool_choice_guided_decoding(&auto, &mut common_request, false)
            .unwrap();
        let guided = common_request.sampling_options.guided_decoding.unwrap();
        assert_eq!(guided.json, Some(event));
        assert!(guided.grammar.is_none());
    }

    /// `mistral` also names the v1 parsers, which keep the JSON-schema fallback.
    #[test]
    fn v1_mistral_forced_choices_keep_the_json_schema_fallback() {
        if crate::test_utils::run_isolated(
            concat!(
                module_path!(),
                "::v1_mistral_forced_choices_keep_the_json_schema_fallback"
            ),
            &[(env_llm::DYN_PARSER_VERSION, "1")],
        ) {
            return;
        }
        let preprocessor = mistral_preprocessor(true);
        let request = request(json!({"tools": tools(), "tool_choice": "required"}));
        let mut common_request = preprocessed_request();

        let applied = preprocessor
            .apply_tool_choice_guided_decoding(&request, &mut common_request, false)
            .unwrap();

        assert_eq!(applied, GuidedToolConstraint::GuidedJsonRequired);
        let guided = common_request.sampling_options.guided_decoding.unwrap();
        assert!(guided.json.is_some() && guided.grammar.is_none());
        assert!(common_request.extra_args.is_none());
        assert_eq!(
            guided_tool_constraint(&request, Some("mistral"), Some("mistral"), false).unwrap(),
            GuidedToolConstraint::GuidedJsonRequired
        );

        let auto = self::request(json!({"tools": tools(), "tool_choice": "auto"}));
        let mut common_request = preprocessed_request();
        preprocessor
            .apply_tool_choice_guided_decoding(&auto, &mut common_request, false)
            .unwrap();
        assert!(common_request.sampling_options.guided_decoding.is_none());
    }

    #[test]
    fn test_tool_choice_conversion_preserves_request_level_parser_policy() {
        use dynamo_frontend_protocols::anthropic::types::AnthropicCreateMessageRequest;

        for (label, tool_choice, parsing_enabled) in [
            ("auto", serde_json::json!({"type": "auto"}), true),
            ("any", serde_json::json!({"type": "any"}), true),
            (
                "named",
                serde_json::json!({"type": "tool", "name": "get_weather"}),
                true,
            ),
            ("none", serde_json::json!({"type": "none"}), false),
        ] {
            let req: AnthropicCreateMessageRequest = serde_json::from_value(serde_json::json!({
                "model": "test-model",
                "max_tokens": 100,
                "messages": [{"role": "user", "content": "Hi"}],
                "tools": [{
                    "name": "get_weather",
                    "description": "Get weather",
                    "input_schema": {"type": "object"}
                }],
                "tool_choice": tool_choice
            }))
            .unwrap();

            let chat_req: NvCreateChatCompletionRequest = req.try_into().unwrap();
            assert_eq!(
                chat_req.inner.tools.as_ref().map(Vec::len),
                Some(1),
                "{label} must preserve tools"
            );
            assert_eq!(
                crate::OpenAIPreprocessor::tool_call_parsing_enabled(&chat_req),
                parsing_enabled,
                "unexpected parser policy for Anthropic {label}"
            );

            match (label, chat_req.inner.tool_choice.as_ref()) {
                ("auto", Some(ChatCompletionToolChoiceOption::Auto))
                | ("any", Some(ChatCompletionToolChoiceOption::Required))
                | ("none", Some(ChatCompletionToolChoiceOption::None)) => {}
                ("named", Some(ChatCompletionToolChoiceOption::Named(named))) => {
                    assert_eq!(named.function.name, "get_weather");
                }
                (_, actual) => panic!("unexpected converted tool choice for {label}: {actual:?}"),
            }
        }
    }
}
