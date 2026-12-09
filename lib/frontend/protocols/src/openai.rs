// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use anyhow::Result;
use dynamo_parsers::tool_calling::ToolDefinition;
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

use crate::nvext::NvExt;
use crate::openai::common_ext::CommonExtProvider;
use crate::types::TokenIdType;
use crate::{
    ContentProvider,
    worker::{self, OutputOptionsProvider, SamplingOptionsProvider, StopConditionsProvider},
};

pub mod audios;
pub mod batches;
pub mod chat_completions;
pub mod classify;
pub mod common_ext;
pub mod completions;
pub mod delta_common;
pub mod embeddings;
pub mod images;
#[cfg(test)]
mod media_fixtures;
#[cfg(test)]
mod media_schemas;
pub mod models;
pub mod pooling;
mod renderer;
pub mod rerank;
pub mod responses;
pub mod stream_aggregator;
pub(crate) mod strict_schema;
pub mod tools;
pub mod transcriptions;
pub mod validate;
pub mod videos;

use validate::{
    BEST_OF_RANGE, FREQUENCY_PENALTY_RANGE, MAX_STOP_SEQUENCES, MIN_P_RANGE, N_RANGE,
    PRESENCE_PENALTY_RANGE, TEMPERATURE_RANGE, validate_range, validate_top_p,
};

/// Key under `extra_args` where media handlers nest a request's captured
/// top-level passthrough before dispatching it to a worker.
pub const MEDIA_PASSTHROUGH_KEY: &str = "media_passthrough";

/// Move a media request's captured top-level unknowns under an explicit
/// `extra_args["media_passthrough"]` entry. Handlers call this before
/// dispatch so the worker boundary carries one nested, namespaced field
/// instead of loose top-level unknowns.
pub(crate) fn nest_media_passthrough(
    passthrough: &mut serde_json::Map<String, serde_json::Value>,
    extra_args: &mut Option<serde_json::Map<String, serde_json::Value>>,
) {
    if passthrough.is_empty() {
        return;
    }
    let nested = std::mem::take(passthrough);
    extra_args.get_or_insert_with(serde_json::Map::new).insert(
        MEDIA_PASSTHROUGH_KEY.to_string(),
        serde_json::Value::Object(nested),
    );
}

/// Delivery mode of generated media: a URL to the file, or the bytes as
/// base64 text.
///
/// The set has two values. A request with an unknown value fails to parse.
#[derive(ToSchema, Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MediaDelivery {
    /// The response carries a URL to the media file.
    Url,
    /// The response carries the media bytes as base64 text.
    B64Json,
}

/// Side from which prompt tokens are truncated.
#[derive(ToSchema, Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PromptTruncationSide {
    Left,
    Right,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct AnnotatedDelta<R> {
    pub delta: R,
    pub id: Option<String>,
    pub event: Option<String>,
    pub comment: Option<String>,
}

pub(crate) trait OpenAISamplingOptionsProvider {
    fn get_temperature(&self) -> Option<f32>;

    fn get_top_p(&self) -> Option<f32>;

    fn get_frequency_penalty(&self) -> Option<f32>;

    fn get_presence_penalty(&self) -> Option<f32>;

    fn get_seed(&self) -> Option<i64>;

    fn get_n(&self) -> Option<u8>;

    fn get_best_of(&self) -> Option<u8>;

    fn get_logit_bias(&self) -> Option<std::collections::HashMap<u32, f32>> {
        None
    }

    fn nvext(&self) -> Option<&NvExt>;
}

pub(crate) trait OpenAIStopConditionsProvider {
    fn get_max_tokens(&self) -> Option<u32>;

    fn get_min_tokens(&self) -> Option<u32>;

    fn get_stop(&self) -> Option<Vec<String>>;

    fn get_stop_token_ids(&self) -> Option<Vec<TokenIdType>> {
        None
    }

    fn nvext(&self) -> Option<&NvExt>;

    /// Get ignore_eos from CommonExt if the type supports it.
    /// Default returns None for types without CommonExt support.
    fn get_common_ignore_eos(&self) -> Option<bool> {
        None
    }

    /// Get the effective ignore_eos value from CommonExt.
    fn get_ignore_eos(&self) -> Option<bool> {
        self.get_common_ignore_eos()
    }

    /// Get max_thinking_tokens from nvext
    /// NOTE: This is a legacy passthrough; prefer root-level `thinking_token_budget`.
    fn get_max_thinking_tokens(&self) -> Option<u32> {
        self.nvext().and_then(|nv| nv.max_thinking_tokens)
    }

    fn get_thinking_token_budget(&self) -> Option<u32> {
        None
    }
}

pub(crate) trait OpenAIOutputOptionsProvider {
    fn get_logprobs(&self) -> Option<u32>;

    fn get_prompt_logprobs(&self) -> Option<u32>;

    fn get_skip_special_tokens(&self) -> Option<bool>;

    fn get_formatted_prompt(&self) -> Option<bool>;

    fn get_return_tokens_as_token_ids(&self) -> Option<bool> {
        None
    }

    fn get_no_stop_trim(&self) -> Option<bool> {
        None
    }
}

impl<T: OpenAISamplingOptionsProvider + CommonExtProvider> SamplingOptionsProvider for T {
    fn extract_sampling_options(&self) -> Result<worker::SamplingOptions> {
        // let result = self.validate();
        // if let Err(e) = result {
        //     return Err(format!("Error validating sampling options: {}", e));
        // }

        let mut temperature = validate_range(self.get_temperature(), &TEMPERATURE_RANGE)
            .map_err(|e| anyhow::anyhow!("Error validating temperature: {}", e))?;
        // `top_p` must be in (MIN_TOP_P_EXCLUSIVE, MAX_TOP_P].
        let mut top_p: Option<f32> = self.get_top_p();
        validate_top_p(top_p).map_err(|e| anyhow::anyhow!("Error validating top_p: {}", e))?;
        let frequency_penalty =
            validate_range(self.get_frequency_penalty(), &FREQUENCY_PENALTY_RANGE)
                .map_err(|e| anyhow::anyhow!("Error validating frequency_penalty: {}", e))?;
        let presence_penalty = validate_range(self.get_presence_penalty(), &PRESENCE_PENALTY_RANGE)
            .map_err(|e| anyhow::anyhow!("Error validating presence_penalty: {}", e))?;
        // Canonicalize the public disabled sentinels before backend dispatch.
        // Backend adapters translate -1 when their native API uses a different value.
        let top_k = CommonExtProvider::get_top_k(self).map(|k| if k == 0 { -1 } else { k });
        let repetition_penalty = CommonExtProvider::get_repetition_penalty(self);
        let include_stop_str_in_output = CommonExtProvider::get_include_stop_str_in_output(self);
        let seed = self.get_seed();
        let n = validate_range(self.get_n(), &N_RANGE)
            .map_err(|e| anyhow::anyhow!("Error validating n: {}", e))?;
        let best_of = validate_range(self.get_best_of(), &BEST_OF_RANGE)
            .map_err(|e| anyhow::anyhow!("Error validating best_of: {}", e))?;

        let min_p = validate_range(CommonExtProvider::get_min_p(self), &MIN_P_RANGE)
            .map_err(|e| anyhow::anyhow!("Error validating min_p: {}", e))?;

        let logit_bias = self.get_logit_bias();

        if let Some(nvext) = self.nvext() {
            let greedy = nvext.greed_sampling.unwrap_or(false);
            if greedy {
                top_p = None;
                temperature = Some(0.0);
            }
        }

        let guided_decoding_backend = self.get_guided_decoding_backend();
        let guided_json = self.get_guided_json();
        let guided_regex = self.get_guided_regex();
        let guided_grammar = self.get_guided_grammar();
        let guided_choice = self.get_guided_choice();
        let guided_whitespace_pattern = self.get_guided_whitespace_pattern();
        let guided_decoding = worker::GuidedDecodingOptions::from_optional(
            guided_json,
            guided_regex,
            guided_choice,
            guided_grammar,
            guided_decoding_backend,
            guided_whitespace_pattern,
            None,
        )?;
        Ok(worker::SamplingOptions {
            n,
            best_of,
            frequency_penalty,
            presence_penalty,
            repetition_penalty,
            temperature,
            top_p,
            top_k,
            min_p,
            seed,
            use_beam_search: None,
            length_penalty: None,
            logit_bias,
            guided_decoding,
            include_stop_str_in_output,
            watermarking: self.common_ext().and_then(|ext| ext.watermarking),
        })
    }
}

impl<T: OpenAIStopConditionsProvider> StopConditionsProvider for T {
    fn extract_stop_conditions(&self) -> Result<worker::StopConditions> {
        let max_tokens = self.get_max_tokens();
        let min_tokens = self.get_min_tokens();
        let stop = self.get_stop();
        let stop_token_ids = self.get_stop_token_ids();
        let max_thinking_tokens = self
            .get_thinking_token_budget()
            .or_else(|| self.get_max_thinking_tokens());

        if let Some(stop) = &stop
            && stop.len() > MAX_STOP_SEQUENCES
        {
            return Err(worker::invalid_argument_error(format!(
                "Maximum of {} stop sequences allowed, got {}",
                MAX_STOP_SEQUENCES,
                stop.len()
            )));
        }
        if let Some(stop_token_ids) = &stop_token_ids {
            validate::validate_stop_token_id_count(stop_token_ids)?;
        }

        // Use the trait method to get ignore_eos, which handles precedence
        let ignore_eos = self.get_ignore_eos();

        Ok(worker::StopConditions {
            max_tokens,
            min_tokens,
            stop,
            stop_token_ids,
            stop_token_ids_visible: None,
            stop_token_ids_hidden: None,
            ignore_eos,
            max_thinking_tokens,
        })
    }
}

impl<T: OpenAIOutputOptionsProvider> OutputOptionsProvider for T {
    fn extract_output_options(&self) -> Result<worker::OutputOptions> {
        let logprobs = self.get_logprobs();
        let prompt_logprobs = self.get_prompt_logprobs();
        let skip_special_tokens = self.get_skip_special_tokens();
        let formatted_prompt = self.get_formatted_prompt();
        let return_tokens_as_token_ids = self.get_return_tokens_as_token_ids();

        Ok(worker::OutputOptions {
            retain_model_stop_token_text: None,
            logprobs,
            prompt_logprobs,
            skip_special_tokens,
            formatted_prompt,
            return_tokens_as_token_ids,
            no_stop_trim: self.get_no_stop_trim(),
            // Not an OpenAI sampling parameter: the preprocessor sets it from
            // the request's `return_token_ids`, once it knows whether the
            // prompt it rendered is the one the engine will receive.
            return_prompt_token_ids: None,
        })
    }
}

/// Converts a token string to its UTF-8 byte representation for OpenAI logprobs responses.
/// Returns `None` for empty tokens (unknown/unresolved tokens from the backend).
pub fn token_to_utf8_bytes(token: &str) -> Option<Vec<u8>> {
    if token.is_empty() {
        None
    } else {
        Some(token.as_bytes().to_vec())
    }
}

/// Converts a list of internal backend `TopLogprob` entries into the OpenAI-compatible
/// `TopLogprobs` format. Ensures the selected token is present in the list.
pub fn convert_backend_top_logprobs(
    top_lps: &[worker::llm_backend::TopLogprob],
    selected_token: &str,
    selected_token_id: TokenIdType,
    selected_logprob: f32,
    return_tokens_as_token_ids: bool,
) -> Vec<dynamo_protocols::types::TopLogprobs> {
    let mut found_selected = false;
    let mut result: Vec<dynamo_protocols::types::TopLogprobs> = top_lps
        .iter()
        .map(|top_lp| {
            let tok = if return_tokens_as_token_ids {
                format!("token_id:{}", top_lp.token_id)
            } else {
                top_lp.token.clone().unwrap_or_default()
            };
            found_selected = found_selected || top_lp.token_id == selected_token_id;
            let bytes = if return_tokens_as_token_ids {
                token_to_utf8_bytes(&tok)
            } else {
                top_lp.bytes.clone().or_else(|| token_to_utf8_bytes(&tok))
            };
            dynamo_protocols::types::TopLogprobs {
                token_id: None,
                token: tok,
                logprob: top_lp.logprob as f32,
                bytes,
            }
        })
        .collect();

    if !found_selected {
        let token = if return_tokens_as_token_ids {
            format!("token_id:{}", selected_token_id)
        } else {
            selected_token.to_string()
        };
        result.push(dynamo_protocols::types::TopLogprobs {
            token_id: None,
            bytes: token_to_utf8_bytes(&token),
            token,
            logprob: selected_logprob,
        });
    }
    result
}

pub trait DeltaGeneratorExt<ResponseType: Send + 'static + std::fmt::Debug>:
    Send + 'static
{
    fn choice_from_postprocessor(
        &mut self,
        response: worker::llm_backend::BackendOutput,
    ) -> Result<ResponseType>;

    /// Gets the current prompt token count (Input Sequence Length).
    fn get_isl(&self) -> Option<u32>;

    /// Creates a final usage-only chunk for OpenAI compliance.
    fn create_usage_chunk(&self) -> ResponseType;

    /// Check if usage tracking is enabled.
    fn is_usage_enabled(&self) -> bool;

    /// Check if continuous usage tracking is enabled.
    fn is_continuous_usage_enabled(&self) -> bool;

    /// Get the current usage statistics with properly calculated total_tokens.
    fn get_usage(&self) -> dynamo_protocols::types::CompletionUsage;

    /// Returns the request tracker if available, for accessing worker timing metrics.
    /// Implementors that own request timing data must override this method.
    fn tracker(&self) -> Option<std::sync::Arc<crate::request_state::tracker::RequestTracker>> {
        None
    }
}

/// The tool-output grammar installed for one request.
///
/// Batch and streaming consumers carry this decision forward instead of deriving it
/// again from `tool_choice`, which cannot distinguish JSON guidance from a native
/// structural tag or a family-specific prompt constraint.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuidedToolConstraint {
    /// No tool-choice generation constraint was installed.
    #[default]
    None,
    /// Generation was pinned to the model family's native tool-call markup.
    StructuralTag,
    /// The model emits only the named tool's argument object.
    GuidedJsonNamed { tool_name: String },
    /// The model emits one call object or an array of `{name, parameters}` objects.
    GuidedJsonRequired,
    /// The parsers crate's Beam turn grammar holds the whole turn on the model's own
    /// wire: a non-empty analysis, then native calls whose arguments keep their schema
    /// types, or the answer. Parsing stays native, framing every held tool's typed
    /// arguments the way the grammar wrote them. `frames_answer`: the request's
    /// `response_format` document is held inside the final channel behind the analysis
    /// instead of being installed as a bare JSON constraint from the first token.
    BeamTurnGrammar { frames_answer: bool },
}

impl GuidedToolConstraint {
    pub fn installs_guided_json(&self) -> bool {
        matches!(
            self,
            Self::GuidedJsonNamed { .. } | Self::GuidedJsonRequired
        )
    }

    pub fn uses_structural_tag(&self) -> bool {
        matches!(self, Self::StructuralTag)
    }

    /// The request's `response_format` is produced inside the model's answer channel
    /// behind its reasoning, so the output is a native turn and not a bare document.
    pub fn frames_structured_answer(&self) -> bool {
        matches!(
            self,
            Self::StructuralTag
                | Self::BeamTurnGrammar {
                    frames_answer: true
                }
        )
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParsingOptions {
    /// Request mode retained so stream and batch use the same native-family eligibility.
    #[serde(default)]
    pub tool_choice: Option<dynamo_protocols::types::ChatCompletionToolChoiceOption>,
    pub tool_call_parser: Option<String>,

    pub reasoning_parser: Option<String>,

    /// Frontend-only Responses output policy of the selected deployment.
    #[serde(skip)]
    pub responses_emit_raw_reasoning: bool,

    /// A disabled thinking request must not regain a reasoning channel during raw batch recovery.
    #[serde(default)]
    pub reasoning_disabled: bool,

    /// JSON response formatting is a content contract, separate from guided tool JSON.
    #[serde(default)]
    pub structured_response: bool,

    /// The request constrains the answer to one JSON document: a JSON
    /// `response_format` or a top-level `guided_json`.
    #[serde(default)]
    pub json_answer: bool,

    #[serde(default)]
    pub default_thinking_mode: Option<String>,

    /// Final request policy for tool output. Some model parsers (currently
    /// Harmony) must still run during non-streaming aggregation to remove
    /// model-internal channel markup even when the request forbids tool calls.
    /// In that case the parser is retained for content decoding and this flag
    /// suppresses any structured calls it discovers.
    #[serde(default)]
    pub suppress_tool_calls: bool,

    /// Exact tool-output grammar installed while preprocessing this request.
    #[serde(default)]
    pub guided_tool_constraint: GuidedToolConstraint,

    /// The request's `parallel_tool_calls`. When `Some(false)`, the aggregator
    /// caps each choice to a single tool call as a post-parse fallback for
    /// tool_choice modes / engines where generation-time enforcement does not
    /// fire. `None` / `Some(true)` leave the tool calls untouched.
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,

    /// Non-streaming only: when the aggregated message has no non-reasoning
    /// `content`, move the parsed `reasoning_content` into `content` instead of
    /// returning empty content. Set by the chat and Anthropic HTTP handlers for
    /// any request carrying `force_nonempty_content=true` — the caller asked for
    /// non-empty content, so a reasoning-only turn must surface the reasoning as
    /// content. Not keyed on the model or its parser. When content was
    /// generated, reasoning stays in `reasoning_content`.
    #[serde(default)]
    pub move_reasoning_to_content_when_empty: bool,

    /// The worker's structural-tag policy. Carried through so the HTTP-layer
    /// tool-call-gate reconstruction consults the same configuration as the
    /// request preprocessor. Presence enables operator-controlled tags.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structural_tag: Option<dynamo_model_card_types::structural_tag::StructuralTagConfig>,

    #[serde(
        default = "dynamo_model_card_types::structural_tag::default_exclude_tools_when_tool_choice_none"
    )]
    pub exclude_tools_when_tool_choice_none: bool,

    /// Whether the worker's backend defers structured-output grammars until after
    /// reasoning (for example, vLLM's engine reasoning gate or SGLang's per-request
    /// reasoning gate), so the preprocessor does not wrap standalone `response_format`
    /// in a reasoning-aware structural tag.
    #[serde(default)]
    pub backend_defers_structured_output_reasoning: bool,

    /// The request's declared tool schemas. Threaded through so batch-path
    /// argument parsing (`unified_parser::parse_complete`) can type-coerce
    /// arguments against the same schema the streaming path already uses via
    /// `apply_stream_with_constraint`'s `tool_definitions`. Empty for requests
    /// that declare no tools, matching prior (correct) behavior for those.
    /// `ToolDefinition` does not implement `Serialize`/`Deserialize`, and this
    /// field is always populated fresh from the live request rather than
    /// round-tripped, so it is skipped rather than wired into the wire format.
    #[serde(skip)]
    pub tools: Vec<ToolDefinition>,

    /// The chat engine is a Python chat processor that already split reasoning
    /// and tool calls from the generated text. Non-streaming aggregation keeps
    /// its content and structured calls instead of parsing the text again.
    #[serde(default)]
    pub output_parsed_by_chat_processor: bool,
}

impl Default for ParsingOptions {
    fn default() -> Self {
        Self::new(None, None)
    }
}

impl ParsingOptions {
    pub fn new(tool_call_parser: Option<String>, reasoning_parser: Option<String>) -> Self {
        Self {
            tool_call_parser,
            reasoning_parser,
            responses_emit_raw_reasoning: false,
            reasoning_disabled: false,
            structured_response: false,
            json_answer: false,
            default_thinking_mode: None,
            tool_choice: None,
            suppress_tool_calls: false,
            guided_tool_constraint: GuidedToolConstraint::None,
            parallel_tool_calls: None,
            move_reasoning_to_content_when_empty: false,
            structural_tag: None,
            exclude_tools_when_tool_choice_none:
                dynamo_model_card_types::structural_tag::default_exclude_tools_when_tool_choice_none(
                ),
            backend_defers_structured_output_reasoning: false,
            tools: Vec::new(),
            output_parsed_by_chat_processor: false,
        }
    }

    pub fn responses_preserve_bare_tool_spelling(&self) -> bool {
        use chat_completions::unified_parser::selected_family;
        use dynamo_model_card_types::parser_family::KIMI_K3_UNIFIED_FAMILY;

        let tool_parser = self.tool_call_parser.as_deref();
        selected_family(tool_parser, self.reasoning_parser.as_deref())
            == Some(KIMI_K3_UNIFIED_FAMILY)
            || matches!(tool_parser, Some("kimi_k3" | "kimi-k3"))
    }

    pub fn with_guided_tool_constraint(mut self, constraint: GuidedToolConstraint) -> Self {
        self.guided_tool_constraint = constraint;
        self
    }

    /// Thread the request's declared tool schemas through for batch-path
    /// argument type coercion. See the `tools` field doc comment.
    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    /// Enforce request-level tool-call permission while preserving independent
    /// reasoning parsing and any parser needed for whole-response decoding.
    /// `tool_call_parser` originates in model configuration, so HTTP handlers
    /// must narrow it to requests that actually permit tool calls. Whole-response
    /// decoders are retained because they also remove internal channel markup from
    /// ordinary content; `suppress_tool_calls` remains the output policy boundary.
    pub fn with_tool_call_parsing_enabled(mut self, enabled: bool) -> Self {
        if !enabled {
            self.suppress_tool_calls = true;
            let whole_response_decoder = matches!(
                self.tool_call_parser.as_deref(),
                Some("harmony" | "kimi_k3" | "kimi-k3")
            )
                || chat_completions::unified_parser::selected_content_decoder_family(
                    self.tool_call_parser.as_deref(),
                    self.reasoning_parser.as_deref(),
                )
                .is_some();
            // Removing an incompatible tool parser must not manufacture a reasoning-only V2 route.
            // TODO: Separate pair identity from legacy decoder activation: with suppressed calls,
            // hermes + qwen3 must retain literal tool-call text in batch as streaming does.
            let reasoning_would_select_v2 =
                chat_completions::unified_parser::selected_content_decoder_family(
                    None,
                    self.reasoning_parser.as_deref(),
                )
                .is_some();
            if !whole_response_decoder && !reasoning_would_select_v2 {
                self.tool_call_parser = None;
            }
            // The Beam turn grammar shaped the whole turn (answer included), and a
            // reasoning-aware structural tag for `response_format` owns the structured
            // answer even when tool calls are disabled. Neither installs tool JSON.
            let preserves_turn_grammar = matches!(
                self.guided_tool_constraint,
                GuidedToolConstraint::BeamTurnGrammar { .. }
            ) || (self.structured_response
                && self.guided_tool_constraint.frames_structured_answer());
            if !preserves_turn_grammar {
                self.guided_tool_constraint = GuidedToolConstraint::None;
            }
        }
        self
    }

    /// Set the request's `parallel_tool_calls`. `Some(false)` caps the aggregated
    /// response to the first tool call. `None` / `Some(true)` leave tool calls
    /// untouched.
    pub fn with_parallel_tool_calls(mut self, parallel_tool_calls: Option<bool>) -> Self {
        self.parallel_tool_calls = parallel_tool_calls;
        self
    }

    /// Set whether a reasoning-only aggregated message should surface its
    /// `reasoning_content` as `content` (non-streaming force_nonempty_content;
    /// see the field docs).
    pub fn with_move_reasoning_to_content_when_empty(mut self, enabled: bool) -> Self {
        self.move_reasoning_to_content_when_empty = enabled;
        self
    }
}

#[cfg(test)]
mod parsing_options_tests {
    use super::ParsingOptions;

    #[test]
    fn disabling_tool_parsing_preserves_reasoning_parser() {
        let options = ParsingOptions::new(Some("hermes".to_string()), Some("qwen3".to_string()))
            .with_tool_call_parsing_enabled(false);

        let would_select_v2 =
            super::chat_completions::unified_parser::selected_family(None, Some("qwen3")).is_some();
        assert_eq!(
            options.tool_call_parser.as_deref(),
            would_select_v2.then_some("hermes")
        );
        assert_eq!(
            super::chat_completions::unified_parser::selected_batch_family(
                options.tool_call_parser.as_deref(),
                options.reasoning_parser.as_deref()
            ),
            None
        );
        assert_eq!(options.reasoning_parser.as_deref(), Some("qwen3"));
        assert!(options.suppress_tool_calls);
    }

    #[test]
    fn disabling_tool_calls_retains_harmony_for_content_decoding() {
        let options = ParsingOptions::new(Some("harmony".to_string()), Some("gpt_oss".to_string()))
            .with_tool_call_parsing_enabled(false);

        assert_eq!(options.tool_call_parser.as_deref(), Some("harmony"));
        assert_eq!(options.reasoning_parser.as_deref(), Some("gpt_oss"));
        assert!(options.suppress_tool_calls);
    }

    #[test]
    fn disabling_tool_calls_retains_kimi_k3_for_content_decoding() {
        for parser in ["kimi_k3", "kimi-k3"] {
            let options =
                ParsingOptions::new(Some(parser.to_string()), Some("kimi_k3".to_string()))
                    .with_tool_call_parsing_enabled(false);

            assert_eq!(options.tool_call_parser.as_deref(), Some(parser));
            assert_eq!(options.reasoning_parser.as_deref(), Some("kimi_k3"));
            assert!(options.suppress_tool_calls);
        }
    }

    #[test]
    fn disabling_tool_calls_retains_muse_for_content_decoding() {
        for parser in ["muse_glimmer", "muse"] {
            let options = ParsingOptions::new(Some(parser.to_string()), None)
                .with_tool_call_parsing_enabled(false);

            assert_eq!(options.tool_call_parser.as_deref(), Some(parser));
            assert_eq!(options.reasoning_parser, None);
            assert!(options.suppress_tool_calls);
        }
    }

    #[test]
    fn disabling_tool_calls_retains_exact_qwen_unified_pair() {
        let options =
            ParsingOptions::new(Some("qwen3_coder".to_string()), Some("qwen3".to_string()))
                .with_tool_call_parsing_enabled(false);

        assert_eq!(
            options.tool_call_parser.as_deref(),
            crate::openai::chat_completions::unified_parser::selected_family(
                Some("qwen3_coder"),
                Some("qwen3")
            )
            .map(|_| "qwen3_coder")
        );
        assert_eq!(options.reasoning_parser.as_deref(), Some("qwen3"));
        assert!(options.suppress_tool_calls);
    }
}
