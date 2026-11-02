// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Protocol types for the token-in/token-out `Generate` API
//! (`POST /inference/v1/generate`).
//!
//! The request follows vLLM's Rust frontend wire contract
//! (`rust/src/server/src/routes/inference/generate/types.rs`). Fields that the
//! Rust frontend types are mirrored here; future top-level fields are captured
//! in `passthrough`. `sampling_params` is validated while its complete JSON
//! object is retained for the version-matched worker.

use std::collections::HashMap;

use anyhow::Result;
use base64::Engine as _;
use dynamo_protocols::types::ChatCompletionTokenLogprob;
use dynamo_runtime::error::{BackendError, DynamoError, ErrorType as DynamoErrorType};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

use dynamo_llm::preprocessor::media::max_data_url_bytes;
use dynamo_llm::protocols::TokenIdType;
use dynamo_llm::protocols::common::llm_backend::{LLMEngineOutput, PromptLogprobs};
use dynamo_llm::protocols::common::{OutputOptions, SamplingOptions, StopConditions};
use dynamo_llm::protocols::openai::validate;
use dynamo_llm::protocols::openai::{convert_backend_top_logprobs, token_to_utf8_bytes};

/// Token-in/token-out generation request.
///
/// The vLLM Rust frontend's public fields are typed. Future top-level fields
/// remain forward-compatible through [`Self::passthrough`].
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct GenerateRequest {
    /// Client-supplied request id, echoed back. The server generates one if absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,

    /// Pre-tokenized prompt. Required — this is the KV-routing input.
    pub token_ids: Vec<u32>,

    /// vLLM Rust-compatible sampling view backed by the original JSON object.
    pub sampling_params: SamplingParams,

    /// Model / alias for worker selection. Optional (single-model deployments omit it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,

    /// Streaming vs. unary response.
    #[serde(default)]
    pub stream: bool,

    /// Streaming usage options.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream_options: Option<StreamOptions>,

    /// Prefix-cache isolation salt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_salt: Option<String>,

    /// Engine scheduling priority. vLLM Rust exposes this as a signed 32-bit value.
    #[serde(default)]
    pub priority: i32,

    /// Disaggregated-serving transfer parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_transfer_params: Option<Map<String, Value>>,

    /// Raw media for the multimodal placeholders in `token_ids`, in prompt
    /// order. The worker expands each placeholder while rendering the prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_parts: Option<Vec<GenerateContentPart>>,

    /// Return the prompt the engine ran, with multimodal placeholders
    /// expanded, and the placeholder ranges within it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub return_token_ids: Option<bool>,

    /// Future top-level fields, including Python-frontend-only fields such as
    /// `features`, are retained and forwarded to the worker.
    #[serde(flatten)]
    pub passthrough: Map<String, Value>,
}

/// One raw media item of `content_parts`, as vLLM's Generate API accepts it.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct GenerateContentPart {
    /// `image_url`, `video_url`, or `audio_url`.
    #[serde(rename = "type")]
    pub kind: String,

    /// Media URL, including inline `data:` URLs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,

    /// Cache identity of the media. Without `url`, the item must already be in
    /// the worker's multimodal cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uuid: Option<String>,
}

impl GenerateContentPart {
    /// Apply the chat preprocessor's media rules to one content part.
    fn validate(&self) -> Result<(), String> {
        let kind = self.kind.as_str();
        if !matches!(kind, "image_url" | "video_url" | "audio_url") {
            return Err(format!(
                "content_parts type {kind:?} is not supported; use image_url, video_url, or audio_url."
            ));
        }
        if self.uuid.as_deref().is_some_and(str::is_empty) {
            return Err(format!("{kind} uuid must be a non-empty string."));
        }
        match (&self.url, &self.uuid) {
            (None, None) => Err(format!(
                "{kind} part has neither url nor uuid; at least one is required."
            )),
            (None, Some(_)) if kind != "image_url" => Err(format!(
                "UUID-only cache reuse is not supported for {kind}; provide a media url."
            )),
            (Some(url), _) if url.starts_with("data:") && url.len() > max_data_url_bytes() => {
                Err(format!(
                    "{kind} data: URL is {} bytes, exceeds the {}-byte limit. To raise the limit, \
                     set DYN_MM_MAX_DATA_URL_MB (in megabytes) on both the frontend and the workers.",
                    url.len(),
                    max_data_url_bytes()
                ))
            }
            _ => Ok(()),
        }
    }
}

impl GenerateRequest {
    pub(crate) fn response_options(&self) -> GenerateResponseOptions {
        GenerateResponseOptions {
            include_logprobs: self.sampling_params.logprobs().is_some(),
            include_prompt_logprobs: self.sampling_params.prompt_logprobs().is_some(),
            include_prompt_token_ids: self.return_token_ids.unwrap_or(false),
        }
    }

    /// Validate the request-level rules enforced by vLLM's Rust generate route.
    pub fn validate(&self) -> Result<(), String> {
        if self.token_ids.is_empty() {
            return Err("token_ids must contain at least one token ID.".to_string());
        }

        if self.stream_options.is_some() && !self.stream {
            return Err("stream_options are only supported when stream=true.".to_string());
        }

        if self.sampling_params.max_tokens() == Some(0) {
            return Err("sampling_params.max_tokens must be greater than 0.".to_string());
        }

        if self.sampling_params.thinking_token_budget.is_some() {
            return Err(
                "sampling_params.thinking_token_budget is not supported by vLLM gRPC.".to_string(),
            );
        }

        validate::validate_temperature(self.sampling_params.temperature)
            .map_err(|error| error.to_string())?;
        validate::validate_top_p(self.sampling_params.top_p).map_err(|error| error.to_string())?;
        validate::validate_top_k(self.sampling_params.top_k).map_err(|error| error.to_string())?;
        validate::validate_frequency_penalty(self.sampling_params.frequency_penalty)
            .map_err(|error| error.to_string())?;
        validate::validate_presence_penalty(self.sampling_params.presence_penalty)
            .map_err(|error| error.to_string())?;
        if let Some(value) = self.sampling_params.repetition_penalty
            && (!value.is_finite() || value <= 0.0)
        {
            return Err(format!(
                "sampling_params.repetition_penalty must be a finite positive number, got {value}"
            ));
        }
        validate::validate_min_p(self.sampling_params.min_p).map_err(|error| error.to_string())?;

        project_logprob_count(self.sampling_params.logprobs(), "logprobs")?;
        project_logprob_count(self.sampling_params.prompt_logprobs(), "prompt_logprobs")?;
        if self.sampling_params.prompt_logprobs().is_some() && self.stream {
            return Err(
                "sampling_params.prompt_logprobs are not available when stream=true.".to_string(),
            );
        }

        if let (Some(min_tokens), Some(max_tokens)) = (
            self.sampling_params.min_tokens(),
            self.sampling_params.max_tokens(),
        ) && min_tokens > max_tokens
        {
            return Err(format!(
                "sampling_params.min_tokens ({min_tokens}) exceeds max_tokens ({max_tokens})."
            ));
        }

        if let Some(content_parts) = &self.content_parts {
            // As in vLLM, an empty list does not conflict with features.
            if !content_parts.is_empty()
                && self
                    .passthrough
                    .get("features")
                    .is_some_and(|f| !f.is_null())
            {
                return Err("content_parts and features are mutually exclusive.".to_string());
            }
            for part in content_parts {
                part.validate()?;
            }
        }

        Ok(())
    }
}

/// vLLM Rust streaming options. Unknown options are retained for forward
/// compatibility.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct StreamOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_usage: Option<bool>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub continuous_usage_stats: Option<bool>,

    #[serde(flatten)]
    pub other: Map<String, Value>,
}

// Declare types and parse in the same order: malformed-field precedence is part
// of the existing HTTP contract. Retain raw JSON for exact backend forwarding.
macro_rules! sampling_params {
    ($($field:ident: $ty:ty),* $(,)?) => {
        /// Typed routing/validation fields backed by the original sampling JSON.
        #[allow(dead_code)]
        #[derive(Debug, Clone, Serialize)]
        #[serde(transparent)]
        pub struct SamplingParams {
            raw: Value,
            $(#[serde(skip)] $field: $ty,)*
        }

        impl<'de> Deserialize<'de> for SamplingParams {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let raw = Value::deserialize(deserializer)?;
                let object = raw.as_object().ok_or_else(|| {
                    serde::de::Error::custom("sampling_params must be a JSON object")
                })?;
                Ok(Self {
                    $($field: object.get(stringify!($field))
                        .map(|value| serde_json::from_value::<$ty>(value.clone()))
                        .transpose()
                        .map_err(|error| serde::de::Error::custom(format!(
                            "sampling_params.{}: {error}", stringify!($field)
                        )))?
                        .unwrap_or_default(),)*
                    raw,
                })
            }
        }
    };
}

sampling_params! {
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    seed: Option<i64>,
    max_tokens: Option<u32>,
    min_tokens: Option<u32>,
    thinking_token_budget: Option<i64>,
    logprobs: Option<i32>,
    prompt_logprobs: Option<i32>,
    min_p: Option<f32>,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    stop_token_ids: Option<Vec<u32>>,
    ignore_eos: bool,
    logit_bias: Option<HashMap<u32, f32>>,
    allowed_token_ids: Option<Vec<u32>>,
    bad_words: Option<Vec<String>>,
    logprob_token_ids: Option<Vec<u32>>,
    skip_reading_prefix_cache: Option<bool>,
    skip_special_tokens: Option<bool>,
    vllm_xargs: Option<HashMap<String, Value>>,
}

impl SamplingParams {
    pub fn max_tokens(&self) -> Option<u32> {
        self.max_tokens
    }

    pub fn min_tokens(&self) -> Option<u32> {
        self.min_tokens
    }

    pub fn logprobs(&self) -> Option<i32> {
        self.logprobs
    }

    pub fn prompt_logprobs(&self) -> Option<i32> {
        self.prompt_logprobs
    }

    pub fn skip_reading_prefix_cache(&self) -> Option<bool> {
        self.skip_reading_prefix_cache
    }

    pub(crate) fn project_sampling_options(&self) -> SamplingOptions {
        SamplingOptions {
            n: Some(1),
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            repetition_penalty: self.repetition_penalty,
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            min_p: self.min_p,
            seed: self.seed,
            ..Default::default()
        }
    }

    pub(crate) fn project_stop_conditions(&self) -> StopConditions {
        StopConditions {
            max_tokens: self.max_tokens,
            min_tokens: self.min_tokens,
            stop_token_ids_hidden: self.stop_token_ids.clone(),
            ignore_eos: Some(self.ignore_eos),
            ..Default::default()
        }
    }

    pub(crate) fn project_output_options(&self) -> Result<OutputOptions, String> {
        Ok(OutputOptions {
            logprobs: project_logprob_count(self.logprobs, "logprobs")?,
            prompt_logprobs: project_logprob_count(self.prompt_logprobs, "prompt_logprobs")?,
            skip_special_tokens: self.skip_special_tokens,
            ..Default::default()
        })
    }
}

fn project_logprob_count(value: Option<i32>, field: &str) -> Result<Option<u32>, String> {
    match value {
        None => Ok(None),
        Some(-1) => Ok(Some(u32::MAX)),
        Some(value) if value >= 0 => Ok(Some(value as u32)),
        Some(_) => Err(format!(
            "sampling_params.{field} must be non-negative or -1."
        )),
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(untagged)]
pub enum GenerateRoutedExperts {
    Legacy(String),
    Tensor(GenerateRoutedExpertsTensor),
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct GenerateRoutedExpertsTensor {
    pub data: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub dtype: String,
}

impl GenerateRoutedExperts {
    fn validate(&self) -> Result<()> {
        let Self::Tensor(tensor) = self else {
            return Ok(());
        };
        // No routed tokens is valid: vLLM accepts a start at the prompt's end,
        // and with one output token it returns no rows.
        anyhow::ensure!(
            tensor.shape.len() == 3 && tensor.shape[1..].iter().all(|dimension| *dimension > 0),
            "structured routed_experts shape must have three dimensions, the last two positive"
        );
        let width = match tensor.dtype.as_str() {
            "uint8" | "int8" => 1,
            "uint16" | "int16" => 2,
            "uint32" | "int32" => 4,
            "uint64" | "int64" => 8,
            other => anyhow::bail!("unsupported routed_experts dtype {other:?}"),
        };
        let elements = tensor.shape.iter().try_fold(1usize, |total, dimension| {
            total
                .checked_mul(*dimension)
                .ok_or_else(|| anyhow::anyhow!("routed_experts shape overflows"))
        })?;
        let expected_bytes = elements
            .checked_mul(width)
            .ok_or_else(|| anyhow::anyhow!("routed_experts byte count overflows"))?;
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(&tensor.data)
            .map_err(|error| anyhow::anyhow!("invalid routed_experts base64 data: {error}"))?;
        anyhow::ensure!(
            decoded.len() == expected_bytes,
            "routed_experts decoded byte count {} does not match shape and dtype ({expected_bytes})",
            decoded.len()
        );
        Ok(())
    }
}

/// A single choice in a `GenerateResponse`.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct GenerateResponseChoice {
    pub index: u32,

    pub token_ids: Option<Vec<u32>>,

    pub logprobs: Option<GenerateLogprobs>,

    pub finish_reason: Option<String>,

    pub routed_experts: Option<GenerateRoutedExperts>,

    pub sampling_mask: Option<Vec<Vec<u32>>>,
}

/// A choice's completion logprobs.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct GenerateLogprobs {
    pub content: Vec<ChatCompletionTokenLogprob>,
}

/// Token-in/token-out generation response.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct GenerateResponse {
    pub request_id: String,

    pub choices: Vec<GenerateResponseChoice>,

    pub prompt_logprobs: Option<PromptLogprobs>,

    pub kv_transfer_params: Option<serde_json::Value>,

    /// Prompt the engine ran, with multimodal placeholders expanded. Set when
    /// the request asks for `return_token_ids`.
    pub prompt_token_ids: Option<Vec<TokenIdType>>,

    /// Per-modality `{offset, length}` ranges within `prompt_token_ids`, or
    /// `null` for a text-only prompt.
    pub mm_placeholders: Option<Value>,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct GenerateResponseOptions {
    include_logprobs: bool,
    pub(crate) include_prompt_logprobs: bool,
    include_prompt_token_ids: bool,
}

/// Per-index accumulation state while folding a stream of
/// [`LLMEngineOutput`] deltas into a single [`GenerateResponse`].
struct GenerateChoiceAcc {
    index: u32,
    token_ids: Vec<dynamo_llm::protocols::TokenIdType>,
    logprobs: Vec<ChatCompletionTokenLogprob>,
    finish_reason: Option<String>,
    routed_experts: Option<GenerateRoutedExperts>,
    sampling_mask: Option<Vec<Vec<u32>>>,
}

impl GenerateChoiceAcc {
    fn apply(&mut self, output: &LLMEngineOutput, options: GenerateResponseOptions) -> Result<()> {
        if let Some(finish_reason) = finish_reason(output)? {
            self.finish_reason = Some(finish_reason);
        }
        if options.include_logprobs {
            let has_logprobs = append_completion_logprobs_from_output(output, &mut self.logprobs)?;
            if !has_logprobs && !output.token_ids.is_empty() {
                anyhow::bail!(
                    "generate choice {} requested logprobs but a token-bearing delta returned none",
                    self.index
                );
            }
        }
        self.token_ids.extend_from_slice(&output.token_ids);
        Ok(())
    }

    fn into_response(self, options: GenerateResponseOptions) -> Result<GenerateResponseChoice> {
        let Self {
            index,
            token_ids,
            logprobs,
            finish_reason,
            routed_experts,
            sampling_mask,
        } = self;
        let logprobs = if options.include_logprobs {
            anyhow::ensure!(
                !logprobs.is_empty(),
                "generate choice {index} requested logprobs but returned none"
            );
            anyhow::ensure!(
                logprobs.len() == token_ids.len(),
                "generate choice {index} returned {} logprob positions for {} tokens",
                logprobs.len(),
                token_ids.len()
            );
            Some(GenerateLogprobs { content: logprobs })
        } else {
            None
        };

        if let Some(rows) = sampling_mask.as_ref() {
            anyhow::ensure!(
                rows.len() == token_ids.len(),
                "generate choice {index} returned {} sampling-mask positions for {} tokens",
                rows.len(),
                token_ids.len()
            );
        }

        Ok(GenerateResponseChoice {
            index,
            token_ids: Some(token_ids),
            logprobs,
            finish_reason,
            routed_experts,
            sampling_mask,
        })
    }
}

/// The client finish reason; a backend error or cancellation fails the request.
fn finish_reason(output: &LLMEngineOutput) -> Result<Option<String>> {
    match output.finish_reason.as_ref() {
        Some(dynamo_llm::protocols::common::FinishReason::Error(message)) => {
            Err(DynamoError::builder()
                .error_type(DynamoErrorType::Backend(BackendError::Unknown))
                .message(message)
                .build()
                .into())
        }
        Some(dynamo_llm::protocols::common::FinishReason::Cancelled) => Err(DynamoError::builder()
            .error_type(DynamoErrorType::Cancelled)
            .message("backend cancelled generation")
            .build()
            .into()),
        Some(finish_reason) => Ok(Some(finish_reason.to_string())),
        None => Ok(None),
    }
}

fn take_routed_experts(
    engine_data: &mut Map<String, Value>,
) -> Result<Option<GenerateRoutedExperts>> {
    let Some(routed_experts) = engine_data.remove("routed_experts") else {
        return Ok(None);
    };
    let routed_experts: GenerateRoutedExperts = serde_json::from_value(routed_experts)
        .map_err(|error| anyhow::anyhow!("invalid generate routed_experts payload: {error}"))?;
    routed_experts
        .validate()
        .map_err(|error| anyhow::anyhow!("invalid generate routed_experts payload: {error}"))?;
    Ok(Some(routed_experts))
}

fn take_sampling_mask(engine_data: &mut Map<String, Value>) -> Result<Option<Vec<Vec<u32>>>> {
    engine_data
        .remove("sampling_mask")
        .map(|sampling_mask| {
            serde_json::from_value(sampling_mask)
                .map_err(|error| anyhow::anyhow!("invalid generate sampling_mask payload: {error}"))
        })
        .transpose()
}

fn clamp_vllm_logprob(logprob: f32) -> f32 {
    logprob.max(-9999.0)
}

fn append_completion_logprobs_from_output(
    output: &LLMEngineOutput,
    content: &mut Vec<ChatCompletionTokenLogprob>,
) -> Result<bool> {
    let Some(log_probs) = output.log_probs.as_ref() else {
        anyhow::ensure!(
            output.top_logprobs.is_none(),
            "generate output returned top_logprobs without selected-token logprobs"
        );
        return Ok(false);
    };
    anyhow::ensure!(
        log_probs.len() == output.token_ids.len(),
        "generate output returned {} selected-token logprobs for {} tokens",
        log_probs.len(),
        output.token_ids.len()
    );
    if let Some(top_logprobs) = output.top_logprobs.as_ref() {
        anyhow::ensure!(
            top_logprobs.len() == output.token_ids.len(),
            "generate output returned {} top-logprob positions for {} tokens",
            top_logprobs.len(),
            output.token_ids.len()
        );
    }
    if output.token_ids.is_empty() {
        return Ok(false);
    }

    content.reserve(output.token_ids.len());
    for (position, (token_id, logprob)) in output.token_ids.iter().zip(log_probs).enumerate() {
        let token = format!("token_id:{token_id}");
        let backend_top_logprobs = output
            .top_logprobs
            .as_ref()
            .map_or(&[][..], |all| all[position].as_slice());
        let logprob = clamp_vllm_logprob(*logprob as f32);
        let mut top_logprobs =
            convert_backend_top_logprobs(backend_top_logprobs, &token, *token_id, logprob, true);
        for entry in &mut top_logprobs {
            entry.logprob = clamp_vllm_logprob(entry.logprob);
        }
        content.push(ChatCompletionTokenLogprob {
            bytes: token_to_utf8_bytes(&token),
            token,
            logprob,
            token_id: None,
            top_logprobs,
        });
    }
    Ok(true)
}

fn parse_prompt_logprobs(prompt_logprobs: Value) -> Result<PromptLogprobs> {
    let mut prompt_logprobs: PromptLogprobs = serde_json::from_value(prompt_logprobs)
        .map_err(|error| anyhow::anyhow!("invalid generate prompt_logprobs payload: {error}"))?;
    for entries in prompt_logprobs.iter_mut().flatten() {
        for (token_id, entry) in entries {
            entry.logprob = clamp_vllm_logprob(entry.logprob);
            entry
                .decoded_token
                .get_or_insert_with(|| format!("token_id:{token_id}"));
        }
    }
    Ok(prompt_logprobs)
}

/// Folds worker output deltas into a single
/// [`GenerateResponse`]. Each chunk carries a delta of newly generated
/// `token_ids` keyed by `index` (default 0).
pub(crate) struct GenerateAggregator {
    request_id: String,
    choices: HashMap<u32, GenerateChoiceAcc>,
    prompt_logprobs: Option<PromptLogprobs>,
    /// Trailing prompt positions to drop: a retry's prompt ends with the
    /// tokens already delivered as output.
    retry_prompt_suffix: usize,
    kv_transfer_params: Option<Value>,
    kv_transfer_params_from_engine_data: bool,
    prompt_token_ids: Option<Vec<TokenIdType>>,
    mm_placeholders: Option<Value>,
}

impl GenerateAggregator {
    pub(crate) fn new(request_id: String) -> Self {
        Self {
            request_id,
            choices: HashMap::new(),
            prompt_logprobs: None,
            retry_prompt_suffix: 0,
            kv_transfer_params: None,
            kv_transfer_params_from_engine_data: false,
            prompt_token_ids: None,
            mm_placeholders: None,
        }
    }

    pub(crate) fn prompt_logprobs_delivered(&self) -> bool {
        self.prompt_logprobs.is_some()
    }

    /// The next attempt's prompt ends with `delivered` output tokens; keep
    /// only the original prompt's logprobs from it.
    pub(crate) fn retry_after(&mut self, delivered: usize) {
        self.retry_prompt_suffix = delivered;
    }

    /// Sampling masks cover a single attempt's tokens.
    pub(crate) fn has_sampling_mask(&self) -> bool {
        self.choices
            .values()
            .any(|choice| choice.sampling_mask.is_some())
    }

    pub(crate) fn apply_output(
        &mut self,
        mut output: LLMEngineOutput,
        options: GenerateResponseOptions,
    ) -> Result<()> {
        // Take the payloads out of the owned output instead of cloning them.
        let mut engine_data = match output.engine_data.take().map(|data| *data) {
            Some(Value::Object(engine_data)) => engine_data,
            _ => Map::new(),
        };
        if options.include_prompt_logprobs
            && self.prompt_logprobs.is_none()
            && let Some(prompt_logprobs) = engine_data.remove("prompt_logprobs")
        {
            let mut prompt_logprobs = parse_prompt_logprobs(prompt_logprobs)?;
            let Some(len) = prompt_logprobs.len().checked_sub(self.retry_prompt_suffix) else {
                anyhow::bail!(
                    "retry returned {} prompt logprobs for {} delivered tokens",
                    prompt_logprobs.len(),
                    self.retry_prompt_suffix
                );
            };
            prompt_logprobs.truncate(len);
            self.prompt_logprobs = Some(prompt_logprobs);
        }
        if options.include_prompt_token_ids
            && self.prompt_token_ids.is_none()
            && let Some(prompt_token_ids) = engine_data.remove("prompt_token_ids")
        {
            self.prompt_token_ids = serde_json::from_value(prompt_token_ids).map_err(|error| {
                anyhow::anyhow!("invalid generate prompt_token_ids payload: {error}")
            })?;
        }
        if options.include_prompt_token_ids
            && let Some(mm_placeholders) = engine_data.remove("mm_placeholders")
        {
            self.mm_placeholders = Some(mm_placeholders);
        }
        if !self.kv_transfer_params_from_engine_data
            && output.finish_reason.is_some()
            && output.disaggregated_params.is_some()
        {
            self.kv_transfer_params = output.disaggregated_params.take().map(|params| *params);
        }
        let index = output.index.unwrap_or(0);
        let choice = self.choices.entry(index).or_insert(GenerateChoiceAcc {
            index,
            token_ids: Vec::new(),
            logprobs: Vec::new(),
            finish_reason: None,
            routed_experts: None,
            sampling_mask: None,
        });
        if let Some(routed_experts) = take_routed_experts(&mut engine_data)? {
            choice.routed_experts = Some(routed_experts);
        }
        if let Some(sampling_mask) = take_sampling_mask(&mut engine_data)? {
            choice.sampling_mask = Some(sampling_mask);
        }
        if let Some(kv_transfer_params) = engine_data.remove("kv_transfer_params") {
            self.kv_transfer_params = Some(kv_transfer_params);
            self.kv_transfer_params_from_engine_data = true;
        }
        choice.apply(&output, options)
    }

    pub(crate) fn finish(self, options: GenerateResponseOptions) -> Result<GenerateResponse> {
        let GenerateAggregator {
            request_id,
            choices,
            prompt_logprobs,
            kv_transfer_params,
            kv_transfer_params_from_engine_data: _,
            prompt_token_ids,
            mm_placeholders,
            retry_prompt_suffix: _,
        } = self;

        let mut choices: Vec<GenerateResponseChoice> = choices
            .into_values()
            .map(|choice| choice.into_response(options))
            .collect::<Result<_>>()?;
        choices.sort_by_key(|choice| choice.index);

        let prompt_logprobs = if options.include_prompt_logprobs {
            let prompt_logprobs = prompt_logprobs.ok_or_else(|| {
                anyhow::anyhow!("generate response requested prompt_logprobs but returned none")
            })?;
            Some(prompt_logprobs)
        } else {
            None
        };

        anyhow::ensure!(
            !choices.is_empty() && choices.iter().all(|choice| choice.finish_reason.is_some()),
            "generate stream ended without a complete choice"
        );

        anyhow::ensure!(
            !options.include_prompt_token_ids || prompt_token_ids.is_some(),
            "generate response requested return_token_ids but returned no prompt_token_ids"
        );

        Ok(GenerateResponse {
            request_id,
            choices,
            prompt_logprobs,
            kv_transfer_params,
            prompt_token_ids,
            mm_placeholders,
        })
    }
}

/// Token counts for a streaming response, shaped like vLLM's `UsageInfo`.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenerateUsage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

impl GenerateUsage {
    fn new(prompt_tokens: usize, completion_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        }
    }
}

/// One choice delta in a streaming `GenerateStreamResponse`.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct GenerateStreamChoice {
    pub index: u32,

    pub token_ids: Vec<u32>,

    pub logprobs: Option<GenerateLogprobs>,

    pub finish_reason: Option<String>,

    pub routed_experts: Option<GenerateRoutedExperts>,

    pub sampling_mask: Option<Vec<Vec<u32>>>,
}

/// One SSE event of a streaming response. As in vLLM, the optional final
/// event has no choices and carries the request's usage.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct GenerateStreamResponse {
    pub request_id: String,

    pub choices: Vec<GenerateStreamChoice>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<GenerateUsage>,
}

/// Turns each worker delta into one client event.
pub(crate) struct GenerateStreamer {
    request_id: String,
    options: GenerateResponseOptions,
    include_usage: bool,
    include_continuous_usage: bool,
    prompt_tokens: usize,
    completion_tokens: usize,
    finished: bool,
}

impl GenerateStreamer {
    pub(crate) fn new(request: &GenerateRequest, request_id: String) -> Self {
        let stream_options = request.stream_options.as_ref();
        Self {
            request_id,
            options: request.response_options(),
            include_usage: stream_options.and_then(|o| o.include_usage) == Some(true),
            include_continuous_usage: stream_options.and_then(|o| o.continuous_usage_stats)
                == Some(true),
            prompt_tokens: request.token_ids.len(),
            completion_tokens: 0,
            finished: false,
        }
    }

    pub(crate) fn chunk(
        &mut self,
        mut output: LLMEngineOutput,
    ) -> Result<Option<GenerateStreamResponse>> {
        let finish_reason = finish_reason(&output)?;
        let mut engine_data = match output.engine_data.take().map(|data| *data) {
            Some(Value::Object(engine_data)) => engine_data,
            _ => Map::new(),
        };
        let routed_experts = take_routed_experts(&mut engine_data)?;
        let sampling_mask = take_sampling_mask(&mut engine_data)?;
        if output.token_ids.is_empty() && finish_reason.is_none() {
            return Ok(None);
        }
        let logprobs = if self.options.include_logprobs && !output.token_ids.is_empty() {
            let mut content = Vec::new();
            anyhow::ensure!(
                append_completion_logprobs_from_output(&output, &mut content)?,
                "generate stream requested logprobs but a token-bearing delta returned none"
            );
            Some(GenerateLogprobs { content })
        } else {
            None
        };
        if let Some(rows) = sampling_mask.as_ref() {
            anyhow::ensure!(
                rows.len() == output.token_ids.len(),
                "generate delta returned {} sampling-mask positions for {} tokens",
                rows.len(),
                output.token_ids.len()
            );
        }
        self.completion_tokens += output.token_ids.len();
        self.finished |= finish_reason.is_some();
        Ok(Some(GenerateStreamResponse {
            request_id: self.request_id.clone(),
            choices: vec![GenerateStreamChoice {
                index: output.index.unwrap_or(0),
                token_ids: output.token_ids,
                logprobs,
                finish_reason,
                routed_experts,
                sampling_mask,
            }],
            usage: self.include_continuous_usage.then(|| self.usage()),
        }))
    }

    pub(crate) fn finish(&mut self) -> Result<Option<GenerateStreamResponse>> {
        anyhow::ensure!(
            self.finished,
            "generate stream ended without a finish reason"
        );
        Ok(self.include_usage.then(|| GenerateStreamResponse {
            request_id: std::mem::take(&mut self.request_id),
            choices: Vec::new(),
            usage: Some(self.usage()),
        }))
    }

    fn usage(&self) -> GenerateUsage {
        GenerateUsage::new(self.prompt_tokens, self.completion_tokens)
    }
}

pub(crate) mod migrate;

#[cfg(test)]
mod tests;
