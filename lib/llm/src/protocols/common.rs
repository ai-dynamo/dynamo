// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine Protocols
//! ================
//!
//! This module contains the protocols in public API for the LLM Engine and AsyncEngine facades.
//!
//! The core components are the `CompletionRequest` and `StreamingCompletionResponse` objects.
//!
//! The `StreamingCompletionResponse` objects are the outputs of the LLM Engine; however, we
//! need some additional information to propagate intermediate results for improved observability.
//! The metadata is transferred via the other arms of the `StreamingResponse` enum.
//!

use anyhow::Result;
use derive_builder::Builder;
use dynamo_runtime::error::{DynamoError, ErrorType};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::TokenIdType;
use dynamo_protocols::types::StopReason;

/// Maximum nesting depth allowed in guided_grammar EBNF strings.
const MAX_GRAMMAR_NESTING_DEPTH: usize = 500;
const PREPROCESSED_MM_ID_DOMAIN: &[u8] = b"vllm.grpc.preprocessed-mm.v1";

/// Return a content-bound identity shared by frontend routing and vLLM workers.
pub fn preprocessed_mm_identifier(modality: &str, raw_kwargs: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(PREPROCESSED_MM_ID_DOMAIN);
    hasher.update((modality.len() as u64).to_be_bytes());
    hasher.update(modality.as_bytes());
    hasher.update((raw_kwargs.len() as u64).to_be_bytes());
    hasher.update(raw_kwargs);
    format!("grpc-mm:{:x}", hasher.finalize())
}

/// Return the KV-event marker for a content-bound preprocessed-media identity.
pub fn preprocessed_mm_routing_hash(modality: &str, raw_kwargs: &[u8]) -> String {
    let identifier = preprocessed_mm_identifier(modality, raw_kwargs);
    let hash = dynamo_kv_hashing::multimodal::hash_mm_identifier(&identifier)
        .expect("content-derived multimodal identity is non-empty");
    dynamo_kv_hashing::multimodal::mark_mm_hash_for_extra_key(hash)
}

pub(crate) fn invalid_argument_error(message: impl Into<String>) -> anyhow::Error {
    let message = message.into();
    DynamoError::builder()
        .error_type(ErrorType::InvalidArgument)
        .message(message.clone())
        .public_message(message)
        .build()
        .into()
}

pub mod extensions;
mod guided_grammar;
pub mod input_trigger;
pub mod llm_backend;
pub mod metadata_upload;
pub mod metrics;
pub mod postprocessor;
pub mod preprocessor;
pub mod timing;

/// SamplingOptionsProvider is a trait that allows the caller to extract the sampling options from
/// the object that implements it. This will mutate the object.
pub trait SamplingOptionsProvider {
    fn extract_sampling_options(&self) -> Result<SamplingOptions>;
}

pub trait StopConditionsProvider {
    fn extract_stop_conditions(&self) -> Result<StopConditions>;
}

pub trait OutputOptionsProvider {
    fn extract_output_options(&self) -> Result<OutputOptions>;
}

/// Why an engine stopped producing tokens for a request.
///
/// # Wire contract
///
/// Serializes as a bare string for the unit variants (`"stop"`, etc.) and a
/// single-key map for [`FinishReason::Error`] (`{"error": "<message>"}`) —
/// the form every Rust producer emits and every frontend expects.
///
/// Deserialization also accepts the [`Display`] form, `"error: <message>"`,
/// since Python engine adapters (e.g. `dynamo.vllm`'s custom-encoder path)
/// report failures that way. A bare `"error"` is accepted defensively with a
/// diagnostic fallback message so a malformed backend error does not become a
/// frontend deserialization failure.
///
/// [`Display`]: std::fmt::Display
#[derive(Serialize, Debug, Clone, PartialEq, Eq)]
pub enum FinishReason {
    #[serde(rename = "eos")]
    EoS,

    #[serde(rename = "length")]
    Length,

    #[serde(rename = "stop")]
    Stop,

    #[serde(rename = "error")]
    Error(String),

    #[serde(rename = "cancelled", alias = "abort")]
    Cancelled,

    #[serde(rename = "content_filter")]
    ContentFilter,
}

impl std::fmt::Display for FinishReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FinishReason::EoS => write!(f, "eos"),
            FinishReason::Length => write!(f, "length"),
            FinishReason::Stop => write!(f, "stop"),
            FinishReason::Error(msg) => write!(f, "error: {}", msg),
            FinishReason::Cancelled => write!(f, "cancelled"),
            FinishReason::ContentFilter => write!(f, "content_filter"),
        }
    }
}

impl std::str::FromStr for FinishReason {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "eos" => Ok(FinishReason::EoS),
            "length" => Ok(FinishReason::Length),
            "stop" => Ok(FinishReason::Stop),
            "cancelled" | "abort" => Ok(FinishReason::Cancelled),
            "content_filter" => Ok(FinishReason::ContentFilter),
            "error" => Ok(FinishReason::Error(
                "backend emitted finish_reason=error without a message".into(),
            )),
            s if s.starts_with("error: ") => Ok(FinishReason::Error(s[7..].to_string())),
            _ => Err(anyhow::anyhow!("Invalid FinishReason variant: '{}'", s)),
        }
    }
}

impl<'de> Deserialize<'de> for FinishReason {
    // `deserialize_any` needs a self-describing format, since the visitor
    // decides from the wire data itself whether to expect a string or a
    // map. The request-plane codec (`rmp_serde::to_vec_named`) is
    // self-describing, so this holds today. A non-self-describing format
    // (plain `bincode`, for instance) would fail here, even though the
    // derived `Deserialize` this replaced would have accepted it.
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(FinishReasonVisitor)
    }
}

struct FinishReasonVisitor;

impl<'de> serde::de::Visitor<'de> for FinishReasonVisitor {
    type Value = FinishReason;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            r#"a finish reason: "eos", "length", "stop", "cancelled", "abort", "content_filter", "error", "error: <message>", or {"error": "<message>"}"#,
        )
    }

    fn visit_str<E>(self, value: &str) -> Result<FinishReason, E>
    where
        E: serde::de::Error,
    {
        // `parse()` carries the specific reason a string failed to match
        // any known form. `E::custom` passes that message through instead
        // of the generic `invalid_value` error.
        value.parse().map_err(E::custom)
    }

    /// Unit variants route to [`Self::visit_str`] instead; this method
    /// handles only the `Error` map case.
    fn visit_map<A>(self, mut map: A) -> Result<FinishReason, A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        let Some(tag) = map.next_key::<String>()? else {
            return Err(serde::de::Error::invalid_length(0, &self));
        };
        if tag != "error" {
            return Err(serde::de::Error::unknown_variant(&tag, &["error"]));
        }
        let reason = FinishReason::Error(map.next_value()?);
        if map.next_key::<serde::de::IgnoredAny>()?.is_some() {
            return Err(serde::de::Error::custom(
                "expected a finish reason map with a single key",
            ));
        }
        Ok(reason)
    }
}

impl From<FinishReason> for dynamo_protocols::types::CompletionFinishReason {
    fn from(reason: FinishReason) -> Self {
        match reason {
            FinishReason::EoS | FinishReason::Stop | FinishReason::Cancelled => {
                dynamo_protocols::types::CompletionFinishReason::Stop
            }
            FinishReason::ContentFilter => {
                dynamo_protocols::types::CompletionFinishReason::ContentFilter
            }
            FinishReason::Length => dynamo_protocols::types::CompletionFinishReason::Length,
            FinishReason::Error(_) => dynamo_protocols::types::CompletionFinishReason::Stop,
        }
    }
}

impl From<dynamo_protocols::types::CompletionFinishReason> for FinishReason {
    fn from(reason: dynamo_protocols::types::CompletionFinishReason) -> Self {
        match reason {
            dynamo_protocols::types::CompletionFinishReason::Stop => FinishReason::Stop,
            dynamo_protocols::types::CompletionFinishReason::Length => FinishReason::Length,
            dynamo_protocols::types::CompletionFinishReason::ContentFilter => {
                FinishReason::ContentFilter
            }
        }
    }
}

/// LLM Inference Engines can accept a variety of input types. Not all Engines will support all
/// input types. For example, the trtllm::AsyncEngine only supports `PromptType::Tokens` as an
/// input type. The higher-level `Backend` class is a general wrapper around Engines that will
/// enable many of the input options that require pre/postprocessing.
#[derive(Serialize, Deserialize, Debug, Clone, Eq, PartialEq)]
pub enum PromptType {
    /// If allowed, this input type allowed the caller to pass a list of token_ids directly to the
    /// inference engine. This is an advanced feature that requires the caller to handle all of the
    /// necessary prompt formatting and tokenization.
    #[serde(rename = "token_ids")]
    TokenIds(Vec<TokenIdType>),

    /// If allowed, the raw text will be tokenized and converted to token_ids without any additional
    /// preprocessing. This is an advanced features that requires the caller to correctly format the
    /// prompt as defined by the model.
    #[serde(rename = "raw")]
    Raw(String),

    /// If allowed, the `CompletionContext` will be preprocessed server-side. If the `Model` trait
    /// `requires_prompt_template` returns true then the `CompletionContext` will be used to
    /// to render the formatted prompt from the template. `Completion` is the preferred `PromptType`
    /// for single turn completions.
    #[serde(rename = "completion")]
    Completion(CompletionContext),

    /// If allowed, the `ChatContext` will be preprocessed server-side. Most chat models will have
    /// a predefined prompt format/structure. If the `Model` trait `requires_prompt_template` returns
    /// true then the `ChatContext` will be used to to render the formatted prompt from the template.
    /// `ChatCompletion` is the preferred `PromptType` for multi-turn completions.
    #[serde(rename = "chat_completion")]
    ChatCompletion(ChatContext),

    /// If allowed, then `Model::requires_prompt_template()` must also return true. The `serde_json::Value`
    /// will be passed directly the prompt template. This allows for a complete generic data model and
    /// prompt template to be passed to be defined and used by the server.
    #[serde(rename = "custom_json")]
    CustomJson(serde_json::Value),
}

/// TensorRT LLM does not perform preprocessing or postprocessing. The input_ids / token_ids
/// are expected to be preprocessed by the client. The client is responsible for constructing
/// the model specific prompt template and applying the tokenizer.
///
/// TensorRT LLM will perform some server side postprocessing to ensure that generation is
/// efficiently stopped. See `StopConditions` below.
#[derive(Serialize, Deserialize, Debug, Clone, Builder)]
pub struct CompletionRequest {
    /// Type of prompt
    pub prompt: PromptType,

    /// StopConditions are conditions that the inference engine will use to stop generation.
    pub stop_conditions: StopConditions,

    /// SamplingOptions directs the inference engine to use sampling instead of greedy decoding.
    /// More documentation on how and on the order in which sampling options are applied
    /// are needed.
    pub sampling_options: SamplingOptions,

    #[builder(default)]
    pub output_options: OutputOptions,

    /// The computed checksum of the Model Deployment Card (MDC).
    #[builder(default)]
    pub mdc_sum: Option<String>,

    /// User requested annotations for the request
    #[builder(default)]
    pub annotations: Option<Vec<String>>,
}

impl CompletionRequest {
    pub fn builder() -> CompletionRequestBuilder {
        CompletionRequestBuilder::default()
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, Eq, PartialEq)]
/// Defines the prompt template and system prompt for a completion request.
/// If the model does not support prompt templates, the system_prompt will be ignored.
pub struct CompletionContext {
    /// Prompt sent by the user
    pub prompt: String,

    /// Optional system_prompt for models that support prompt templates with system_prompts.
    pub system_prompt: Option<String>,
}

/// ChatTurn is a struct that contains the user and assistant messages in a chat.
#[derive(Serialize, Deserialize, Debug, Clone, Eq, PartialEq)]
pub struct ChatTurn {
    /// The user message
    pub user: String,

    /// The assistant response
    pub assistant: String,
}

/// ChatContext is a struct that contains the role and context of a chat message
/// along with a flattened CompletionContext.
#[derive(Serialize, Deserialize, Debug, Clone, Eq, PartialEq)]
pub struct ChatContext {
    /// CompletionContext for this chat turn
    #[serde(flatten)]
    pub completion: CompletionContext,

    /// The history/context of the user and assistant messages in the chat context
    pub context: Vec<ChatTurn>,
}

/// TensorRT LLM server-side stop conditions. These options allow for the server to evaluate
/// the generated sequence and stop generation if the sequence meets a stop condition.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct StopConditions {
    /// The maximum number of tokens to generate
    pub max_tokens: Option<u32>,

    /// List of strings that stop the generation when they are generated.
    /// The returned output will not contain the stop strings.
    pub stop: Option<Vec<String>>,

    /// List of tokens that stop the generation when they are
    /// generated. The returned output will NOT contain the stop tokens.
    pub stop_token_ids: Option<Vec<TokenIdType>>,

    /// List of tokens that stop generation when they are generated.
    /// The returned output WILL contain the stop tokens.
    pub stop_token_ids_visible: Option<Vec<TokenIdType>>,

    /// List of hidden/system tokens that stop generation when they are
    /// generated. The returned output will NOT contain the stop tokens.
    pub stop_token_ids_hidden: Option<Vec<TokenIdType>>,

    /// The minimum number of tokens to generate
    /// To ignore_eos, set min_tokens to max_tokens
    pub min_tokens: Option<u32>,

    /// Whether to ignore the EOS token and continue generating
    /// tokens after the EOS token is generated.
    // TODO(ignore_eos) - improve this my masking the EOS token with logit bias
    pub ignore_eos: Option<bool>,

    /// Maximum number of thinking tokens allowed.
    /// vLLM maps this to `SamplingParams.thinking_token_budget` (vLLM >= 0.20)
    pub max_thinking_tokens: Option<u32>,
}

impl StopConditions {
    pub fn apply_ignore_eos(&mut self) {
        if self.ignore_eos.unwrap_or(false) {
            self.stop = None;
            self.stop_token_ids = None;
            self.stop_token_ids_visible = None;
            self.stop_token_ids_hidden = None;
        }
    }
}

/// Temperature range for sampling.
pub const TEMPERATURE_RANGE: (f32, f32) = (0.0, 1.0);

/// Top P range for sampling.
pub const TOP_P_RANGE: (f32, f32) = (0.0, 1.0);

/// Frequency Penalty range for sampling.
pub const FREQUENCY_PENALTY_RANGE: (f32, f32) = (-1.0, 1.0);

/// Collection of options that control the sampling behavior of the inference engine.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct SamplingOptions {
    /// Number of output sequences to return for the given prompt
    pub n: Option<u8>,

    /// Number of output sequences that are generated from the prompt.
    /// From these `best_of` sequences, the top `n` sequences are returned.
    /// `best_of` must be greater than or equal to `n`. This is treated as
    /// the beam width when `use_beam_search` is True. By default, `best_of`
    /// is set to `n`.
    pub best_of: Option<u8>,

    /// Float that penalizes new tokens based on whether they
    /// appear in the generated text so far. Values > 0 encourage the model
    /// to use new tokens, while values < 0 encourage the model to repeat
    /// tokens.
    pub presence_penalty: Option<f32>,

    /// Float that penalizes new tokens based on their
    /// frequency in the generated text so far. Values > 0 encourage the
    /// model to use new tokens, while values < 0 encourage the model to
    /// repeat tokens.
    pub frequency_penalty: Option<f32>,

    /// Float that penalizes new tokens based on whether
    /// they appear in the prompt and the generated text so far. Values > 1
    /// encourage the model to use new tokens, while values < 1 encourage
    /// the model to repeat tokens.
    pub repetition_penalty: Option<f32>,

    /// Float that controls the randomness of the sampling. Lower
    /// values make the model more deterministic, while higher values make
    /// the model more random. Zero means greedy sampling.
    pub temperature: Option<f32>,

    /// Float that controls the cumulative probability of the top tokens
    /// to consider. Must be in (0, 1]. Set to 1 to consider all tokens.
    pub top_p: Option<f32>,

    /// Integer that controls the number of top tokens to consider. Set
    /// to -1 to consider all tokens.
    pub top_k: Option<i32>,

    /// Float that represents the minimum probability for a token to be
    /// considered, relative to the probability of the most likely token.
    /// Must be in [0, 1]. Set to 0 to disable this.
    pub min_p: Option<f32>,

    /// Whether to use beam search instead of sampling.
    pub use_beam_search: Option<bool>,

    /// Float that penalizes sequences based on their length.
    /// Used in beam search.
    pub length_penalty: Option<f32>,

    /// The seed to use when sampling
    pub seed: Option<i64>,

    /// Whether to include the stop string in the output.
    pub include_stop_str_in_output: Option<bool>,

    pub logit_bias: Option<std::collections::HashMap<u32, f32>>,

    /// Guided Decoding Options
    pub guided_decoding: Option<GuidedDecodingOptions>,
}

/// Guided Decoding Options
///
/// Only one constraint may be set: `json`, `regex`, `choice`, `grammar` or
/// `structural_tag`. `backend` and `whitespace_pattern` are modifiers rather than
/// constraints, so either may accompany a constraint. See [`Self::validate`].
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct GuidedDecodingOptions {
    /// If specified, the output will follow the JSON schema. Can be a string, an object, or null.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_guided_json"
    )]
    pub json: Option<serde_json::Value>,

    /// If specified, the output will follow the regex pattern. Can be a string or null.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub regex: Option<String>,

    /// If specified, the output will be exactly one of the choices.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub choice: Option<Vec<String>>,

    /// If specified, the output will follow the context-free grammar. Can be a string or null.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grammar: Option<String>,

    /// If specified, the backend to use for guided decoding, can be backends like xgrammar or custom guided decoding backend
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,

    /// If specified, whitespace pattern to use for guided decoding. Can be a string or null.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub whitespace_pattern: Option<String>,

    /// If specified, xgrammar structural tag constraint for guided decoding.
    /// Backend workers accept an opaque JSON string as well as an object.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_structural_tag"
    )]
    pub structural_tag: Option<serde_json::Value>,
}

fn serialize_guided_json<S>(
    value: &Option<serde_json::Value>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    if serializer.is_human_readable() {
        value.serialize(serializer)
    } else {
        value.as_ref().map(NativeGuidedJson).serialize(serializer)
    }
}

/// Preserve the schema object expected by N-2 Python workers, whose JSON
/// consumers do not all accept an opaque string. Serialize actual Number
/// variants as native scalars rather than arbitrary_precision's private
/// structs; ordinary user maps, including marker-shaped maps, stay maps.
struct NativeGuidedJson<'a>(&'a serde_json::Value);

impl Serialize for NativeGuidedJson<'_> {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::{Error, SerializeMap, SerializeSeq};

        match self.0 {
            serde_json::Value::Number(number) => {
                if let Some(value) = number.as_i64() {
                    serializer.serialize_i64(value)
                } else if let Some(value) = number.as_u64() {
                    serializer.serialize_u64(value)
                } else if let Some(value) = number.as_f64().filter(|value| value.is_finite())
                    && normalized_json_decimal(&number.to_string())
                        == normalized_json_decimal(&value.to_string())
                {
                    serializer.serialize_f64(value)
                } else {
                    Err(S::Error::custom(format!(
                        "guided_decoding.json number {number} cannot be represented exactly by the binary request codec"
                    )))
                }
            }
            serde_json::Value::Array(values) => {
                let mut seq = serializer.serialize_seq(Some(values.len()))?;
                for value in values {
                    seq.serialize_element(&NativeGuidedJson(value))?;
                }
                seq.end()
            }
            serde_json::Value::Object(values) => {
                let mut map = serializer.serialize_map(Some(values.len()))?;
                for (key, value) in values {
                    map.serialize_entry(key, &NativeGuidedJson(value))?;
                }
                map.end()
            }
            value => value.serialize(serializer),
        }
    }
}

/// Compare decimal values without rounding either side through f64. Equivalent
/// spellings such as 1.00 and 1e0 must remain usable with older workers.
fn normalized_json_decimal(text: &str) -> Option<(bool, String, i64)> {
    let negative = text.starts_with('-');
    let text = text.strip_prefix('-').unwrap_or(text);
    let (mantissa, exponent) = text.split_once(['e', 'E']).unwrap_or((text, "0"));
    let (integer, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = format!("{integer}{fraction}");
    let digits = digits.trim_start_matches('0');
    if digits.is_empty() {
        return Some((false, String::new(), 0));
    }
    let significant = digits.trim_end_matches('0');
    let exponent = exponent
        .parse::<i64>()
        .ok()?
        .checked_sub(fraction.len().try_into().ok()?)?
        .checked_add((digits.len() - significant.len()).try_into().ok()?)?;
    Some((negative, significant.to_owned(), exponent))
}

/// Keep the grammar's JSON number semantics across non-JSON backend codecs.
///
/// With `serde_json/arbitrary_precision`, a JSON number emits a private Serde
/// struct. MessagePack would encode that implementation detail as a map, so
/// Python workers would receive objects instead of numeric token IDs/schema
/// bounds. Structural tags are opaque backend JSON documents: encode this
/// typed field once, retaining its internal Value and existing string inputs.
/// No marker-shaped user maps are inspected or rewritten.
fn serialize_structural_tag<S>(
    value: &Option<serde_json::Value>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    match value {
        None => serializer.serialize_none(),
        Some(serde_json::Value::String(text)) => serializer.serialize_some(text),
        Some(value) => {
            let text = serde_json::to_string(value).map_err(serde::ser::Error::custom)?;
            serializer.serialize_some(&text)
        }
    }
}

impl GuidedDecodingOptions {
    /// Construct without validation
    pub fn new(
        json: Option<serde_json::Value>,
        regex: Option<String>,
        choice: Option<Vec<String>>,
        grammar: Option<String>,
        backend: Option<String>,
        whitespace_pattern: Option<String>,
        structural_tag: Option<serde_json::Value>,
    ) -> Self {
        Self {
            json,
            regex,
            choice,
            grammar,
            backend,
            whitespace_pattern,
            structural_tag,
        }
    }

    /// Construct and validate (fallible)
    pub fn validated(
        json: Option<serde_json::Value>,
        regex: Option<String>,
        choice: Option<Vec<String>>,
        grammar: Option<String>,
        backend: Option<String>,
        whitespace_pattern: Option<String>,
        structural_tag: Option<serde_json::Value>,
    ) -> Result<Self> {
        let instance = Self::new(
            json,
            regex,
            choice,
            grammar,
            backend,
            whitespace_pattern,
            structural_tag,
        );
        instance.validate()?;
        Ok(instance)
    }

    /// Construct only if one field is Some (fallible)
    pub fn from_optional(
        json: Option<serde_json::Value>,
        regex: Option<String>,
        choice: Option<Vec<String>>,
        grammar: Option<String>,
        backend: Option<String>,
        whitespace_pattern: Option<String>,
        structural_tag: Option<serde_json::Value>,
    ) -> Result<Option<Self>> {
        let is_empty_choice = choice.as_ref().is_none_or(|v| v.is_empty());
        if json.is_none()
            && regex.is_none()
            && is_empty_choice
            && grammar.is_none()
            && structural_tag.is_none()
        {
            return Ok(None);
        }
        let instance = Self::validated(
            json,
            regex,
            choice,
            grammar,
            backend,
            whitespace_pattern,
            structural_tag,
        )?;
        Ok(Some(instance))
    }

    /// Validate that only one guided decoding option is set, that grammar
    /// nesting depth is bounded, and that a grammar's `root` rule can produce
    /// a finite string.
    ///
    /// `whitespace_pattern` and `backend` are deliberately absent from the count. Both
    /// modify how a constraint is applied rather than being a constraint themselves, so
    /// pairing either with `json` is a normal request, not a conflict. Counting
    /// `whitespace_pattern` made `guided_json` + `guided_whitespace_pattern` fail while
    /// the error text below never named it, and while the Python frontend
    /// (`components/src/dynamo/frontend/prepost.py`) builds exactly that pair on purpose.
    ///
    /// `from_optional` above skips the same two fields when it decides whether any
    /// constraint was requested at all, so a request carrying only a modifier engages no
    /// guided decoding rather than building a constraint-less object.
    pub fn validate(&self) -> Result<()> {
        let constraints = [
            ("json", self.json.is_some()),
            ("regex", self.regex.is_some()),
            (
                "choice",
                self.choice.as_ref().is_some_and(|value| !value.is_empty()),
            ),
            ("grammar", self.grammar.is_some()),
            ("structural_tag", self.structural_tag.is_some()),
        ];

        if constraints.iter().filter(|(_, is_set)| *is_set).count() > 1 {
            let active_constraints = constraints
                .into_iter()
                .filter_map(|(name, is_set)| is_set.then_some(name))
                .collect::<Vec<_>>();
            return Err(invalid_argument_error(format!(
                "Only one guided-decoding constraint can be set; received: {}",
                active_constraints.join(", ")
            )));
        }

        if let Some(ref grammar) = self.grammar {
            // NOTE: This intentionally scans raw bytes without tracking quoted
            // regions. Delimiters inside quoted terminals (e.g. "(") are counted
            // but balanced quotes contribute net-zero depth, and the 500 limit is
            // generous enough that false positives from unbalanced quoted
            // delimiters are not a practical concern.
            let mut depth: usize = 0;
            let mut max: usize = 0;
            for ch in grammar.bytes() {
                match ch {
                    b'(' | b'[' | b'{' => {
                        depth += 1;
                        if depth > max {
                            max = depth;
                        }
                    }
                    b')' | b']' | b'}' => {
                        depth = depth.saturating_sub(1);
                    }
                    _ => {}
                }
            }
            if max > MAX_GRAMMAR_NESTING_DEPTH {
                return Err(invalid_argument_error(format!(
                    "guided_grammar exceeds maximum nesting depth of {} (got {})",
                    MAX_GRAMMAR_NESTING_DEPTH, max
                )));
            }
            if guided_grammar::root_cannot_terminate(grammar) {
                return Err(invalid_argument_error(format!(
                    "guided_grammar is invalid: rule `{}` cannot produce any finite string \
                     (recursive rules with no terminal base case)",
                    guided_grammar::ROOT_RULE
                )));
            }
        }

        Ok(())
    }
}

impl SamplingOptions {
    pub fn force_greedy(&mut self) {
        self.presence_penalty = None;
        self.frequency_penalty = None;
        self.repetition_penalty = None;
        self.temperature = None;
        self.top_p = None;
        self.top_k = None;
        self.min_p = None;
    }
}

/// Collection of options that control what information the inference engine returns in the response.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct OutputOptions {
    /// Preserve matched stop strings and stop/EOS token text during decoding.
    /// Omitted by older frontends; stop-token visibility is frontend-owned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_stop_trim: Option<bool>,

    /// Keep the text of the model's own end-of-turn stop tokens (the hidden system/EOS
    /// ids) in the decoded output while user stop strings and user stop token ids are
    /// still trimmed. The frontend sets it for grammars whose parser must see the turn
    /// terminator (Beam's `<|call|>` / `<|return|>`); it is not a request field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retain_model_stop_token_text: Option<bool>,

    /// Number of log probabilities to return per output token.
    /// Note that the implementation follows the OpenAI API: The return
    /// result includes the log probabilities on the `logprobs` most likely
    /// tokens, as well the chosen tokens. The API will always return the
    /// log probability of the sampled token, so there  may be up to
    /// `logprobs+1` elements in the response
    pub logprobs: Option<u32>,

    /// Number of log probabilities to return per prompt token.
    pub prompt_logprobs: Option<u32>,

    /// Whether to skip special tokens in the output.
    pub skip_special_tokens: Option<bool>,

    /// If true, the Context object will contain the prompt that was pass to
    /// the tokenizer. This is useful for inspecting the behavior of prompt
    /// templates that are applied during the backend preprocessing.
    pub formatted_prompt: Option<bool>,

    /// When true, logprob token fields are returned as "token_id:`<id>`"
    /// instead of decoded text.
    pub return_tokens_as_token_ids: Option<bool>,
}

// Struct for log probability information
#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatCompletionLogprobs {
    /// A list of message content tokens with log probability information.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<Vec<ChatCompletionTokenLogprob>>,

    /// A list of message refusal tokens with log probability information.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refusal: Option<Vec<ChatCompletionTokenLogprob>>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct ChatCompletionTokenLogprob {
    /// The token.
    pub token: String,

    /// The log probability of this token, if it is within the top 20 most likely tokens.
    /// Otherwise, the value `-9999.0` signifies that the token is very unlikely.
    pub logprob: f64,

    /// A list of integers representing the UTF-8 bytes representation of the token.
    /// Useful in instances where characters are represented by multiple tokens and their
    /// byte representations must be combined to generate the correct text representation.
    /// Can be `None` if there is no bytes representation for the token.
    pub bytes: Option<Vec<u8>>,

    /// List of the most likely tokens and their log probability, at this token position.
    /// In rare cases, there may be fewer than the requested number of `top_logprobs` returned.
    pub top_logprobs: Vec<TopLogprob>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct TopLogprob {
    /// The token.
    pub token: String,

    /// The log probability of this token.
    pub logprob: f64,

    /// A list of integers representing the UTF-8 bytes representation of the token.
    /// Can be `None` if there is no bytes representation for the token.
    pub bytes: Option<Vec<u8>>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum StreamState {
    Active,
    Finished(FinishReason),
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(rename_all = "snake_case")]
pub enum Logits {
    All(Vec<f32>),
    Sparse(Vec<(u32, f32)>),
}

#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(rename_all = "snake_case")]
pub enum LogProbs {
    Normalized(Logits),
    Raw(Logits),
}

/// At each SequencePosition we hold position specific data
pub struct SequencePositionData {
    pub token_id: TokenIdType,

    /// The log probability of the token
    pub logprobs: Option<LogProbs>,
}

#[derive(Debug)]
pub struct StreamingCompletionResponse {
    pub delta: Delta,
    pub logprobs: Option<ChatCompletionLogprobs>,
}

// todo(ryan) - we need to create a DeltaBuilder which is a mutable object that can be passed
// around from the low-level compute engine to the high-level api. The DeltaBuilder will allow
// us to construct the Delta object at multiple layers in the streaming response path.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Delta {
    pub is_complete: bool,

    pub finish_reason: Option<FinishReason>,

    /// The stop string or token that triggered the stop condition.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<StopReason>,

    // new token_ids
    pub token_ids: Option<Vec<u32>>,

    // tokens
    pub tokens: Option<Vec<String>>,

    // decoded text
    pub text: Option<String>,

    // current sequence length
    // when stream, we expect this to increase by 1 on each response
    pub sequence_length: Option<usize>,

    // if the number of slots for a given request is greater than 1
    // this indicates the index of the slot for the response
    pub index: Option<usize>,

    /// cumulative log probabilities
    pub cum_log_probs: Option<f64>,

    /// error message from engine
    /// if this is set, is_complete should also be true
    pub err_msg: Option<String>,

    /// usage info
    pub usage: Option<Usage>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Usage {
    pub input_tokens_count: usize,
    pub output_tokens_count: usize,
}

impl CompletionContext {
    /// Create a new CompletionContext
    pub fn new(prompt: String, system_prompt: Option<String>) -> Self {
        Self {
            prompt,
            system_prompt,
        }
    }

    /// Create a new CompletionContext with only a prompt
    pub fn from_prompt(prompt: String) -> Self {
        Self {
            prompt,
            system_prompt: None,
        }
    }

    /// Create a new CompletionContext with a prompt and system prompt
    pub fn with_system_prompt(prompt: String, system_prompt: String) -> Self {
        Self {
            prompt,
            system_prompt: Some(system_prompt),
        }
    }
}

// todo(ryan) - create a builder for chat context
impl From<CompletionContext> for PromptType {
    fn from(context: CompletionContext) -> Self {
        PromptType::Completion(context)
    }
}

#[cfg(test)]
mod tests {

    use super::*;

    #[test]
    fn guided_json_wire_preserves_native_numbers_for_legacy_workers() {
        use dynamo_runtime::pipeline::network::RequestPlanePayloadCodec;

        // Typed numeric receivers expose the private-map bug; a Rust Value
        // receiver would recognize Serde's marker and hide the wire corruption.
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct BackendSchema {
            minimum: i64,
            maximum: u64,
            multiple_of: f64,
            items: BackendItems,
            literal: std::collections::HashMap<String, String>,
        }
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct BackendItems {
            min_items: u64,
            #[serde(rename = "enum")]
            values: Vec<u64>,
        }
        #[derive(Deserialize)]
        struct BackendConstraint {
            json: BackendSchema,
        }

        let schema = serde_json::json!({
            "minimum": -7,
            "maximum": 9007199254740993_u64,
            "multipleOf": 0.1,
            "items": {"minItems": 1, "enum": [1, 2]},
            "literal": {"$serde_json::private::Number": "10"}
        });
        let opts = GuidedDecodingOptions {
            json: Some(schema.clone()),
            ..Default::default()
        };
        let codec = RequestPlanePayloadCodec::Msgpack;
        let bytes = codec.encode(&opts).unwrap();
        let decoded: BackendConstraint = codec.decode(&bytes).unwrap();
        assert_eq!(decoded.json.minimum, -7);
        assert_eq!(decoded.json.maximum, 9007199254740993);
        assert_eq!(decoded.json.multiple_of, 0.1);
        assert_eq!(decoded.json.items.min_items, 1);
        assert_eq!(decoded.json.items.values, vec![1, 2]);
        assert_eq!(decoded.json.literal["$serde_json::private::Number"], "10");
        let mut into = Vec::new();
        codec.encode_into(&opts, &mut into).unwrap();
        assert_eq!(bytes, into);

        // JSON already understands arbitrary_precision and keeps the same
        // public object representation, including ordinary marker-shaped maps.
        assert_eq!(
            RequestPlanePayloadCodec::Json.encode(&opts).unwrap(),
            format!(r#"{{"json":{}}}"#, serde_json::to_string(&schema).unwrap()).as_bytes()
        );
        assert_eq!(opts.json.as_ref(), Some(&schema));
    }

    #[test]
    fn guided_json_wire_keeps_existing_strings_and_omits_absence() {
        use dynamo_runtime::pipeline::network::RequestPlanePayloadCodec;

        #[derive(Deserialize)]
        struct BackendConstraint {
            #[serde(default)]
            json: Option<String>,
        }

        let text = r#"{"type":"integer","minimum":1}"#;
        for value in [None, Some(serde_json::Value::String(text.to_owned()))] {
            let opts = GuidedDecodingOptions {
                json: value.clone(),
                ..Default::default()
            };
            for codec in [
                RequestPlanePayloadCodec::Json,
                RequestPlanePayloadCodec::Msgpack,
            ] {
                let decoded: BackendConstraint =
                    codec.decode(&codec.encode(&opts).unwrap()).unwrap();
                assert_eq!(decoded.json.as_deref(), value.as_ref().map(|_| text));
            }
        }
    }

    #[test]
    fn guided_json_wire_accepts_equivalent_float_spellings() {
        use dynamo_runtime::pipeline::network::RequestPlanePayloadCodec;

        #[derive(Deserialize)]
        struct BackendConstraint {
            json: Vec<f64>,
        }

        let opts = GuidedDecodingOptions {
            json: Some(serde_json::from_str("[1.00,1e0,0.10,-0.0,1e20,1e-20]").unwrap()),
            ..Default::default()
        };
        let codec = RequestPlanePayloadCodec::Msgpack;
        let decoded: BackendConstraint = codec.decode(&codec.encode(&opts).unwrap()).unwrap();
        assert_eq!(decoded.json, vec![1.0, 1.0, 0.1, -0.0, 1e20, 1e-20]);
    }

    #[test]
    fn guided_json_wire_rejects_unrepresentable_numbers_without_rounding() {
        use dynamo_runtime::pipeline::network::RequestPlanePayloadCodec;

        for number in [
            "340282366920938463463374607431768211473",
            "18446744073709551616",
            "0.123456789123456789",
            "9007199254740993.0",
            "1e-400",
            "1e400",
        ] {
            let schema: serde_json::Value =
                serde_json::from_str(&format!(r#"{{"minimum":{number}}}"#)).unwrap();
            let opts = GuidedDecodingOptions {
                json: Some(schema),
                ..Default::default()
            };
            let error = RequestPlanePayloadCodec::Msgpack.encode(&opts).unwrap_err();
            assert!(error.to_string().contains("guided_decoding.json number"));
            assert!(error.to_string().contains("cannot be represented exactly"));
            // The same arbitrary-precision document is intact on JSON transport.
            assert_eq!(
                String::from_utf8(RequestPlanePayloadCodec::Json.encode(&opts).unwrap()).unwrap(),
                format!(
                    r#"{{"json":{}}}"#,
                    serde_json::to_string(opts.json.as_ref().unwrap()).unwrap()
                )
            );
        }
    }

    #[test]
    fn structural_tag_wire_preserves_numeric_grammar_and_literal_objects() {
        use dynamo_runtime::pipeline::network::RequestPlanePayloadCodec;

        #[derive(Deserialize)]
        struct BackendConstraint {
            structural_tag: String,
        }

        let mut tag = serde_json::json!({
            "type": "structural_tag",
            "format": {
                "type": "token_triggered_tags",
                "trigger_tokens": [10],
                "tags": [{"begin": {"type": "token", "token": 10},
                    "end": {"type": "token", "token": 11}}],
                "exclude_tokens": [7, 8, 9],
                "at_least_one": true,
                "max_whitespace_cnt": 4
            },
            "schema": {"minimum": -7, "maximum": 9007199254740993_u64,
                "literal": {"const": {"$serde_json::private::Number": "10"}}}
        });
        tag["schema"]["large_integer"] =
            serde_json::Value::Number("340282366920938463463374607431768211473".parse().unwrap());
        let expected = serde_json::to_string(&tag).unwrap();
        let opts = GuidedDecodingOptions {
            structural_tag: Some(tag.clone()),
            ..Default::default()
        };
        for codec in [
            RequestPlanePayloadCodec::Json,
            RequestPlanePayloadCodec::Msgpack,
        ] {
            let bytes = codec.encode(&opts).unwrap();
            let decoded: BackendConstraint = codec.decode(&bytes).unwrap();
            // This typed String receiver also rejects the old MessagePack map
            // representation instead of silently reinterpreting Serde markers.
            assert_eq!(decoded.structural_tag, expected);
            assert!(decoded.structural_tag.contains("\"trigger_tokens\":[10]"));
            assert!(
                decoded
                    .structural_tag
                    .contains("\"maximum\":9007199254740993")
            );
            assert!(
                decoded
                    .structural_tag
                    .contains("340282366920938463463374607431768211473")
            );
            assert!(
                decoded
                    .structural_tag
                    .contains("{\"$serde_json::private::Number\":\"10\"}")
            );
            let mut into = Vec::new();
            codec.encode_into(&opts, &mut into).unwrap();
            assert_eq!(bytes, into);
        }
        assert_eq!(opts.structural_tag.as_ref(), Some(&tag));
    }

    #[test]
    fn structural_tag_wire_keeps_existing_strings_and_omits_absence() {
        use dynamo_runtime::pipeline::network::RequestPlanePayloadCodec;

        #[derive(Deserialize)]
        struct BackendConstraint {
            #[serde(default)]
            structural_tag: Option<String>,
        }

        let text = r#"{"type":"structural_tag","format":{"trigger_tokens":[10]}}"#;
        for value in [None, Some(serde_json::Value::String(text.to_owned()))] {
            let opts = GuidedDecodingOptions {
                structural_tag: value.clone(),
                ..Default::default()
            };
            for codec in [
                RequestPlanePayloadCodec::Json,
                RequestPlanePayloadCodec::Msgpack,
            ] {
                let decoded: BackendConstraint =
                    codec.decode(&codec.encode(&opts).unwrap()).unwrap();
                assert_eq!(
                    decoded.structural_tag.as_deref(),
                    value.as_ref().map(|_| text)
                );
            }
        }
    }

    fn all_finish_reasons() -> Vec<FinishReason> {
        vec![
            FinishReason::EoS,
            FinishReason::Length,
            FinishReason::Stop,
            FinishReason::Cancelled,
            FinishReason::ContentFilter,
            FinishReason::Error("boom".to_string()),
            FinishReason::Error(String::new()),
        ]
    }

    /// The wire form Rust producers emit must not drift: every frontend in the
    /// N-2 compatibility window still has to read it.
    #[test]
    fn test_finish_reason_serializes_to_the_external_tag_form() {
        let cases = [
            (FinishReason::EoS, r#""eos""#),
            (FinishReason::Length, r#""length""#),
            (FinishReason::Stop, r#""stop""#),
            (FinishReason::Cancelled, r#""cancelled""#),
            (FinishReason::ContentFilter, r#""content_filter""#),
            (
                FinishReason::Error("boom".to_string()),
                r#"{"error":"boom"}"#,
            ),
        ];
        for (reason, expected) in cases {
            assert_eq!(serde_json::to_string(&reason).unwrap(), expected);
        }
    }

    #[test]
    fn test_finish_reason_deserializes_every_producer_form() {
        let cases = [
            (r#""eos""#, FinishReason::EoS),
            (r#""length""#, FinishReason::Length),
            (r#""stop""#, FinishReason::Stop),
            (r#""cancelled""#, FinishReason::Cancelled),
            (r#""abort""#, FinishReason::Cancelled),
            (r#""content_filter""#, FinishReason::ContentFilter),
            // Rust producers (the `Serialize` form).
            (r#"{"error":"boom"}"#, FinishReason::Error("boom".into())),
            // Python engine adapters (the `Display` form).
            (r#""error: boom""#, FinishReason::Error("boom".into())),
            // A message that itself contains "error: " must survive intact.
            (
                r#""error: CustomEncoder failed: error: nested""#,
                FinishReason::Error("CustomEncoder failed: error: nested".into()),
            ),
        ];
        for (json, expected) in cases {
            assert_eq!(
                serde_json::from_str::<FinishReason>(json).unwrap(),
                expected,
                "deserializing {json}"
            );
        }
    }

    /// The defect this guards: a backend's request-level message reaching the
    /// frontend inside a terminal chunk rather than failing the whole response.
    #[test]
    fn test_engine_output_carries_string_form_error_message() {
        use dynamo_runtime::protocols::maybe_error::MaybeError;

        let chunk = r#"{"token_ids":[],"finish_reason":"error: CustomEncoder failed: placeholder tokens (0) != image tensors (1)"}"#;
        let output: llm_backend::LLMEngineOutput = serde_json::from_str(chunk).unwrap();
        let err = output.err().expect("error finish reason must surface");
        assert!(
            err.to_string().contains("placeholder tokens (0)"),
            "message was dropped: {err}"
        );
    }

    #[test]
    fn test_finish_reason_accepts_bare_error_from_msgpack() {
        let msgpack = rmp_serde::to_vec_named("error").unwrap();
        assert_eq!(
            rmp_serde::from_slice::<FinishReason>(&msgpack).unwrap(),
            FinishReason::Error("backend emitted finish_reason=error without a message".into())
        );
    }

    #[test]
    fn test_finish_reason_rejects_unknown_forms() {
        for json in [
            r#""nonsense""#,
            r#"{"nonsense":"boom"}"#,
            r#"{"error":"a","stop":"b"}"#,
            "{}",
            "17",
        ] {
            assert!(
                serde_json::from_str::<FinishReason>(json).is_err(),
                "{json} should not deserialize"
            );
        }
    }

    #[test]
    fn test_finish_reason_round_trips_through_json_and_msgpack() {
        for reason in all_finish_reasons() {
            let json = serde_json::to_string(&reason).unwrap();
            assert_eq!(
                serde_json::from_str::<FinishReason>(&json).unwrap(),
                reason,
                "json round trip"
            );

            let msgpack = rmp_serde::to_vec_named(&reason).unwrap();
            assert_eq!(
                rmp_serde::from_slice::<FinishReason>(&msgpack).unwrap(),
                reason,
                "msgpack round trip"
            );
        }
    }

    /// `Display` and `FromStr` are the string convention; keeping them mutually
    /// inverse is what lets the tolerant reader defer to `FromStr`.
    #[test]
    fn test_finish_reason_display_round_trips_through_from_str() {
        for reason in all_finish_reasons() {
            let rendered = reason.to_string();
            assert_eq!(
                rendered.parse::<FinishReason>().unwrap(),
                reason,
                "{rendered} did not round trip"
            );
        }
    }

    #[test]
    fn test_completion_context_into_prompt_type() {
        let prompt = "Hello, world!".to_string();
        let system_prompt = "This is a system prompt.".to_string();
        let context = CompletionContext::with_system_prompt(prompt.clone(), system_prompt.clone());
        let prompt_type: PromptType = context.into();

        if let PromptType::Completion(completion_context) = prompt_type {
            assert_eq!(completion_context.prompt, prompt);
            assert_eq!(completion_context.system_prompt, Some(system_prompt));
        } else {
            panic!("Expected a Completion variant");
        }
    }

    #[test]
    fn test_guided_decoding_options_new_and_exclusive() {
        // Only JSON set
        let json_val = serde_json::json!({"type": "object"});
        let backend = Some("xgrammar".to_string());
        let opts = GuidedDecodingOptions::validated(
            Some(json_val.clone()),
            None,
            None,
            None,
            backend.clone(),
            None,
            None,
        );
        assert!(opts.is_ok());
        let opts = opts.unwrap();
        assert_eq!(opts.json, Some(json_val));
        assert!(opts.regex.is_none());
        assert!(opts.choice.is_none());
        assert!(opts.grammar.is_none());
        assert_eq!(opts.backend, backend);
        assert!(opts.whitespace_pattern.is_none());
        assert!(opts.structural_tag.is_none());

        // Only regex set
        let regex = Some(r"\d+".to_string());
        let opts =
            GuidedDecodingOptions::validated(None, regex.clone(), None, None, None, None, None);
        assert!(opts.is_ok());
        let opts = opts.unwrap();
        assert_eq!(opts.regex, regex);
        assert!(opts.json.is_none());
        assert!(opts.choice.is_none());
        assert!(opts.grammar.is_none());
        assert!(opts.whitespace_pattern.is_none());

        // Only choice set
        let choice = Some(vec!["A".to_string(), "B".to_string()]);
        let opts =
            GuidedDecodingOptions::validated(None, None, choice.clone(), None, None, None, None);
        assert!(opts.is_ok());
        let opts = opts.unwrap();
        assert_eq!(opts.choice, choice);
        assert!(opts.json.is_none());
        assert!(opts.regex.is_none());
        assert!(opts.grammar.is_none());
        assert!(opts.whitespace_pattern.is_none());

        // Only grammar set
        let grammar = Some("root ::= 'yes' | 'no'".to_string());
        let opts =
            GuidedDecodingOptions::validated(None, None, None, grammar.clone(), None, None, None);
        assert!(opts.is_ok());
        let opts = opts.unwrap();
        assert_eq!(opts.grammar, grammar);
        assert!(opts.json.is_none());
        assert!(opts.regex.is_none());
        assert!(opts.choice.is_none());
        assert!(opts.whitespace_pattern.is_none());

        // Only whitespace_pattern set
        let whitespace_pattern = Some(r"\s+".to_string());
        let opts = GuidedDecodingOptions::validated(
            None,
            None,
            None,
            None,
            None,
            whitespace_pattern.clone(),
            None,
        );
        assert!(opts.is_ok());
        let opts = opts.unwrap();
        assert_eq!(opts.whitespace_pattern, whitespace_pattern);
        assert!(opts.json.is_none());
        assert!(opts.regex.is_none());
        assert!(opts.choice.is_none());
        assert!(opts.grammar.is_none());

        // Only structural_tag set
        let structural_tag = Some(serde_json::json!({"type": "structural_tag"}));
        let opts = GuidedDecodingOptions::validated(
            None,
            None,
            None,
            None,
            None,
            None,
            structural_tag.clone(),
        );
        assert!(opts.is_ok());
        let opts = opts.unwrap();
        assert_eq!(opts.structural_tag, structural_tag);
        assert!(opts.json.is_none());
        assert!(opts.regex.is_none());
        assert!(opts.choice.is_none());
        assert!(opts.grammar.is_none());
        assert!(opts.whitespace_pattern.is_none());

        // Multiple fields set (should error)
        let opts = GuidedDecodingOptions::validated(
            Some(serde_json::json!({})),
            Some(r"\d+".to_string()),
            None,
            None,
            None,
            None,
            None,
        );
        assert!(opts.is_err());

        let opts = GuidedDecodingOptions::validated(
            None,
            Some(r"\d+".to_string()),
            Some(vec!["A".to_string()]),
            None,
            None,
            None,
            None,
        );
        assert!(opts.is_err());

        let opts = GuidedDecodingOptions::validated(
            Some(serde_json::json!({})),
            None,
            Some(vec!["A".to_string()]),
            Some("root ::= 'yes'".to_string()),
            None,
            None,
            None,
        );
        assert!(opts.is_err());

        // All fields None (should be ok, but not useful)
        let opts = GuidedDecodingOptions::validated(None, None, None, None, None, None, None);
        assert!(opts.is_ok());
    }

    #[test]
    fn test_guided_decoding_options_from_optional() {
        // All None returns Ok(None)
        let opts = GuidedDecodingOptions::from_optional(None, None, None, None, None, None, None);
        assert!(opts.is_ok());
        assert!(opts.unwrap().is_none());

        // Only one set returns Ok(Some)
        let regex = Some(r"\w+".to_string());
        let opts =
            GuidedDecodingOptions::from_optional(None, regex.clone(), None, None, None, None, None);
        assert!(opts.is_ok());
        let val = opts.unwrap();
        assert!(val.is_some());
        let val = val.unwrap();
        assert_eq!(val.regex, regex);

        // Only structural_tag set returns Ok(Some)
        let structural_tag = Some(serde_json::json!({"type": "structural_tag"}));
        let opts = GuidedDecodingOptions::from_optional(
            None,
            None,
            None,
            None,
            None,
            None,
            structural_tag.clone(),
        );
        assert!(opts.is_ok());
        let val = opts.unwrap();
        assert!(val.is_some());
        let val = val.unwrap();
        assert_eq!(val.structural_tag, structural_tag);

        // Multiple set returns Err
        let opts = GuidedDecodingOptions::from_optional(
            Some(serde_json::json!({})),
            Some(r"\d+".to_string()),
            None,
            None,
            None,
            None,
            None,
        );
        assert!(opts.is_err());

        // Choice set but empty vector should not count as set
        let opts =
            GuidedDecodingOptions::from_optional(None, None, Some(vec![]), None, None, None, None);
        assert!(opts.is_ok());
        let val = opts.unwrap();
        assert!(val.is_none());

        // whitespace_pattern modifies a constraint rather than being one, so on its own it
        // must not engage guided decoding. Returning Some here would hand the backend a
        // constraint-less object, which vLLM rejects and which disables request migration.
        let opts = GuidedDecodingOptions::from_optional(
            None,
            None,
            None,
            None,
            None,
            Some(r"[\n ]?".to_string()),
            None,
        );
        assert!(opts.is_ok());
        let val = opts.unwrap();
        assert!(val.is_none());

        // Choice set with non-empty vector
        let opts = GuidedDecodingOptions::from_optional(
            None,
            None,
            Some(vec!["A".to_string()]),
            None,
            None,
            None,
            None,
        );
        assert!(opts.is_ok());
        let val = opts.unwrap();
        assert!(val.is_some());
        let val = val.unwrap();
        assert_eq!(val.choice, Some(vec!["A".to_string()]));
    }

    #[test]
    fn test_guided_decoding_conflict_is_typed_and_bounded() {
        let large_schema = serde_json::json!({
            "type": "object",
            "description": "x".repeat(1_200_000),
        });
        let error = GuidedDecodingOptions::validated(
            Some(large_schema),
            Some("a+".to_string()),
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap_err();

        let dynamo_error = error
            .downcast_ref::<dynamo_runtime::error::DynamoError>()
            .expect("guided-decoding conflicts must remain typed for HTTP 400 mapping");
        assert_eq!(
            dynamo_error.error_type(),
            dynamo_runtime::error::ErrorType::InvalidArgument
        );
        assert_eq!(
            dynamo_error.message(),
            "Only one guided-decoding constraint can be set; received: json, regex"
        );
    }

    #[test]
    fn test_guided_grammar_deep_nesting_rejected() {
        let grammar = "(".repeat(501) + "a" + &")".repeat(501);
        let result =
            GuidedDecodingOptions::validated(None, None, None, Some(grammar), None, None, None);
        let error = result.unwrap_err();
        let dynamo_error = error
            .downcast_ref::<dynamo_runtime::error::DynamoError>()
            .expect("guided grammar depth must remain typed for HTTP 400 mapping");
        assert_eq!(
            dynamo_error.error_type(),
            dynamo_runtime::error::ErrorType::InvalidArgument
        );
        assert!(dynamo_error.message().contains("nesting depth"));
    }

    #[test]
    fn test_guided_grammar_acceptable_nesting_ok() {
        let grammar = "(".repeat(500) + "a" + &")".repeat(500);
        let result =
            GuidedDecodingOptions::validated(None, None, None, Some(grammar), None, None, None);
        assert!(result.is_ok());
    }

    fn validate_grammar(grammar: &str) -> Result<GuidedDecodingOptions> {
        GuidedDecodingOptions::validated(
            None,
            None,
            None,
            Some(grammar.to_string()),
            None,
            None,
            None,
        )
    }

    fn assert_grammar_rejected(grammar: &str) {
        let error = validate_grammar(grammar)
            .expect_err("grammar whose root cannot terminate must be rejected");
        let dynamo_error = error
            .downcast_ref::<dynamo_runtime::error::DynamoError>()
            .expect("non-terminating guided grammar must remain typed for HTTP 400 mapping");
        assert_eq!(
            dynamo_error.error_type(),
            dynamo_runtime::error::ErrorType::InvalidArgument
        );
        assert!(
            dynamo_error.message().contains("guided_grammar"),
            "unexpected message: {}",
            dynamo_error.message()
        );
        assert!(dynamo_error.message().contains("`root`"));
    }

    // Engines accept these grammars but cannot complete any output for them.
    #[test]
    fn test_guided_grammar_without_base_case_rejected() {
        for grammar in [
            "root ::= root root",
            "root ::= a\na ::= b\nb ::= a",
            "root ::= (root)",
            "root ::= root+ | (\"x\" root)",
            "root ::= \"a\" item\nitem ::= item \"b\"",
        ] {
            assert_grammar_rejected(grammar);
        }
    }

    #[test]
    fn test_guided_grammar_with_base_case_accepted() {
        for grammar in [
            "root ::= \"a\"",
            "root ::= \"a\" root | \"a\"",
            "root ::= root \"a\" | \"a\"",
            "root ::= 'yes' | 'no'",
            "root ::= root*",
            "root ::= \"\"",
            "# a comment ::= root root\nroot ::= [a-z]+ (\",\" [0-9]{1,3})* ws? \"\\\"\" # trailing\nws ::= [ \\t\\n]*",
            "root ::= item{0,2} \"x\"\nitem ::= item",
            "root ::= \"a\"\nunused ::= unused unused",
            "root ::= undefined_rule root | undefined_rule",
            "item ::= item item",
            "start: \"a\"",
            "root ::= root (= \"lookahead\")",
            "root ::= \"unterminated root root",
        ] {
            assert!(
                validate_grammar(grammar).is_ok(),
                "grammar should be accepted: {grammar:?}"
            );
        }
    }

    #[test]
    fn test_guided_grammar_long_rule_chain() {
        let rules = 5000;
        let chain = (0..rules)
            .map(|i| format!("r{i} ::= r{}", i + 1))
            .collect::<Vec<_>>()
            .join("\n");
        let grammar = format!("root ::= r0\n{chain}");

        assert!(validate_grammar(&format!("{grammar}\nr{rules} ::= \"end\"")).is_ok());
        assert_grammar_rejected(&format!("{grammar}\nr{rules} ::= r0"));
    }

    // The `]` inside each literal lowers the byte-level nesting count, so only the
    // scanner's own group limit keeps this from overflowing the stack.
    #[test]
    fn test_guided_grammar_deep_groups_hidden_by_literals_accepted() {
        let grammar = format!("root ::= {}", "(\"]\" ".repeat(100_000));
        assert!(validate_grammar(&grammar).is_ok());
    }
}
