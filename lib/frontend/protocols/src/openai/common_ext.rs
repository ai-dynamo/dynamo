// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use derive_builder::Builder;
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;
use validator::Validate;

use crate::worker::GuidedDecodingOptions;

/// Common extensions for OpenAI API requests that are not part of the standard OpenAI spec
/// but are commonly needed across different request types.
#[derive(ToSchema, Serialize, Deserialize, Builder, Validate, Debug, Clone, Default)]
pub struct CommonExt {
    /// If true, the model will ignore the end of string token and generate to max_tokens.
    /// This field can also be specified in nvext, but the root-level value takes precedence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub ignore_eos: Option<bool>,

    /// Request the engine's configured watermark or opt out. Omit to use its default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub watermarking: Option<bool>,

    /// The minimum number of tokens to generate.
    /// This is a common parameter needed across different request types.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub min_tokens: Option<u32>,

    /// Integer that controls the number of top tokens to consider. Set to -1 or 0 to consider all
    /// tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub top_k: Option<i32>,

    /// Relative probability floor
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub min_p: Option<f32>,

    /// How much to penalize tokens based on how frequently they occur in the text.
    /// A value of 1 means no penalty, while values larger than 1 discourage and values smaller encourage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub repetition_penalty: Option<f32>,

    /// include_stop_str_in_output
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub include_stop_str_in_output: Option<bool>,

    /// vLLM's `return_token_ids`: return the token ids alongside the generated
    /// text. Chat puts `prompt_token_ids` at the response root and `token_ids`
    /// on each choice; `/v1/completions` puts BOTH on each choice. In streaming,
    /// `prompt_token_ids` rides the first chunk only and `token_ids` carries the
    /// per-chunk delta. Matches vLLM's OpenAI server
    /// (entrypoints/openai/{chat_completion,completion}/protocol.py).
    ///
    /// Flattened into both request types, so one field serves both endpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub return_token_ids: Option<bool>,

    /// Guided Decoding Options
    /// If specified, the output will be a JSON object. Can be a string, an object, or null.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub guided_json: Option<serde_json::Value>,

    /// If specified, the output will follow the regex pattern. Can be a string or null.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub guided_regex: Option<String>,

    /// If specified, the output will follow the context-free grammar. Can be a string or null.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub guided_grammar: Option<String>,

    /// If specified, the output will be exactly one of the choices.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub guided_choice: Option<Vec<String>>,

    /// If specified, the backend to use for guided decoding, can be backends like xgrammar or custom guided decoding backend
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub guided_decoding_backend: Option<String>,

    /// If specified, the output will follow the whitespace pattern. Can be a string or null.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub guided_whitespace_pattern: Option<String>,

    /// Whether to skip special tokens in the decoded output.
    /// When true, special tokens (like EOS, BOS, PAD) are removed from the output text.
    /// When false, special tokens are included in the output text.
    /// Defaults to false if not specified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub skip_special_tokens: Option<bool>,

    /// Number of log probabilities to return per prompt token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[builder(default, setter(strip_option))]
    pub prompt_logprobs: Option<u32>,

    /// If true, append the assistant generation prompt after the last message.
    /// Defaults to true when omitted, matching vLLM 0.27.1 and the Python
    /// frontend (HuggingFace Transformers defaults this flag to false).
    /// Incompatible with `continue_final_message`. Chat-only: runtime-rejected
    /// on `/v1/completions`. Hidden from the shared OpenAPI schema so
    /// completions does not advertise these fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(ignore)]
    #[builder(default, setter(strip_option))]
    pub add_generation_prompt: Option<bool>,

    /// If true, leave the last message open so the model continues that turn
    /// instead of starting a new one. Any final message role can be continued.
    /// Incompatible with omitted or `true` `add_generation_prompt` (vLLM 0.27.1
    /// finalizes the omitted field to true). Chat-only: runtime-rejected on
    /// `/v1/completions`. Hidden from the shared OpenAPI schema so completions
    /// does not advertise these fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schema(ignore)]
    #[builder(default, setter(strip_option))]
    pub continue_final_message: Option<bool>,
}

/// Schema-only view of common extensions for the chat endpoint.
///
/// The runtime type remains `CommonExt`. Its shared schema omits these two
/// fields because completions rejects them; the chat request must expose them.
#[derive(ToSchema)]
#[allow(dead_code)]
pub(crate) struct ChatCommonExt {
    #[serde(flatten)]
    common: CommonExt,
    /// Append the assistant generation prompt after the last message.
    /// Defaults to true when omitted or null. Incompatible with
    /// `continue_final_message=true`; set this explicitly to false to continue.
    #[schema(default = true)]
    add_generation_prompt: Option<bool>,
    /// Continue the final message rather than starting a new assistant turn.
    /// Any final message role can be continued. Requires an explicit
    /// `add_generation_prompt=false`; omission or null defaults that flag to true.
    continue_final_message: Option<bool>,
}

pub(crate) fn extract_guided_decoding_options(
    request: &impl CommonExtProvider,
) -> anyhow::Result<Option<GuidedDecodingOptions>> {
    let guided_whitespace_pattern = request.get_guided_whitespace_pattern();
    GuidedDecodingOptions::from_optional(
        request.get_guided_json(),
        request.get_guided_regex(),
        request.get_guided_choice(),
        request.get_guided_grammar(),
        request.get_guided_decoding_backend(),
        guided_whitespace_pattern.clone(),
        None,
    )
}

impl CommonExt {
    pub fn builder() -> CommonExtBuilder {
        CommonExtBuilder::default()
    }
}

/// Trait for types that provide CommonExt fields
pub trait CommonExtProvider {
    /// Get a reference to the CommonExt struct if available
    fn common_ext(&self) -> Option<&CommonExt>;

    /// Guided Decoding Options
    fn get_guided_json(&self) -> Option<serde_json::Value>;
    fn get_guided_regex(&self) -> Option<String>;
    fn get_guided_grammar(&self) -> Option<String>;
    fn get_guided_choice(&self) -> Option<Vec<String>>;
    fn get_guided_decoding_backend(&self) -> Option<String>;
    #[allow(unused)] // Not used
    fn get_guided_whitespace_pattern(&self) -> Option<String>;

    /// Other sampling Options
    fn get_top_k(&self) -> Option<i32>;
    fn get_min_p(&self) -> Option<f32>;
    fn get_repetition_penalty(&self) -> Option<f32>;
    fn get_include_stop_str_in_output(&self) -> Option<bool>;

    /// Output Options
    fn get_skip_special_tokens(&self) -> Option<bool>;

    /// Number of prompt logprobs to request from the engine.
    fn get_prompt_logprobs_count(&self) -> Option<u32> {
        None
    }

    /// Whether to continue the last message instead of starting a new turn.
    fn get_continue_final_message(&self) -> Option<bool> {
        self.common_ext()
            .and_then(|common| common.continue_final_message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use serde_json;

    /// The pre-`return_token_ids` reader: the fields an older frontend or a
    /// worker pulls back off this payload. Deliberately not
    /// `deny_unknown_fields` -- tolerating an unknown key is the property the
    /// new field rides on, and this pins it.
    #[derive(Debug, Deserialize, PartialEq)]
    struct LegacyCommonExt {
        #[serde(default)]
        ignore_eos: Option<bool>,
        #[serde(default)]
        min_tokens: Option<u32>,
        #[serde(default)]
        skip_special_tokens: Option<bool>,
    }

    /// Cross-version: an older peer's payload reads into the new type, and the
    /// new type's output reads back into the old shape.
    #[test]
    fn return_token_ids_is_compatible_in_both_directions() {
        let old_shape = serde_json::json!({"ignore_eos": true, "min_tokens": 4});
        let new: CommonExt = serde_json::from_value(old_shape.clone()).unwrap();
        assert_eq!(new.ignore_eos, Some(true));
        assert_eq!(
            new.return_token_ids, None,
            "an absent field must not acquire a value"
        );

        // A request that did not opt in is byte-identical on the wire, so a peer
        // that rejects unknown fields sees nothing new until a client asks.
        assert_eq!(serde_json::to_value(&new).unwrap(), old_shape);

        // Populated: the older reader keeps every field it knows and ignores the
        // one it does not.
        let populated = CommonExt {
            return_token_ids: Some(true),
            ..new
        };
        let wire = serde_json::to_value(&populated).unwrap();
        assert_eq!(wire["return_token_ids"], serde_json::json!(true));
        assert_eq!(
            serde_json::from_value::<LegacyCommonExt>(wire).unwrap(),
            LegacyCommonExt {
                ignore_eos: Some(true),
                min_tokens: Some(4),
                skip_special_tokens: None,
            }
        );
    }

    /// The field is flattened, so it reaches a worker at the ROOT of the request
    /// it reads (`request["return_token_ids"]`), not under a `common` key.
    #[test]
    fn return_token_ids_rides_the_request_root() {
        use crate::openai::chat_completions::NvCreateChatCompletionRequest;

        let body = serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "return_token_ids": true
        });
        let request: NvCreateChatCompletionRequest =
            serde_json::from_value(body).expect("request with the new field");
        assert_eq!(request.common.return_token_ids, Some(true));

        let wire = serde_json::to_value(&request).unwrap();
        assert_eq!(wire["return_token_ids"], serde_json::json!(true));
        assert!(
            wire.get("common").is_none(),
            "the field must stay flattened"
        );

        // An older frontend's request omits it, and the worker-facing wrapper
        // still deserializes.
        let old_body = serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}]
        });
        let old: NvCreateChatCompletionRequest = serde_json::from_value(old_body).unwrap();
        assert_eq!(old.common.return_token_ids, None);
        assert!(
            serde_json::to_value(&old)
                .unwrap()
                .get("return_token_ids")
                .is_none(),
            "an un-opted request must not emit the key"
        );
    }

    #[test]
    fn test_validation_min_tokens() {
        // Test that min_tokens with 0 is valid
        let common_ext = CommonExt {
            ignore_eos: None,
            watermarking: None,
            min_tokens: Some(0), // Should be valid (min = 0)
            top_k: None,
            min_p: None,
            repetition_penalty: None,
            include_stop_str_in_output: None,
            guided_json: None,
            guided_regex: None,
            guided_grammar: None,
            guided_choice: None,
            guided_decoding_backend: None,
            guided_whitespace_pattern: None,
            skip_special_tokens: None,
            prompt_logprobs: None,
            add_generation_prompt: None,
            continue_final_message: None,
            return_token_ids: None,
        };
        assert!(common_ext.validate().is_ok());
    }

    #[test]
    fn test_skip_special_tokens_serialization() {
        // Test that skip_special_tokens can be serialized and deserialized
        let common_ext = CommonExt::builder()
            .skip_special_tokens(true)
            .build()
            .unwrap();

        let json = serde_json::to_string(&common_ext).unwrap();
        let deserialized: CommonExt = serde_json::from_str(&json).unwrap();

        assert_eq!(deserialized.skip_special_tokens, Some(true));

        // Test with false value
        let common_ext = CommonExt::builder()
            .skip_special_tokens(false)
            .build()
            .unwrap();

        let json = serde_json::to_string(&common_ext).unwrap();
        let deserialized: CommonExt = serde_json::from_str(&json).unwrap();

        assert_eq!(deserialized.skip_special_tokens, Some(false));

        // Test that None is not serialized (skip_serializing_if = "Option::is_none")
        let common_ext = CommonExt::builder().build().unwrap();
        let json = serde_json::to_string(&common_ext).unwrap();
        assert!(!json.contains("skip_special_tokens"));
    }
}
