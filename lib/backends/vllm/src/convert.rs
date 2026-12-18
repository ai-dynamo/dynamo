// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, sync::Arc};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use dynamo_backend_common::{
    CompletionUsage, DisaggregationMode, DynamoError, GuidedDecodingOptions, KvHint, KvHintAction,
    LLMEngineOutput, MultimodalData, PrefillResult, PreprocessedRequest, PromptTokensDetails,
    StopReason, TopLogprob, usage,
};
use dynamo_frontend_protocols::worker::{preprocessed_mm_identifier, preprocessed_mm_routing_hash};
use serde::Deserialize;

use crate::client;
use dynamo_backend_common::transport::v14::PromptField;
use dynamo_backend_common::transport::{json_to_struct_v14, struct_to_json_v14};

/// Payload names and peer, used only to name the source in codec errors.
const PEER: &str = "vLLM";
const KV_TRANSFER_PARAMS: &str = "kv_transfer_params";
const EC_TRANSFER_PARAMS: &str = "ec_transfer_params";
const KV_HINT_PAYLOAD: &str = "kv_hints action payload";
/// Key of the session block of disaggregated speculative decoding, in `extra_args` and in
/// `kv_transfer_params`.
const DISAGG_SPEC_DECODE: &str = "disagg_spec_decode";
/// Key of the `disagg_spec_decode` block of a release request: a decode request that has no
/// draft session and only receives the blocks of a completed prefill transfer.
const RELEASE_ONLY: &str = "release_only";
use crate::proto as pb;

const VLLM_LOGPROB_FLOOR: f64 = -9999.0;
const MULTIMODAL_PROMPT_TOKEN_IDS_KEY: &str = "_dynamo_sidecar_multimodal_prompt_token_ids";
const MM_HASHES_KEY: &str = "mm_hashes";
const IMAGE_URL_KEY: &str = "image_url";
const VIDEO_URL_KEY: &str = "video_url";
const AUDIO_URL_KEY: &str = "audio_url";
// Must match DYNAMO_CACHE_SALT_PREFIX in lib/router/kv-events/src/zmq_wire/extra_keys.rs.
const DYNAMO_CACHE_SALT_PREFIX: &str = "dynamo-cache-salt:";

const MAX_PREPROCESSED_MM_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct VllmTitoFeatures {
    mm_hashes: BTreeMap<String, Vec<String>>,
    mm_placeholders: BTreeMap<String, Vec<VllmTitoPlaceholder>>,
    kwargs_data: BTreeMap<String, Vec<String>>,
    #[serde(default, rename = "mm_metadata")]
    _mm_metadata: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct VllmTitoPlaceholder {
    offset: u64,
    length: u64,
    #[serde(default)]
    is_embed: Option<Vec<bool>>,
}

fn request_has_raw_media(request: &PreprocessedRequest) -> bool {
    request
        .multi_modal_data
        .as_ref()
        .is_some_and(|media| media.values().any(|items| !items.is_empty()))
}

fn request_has_preprocessed_media(request: &PreprocessedRequest) -> bool {
    request
        .extra_args
        .as_ref()
        .and_then(serde_json::Value::as_object)
        .and_then(|extra| extra.get("vllm_tito"))
        .and_then(serde_json::Value::as_object)
        .and_then(|envelope| envelope.get("features"))
        .is_some_and(|features| !features.is_null())
}

pub(crate) fn request_has_multimodal_input(request: &PreprocessedRequest) -> bool {
    request_has_raw_media(request) || request_has_preprocessed_media(request)
}

pub(crate) fn build_generate_request(
    mut request: PreprocessedRequest,
    request_id: String,
    mode: DisaggregationMode,
    use_json_hints: bool,
) -> Result<pb::GenerateRequest, DynamoError> {
    validate_request(&request, mode)?;
    validate_multimodal_cache_uuids(&request)?;
    // Native envelopes may only carry controls preserved by the typed request.
    if !mode.is_prefill()
        && !mode.is_encode()
        && let Some(sampling) = vllm_tito_sampling(&request.extra_args)?
    {
        if sampling_bool(sampling, "return_token_ids")? == Some(false) {
            return Err(client::invalid_argument(
                "extra_args.vllm_tito.sampling_params.return_token_ids must be true for vLLM gRPC",
            ));
        }
        if let Some(key) = sampling.keys().find(|key| {
            !matches!(
                key.as_str(),
                "temperature"
                    | "top_p"
                    | "top_k"
                    | "seed"
                    | "max_tokens"
                    | "min_tokens"
                    | "min_p"
                    | "frequency_penalty"
                    | "presence_penalty"
                    | "repetition_penalty"
                    | "stop_token_ids"
                    | "ignore_eos"
                    | "logprobs"
                    | "prompt_logprobs"
                    // Accepted but unused: the frontend decodes output.
                    | "skip_special_tokens"
                    | "return_token_ids"
                    | "skip_reading_prefix_cache"
            )
        }) {
            return Err(client::invalid_argument(format!(
                "extra_args.vllm_tito.sampling_params.{key} is not supported by the sidecar; use the chat/completions API"
            )));
        }
    }

    // As in the Python worker, the decode leg of a prefill handoff gets no hint.
    let kv_hints = match mode {
        DisaggregationMode::Aggregated | DisaggregationMode::Prefill => request
            .kv_hint
            .take()
            .map(|hint| kv_hint_to_proto(hint, use_json_hints)),
        DisaggregationMode::Decode | DisaggregationMode::Encode => None,
    };

    let has_raw_media = request_has_raw_media(&request);
    let has_preprocessed_media = request_has_preprocessed_media(&request);
    let has_raw_media_metadata = has_raw_media
        || request
            .multi_modal_uuids
            .as_ref()
            .is_some_and(|uuids| uuids.values().any(|items| !items.is_empty()));
    if has_raw_media && has_preprocessed_media {
        return Err(client::invalid_argument(
            "raw multimodal data and preprocessed features cannot be mixed",
        ));
    }
    let has_media = has_raw_media || has_preprocessed_media;
    let has_images = request
        .multi_modal_data
        .as_ref()
        .and_then(|media| media.get(IMAGE_URL_KEY))
        .is_some_and(|items| !items.is_empty());
    let forwarded_image_uuids = if has_images {
        forwarded_image_uuids(&request)?
    } else {
        None
    };
    let raw_media = if has_raw_media_metadata {
        build_media(&mut request, forwarded_image_uuids.as_deref())?
    } else {
        Vec::new()
    };
    let prompt_token_count = request.token_ids.len();
    let mut prefill_result = request.prefill_result;
    let token_ids = Arc::unwrap_or_clone(request.token_ids);
    if mode.is_decode() && has_media {
        // Remove sidecar-private prefill metadata before the KV handoff is
        // serialized to vLLM. Decode rebuilds the expanded prompt and
        // multimodal positions from the original prompt and media while NIXL
        // supplies the prompt KV.
        strip_multimodal_prompt_token_ids(&mut prefill_result);
    }
    let prompt_logprobs = request.output_options.prompt_logprobs;
    let output_logprobs = request.output_options.logprobs;
    let max_new_tokens = if mode.is_prefill() || mode.is_encode() {
        1
    } else {
        request.stop_conditions.max_tokens.unwrap_or(0)
    };
    let min_new_tokens = if mode.is_prefill() || mode.is_encode() {
        1
    } else {
        request.stop_conditions.min_tokens.unwrap_or(0)
    };
    let mut routing = request.routing;
    let dynamo_priority = routing
        .as_ref()
        .and_then(|routing| routing.priority)
        .unwrap_or(0);
    let priority = dynamo_priority.saturating_neg();
    let lora_name = routing
        .as_mut()
        .and_then(|routing| routing.lora_name.take())
        .unwrap_or_default();
    let cache_salt = routing
        .as_mut()
        .and_then(|routing| routing.cache_namespace.take());

    let sampling = request.sampling_options;
    let stop_conditions = request.stop_conditions;
    let encoder_result = request.encoder_result;
    let mut extra_args = request.extra_args;
    // The Python worker uses this frontend marker; gRPC keeps its own defaults.
    if let Some(serde_json::Value::Object(extra)) = extra_args.as_mut()
        && extra
            .get("request_type")
            .and_then(serde_json::Value::as_str)
            == Some("completions")
    {
        extra.remove("request_type");
    }
    let features = consume_vllm_tito(&mut extra_args)?;
    let routing_hashes = consume_preprocessed_mm_routing_hashes(&mut extra_args)?;
    if features.is_none() && routing_hashes.is_some() {
        return Err(client::invalid_argument(
            "dynamo_mm_routing_hashes requires preprocessed multimodal features",
        ));
    }
    let media = if let Some(features) = features {
        build_preprocessed_media(
            features,
            prompt_token_count,
            routing_hashes.as_deref(),
            &lora_name,
        )?
    } else {
        raw_media
    };
    if mode.is_encode()
        && media
            .iter()
            .any(|item| !matches!(item.modality(), pb::Modality::Image | pb::Modality::Video))
    {
        return Err(client::invalid_argument(
            "encode requests support image and video media only",
        ));
    }
    consume_redundant_nvext(&mut extra_args, cache_salt.as_deref())?;
    if has_media && let Some(serde_json::Value::Object(extra)) = extra_args.as_mut() {
        // These fields are already represented by token_ids and media.
        extra.remove("messages");
        extra.remove("formatted_prompt");
        extra.remove(MM_HASHES_KEY);
    }
    let engine_reasoning_gate = take_engine_reasoning_gate(&mut extra_args)?;
    let SamplingExtensions {
        bad_words_token_ids,
        allowed_token_ids,
    } = take_sampling_extensions(&mut extra_args)?;
    let kv = build_kv_parameters(extra_args, prefill_result, encoder_result, cache_salt, mode)?;

    Ok(pb::GenerateRequest {
        request_id,
        model: String::new(),
        prompt: Some(pb::generate_request::Prompt::TokenIds(pb::TokenIds {
            ids: token_ids,
        })),
        temperature: sampling.temperature.or(Some(1.0)),
        sampling: Some(pb::RandomSampling {
            num_sequences: 1,
            top_k: normalize_top_k(sampling.top_k)?,
            top_p: sampling.top_p,
            min_p: sampling.min_p,
            seed: sampling.seed,
        }),
        decoding: Some(pb::DecodingParameters {
            presence_penalty: sampling.presence_penalty,
            frequency_penalty: sampling.frequency_penalty,
            repetition_penalty: sampling.repetition_penalty,
            logit_bias: sampling.logit_bias.unwrap_or_default(),
            allowed_token_ids,
            legacy_structured_output: structured_output(sampling.guided_decoding)?,
            bad_words_token_ids,
            structured_output: None,
            repetition_detection: None,
        }),
        stopping: Some(pb::StoppingCriteria {
            max_new_tokens,
            min_new_tokens,
            stop_token_ids: stop_token_ids(
                stop_conditions.stop_token_ids,
                stop_conditions.stop_token_ids_hidden,
                stop_conditions.stop_token_ids_visible,
            ),
            // Frontend matches stop strings; vLLM must not end output earlier.
            stop_strings: Vec::new(),
            include_stop_strings: false,
            ignore_eos: stop_conditions.ignore_eos.unwrap_or(false),
            thinking_token_budget: stop_conditions.max_thinking_tokens.map(i64::from),
        }),
        response: Some(pb::ResponseOptions {
            prompt_token_ids: prompt_logprobs.is_some() || (has_media && mode.is_prefill()),
            prompt_logprobs: prompt_logprobs.is_some(),
            prompt_candidates: prompt_logprobs.map(top_n_candidates).transpose()?,
            output_text: Some(false),
            output_token_ids: true,
            output_logprobs: output_logprobs.is_some(),
            output_candidates: output_logprobs.map(top_n_candidates).transpose()?,
            // Only vLLM's text uses this; the frontend applies the request's
            // skip_special_tokens when it decodes.
            skip_special_tokens: None,
            prompt_media: false,
        }),
        kv: Some(kv),
        truncate_prompt_tokens: 0,
        priority,
        session_id: None,
        media,
        lora_name,
        watermarking: None,
        engine_reasoning_gate,
        media_io_kwargs: None,
        stream_interval: None,
        kv_hints,
        extra_args_json: None,
    })
}

/// Lowers the router's hint to vLLM's envelope. vLLM reads each action's
/// payload by its type.
///
/// vLLM 0.36 and later read `payload_json`, which carries 64-bit integers
/// such as block hashes losslessly. Older servers only read
/// `google.protobuf.Struct`, whose numbers are doubles, so an integer above
/// 2^53 cannot pass exactly and that advisory action is dropped.
fn kv_hint_to_proto(hint: KvHint, use_json_payload: bool) -> pb::KvHintsEnvelope {
    let KvHint {
        protocol_version,
        message_id,
        actions,
    } = hint;
    let actions = actions
        .into_iter()
        .filter_map(|action| {
            let KvHintAction {
                action_id,
                action_type,
                action_version,
                payload,
            } = action;
            let payload = serde_json::Value::Object(payload.into_iter().collect());
            let payload_encoding = if use_json_payload {
                match serde_json::to_string(&payload) {
                    Ok(json) => Some(pb::kv_hint_action::PayloadEncoding::PayloadJson(json)),
                    Err(error) => {
                        tracing::warn!(
                            %message_id, %action_id, %action_type, %error,
                            "Dropping a KV hint action that could not be encoded as JSON"
                        );
                        return None;
                    }
                }
            } else {
                match json_to_struct_v14(payload, KV_HINT_PAYLOAD) {
                    Ok(payload) => Some(pb::kv_hint_action::PayloadEncoding::Payload(payload)),
                    Err(error) => {
                        tracing::warn!(
                            %message_id, %action_id, %action_type, %error,
                            "Dropping a KV hint action that vLLM gRPC cannot carry exactly"
                        );
                        return None;
                    }
                }
            };
            Some(pb::KvHintAction {
                action_id,
                action_type,
                action_version,
                payload_encoding,
            })
        })
        .collect();
    pb::KvHintsEnvelope {
        protocol_version,
        message_id,
        actions,
    }
}

pub(crate) fn data_parallel_rank(
    request: &PreprocessedRequest,
    mode: DisaggregationMode,
) -> Option<u32> {
    request.routing.as_ref().and_then(|routing| match mode {
        DisaggregationMode::Encode => None,
        DisaggregationMode::Prefill => routing.prefill_dp_rank.or(routing.dp_rank),
        DisaggregationMode::Aggregated | DisaggregationMode::Decode => routing.dp_rank,
    })
}

fn vllm_tito_sampling(
    extra_args: &Option<serde_json::Value>,
) -> Result<Option<&serde_json::Map<String, serde_json::Value>>, DynamoError> {
    let Some(serde_json::Value::Object(extra)) = extra_args else {
        return Ok(None);
    };
    let Some(envelope) = extra.get("vllm_tito") else {
        return Ok(None);
    };
    let serde_json::Value::Object(envelope) = envelope else {
        return Err(client::invalid_argument(
            "extra_args.vllm_tito must be a JSON object",
        ));
    };
    let sampling = envelope.get("sampling_params").ok_or_else(|| {
        client::invalid_argument("extra_args.vllm_tito.sampling_params is required")
    })?;
    let serde_json::Value::Object(sampling) = sampling else {
        return Err(client::invalid_argument(
            "extra_args.vllm_tito.sampling_params must be a JSON object",
        ));
    };
    Ok(Some(sampling))
}

fn sampling_bool(
    sampling: &serde_json::Map<String, serde_json::Value>,
    field: &str,
) -> Result<Option<bool>, DynamoError> {
    match sampling.get(field) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(client::invalid_argument(format!(
            "extra_args.vllm_tito.sampling_params.{field} must be a boolean"
        ))),
    }
}

fn consume_vllm_tito(
    extra_args: &mut Option<serde_json::Value>,
) -> Result<Option<VllmTitoFeatures>, DynamoError> {
    let Some(serde_json::Value::Object(extra)) = extra_args.as_mut() else {
        return Ok(None);
    };
    let Some(envelope) = extra.remove("vllm_tito") else {
        return Ok(None);
    };
    let serde_json::Value::Object(mut envelope) = envelope else {
        return Err(client::invalid_argument(
            "extra_args.vllm_tito must be a JSON object",
        ));
    };
    for (key, value) in &envelope {
        let supported = matches!(
            key.as_str(),
            "request_id"
                | "sampling_params"
                | "model"
                | "stream"
                | "stream_options"
                | "cache_salt"
                | "priority"
                | "kv_transfer_params"
                | "features"
        );
        let nullable_renderer_metadata = value.is_null()
            && matches!(
                key.as_str(),
                "assistant_tokens_mask"
                    | "token_offsets"
                    | "content_parts"
                    | "return_token_ids"
                    | "ec_transfer_params"
            );
        if !supported && !nullable_renderer_metadata {
            return Err(client::invalid_argument(format!(
                "extra_args.vllm_tito.{key} is not supported by vLLM gRPC"
            )));
        }
    }
    let Some(features) = envelope.remove("features") else {
        return Ok(None);
    };
    if features.is_null() {
        return Ok(None);
    }
    serde_json::from_value(features).map(Some).map_err(|error| {
        client::invalid_argument(format!("extra_args.vllm_tito.features is invalid: {error}"))
    })
}

fn consume_preprocessed_mm_routing_hashes(
    extra_args: &mut Option<serde_json::Value>,
) -> Result<Option<Vec<String>>, DynamoError> {
    let Some(serde_json::Value::Object(extra)) = extra_args.as_mut() else {
        return Ok(None);
    };
    let Some(value) = extra.remove("dynamo_mm_routing_hashes") else {
        return Ok(None);
    };
    let hashes: Vec<String> = serde_json::from_value(value).map_err(|error| {
        client::invalid_argument(format!("dynamo_mm_routing_hashes is invalid: {error}"))
    })?;
    if hashes.iter().any(String::is_empty) {
        return Err(client::invalid_argument(
            "dynamo_mm_routing_hashes entries must not be empty",
        ));
    }
    Ok(Some(hashes))
}

/// The frontend adds these for vLLM's structured-output reasoning gate. Servers
/// before vllm-proto 0.6.0 can't confirm they read the gate, so the caller
/// drops them there. Returns whether the request carried any.
pub(crate) fn consume_reasoning_parser_args(extra_args: &mut Option<serde_json::Value>) -> bool {
    let Some(serde_json::Value::Object(extra)) = extra_args.as_mut() else {
        return false;
    };
    let kwargs = extra.remove("reasoning_parser_kwargs");
    let ended = extra.remove("reasoning_ended");
    [kwargs, ended]
        .into_iter()
        .flatten()
        .any(|value| !value.is_null())
}

/// Reject vllm-proto 0.5 generation controls for a server that doesn't report
/// 0.6.0 or later. Older schemas drop the new fields and read an explicit zero
/// `top_k` or `min_p` as "use the model default", so the request would succeed
/// without them.
pub(crate) fn require_proto_0_6_controls(
    request: &pb::GenerateRequest,
    proto_version: &str,
) -> Result<(), DynamoError> {
    let sampling = request.sampling.as_ref();
    let used = [
        (
            "bad_words_token_ids",
            request
                .decoding
                .as_ref()
                .is_some_and(|decoding| !decoding.bad_words_token_ids.is_empty()),
        ),
        (
            "max_thinking_tokens",
            request
                .stopping
                .as_ref()
                .is_some_and(|stopping| stopping.thinking_token_budget.is_some()),
        ),
        (
            "top_k=-1 or top_k=0",
            sampling.is_some_and(|sampling| sampling.top_k == Some(0)),
        ),
        (
            "min_p=0",
            sampling.is_some_and(|sampling| sampling.min_p == Some(0.0)),
        ),
    ];
    let Some((control, _)) = used.into_iter().find(|&(_, used)| used) else {
        return Ok(());
    };
    let reported = match proto_version {
        "" => "no version".to_string(),
        version => format!("vllm-proto {version}"),
    };
    Err(client::invalid_argument(format!(
        "{control} requires a vLLM gRPC server that reports vllm-proto 0.6.0 or later; this server reports {reported}"
    )))
}

fn take_engine_reasoning_gate(
    extra_args: &mut Option<serde_json::Value>,
) -> Result<Option<pb::EngineReasoningGate>, DynamoError> {
    let Some(serde_json::Value::Object(extra)) = extra_args.as_mut() else {
        return Ok(None);
    };
    let reasoning_ended = bool_extra(Some(extra), "reasoning_ended")?;
    extra.remove("reasoning_ended");
    // Keep the frontend's established envelope on the Dynamo wire. Only the
    // vLLM boundary unwraps it into the transitional proto 0.5 gate. The gate
    // carries only `chat_template_kwargs`, so other keys from newer frontends
    // (N-2) are ignored rather than failing every reasoning request.
    #[derive(Deserialize)]
    struct ReasoningParserKwargs {
        chat_template_kwargs: Option<serde_json::Map<String, serde_json::Value>>,
    }
    let chat_template_kwargs = extra
        .remove("reasoning_parser_kwargs")
        .filter(|value| !value.is_null())
        .map(|value| {
            serde_json::from_value::<ReasoningParserKwargs>(value).map_err(|error| {
                client::invalid_argument(format!("reasoning_parser_kwargs is invalid: {error}"))
            })
        })
        .transpose()?
        .and_then(|kwargs| kwargs.chat_template_kwargs)
        .map(|kwargs| json_to_struct_v14(kwargs.into(), "chat_template_kwargs"))
        .transpose()?;
    Ok(
        (reasoning_ended.is_some() || chat_template_kwargs.is_some()).then_some(
            pb::EngineReasoningGate {
                reasoning_ended,
                chat_template_kwargs_encoding: chat_template_kwargs
                    .map(pb::engine_reasoning_gate::ChatTemplateKwargsEncoding::ChatTemplateKwargs),
            },
        ),
    )
}

/// vLLM's defaults for `VLLM_MAX_NUM_BAD_WORDS` and
/// `VLLM_MAX_BAD_WORDS_TOTAL_TOKENS`. Its model runner enforces them inside the
/// engine worker, where an oversized request can fail the engine.
/// TODO: Remove these caps once vllm-rs rejects oversized bad-words lists
/// during request lowering (vllm-project/vllm#61933) and Dynamo's minimum vLLM
/// includes that check.
const MAX_BAD_WORDS: usize = 128;
const MAX_BAD_WORDS_TOKENS: usize = 1024;

#[derive(Default)]
struct SamplingExtensions {
    bad_words_token_ids: Vec<pb::TokenIds>,
    allowed_token_ids: Vec<u32>,
}

fn take_sampling_extensions(
    extra_args: &mut Option<serde_json::Value>,
) -> Result<SamplingExtensions, DynamoError> {
    let Some(serde_json::Value::Object(extra)) = extra_args.as_mut() else {
        return Ok(SamplingExtensions::default());
    };
    let Some(value) = extra.remove("sampling_options") else {
        return Ok(SamplingExtensions::default());
    };
    // The frontend forwards exactly these vLLM sampling fields.
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Passthrough {
        bad_words_token_ids: Option<Vec<Vec<u32>>>,
        allowed_token_ids: Option<Vec<u32>>,
        // Ignored, as in-process: vLLM never decodes and the frontend does.
        #[serde(rename = "detokenize")]
        _detokenize: Option<bool>,
        logprob_token_ids: Option<serde_json::Value>,
    }
    let passthrough: Passthrough = serde_json::from_value(value).map_err(|error| {
        client::invalid_argument(format!("extra_args.sampling_options is invalid: {error}"))
    })?;
    if passthrough.logprob_token_ids.is_some() {
        return Err(client::invalid_argument(
            "logprob_token_ids is not supported by vLLM gRPC",
        ));
    }
    if passthrough
        .allowed_token_ids
        .as_ref()
        .is_some_and(Vec::is_empty)
    {
        // An empty list would mean "unrestricted" on the wire.
        return Err(client::invalid_argument(
            "allowed_token_ids must not be empty",
        ));
    }
    let bad_words = passthrough.bad_words_token_ids.unwrap_or_default();
    if bad_words.iter().any(Vec::is_empty) {
        return Err(client::invalid_argument(
            "bad_words_token_ids sequences must not be empty",
        ));
    }
    if bad_words.len() > MAX_BAD_WORDS
        || bad_words.iter().map(Vec::len).sum::<usize>() > MAX_BAD_WORDS_TOKENS
    {
        return Err(client::invalid_argument(format!(
            "bad_words_token_ids allows at most {MAX_BAD_WORDS} sequences and {MAX_BAD_WORDS_TOKENS} tokens in total"
        )));
    }
    Ok(SamplingExtensions {
        bad_words_token_ids: bad_words
            .into_iter()
            .map(|ids| pb::TokenIds { ids })
            .collect(),
        allowed_token_ids: passthrough.allowed_token_ids.unwrap_or_default(),
    })
}

fn consume_redundant_nvext(
    extra_args: &mut Option<serde_json::Value>,
    cache_namespace: Option<&str>,
) -> Result<(), DynamoError> {
    let Some(serde_json::Value::Object(extra)) = extra_args.as_mut() else {
        return Ok(());
    };
    let remove_nvext = {
        let Some(serde_json::Value::Object(nvext)) = extra.get_mut("nvext") else {
            return Ok(());
        };
        if let Some(value) = nvext.remove("cache_salt") {
            let value = value
                .as_str()
                .filter(|value| !value.is_empty())
                .ok_or_else(|| {
                    client::invalid_argument(
                        "extra_args.nvext.cache_salt must be a non-empty string",
                    )
                })?;
            match cache_namespace {
                Some(expected) if value == expected => {}
                Some(expected) => {
                    return Err(client::invalid_argument(format!(
                        "extra_args.nvext.cache_salt `{value}` does not match routing.cache_namespace `{expected}`"
                    )));
                }
                None => {
                    return Err(client::invalid_argument(
                        "extra_args.nvext.cache_salt requires routing.cache_namespace",
                    ));
                }
            }
        }
        if let Some(token_in) = nvext.remove("token_in")
            && token_in != serde_json::Value::Bool(true)
        {
            return Err(client::invalid_argument(
                "extra_args.nvext.token_in must be true when present",
            ));
        }
        // These response fields are assembled by the frontend.
        if let Some(fields) = nvext.get_mut("extra_fields") {
            let fields = fields.as_array_mut().ok_or_else(|| {
                client::invalid_argument("extra_args.nvext.extra_fields must be an array")
            })?;
            fields.retain(|field| {
                !matches!(
                    field.as_str(),
                    Some(
                        "worker_id"
                            | "timing"
                            | "completion_token_ids"
                            | "prompt_token_ids"
                            | "prompt_logprobs"
                            | "detailed_finish_reason"
                            | "stop_reason"
                    )
                )
            });
            if fields.is_empty() {
                nvext.remove("extra_fields");
            }
        }
        nvext.is_empty()
    };
    if remove_nvext {
        extra.remove("nvext");
    }
    Ok(())
}

fn strip_multimodal_prompt_token_ids(prefill_result: &mut Option<PrefillResult>) {
    if let Some(params) = prefill_result
        .as_mut()
        .and_then(|result| result.disaggregated_params.as_object_mut())
    {
        params.remove(MULTIMODAL_PROMPT_TOKEN_IDS_KEY);
    }
}

fn media_source(modality: &str, source: String) -> Result<pb::media_item::Source, DynamoError> {
    if source.starts_with("data:") {
        Ok(pb::media_item::Source::DataUri(source))
    } else if source.starts_with("http://") || source.starts_with("https://") {
        Ok(pb::media_item::Source::Url(source))
    } else {
        Err(client::invalid_argument(format!(
            "vLLM gRPC {modality} input must use an http://, https://, or data: URI"
        )))
    }
}

fn validate_multimodal_cache_uuids(request: &PreprocessedRequest) -> Result<(), DynamoError> {
    let Some(uuids_by_modality) = request.multi_modal_uuids.as_ref() else {
        return Ok(());
    };
    for (modality, uuids) in uuids_by_modality {
        if modality != IMAGE_URL_KEY
            && uuids
                .iter()
                .any(|uuid| uuid.as_ref().is_some_and(|uuid| !uuid.is_empty()))
        {
            return Err(client::invalid_argument(format!(
                "multimodal cache UUIDs are supported only for {IMAGE_URL_KEY}; got non-empty multi_modal_uuids.{modality}"
            )));
        }
    }
    Ok(())
}

fn forwarded_image_uuids(
    request: &PreprocessedRequest,
) -> Result<Option<Vec<String>>, DynamoError> {
    let has_user_uuid = request
        .multi_modal_uuids
        .as_ref()
        .and_then(|by_modality| by_modality.get(IMAGE_URL_KEY))
        .is_some_and(|uuids| {
            uuids
                .iter()
                .any(|uuid| uuid.as_ref().is_some_and(|uuid| !uuid.is_empty()))
        });
    if has_user_uuid {
        return Ok(None);
    }

    let hashes = match request.extra_args.as_ref() {
        Some(serde_json::Value::Object(extra)) => extra.get(MM_HASHES_KEY),
        _ => None,
    };
    let Some(hashes) = hashes else {
        return Ok(None);
    };
    let hashes = hashes.as_array().ok_or_else(|| {
        client::invalid_argument("extra_args.mm_hashes must be an array of strings")
    })?;
    if hashes.is_empty() {
        return Ok(None);
    }
    hashes
        .iter()
        .enumerate()
        .map(|(index, hash)| {
            let hash = hash
                .as_str()
                .filter(|hash| !hash.is_empty())
                .ok_or_else(|| {
                    client::invalid_argument(format!(
                        "extra_args.mm_hashes[{index}] must be a non-empty string"
                    ))
                })?;
            let mut uuid = hash.to_string();
            if uuid.len() < 64 {
                uuid.extend(std::iter::repeat_n('0', 64 - uuid.len()));
            }
            Ok(uuid)
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

fn validate_media_uuid(uuid: &str) -> Result<(), DynamoError> {
    if uuid == "."
        || uuid == ".."
        || uuid
            .chars()
            .any(|character| matches!(character, '/' | '\\' | '\0'))
    {
        return Err(client::invalid_argument(
            "multimodal media uuid must be a safe identifier without path separators, NUL bytes, or dot path components",
        ));
    }
    Ok(())
}

fn build_media(
    request: &mut PreprocessedRequest,
    forwarded_uuids: Option<&[String]>,
) -> Result<Vec<pb::MediaItem>, DynamoError> {
    let Some(media_by_modality) = request.multi_modal_data.take().map(Arc::unwrap_or_clone) else {
        if request
            .multi_modal_uuids
            .as_ref()
            .is_some_and(|uuids| !uuids.is_empty())
        {
            return Err(client::invalid_argument(
                "multi_modal_uuids were provided without multi_modal_data",
            ));
        }
        return Ok(Vec::new());
    };

    let mut media = Vec::new();
    for (key, items) in media_by_modality {
        if items.is_empty() {
            continue;
        }
        let modality = match key.as_str() {
            IMAGE_URL_KEY => pb::Modality::Image,
            VIDEO_URL_KEY => pb::Modality::Video,
            AUDIO_URL_KEY => pb::Modality::Audio,
            _ => {
                return Err(client::invalid_argument(format!(
                    "vLLM gRPC does not support media modality `{key}`"
                )));
            }
        };
        let uuids = request
            .multi_modal_uuids
            .as_ref()
            .and_then(|by_modality| by_modality.get(&key));
        if let Some(uuids) = uuids
            && uuids.len() != items.len()
        {
            return Err(client::invalid_argument(format!(
                "multi_modal_uuids.{key} has {} entries for {} media items",
                uuids.len(),
                items.len()
            )));
        }
        if modality == pb::Modality::Image
            && let Some(uuids) = forwarded_uuids
            && uuids.len() != items.len()
        {
            return Err(client::invalid_argument(format!(
                "extra_args.mm_hashes has {} entries for {} media items",
                uuids.len(),
                items.len()
            )));
        }

        for (index, item) in items.into_iter().enumerate() {
            let source = match item {
                MultimodalData::Json(_) => {
                    return Err(client::invalid_argument(
                        "Custom JSON content requires a dynamo.vllm worker; the sidecar media transport does not support it",
                    ));
                }
                MultimodalData::Url(url) => media_source(&key, url.into())?,
                MultimodalData::RawUrl(source) => media_source(&key, source)?,
                MultimodalData::Decoded(_) => {
                    return Err(client::invalid_argument(
                        "vLLM sidecar cannot dereference pre-decoded RDMA media; configure URL passthrough",
                    ));
                }
                MultimodalData::UuidOnly(_) => {
                    return Err(client::invalid_argument(
                        "vLLM gRPC requires a media source and cannot resolve UUID-only media",
                    ));
                }
            };
            let uuid = if modality == pb::Modality::Image {
                uuids
                    .and_then(|uuids| uuids.get(index))
                    .and_then(Clone::clone)
                    .or_else(|| forwarded_uuids.and_then(|uuids| uuids.get(index)).cloned())
                    .unwrap_or_default()
            } else {
                String::new()
            };
            if !uuid.is_empty() {
                validate_media_uuid(&uuid)?;
            }
            media.push(pb::MediaItem {
                modality: modality as i32,
                source: Some(source),
                mime_type: String::new(),
                uuid,
            });
        }
    }
    Ok(media)
}

fn build_preprocessed_media(
    features: VllmTitoFeatures,
    prompt_token_count: usize,
    routing_hashes: Option<&[String]>,
    lora_name: &str,
) -> Result<Vec<pb::MediaItem>, DynamoError> {
    if features.mm_hashes.is_empty() {
        return Err(client::invalid_argument(
            "preprocessed multimodal features must not be empty",
        ));
    }
    if features
        .mm_hashes
        .keys()
        .ne(features.mm_placeholders.keys())
        || features.mm_hashes.keys().ne(features.kwargs_data.keys())
    {
        return Err(client::invalid_argument(
            "preprocessed multimodal feature modalities must match",
        ));
    }

    let image_count = features.mm_hashes.get("image").map_or(0, Vec::len);
    if let Some(routing_hashes) = routing_hashes
        && routing_hashes.len() != image_count
    {
        return Err(client::invalid_argument(format!(
            "dynamo_mm_routing_hashes has {} entries for {image_count} images",
            routing_hashes.len()
        )));
    }

    let mut decoded_bytes = 0usize;
    let mut media = Vec::new();
    for (modality_name, producer_hashes) in &features.mm_hashes {
        let modality = match modality_name.as_str() {
            "image" => pb::Modality::Image,
            "video" => pb::Modality::Video,
            "audio" => pb::Modality::Audio,
            _ => {
                return Err(client::invalid_argument(format!(
                    "vLLM gRPC does not support preprocessed modality `{modality_name}`"
                )));
            }
        };
        let placeholders = &features.mm_placeholders[modality_name];
        let kwargs_data = &features.kwargs_data[modality_name];
        if producer_hashes.len() != placeholders.len() || producer_hashes.len() != kwargs_data.len()
        {
            return Err(client::invalid_argument(format!(
                "preprocessed modality `{modality_name}` has mismatched item counts"
            )));
        }

        for (index, ((producer_hash, placeholder), encoded_kwargs)) in producer_hashes
            .iter()
            .zip(placeholders)
            .zip(kwargs_data)
            .enumerate()
        {
            if producer_hash.is_empty() {
                return Err(client::invalid_argument(format!(
                    "preprocessed modality `{modality_name}` item {index} has an empty hash"
                )));
            }
            if placeholder.length == 0 {
                return Err(client::invalid_argument(format!(
                    "preprocessed modality `{modality_name}` item {index} has an empty placeholder"
                )));
            }
            let end = placeholder
                .offset
                .checked_add(placeholder.length)
                .ok_or_else(|| client::invalid_argument("multimodal placeholder range overflow"))?;
            if end > prompt_token_count as u64 {
                return Err(client::invalid_argument(format!(
                    "preprocessed modality `{modality_name}` item {index} placeholder exceeds the prompt"
                )));
            }
            // An empty mask is vLLM's dense-placeholder representation. Sparse
            // layouts require a renderer that preserves `is_embed` on the wire.
            let is_embed = placeholder.is_embed.clone().unwrap_or_default();
            if !is_embed.is_empty() && is_embed.len() as u64 != placeholder.length {
                return Err(client::invalid_argument(format!(
                    "preprocessed modality `{modality_name}` item {index} is_embed length does not match its placeholder"
                )));
            }

            let kwargs = decode_preprocessed_kwargs(encoded_kwargs, &mut decoded_bytes)?;
            let mm_hash = preprocessed_mm_identifier(modality_name, &kwargs);
            let expected_routing_marker = (modality == pb::Modality::Image)
                .then(|| routing_hashes.and_then(|hashes| hashes.get(index)))
                .flatten();
            if let Some(expected) = expected_routing_marker
                && expected != &preprocessed_mm_routing_hash(modality_name, &kwargs)
            {
                return Err(client::invalid_argument(format!(
                    "dynamo_mm_routing_hashes[{index}] does not match the preprocessed image payload"
                )));
            }
            let identifier = if lora_name.is_empty() {
                expected_routing_marker
                    .cloned()
                    .unwrap_or_else(|| mm_hash.clone())
            } else {
                format!("{lora_name}:{mm_hash}")
            };
            media.push(pb::MediaItem {
                modality: modality as i32,
                source: Some(pb::media_item::Source::Features(
                    pb::PreprocessedMediaFeatures {
                        kwargs: Some(kwargs),
                        identifier: identifier.clone(),
                        offset: placeholder.offset,
                        length: placeholder.length,
                        mm_hash: Some(mm_hash),
                        is_embed,
                    },
                )),
                mime_type: String::new(),
                uuid: String::new(),
            });
        }
    }
    Ok(media)
}

fn decode_preprocessed_kwargs(
    encoded: &str,
    decoded_bytes: &mut usize,
) -> Result<Vec<u8>, DynamoError> {
    if encoded.is_empty() {
        return Err(client::invalid_argument(
            "preprocessed multimodal kwargs must not be empty",
        ));
    }
    let remaining = MAX_PREPROCESSED_MM_BYTES.saturating_sub(*decoded_bytes);
    let max_encoded = remaining.saturating_add(2) / 3 * 4 + 4;
    if encoded.len() > max_encoded {
        return Err(client::invalid_argument(format!(
            "preprocessed multimodal kwargs exceed {MAX_PREPROCESSED_MM_BYTES} decoded bytes"
        )));
    }
    let kwargs = BASE64_STANDARD.decode(encoded).map_err(|error| {
        client::invalid_argument(format!(
            "preprocessed multimodal kwargs are not valid base64: {error}"
        ))
    })?;
    if kwargs.is_empty() {
        return Err(client::invalid_argument(
            "preprocessed multimodal kwargs must not decode to an empty payload",
        ));
    }
    *decoded_bytes = decoded_bytes
        .checked_add(kwargs.len())
        .filter(|total| *total <= MAX_PREPROCESSED_MM_BYTES)
        .ok_or_else(|| {
            client::invalid_argument(format!(
                "preprocessed multimodal kwargs exceed {MAX_PREPROCESSED_MM_BYTES} decoded bytes"
            ))
        })?;
    Ok(kwargs)
}

fn top_n_candidates(count: u32) -> Result<pb::CandidateTokens, DynamoError> {
    if count == u32::MAX {
        return Ok(pb::CandidateTokens {
            select: Some(pb::candidate_tokens::Select::All(true)),
        });
    }
    i32::try_from(count).map_err(|_| {
        client::invalid_argument(format!(
            "vLLM logprobs request must fit in i32; got {count}"
        ))
    })?;
    Ok(pb::CandidateTokens {
        select: Some(pb::candidate_tokens::Select::TopN(count)),
    })
}

fn normalize_top_k(top_k: Option<i32>) -> Result<Option<u32>, DynamoError> {
    match top_k {
        None => Ok(None),
        Some(-1 | 0) => Ok(Some(0)),
        Some(value) if value > 0 => Ok(Some(value as u32)),
        Some(value) => Err(client::invalid_argument(format!(
            "top_k must be -1, 0, or positive; got {value}"
        ))),
    }
}

fn stop_token_ids(
    user: Option<Vec<u32>>,
    hidden: Option<Vec<u32>>,
    visible: Option<Vec<u32>>,
) -> Vec<u32> {
    let mut ids = user.unwrap_or_default();
    if let Some(hidden) = hidden {
        ids.extend(hidden);
    }
    if let Some(visible) = visible {
        ids.extend(visible);
    }
    ids.sort_unstable();
    ids.dedup();
    ids
}

fn structured_output(
    guided: Option<GuidedDecodingOptions>,
) -> Result<Option<pb::decoding_parameters::LegacyStructuredOutput>, DynamoError> {
    let Some(guided) = guided else {
        return Ok(None);
    };
    if guided.backend.is_some() || guided.whitespace_pattern.is_some() {
        return Err(client::invalid_argument(
            "guided decoding backend and whitespace_pattern are not supported by vLLM gRPC",
        ));
    }

    use pb::decoding_parameters::LegacyStructuredOutput as StructuredOutput;
    let mut values = Vec::new();
    if let Some(json) = guided.json {
        values.push(StructuredOutput::Json(json.to_string()));
    }
    if let Some(regex) = guided.regex {
        values.push(StructuredOutput::Regex(regex));
    }
    if let Some(choice) = guided.choice {
        values.push(StructuredOutput::Choice(
            pb::structured_output::StringChoices { choices: choice },
        ));
    }
    if let Some(grammar) = guided.grammar {
        values.push(StructuredOutput::Grammar(grammar));
    }
    if let Some(tag) = guided.structural_tag {
        values.push(StructuredOutput::StructuralTag(match tag {
            serde_json::Value::String(tag) => tag,
            tag => tag.to_string(),
        }));
    }
    if values.len() > 1 {
        return Err(client::invalid_argument(
            "only one structured output constraint may be set",
        ));
    }
    Ok(values.pop())
}

fn build_kv_parameters(
    extra_args: Option<serde_json::Value>,
    prefill_result: Option<PrefillResult>,
    encoder_result: Option<serde_json::Value>,
    cache_salt: Option<String>,
    mode: DisaggregationMode,
) -> Result<pb::KvCacheParameters, DynamoError> {
    let mut extra = match extra_args {
        None => None,
        Some(serde_json::Value::Object(extra)) => Some(extra),
        Some(_) => {
            return Err(client::invalid_argument("extra_args must be a JSON object"));
        }
    };
    if let Some(extra) = extra.as_ref() {
        for key in extra.keys() {
            // Only a decode request can have the session block.
            let session_block = mode.is_decode() && key == DISAGG_SPEC_DECODE;
            if !session_block
                && !matches!(
                    key.as_str(),
                    "bypass_prefix_cache" | "skip_reading_prefix_cache" | "kv_transfer_params"
                )
            {
                return Err(client::invalid_argument(format!(
                    "extra_args.{key} is not supported by vLLM gRPC"
                )));
            }
        }
    }

    let bypass_prefix_cache = bool_extra(extra.as_ref(), "bypass_prefix_cache")?
        .or(bool_extra(extra.as_ref(), "skip_reading_prefix_cache")?)
        .unwrap_or(false);
    let caller_kv = extra
        .as_mut()
        .and_then(|extra| extra.remove("kv_transfer_params"));

    let kv_transfer_params = match mode {
        DisaggregationMode::Aggregated => caller_kv,
        DisaggregationMode::Prefill => {
            let mut params = match caller_kv {
                None => serde_json::Map::new(),
                Some(serde_json::Value::Object(params)) => params,
                Some(_) => {
                    return Err(client::invalid_argument(
                        "extra_args.kv_transfer_params must be a JSON object",
                    ));
                }
            };
            params.insert(
                "do_remote_decode".to_string(),
                serde_json::Value::Bool(true),
            );
            Some(serde_json::Value::Object(params))
        }
        DisaggregationMode::Decode => {
            let mut params = prefill_result
                .ok_or_else(|| {
                    client::invalid_argument(
                        "decode request is missing the prefill_result KV payload",
                    )
                })?
                .disaggregated_params;
            // The prefill handoff carries the NIXL side-channel port; normalize it
            // so vLLM builds a valid ZMQ URL (see stringify_remote_port).
            stringify_remote_port(&mut params);
            // The descriptor of the draft session goes to vLLM as a compact JSON string. The
            // gRPC contract has no other free-form field, and a string keeps the integer
            // `request_id`. A release request has no draft session: the string then tells
            // the decoder to receive the transferred blocks and to start no draft session.
            if let Some(block) = extra
                .as_mut()
                .and_then(|extra| extra.remove(DISAGG_SPEC_DECODE))
            {
                let release_only =
                    block.get(RELEASE_ONLY).and_then(serde_json::Value::as_bool) == Some(true);
                let descriptor = match block.get("descriptor") {
                    Some(descriptor) if !release_only => descriptor.to_string(),
                    None if release_only => serde_json::json!({RELEASE_ONLY: true}).to_string(),
                    Some(_) => {
                        return Err(client::invalid_argument(
                            "extra_args.disagg_spec_decode has a descriptor and release_only",
                        ));
                    }
                    None => {
                        return Err(client::invalid_argument(
                            "extra_args.disagg_spec_decode has no descriptor",
                        ));
                    }
                };
                if let Some(params) = params.as_object_mut() {
                    params.insert(
                        DISAGG_SPEC_DECODE.to_string(),
                        serde_json::Value::String(descriptor),
                    );
                }
            }
            Some(params)
        }
        DisaggregationMode::Encode => None,
    };

    let ec_transfer_params = match mode {
        DisaggregationMode::Aggregated
        | DisaggregationMode::Prefill
        | DisaggregationMode::Decode => match encoder_result {
            None => None,
            Some(serde_json::Value::Object(params)) => Some(serde_json::Value::Object(params)),
            Some(_) => {
                return Err(client::invalid_argument(
                    "encoder_result must be a JSON object",
                ));
            }
        },
        DisaggregationMode::Encode => None,
    };

    Ok(pb::KvCacheParameters {
        bypass_prefix_cache,
        cache_salt: cache_salt
            .map(|cache_salt| format!("{DYNAMO_CACHE_SALT_PREFIX}{cache_salt}"))
            .unwrap_or_default(),
        kv_transfer_params_encoding: kv_transfer_params
            .map(|value| json_to_struct_v14(value, KV_TRANSFER_PARAMS))
            .transpose()?
            .map(pb::kv_cache_parameters::KvTransferParamsEncoding::KvTransferParams),
        ec_transfer_params_encoding: ec_transfer_params
            .map(|value| json_to_struct_v14(value, EC_TRANSFER_PARAMS))
            .transpose()?
            .map(pb::kv_cache_parameters::EcTransferParamsEncoding::EcTransferParams),
    })
}

/// vLLM's NIXL connector builds the decode->prefill side-channel address by
/// f-stringing `remote_port` (`f"tcp://{host}:{port}"`). The value reaches the
/// engine through a `google.protobuf.Struct`, whose numbers are always `double`,
/// so an integer port arrives as `5600.0` and the ZMQ URL fails to parse. Send it
/// as a string instead — vLLM renders `5600` and only ever uses it to build that
/// URL. Remove once vLLM coerces the port itself.
fn stringify_remote_port(params: &mut serde_json::Value) {
    let serde_json::Value::Object(map) = params else {
        return;
    };
    // struct_to_json recovers a whole port as an integer; coerce a whole float
    // defensively so a bare `5600.0` never slips through unmodified.
    let port = map.get("remote_port").and_then(|value| {
        value.as_u64().or_else(|| {
            value
                .as_f64()
                .filter(|f| f.fract() == 0.0 && *f >= 0.0)
                .map(|f| f as u64)
        })
    });
    if let Some(port) = port {
        map.insert(
            "remote_port".to_string(),
            serde_json::Value::String(port.to_string()),
        );
    }
}

fn bool_extra(
    extra: Option<&serde_json::Map<String, serde_json::Value>>,
    key: &str,
) -> Result<Option<bool>, DynamoError> {
    match extra.and_then(|extra| extra.get(key)) {
        None => Ok(None),
        Some(serde_json::Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(client::invalid_argument(format!(
            "extra_args.{key} must be a boolean"
        ))),
    }
}

fn validate_request(
    request: &PreprocessedRequest,
    mode: DisaggregationMode,
) -> Result<(), DynamoError> {
    if request.token_ids.is_empty() {
        return Err(client::invalid_argument("token_ids must not be empty"));
    }
    if request.prompt_embeds.is_some() {
        return Err(client::invalid_argument(
            "prompt embeddings are not supported by vLLM gRPC",
        ));
    }
    if request.mm_processor_kwargs.is_some() {
        return Err(client::invalid_argument(
            "mm_processor_kwargs are not supported by vLLM gRPC",
        ));
    }
    let has_media = request_has_multimodal_input(request);
    if mode.is_encode() && !has_media {
        return Err(client::invalid_argument(
            "encode requests require multimodal media",
        ));
    }
    if mode.is_encode() && request.encoder_result.is_some() {
        return Err(client::invalid_argument(
            "encode requests must not include encoder_result",
        ));
    }
    if request.bootstrap_info.is_some() {
        return Err(client::invalid_argument(
            "Dynamo bootstrap handoff is not supported by the vLLM sidecar",
        ));
    }
    let sampling = &request.sampling_options;
    if sampling.n.unwrap_or(1) != 1 {
        return Err(client::invalid_argument("n must be 1"));
    }
    if sampling.best_of.unwrap_or(1) != 1 {
        return Err(client::invalid_argument("best_of must be 1"));
    }
    if sampling.use_beam_search.unwrap_or(false) {
        return Err(client::invalid_argument("beam search is not supported"));
    }
    if sampling
        .top_p
        .is_some_and(|value| !value.is_finite() || value <= 0.0 || value > 1.0)
    {
        return Err(client::invalid_argument("top_p must be in (0, 1]"));
    }
    if let Some(length_penalty) = sampling.length_penalty
        && (length_penalty - 1.0).abs() > f32::EPSILON
    {
        return Err(client::invalid_argument(
            "non-default length_penalty is not supported",
        ));
    }
    Ok(())
}

pub(crate) struct ResponseState {
    prompt_tokens: u32,
    has_media: bool,
    multimodal_prompt_token_ids: Option<Vec<u32>>,
    completion_tokens: u32,
    mode: DisaggregationMode,
    /// The prefill leg's prefix-cache hit count, when it reported one.
    prefill_cached_tokens: Option<u32>,
    /// The engine's prefix-cache hit count from `PromptInfo`, when reported early.
    prompt_cached_tokens: Option<u32>,
    output_logprobs: Option<u32>,
    expect_prompt_logprobs: bool,
    prompt_info: Option<pb::PromptInfo>,
    user_stop_token_ids: Vec<u32>,
    hidden_stop_token_ids: Vec<u32>,
}

impl ResponseState {
    pub(crate) fn new(request: &PreprocessedRequest, mode: DisaggregationMode) -> Self {
        Self {
            prompt_tokens: request.token_ids.len() as u32,
            has_media: request
                .multi_modal_data
                .as_ref()
                .is_some_and(|media| media.values().any(|items| !items.is_empty())),
            multimodal_prompt_token_ids: None,
            completion_tokens: 0,
            mode,
            prefill_cached_tokens: request
                .prefill_result
                .as_ref()
                .and_then(|prefill| prefill.prompt_tokens_details.as_ref())
                .and_then(|details| details.cached_tokens),
            prompt_cached_tokens: None,
            output_logprobs: request.output_options.logprobs,
            expect_prompt_logprobs: request.output_options.prompt_logprobs.is_some(),
            prompt_info: None,
            user_stop_token_ids: request
                .stop_conditions
                .stop_token_ids
                .clone()
                .unwrap_or_default(),
            hidden_stop_token_ids: request
                .stop_conditions
                .stop_token_ids_hidden
                .clone()
                .unwrap_or_default(),
        }
    }

    pub(crate) fn prompt_cached_tokens(&self) -> Option<u32> {
        self.prompt_cached_tokens
    }

    pub(crate) fn reported_completion_tokens(&self) -> u32 {
        if self.mode.is_prefill() || self.mode.is_encode() {
            0
        } else {
            self.completion_tokens
        }
    }

    /// Usage with the engine's prefix-cache hit count, when it reported one.
    pub(crate) fn completion_usage(
        &self,
        completion_tokens: u32,
        engine_cached_tokens: Option<u32>,
    ) -> CompletionUsage {
        // A decode engine counts the KV received from prefill as cached, which
        // would read as a ~100% hit on every disaggregated request. The prefill
        // leg is the only source there, even when it reported no count.
        let cached_tokens = if self.mode.is_decode() {
            self.prefill_cached_tokens
        } else {
            engine_cached_tokens
        };
        let mut completion_usage = usage(self.prompt_tokens, completion_tokens);
        completion_usage.prompt_tokens_details =
            cached_tokens.map(|cached_tokens| PromptTokensDetails {
                cached_tokens: Some(cached_tokens.min(self.prompt_tokens)),
                ..Default::default()
            });
        completion_usage
    }

    pub(crate) fn convert(
        &mut self,
        response: pb::GenerateResponse,
    ) -> Result<Option<LLMEngineOutput>, DynamoError> {
        if let Some(prompt) = response.prompt_info {
            self.consume_prompt_info(prompt)?;
        }
        let Some(output) = response.outputs else {
            return Ok(None);
        };
        if output.index != 0 {
            return Err(client::protocol_error(format!(
                "received unsupported sequence index {}",
                output.index
            )));
        }
        if output.num_tokens as usize != output.token_ids.len() {
            return Err(client::protocol_error(format!(
                "num_tokens {} does not match {} token IDs",
                output.num_tokens,
                output.token_ids.len()
            )));
        }

        if self.mode.is_encode() && output.num_tokens > 0 {
            return Err(client::protocol_error(
                "encode response produced output tokens",
            ));
        }

        let mapped_logprobs = if let Some(count) = self.output_logprobs
            && !self.mode.is_prefill()
            && !self.mode.is_encode()
        {
            Some(map_output_logprobs(&output, count > 0)?)
        } else {
            None
        };
        let pb::SequenceOutput {
            num_tokens,
            token_ids,
            finish_info,
            sampling_mask,
            ..
        } = output;

        self.completion_tokens = self.completion_tokens.saturating_add(num_tokens);
        let mut mapped = LLMEngineOutput {
            token_ids: if self.mode.is_prefill() || self.mode.is_encode() {
                Vec::new()
            } else {
                token_ids
            },
            // `text` stays `None`: the frontend decodes `token_ids`.
            index: Some(0),
            ..Default::default()
        };
        if let Some(logprobs) = mapped_logprobs {
            mapped.log_probs = Some(logprobs.selected);
            mapped.top_logprobs = logprobs.top;
        }

        let Some(finish) = finish_info else {
            if self.mode.is_prefill() || self.mode.is_encode() || num_tokens == 0 {
                return Ok(None);
            }
            // Send prompt logprobs with the first token chunk, not the terminal: once
            // the frontend matches a stop string it cancels the stream, and vLLM's
            // terminal response never arrives.
            self.attach_prompt_data(&mut mapped);
            return Ok(Some(mapped));
        };
        if finish.num_output_tokens != self.completion_tokens {
            return Err(client::protocol_error(format!(
                "terminal num_output_tokens {} does not match streamed count {}",
                finish.num_output_tokens, self.completion_tokens
            )));
        }

        let reason =
            pb::finish_info::FinishReason::try_from(finish.finish_reason).map_err(|_| {
                client::protocol_error(format!("unknown finish reason {}", finish.finish_reason))
            })?;
        let completion_tokens = self.reported_completion_tokens();
        mapped.finish_reason = Some(match reason {
            pb::finish_info::FinishReason::Length => dynamo_backend_common::FinishReason::Length,
            pb::finish_info::FinishReason::Stop | pb::finish_info::FinishReason::Repetition => {
                dynamo_backend_common::FinishReason::Stop
            }
            pb::finish_info::FinishReason::Aborted => {
                dynamo_backend_common::FinishReason::Cancelled
            }
            pb::finish_info::FinishReason::NotFinished => {
                return Err(client::protocol_error(
                    "terminal response has NOT_FINISHED finish reason",
                ));
            }
        });
        mapped.stop_reason = finish.stop_reason.and_then(|reason| match reason {
            pb::finish_info::StopReason::StopTokenId(id) => {
                (!self.hidden_stop_token_ids.contains(&id)
                    || self.user_stop_token_ids.contains(&id))
                .then_some(StopReason::Int(i64::from(id)))
            }
            pb::finish_info::StopReason::EosTokenId(id) => self
                .user_stop_token_ids
                .contains(&id)
                .then_some(StopReason::Int(i64::from(id))),
            pb::finish_info::StopReason::StopString(value) => Some(StopReason::String(value)),
        });
        mapped.completion_usage = Some(self.completion_usage(
            completion_tokens,
            finish.num_cached_tokens.or(self.prompt_cached_tokens),
        ));
        if self.mode.is_encode() {
            if matches!(
                mapped.finish_reason,
                Some(dynamo_backend_common::FinishReason::Cancelled)
            ) {
                return Ok(Some(mapped));
            }
            if !matches!(
                mapped.finish_reason,
                Some(dynamo_backend_common::FinishReason::Stop)
            ) {
                return Err(client::protocol_error(format!(
                    "encode terminal has invalid finish reason {:?}; expected stop or cancelled",
                    mapped.finish_reason
                )));
            }
            let params = decode_finish_json(
                finish.ec_transfer_params_json,
                finish.ec_transfer_params,
                EC_TRANSFER_PARAMS,
            )?
            .and_then(|value| value.as_object().cloned())
            .ok_or_else(|| {
                client::protocol_error("encode terminal is missing valid ec_transfer_params")
            })?;
            return Ok(Some(LLMEngineOutput::encode_terminal(params)));
        }
        if self.mode.is_prefill() && reason == pb::finish_info::FinishReason::Aborted {
            self.attach_prompt_data(&mut mapped);
            return Ok(Some(mapped));
        }
        mapped.disaggregated_params = decode_finish_json(
            finish.kv_transfer_params_json,
            finish.kv_transfer_params,
            KV_TRANSFER_PARAMS,
        )?
        .map(Box::new);
        if self.mode.is_prefill() && mapped.disaggregated_params.is_none() {
            return Err(client::protocol_error(
                "prefill terminal is missing kv_transfer_params",
            ));
        }
        if self.mode.is_prefill() && self.has_media {
            let token_ids = self.multimodal_prompt_token_ids.take().ok_or_else(|| {
                client::protocol_error(
                    "multimodal prefill did not return expanded prompt token IDs",
                )
            })?;
            let params = mapped
                .disaggregated_params
                .as_deref_mut()
                .and_then(serde_json::Value::as_object_mut)
                .ok_or_else(|| {
                    client::protocol_error("prefill kv_transfer_params is not a JSON object")
                })?;
            params.insert(
                MULTIMODAL_PROMPT_TOKEN_IDS_KEY.to_string(),
                serde_json::to_value(token_ids).map_err(|error| {
                    client::protocol_error(format!(
                        "failed to encode multimodal prefill token IDs: {error}"
                    ))
                })?,
            );
        }
        if !sampling_mask.is_empty() {
            mapped
                .engine_data
                .get_or_insert_with(|| Box::new(serde_json::json!({})))["sampling_mask"] = serde_json::json!(
                sampling_mask
                    .into_iter()
                    .map(|row| row.ids)
                    .collect::<Vec<_>>()
            );
        }
        self.attach_prompt_data(&mut mapped);
        Ok(Some(mapped))
    }

    fn attach_prompt_data(&mut self, output: &mut LLMEngineOutput) {
        if let Some(prompt) = self.prompt_info.take() {
            output
                .engine_data
                .get_or_insert_with(|| Box::new(serde_json::json!({})))["prompt_logprobs"] =
                prompt_logprobs_to_json(prompt);
        }
    }

    fn consume_prompt_info(&mut self, prompt: pb::PromptInfo) -> Result<(), DynamoError> {
        if let Some(cached) = prompt.num_cached_tokens {
            self.prompt_cached_tokens = Some(cached);
        }
        if prompt.num_prompt_tokens != self.prompt_tokens {
            if !self.has_media {
                return Err(client::protocol_error(format!(
                    "prompt token count {} does not match request count {}",
                    prompt.num_prompt_tokens, self.prompt_tokens
                )));
            }
            // vLLM's count includes expanded media tokens.
            self.prompt_tokens = prompt.num_prompt_tokens;
        }
        if self.mode.is_prefill() && self.has_media {
            if prompt.token_ids.len() != prompt.num_prompt_tokens as usize {
                return Err(client::protocol_error(format!(
                    "multimodal prefill returned {} prompt token IDs for {} prompt tokens",
                    prompt.token_ids.len(),
                    prompt.num_prompt_tokens
                )));
            }
            self.multimodal_prompt_token_ids = Some(prompt.token_ids.clone());
        }
        if !self.expect_prompt_logprobs {
            return Ok(());
        }
        let count = prompt.num_prompt_tokens as usize;
        // A single input token has no preceding context to score. vLLM may
        // omit all three score arrays instead of sending an unscored row.
        let score_count = if count == 1 && prompt.logprobs.is_empty() {
            0
        } else {
            count
        };
        if prompt.token_ids.len() != count
            || prompt.logprobs.len() != score_count
            || prompt.ranks.len() != score_count
            || prompt.candidate_tokens.len() != score_count
        {
            return Err(client::protocol_error(format!(
                "prompt logprob array lengths do not match expected count {count}: token_ids={}, logprobs={}, ranks={}, candidate_tokens={}",
                prompt.token_ids.len(),
                prompt.logprobs.len(),
                prompt.ranks.len(),
                prompt.candidate_tokens.len(),
            )));
        }

        self.prompt_info = Some(prompt);
        Ok(())
    }
}

fn decode_finish_json(
    json: Option<String>,
    fallback: Option<prost_types_v14::Struct>,
    field: &str,
) -> Result<Option<serde_json::Value>, DynamoError> {
    if let Some(raw) = json {
        let value: serde_json::Value = serde_json::from_str(&raw).map_err(|error| {
            client::protocol_error(format!("{PEER} {field} is invalid JSON: {error}"))
        })?;
        if !value.is_object() {
            return Err(client::protocol_error(format!(
                "{PEER} {field} JSON is not a JSON object"
            )));
        }
        return Ok(Some(value));
    }
    fallback
        .map(|value| struct_to_json_v14(value, PEER, field))
        .transpose()
}

fn prompt_logprobs_to_json(prompt: pb::PromptInfo) -> serde_json::Value {
    let count = prompt.num_prompt_tokens as usize;
    let mut positions = Vec::with_capacity(count);
    if count > 0 {
        positions.push(serde_json::Value::Null);
    }
    let rows = prompt
        .token_ids
        .into_iter()
        .zip(prompt.logprobs)
        .zip(prompt.ranks)
        .zip(prompt.candidate_tokens);
    for (((token_id, logprob), rank), candidates) in rows.skip(1) {
        let mut entries = serde_json::Map::with_capacity(candidates.tokens.len() + 1);
        entries.insert(token_id.to_string(), prompt_logprob_entry(logprob, rank));
        for candidate in candidates.tokens {
            entries.insert(
                candidate.id.to_string(),
                prompt_logprob_entry(candidate.logprob, candidate.rank),
            );
        }
        positions.push(serde_json::Value::Object(entries));
    }

    serde_json::Value::Array(positions)
}

fn prompt_logprob_entry(logprob: f32, rank: u32) -> serde_json::Value {
    let mut entry = serde_json::Map::with_capacity(2);
    entry.insert(
        "logprob".to_string(),
        serde_json::Value::from(normalize_logprob(logprob)),
    );
    entry.insert("rank".to_string(), serde_json::Value::from(rank));
    serde_json::Value::Object(entry)
}

struct OutputLogprobs {
    selected: Vec<f64>,
    top: Option<Vec<Vec<TopLogprob>>>,
}

fn map_output_logprobs(
    output: &pb::SequenceOutput,
    include_top_logprobs: bool,
) -> Result<OutputLogprobs, DynamoError> {
    let count = output.token_ids.len();
    if output.logprobs.len() != count
        || output.ranks.len() != count
        || output.candidate_tokens.len() != count
    {
        return Err(client::protocol_error(format!(
            "output logprob array lengths do not match expected count {count}: token_ids={}, logprobs={}, ranks={}, candidate_tokens={}",
            output.token_ids.len(),
            output.logprobs.len(),
            output.ranks.len(),
            output.candidate_tokens.len(),
        )));
    }
    let log_probs = output
        .logprobs
        .iter()
        .copied()
        .map(normalize_logprob)
        .collect();
    // vLLM sends the true top N, including the sampled token when it ranks there.
    let top_logprobs = include_top_logprobs.then(|| {
        output
            .candidate_tokens
            .iter()
            .map(|candidates| {
                candidates
                    .tokens
                    .iter()
                    .map(|candidate| TopLogprob {
                        rank: candidate.rank,
                        token_id: candidate.id,
                        token: None,
                        logprob: normalize_logprob(candidate.logprob),
                        bytes: None,
                    })
                    .collect()
            })
            .collect()
    });
    Ok(OutputLogprobs {
        selected: log_probs,
        top: top_logprobs,
    })
}

fn normalize_logprob(logprob: f32) -> f64 {
    if logprob.is_finite() {
        f64::from(logprob).max(VLLM_LOGPROB_FLOOR)
    } else {
        VLLM_LOGPROB_FLOOR
    }
}

/// Where `GenerateRequest` keeps the prompt's token ids: the `token_ids` arm of `prompt`
/// (field 4), then `TokenIds.ids` (field 1).
pub(crate) struct TokenIdsPrompt;

impl PromptField for TokenIdsPrompt {
    type Request = pb::GenerateRequest;
    type Id = u32;
    const PATH: &'static [u32] = &[4, 1];

    fn take_ids(request: &mut pb::GenerateRequest) -> Option<Vec<u32>> {
        match request.prompt.take() {
            Some(pb::generate_request::Prompt::TokenIds(token_ids)) => Some(token_ids.ids),
            other => {
                request.prompt = other;
                None
            }
        }
    }
}

#[cfg(test)]
mod request_tests;

#[cfg(test)]
mod response_tests;
