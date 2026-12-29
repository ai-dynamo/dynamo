// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{Connected, PEER, pb, protocol_error, status_to_dynamo};
use dynamo_backend_common::engine::{prompt_tokens_details, stop_token_ids};
use dynamo_backend_common::{
    DynamoError, FinishReason, LLMEngineOutput, LLMEngineOutputExt, LlmRegistration,
    PreprocessedRequest, StopReason, TopLogprob, error::invalid_argument, usage,
};
use tonic_v14::{Code, Status};

pub fn positive_context_length(model: &pb::ModelInfo) -> Option<u32> {
    model.max_context_length.filter(|&value| value > 0)
}

pub fn capacity_registration(
    capacity: &pb::DeploymentCapacity,
    require_block_size: bool,
    omit_zero_batch_limits: bool,
) -> LlmRegistration {
    let kv_cache_block_size = capacity.kv_block_size.filter(|&value| value > 0);
    LlmRegistration {
        kv_cache_block_size,
        total_kv_blocks: capacity
            .total_kv_blocks
            .filter(|&value| value > 0 && (!require_block_size || kv_cache_block_size.is_some())),
        max_num_seqs: capacity
            .max_running_requests
            .filter(|&value| !omit_zero_batch_limits || value > 0),
        max_num_batched_tokens: capacity
            .max_batched_tokens
            .filter(|&value| !omit_zero_batch_limits || value > 0),
        ..Default::default()
    }
}

#[derive(Clone, Copy)]
pub enum SamplingPolicy {
    PositiveTopK,
    ForwardNegativeTopK,
    RejectNegativeTopK,
}

pub fn sampling(
    source: &PreprocessedRequest,
    policy: SamplingPolicy,
) -> Result<pb::SamplingParams, DynamoError> {
    let sampling = &source.sampling_options;
    let top_k = match (sampling.top_k, policy) {
        (None | Some(-1 | 0), _) => None,
        (Some(k), _) if k > 0 => Some(k),
        (Some(k), SamplingPolicy::ForwardNegativeTopK) => Some(k),
        (_, SamplingPolicy::PositiveTopK) => None,
        (Some(k), SamplingPolicy::RejectNegativeTopK) => {
            return Err(invalid_argument(format!(
                "top_k must be -1, 0, or positive; got {k}"
            )));
        }
    };
    let seed = sampling
        .seed
        .map(|seed| {
            u64::try_from(seed).map_err(|_| match policy {
                SamplingPolicy::PositiveTopK => {
                    invalid_argument("OpenEngine seed must be nonnegative")
                }
                _ => invalid_argument(format!("seed must be non-negative; got {seed}")),
            })
        })
        .transpose()?;
    Ok(pb::SamplingParams {
        temperature: sampling.temperature.map(f64::from),
        top_p: sampling.top_p.map(f64::from),
        top_k,
        min_p: sampling.min_p.map(f64::from),
        frequency_penalty: sampling.frequency_penalty.map(f64::from),
        presence_penalty: sampling.presence_penalty.map(f64::from),
        repetition_penalty: sampling.repetition_penalty.map(f64::from),
        seed,
        num_sequences: Some(1),
    })
}

pub fn visible_stop_in_output(source: &PreprocessedRequest) -> Option<bool> {
    source
        .stop_conditions
        .stop_token_ids_visible
        .as_ref()
        .filter(|ids| !ids.is_empty())
        .map(|_| true)
}

pub fn stopping(
    source: &PreprocessedRequest,
    max_tokens: Option<u32>,
    include_stop_in_output: Option<bool>,
    forward_stop_strings: bool,
) -> pb::StoppingOptions {
    let stop = &source.stop_conditions;
    let texts = stop.stop.iter().flatten().filter(|_| forward_stop_strings);
    pb::StoppingOptions {
        max_tokens,
        min_tokens: stop.min_tokens,
        ignore_eos: stop.ignore_eos,
        include_stop_in_output,
        conditions: texts
            .map(|text| pb::StopCondition {
                condition: Some(pb::stop_condition::Condition::StopText(text.clone())),
            })
            .chain(token_stop_conditions(source))
            .collect(),
    }
}

pub fn output_logprobs(logprobs: Option<u32>, candidate_floor: u32) -> pb::ResponseOptions {
    pb::ResponseOptions {
        return_output_logprobs: Some(logprobs.is_some()),
        output_candidates: logprobs.map(|count| pb::CandidateTokenSelection {
            selection: Some(pb::candidate_token_selection::Selection::TopN(
                count.max(candidate_floor),
            )),
        }),
        ..Default::default()
    }
}

pub fn guided_decoding(
    request: &PreprocessedRequest,
    peer: &str,
) -> Result<Option<pb::GuidedDecoding>, DynamoError> {
    let Some(guided) = request.sampling_options.guided_decoding.as_ref() else {
        return Ok(None);
    };
    if guided.backend.is_some() || guided.whitespace_pattern.is_some() {
        return Err(invalid_argument(format!(
            "guided decoding backend and whitespace_pattern are not supported by the {peer}"
        )));
    }

    use pb::guided_decoding::Guide;
    let mut guides = Vec::new();
    if let Some(json) = &guided.json {
        guides.push(Guide::JsonSchema(
            json.as_str()
                .map_or_else(|| json.to_string(), str::to_owned),
        ));
    }
    if let Some(regex) = &guided.regex {
        guides.push(Guide::Regex(regex.clone()));
    }
    if let Some(grammar) = &guided.grammar {
        guides.push(Guide::EbnfGrammar(grammar.clone()));
    }
    if let Some(tag) = &guided.structural_tag {
        guides.push(Guide::StructuralTag(
            tag.as_str().map_or_else(|| tag.to_string(), str::to_owned),
        ));
    }
    if guided.choice.is_some() {
        // `choice` is in the OpenEngine contract but the TensorRT-LLM server
        // rejects it; fail fast with a clear message.
        return Err(invalid_argument(format!(
            "guided decoding `choice` is not supported by the {peer}"
        )));
    }
    if guides.len() > 1 {
        return Err(invalid_argument(
            "only one guided decoding constraint may be set",
        ));
    }
    Ok(guides.pop().map(|guide| pb::GuidedDecoding {
        guide: Some(guide),
        backend: String::new(),
    }))
}

pub fn token_stop_conditions(
    source: &PreprocessedRequest,
) -> impl Iterator<Item = pb::StopCondition> {
    stop_token_ids(source)
        .into_iter()
        .map(|id| pb::StopCondition {
            condition: Some(pb::stop_condition::Condition::StopTokenId(id)),
        })
}

pub(super) fn request(
    source: &PreprocessedRequest,
    id: &str,
    state: &Connected,
) -> Result<pb::GenerateRequest, DynamoError> {
    let sampling = &source.sampling_options;
    let stop = &source.stop_conditions;
    if sampling.use_beam_search == Some(true) {
        return Err(invalid_argument(
            "beam search is not supported by the OpenEngine plugin",
        ));
    }
    if sampling.watermarking.is_some() {
        return Err(invalid_argument(
            "watermarking is not supported by the OpenEngine plugin",
        ));
    }
    if sampling
        .logit_bias
        .as_ref()
        .is_some_and(|bias| !bias.is_empty())
    {
        return Err(invalid_argument(
            "logit_bias is not supported by the OpenEngine plugin",
        ));
    }
    if let Some(extra_sampling) = source
        .extra_args
        .as_ref()
        .and_then(|extra| extra.get("sampling_options"))
    {
        for field in ["allowed_token_ids", "logprob_token_ids"] {
            if extra_sampling.get(field).is_some() {
                return Err(invalid_argument(format!(
                    "{field} is not supported by the OpenEngine plugin"
                )));
            }
        }
        if extra_sampling
            .get("bad_words_token_ids")
            .and_then(|value| value.as_array())
            .is_some_and(|ids| !ids.is_empty())
        {
            return Err(invalid_argument(
                "bad_words_token_ids is not supported by the OpenEngine plugin",
            ));
        }
    }
    if source.token_ids.is_empty()
        || source.prompt_embeds.is_some()
        || source.multi_modal_data.is_some()
        || source.encoder_result.is_some()
        || sampling.n.is_some_and(|n| n != 1)
        || sampling.best_of.is_some_and(|n| n != 1)
        || sampling.guided_decoding.is_some()
        || stop.max_thinking_tokens.is_some()
        || source.output_options.logprobs.is_some()
        || source.output_options.prompt_logprobs.is_some()
    {
        return Err(invalid_argument(
            "OpenEngine plugin requires one token-only completion without guided decoding or logprobs",
        ));
    }
    let context = state
        .config
        .llm
        .as_ref()
        .and_then(|llm| llm.context_length)
        .unwrap_or_default();
    let remaining = context.saturating_sub(source.token_ids.len() as u32);
    let max_tokens = stop
        .max_tokens
        .unwrap_or(remaining)
        .min(remaining)
        .min(state.max_tokens.unwrap_or(u32::MAX));
    if max_tokens == 0 {
        return Err(invalid_argument(
            "OpenEngine request has no room for output tokens",
        ));
    }
    if let Some(min_tokens) = stop.min_tokens
        && min_tokens > max_tokens
    {
        return Err(invalid_argument(format!(
            "min_tokens ({min_tokens}) exceeds the effective max_tokens ({max_tokens})"
        )));
    }
    let routing = source.routing.as_ref();
    if routing.is_some_and(|r| {
        r.dp_rank.is_some_and(|rank| rank != 0)
            || r.priority.is_some_and(|priority| priority != 0)
            || r.cache_namespace
                .as_ref()
                .is_some_and(|salt| !salt.is_empty())
    }) {
        return Err(invalid_argument(
            "OpenEngine plugin does not support rank overrides, request priority, or cache namespaces",
        ));
    }
    Ok(pb::GenerateRequest {
        request_id: id.to_owned(),
        model: state.config.served_model_name.clone().unwrap_or_default(),
        input: Some(pb::generate_request::Input::TokenIds(pb::TokenIds {
            ids: source.token_ids.as_ref().clone(),
        })),
        sampling: Some(self::sampling(source, SamplingPolicy::PositiveTopK)?),
        stopping: Some(stopping(
            source,
            Some(max_tokens),
            visible_stop_in_output(source),
            false,
        )),
        lora_name: routing
            .and_then(|r| r.lora_name.clone())
            .unwrap_or_default(),
        ..Default::default()
    })
}

pub type MappedTokens = (Vec<u32>, Option<Vec<f64>>, Option<Vec<Vec<TopLogprob>>>);

/// One pass over the owned deltas. Token IDs, selected-token logprobs, and
/// the candidate lists all come from the same `TokenInfo`s, and this runs on
/// every token of every request.
pub fn map_tokens(
    tokens: Vec<pb::TokenInfo>,
    logprobs: Option<u32>,
    error: impl Fn(String) -> DynamoError,
) -> Result<MappedTokens, DynamoError> {
    let mut token_ids = Vec::with_capacity(tokens.len());
    let Some(count) = logprobs else {
        token_ids.extend(tokens.into_iter().map(|info| info.token_id));
        return Ok((token_ids, None, None));
    };
    let mut log_probs = Vec::with_capacity(tokens.len());
    // `logprobs=0` keeps the selected-token logprob but omits the top
    // alternatives.
    let wants_candidates = count != 0;
    let mut top_logprobs = Vec::with_capacity(if wants_candidates { tokens.len() } else { 0 });
    for info in tokens {
        let token_id = info.token_id;
        let rank = info.rank.unwrap_or(0);
        // Logprobs were requested, so every delta token must carry its
        // selected-token logprob; a missing value is protocol drift.
        let logprob = info
            .logprob
            .ok_or_else(|| error(format!("token {token_id} is missing its logprob")))?;
        if wants_candidates {
            top_logprobs.push(if info.candidates.is_empty() {
                vec![TopLogprob {
                    rank,
                    token_id,
                    token: None,
                    logprob,
                    bytes: None,
                }]
            } else {
                info.candidates
                    .into_iter()
                    .map(|candidate| TopLogprob {
                        rank: candidate.rank.unwrap_or(0),
                        token_id: candidate.token_id,
                        token: None,
                        logprob: candidate.logprob,
                        bytes: None,
                    })
                    .collect()
            });
        }
        token_ids.push(token_id);
        log_probs.push(logprob);
    }
    Ok((
        token_ids,
        Some(log_probs),
        wants_candidates.then_some(top_logprobs),
    ))
}

/// The OpenEngine contract requires an explicit index even for output zero, and
/// the sidecar streams a single sequence: anything else is drift.
pub fn check_output_index(
    index: Option<u32>,
    error: impl Fn(String) -> DynamoError,
) -> Result<(), DynamoError> {
    match index {
        Some(0) => Ok(()),
        Some(index) => Err(error(format!("received unsupported output index {index}"))),
        None => Err(error(
            "response carried no output index; the OpenEngine contract requires one".into(),
        )),
    }
}

pub fn finish_reason(
    reason: i32,
    error: impl Fn(String) -> DynamoError,
) -> Result<FinishReason, DynamoError> {
    match pb::FinishReason::try_from(reason) {
        Ok(pb::FinishReason::Stop) => Ok(FinishReason::Stop),
        Ok(pb::FinishReason::Length) => Ok(FinishReason::Length),
        Ok(pb::FinishReason::Cancelled) => Ok(FinishReason::Cancelled),
        Ok(pb::FinishReason::Unspecified) => Err(error(
            "terminal response has an unspecified finish reason".into(),
        )),
        Err(_) => Err(error(format!("unknown finish reason {reason}"))),
    }
}

pub fn stop_reason(matched: pb::stop_match::Match) -> StopReason {
    match matched {
        pb::stop_match::Match::StopTokenId(id) | pb::stop_match::Match::EosTokenId(id) => {
            StopReason::Int(i64::from(id))
        }
        pb::stop_match::Match::StopText(text) => StopReason::String(text),
    }
}

pub fn update_usage_counts(
    reported: &pb::Usage,
    prompt: &mut u32,
    completion: &mut u32,
    floor_completion_at_stream_count: bool,
) {
    if reported.prompt_tokens != 0 {
        *prompt = reported.prompt_tokens;
    }
    if reported.completion_tokens != 0 {
        *completion = if floor_completion_at_stream_count {
            reported.completion_tokens.max(*completion)
        } else {
            reported.completion_tokens
        };
    }
}

pub fn engine_error_message(error: &pb::EngineError, engine: &str) -> (pb::ErrorCode, String) {
    let code = pb::ErrorCode::try_from(error.code).unwrap_or(pb::ErrorCode::Unspecified);
    let message = if error.message.trim().is_empty() {
        format!("{engine} reported engine error {code:?}")
    } else {
        format!("{engine} engine error: {}", error.message)
    };
    (code, message)
}

pub(super) fn response(
    wire: pb::GenerateResponse,
    request_prompt_tokens: u32,
) -> Result<Option<LLMEngineOutput>, DynamoError> {
    use pb::generate_response::Event;
    let invalid = |message| protocol_error(PEER, message);
    match wire.event {
        Some(Event::Token(delta)) if delta.output_index == Some(0) => {
            if delta.tokens.is_empty() {
                return if delta.text.is_empty() {
                    Ok(None)
                } else {
                    Err(invalid("Generate returned text without token IDs"))
                };
            }
            Ok(Some(LLMEngineOutput {
                token_ids: map_tokens(delta.tokens, None, |message| protocol_error(PEER, message))?
                    .0,
                ..Default::default()
            }))
        }
        Some(Event::Finished(done)) if done.output_index == Some(0) => {
            let mut chunk = match pb::FinishReason::try_from(done.reason) {
                Ok(pb::FinishReason::Stop) => LLMEngineOutput {
                    stop_reason: done
                        .stop_match
                        .and_then(|matched| matched.r#match)
                        .map(stop_reason),
                    ..LLMEngineOutput::stop()
                },
                Ok(pb::FinishReason::Length) => LLMEngineOutput::length(),
                Ok(pb::FinishReason::Cancelled) => LLMEngineOutput::cancelled(),
                _ => return Err(invalid("Generate returned an unknown finish reason")),
            };
            if let Some(stats) = wire.usage {
                let prompt_tokens = if stats.prompt_tokens == 0 {
                    request_prompt_tokens
                } else {
                    stats.prompt_tokens
                };
                let mut total = usage(prompt_tokens, stats.completion_tokens);
                total.prompt_tokens_details =
                    prompt_tokens_details(stats.cached_prompt_tokens, None);
                chunk = chunk.with_usage(total);
            }
            Ok(Some(chunk))
        }
        Some(Event::Error(error)) => {
            let code = match pb::ErrorCode::try_from(error.code) {
                Ok(
                    pb::ErrorCode::InvalidArgument
                    | pb::ErrorCode::UnsupportedFeature
                    | pb::ErrorCode::DuplicateRequest
                    | pb::ErrorCode::RoleMismatch,
                ) => Code::InvalidArgument,
                Ok(pb::ErrorCode::Cancelled) => Code::Cancelled,
                _ if error.retryable => Code::Unavailable,
                _ => Code::Internal,
            };
            Err(status_to_dynamo(
                "Generate",
                Status::new(code, error.message),
            ))
        }
        _ => Err(invalid(
            "Generate returned an unsupported event or output index",
        )),
    }
}
