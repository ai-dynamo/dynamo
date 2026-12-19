// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;

use super::{Connected, PEER, pb, protocol_error, status_to_dynamo};
use dynamo_backend_common::{
    DynamoError, LLMEngineOutput, LLMEngineOutputExt, PreprocessedRequest, PromptTokensDetails,
    error::invalid_argument, usage,
};
use tonic_v14::{Code, Status};

pub fn stop_token_ids(source: &PreprocessedRequest) -> BTreeSet<u32> {
    let stop = &source.stop_conditions;
    [
        &stop.stop_token_ids,
        &stop.stop_token_ids_hidden,
        &stop.stop_token_ids_visible,
    ]
    .into_iter()
    .flatten()
    .flatten()
    .copied()
    .collect()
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
        sampling: Some(pb::SamplingParams {
            temperature: sampling.temperature.map(f64::from),
            top_p: sampling.top_p.map(f64::from),
            top_k: sampling.top_k.filter(|&k| k > 0),
            min_p: sampling.min_p.map(f64::from),
            frequency_penalty: sampling.frequency_penalty.map(f64::from),
            presence_penalty: sampling.presence_penalty.map(f64::from),
            repetition_penalty: sampling.repetition_penalty.map(f64::from),
            seed: sampling
                .seed
                .map(u64::try_from)
                .transpose()
                .map_err(|_| invalid_argument("OpenEngine seed must be nonnegative"))?,
            num_sequences: Some(1),
        }),
        stopping: Some(pb::StoppingOptions {
            max_tokens: Some(max_tokens),
            min_tokens: stop.min_tokens,
            ignore_eos: stop.ignore_eos,
            // The Dynamo frontend owns detokenized stop-string handling.
            conditions: token_stop_conditions(source).collect(),
            include_stop_in_output: stop
                .stop_token_ids_visible
                .as_ref()
                .filter(|ids| !ids.is_empty())
                .map(|_| true),
        }),
        lora_name: routing
            .and_then(|r| r.lora_name.clone())
            .unwrap_or_default(),
        ..Default::default()
    })
}

pub(super) fn response(wire: pb::GenerateResponse) -> Result<Option<LLMEngineOutput>, DynamoError> {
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
                token_ids: delta
                    .tokens
                    .into_iter()
                    .map(|token| token.token_id)
                    .collect(),
                ..Default::default()
            }))
        }
        Some(Event::Finished(done)) if done.output_index == Some(0) => {
            let mut chunk = match pb::FinishReason::try_from(done.reason) {
                Ok(pb::FinishReason::Stop) => LLMEngineOutput::stop(),
                Ok(pb::FinishReason::Length) => LLMEngineOutput::length(),
                Ok(pb::FinishReason::Cancelled) => LLMEngineOutput::cancelled(),
                _ => return Err(invalid("Generate returned an unknown finish reason")),
            };
            if let Some(stats) = wire.usage {
                let mut total = usage(stats.prompt_tokens, stats.completion_tokens);
                total.prompt_tokens_details =
                    stats.cached_prompt_tokens.map(|count| PromptTokensDetails {
                        cached_tokens: Some(count),
                        ..Default::default()
                    });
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
