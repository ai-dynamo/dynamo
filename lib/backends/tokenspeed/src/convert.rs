// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo requests to TokenSpeed wire requests, and wire chunks back.

use dynamo_backend_common::error::{backend_error, invalid_argument};
use dynamo_backend_common::{
    BackendError, CompletionUsage, DynamoError, LLMEngineOutput, LLMEngineOutputExt,
    PreprocessedRequest, PromptTokensDetails,
};
use ts_client::OutputChunk;
use ts_wire::msgpack::Integer;
use ts_wire::{Dict, SamplingParams, TokenizedGenerateReqInput, Value};

/// The status code TokenSpeed puts on an abort that refuses a client error.
const CLIENT_ERROR_STATUS: i64 = 400;

/// The prefill/decode rendezvous of one request: the prefill rank's
/// bootstrap server and the transfer room.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Rendezvous {
    pub host: String,
    pub port: u16,
    pub room: u64,
}

impl Rendezvous {
    /// The handoff a prefill worker publishes and a decode worker reads back.
    pub(crate) fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "bootstrap_host": self.host,
            "bootstrap_port": self.port,
            "bootstrap_room": self.room,
        })
    }

    fn from_json(value: &serde_json::Value) -> Result<Self, DynamoError> {
        let field = |name: &str| {
            value
                .get(name)
                .ok_or_else(|| invalid_argument(format!("disaggregated_params.{name} is missing")))
        };
        let host = field("bootstrap_host")?
            .as_str()
            .filter(|host| !host.trim().is_empty())
            .ok_or_else(|| invalid_argument("disaggregated_params.bootstrap_host is empty"))?;
        let port = field("bootstrap_port")?
            .as_u64()
            .and_then(|port| u16::try_from(port).ok())
            .ok_or_else(|| invalid_argument("disaggregated_params.bootstrap_port is not a port"))?;
        let room = field("bootstrap_room")?.as_u64().ok_or_else(|| {
            invalid_argument("disaggregated_params.bootstrap_room is not a room id")
        })?;
        Ok(Self {
            host: host.to_string(),
            port,
            room,
        })
    }

    /// The rendezvous the frontend put on `request`: the router's bootstrap
    /// info first, then the prefill worker's handoff.
    pub(crate) fn from_request(request: &PreprocessedRequest) -> Result<Option<Self>, DynamoError> {
        if let Some(info) = request.bootstrap_info.as_ref() {
            return Ok(Some(Self {
                host: info.bootstrap_host.clone(),
                port: info.bootstrap_port,
                room: info.bootstrap_room,
            }));
        }
        request
            .prefill_result
            .as_ref()
            .map(|prefill| Self::from_json(&prefill.disaggregated_params))
            .transpose()
    }
}

/// A room congruent to `rank` modulo `size`: TokenSpeed finds the prefill
/// rank that holds a request's KV from the room (`room % dp_size`).
pub(crate) fn room_for_rank(rank: u32, size: u32, random: u64) -> u64 {
    let (rank, size) = (u64::from(rank), u64::from(size.max(1)));
    // Rooms stay in a signed 64-bit range, as the engines' peers expect.
    let max_quotient = (i64::MAX as u64 - rank) / size;
    (random % (max_quotient + 1)) * size + rank
}

/// The attention-DP rank the router named for a request in `prefill` or
/// another role, which must be one of the engine's `dp_size` ranks.
pub(crate) fn requested_rank(
    request: &PreprocessedRequest,
    prefill: bool,
    dp_size: u32,
) -> Result<Option<u32>, DynamoError> {
    let rank = request.routing.as_ref().and_then(|routing| {
        if prefill {
            routing.prefill_dp_rank.or(routing.dp_rank)
        } else {
            routing.dp_rank
        }
    });
    match rank {
        Some(rank) if rank >= dp_size => Err(invalid_argument(format!(
            "dp_rank {rank} is outside TokenSpeed's {dp_size} attention-DP rank(s)"
        ))),
        rank => Ok(rank),
    }
}

/// Build the wire request for `request`, submitted under `rid` to
/// attention-DP rank `rank`, with its prefill/decode rendezvous if it has one.
pub(crate) fn build_request(
    request: &PreprocessedRequest,
    rid: &str,
    context_length: Option<u32>,
    rank: u32,
    rendezvous: Option<&Rendezvous>,
) -> Result<TokenizedGenerateReqInput, DynamoError> {
    let input_ids = request
        .token_ids
        .iter()
        .map(|&id| {
            i32::try_from(id).map_err(|_| invalid_argument(format!("token id {id} out of range")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if input_ids.is_empty() {
        return Err(invalid_argument("TokenSpeed needs a tokenized prompt"));
    }
    let sampling_params = sampling_params(request, context_length)?;
    let mut wire = TokenizedGenerateReqInput::new(rid, sampling_params);
    wire.input_ids = Some(input_ids);
    wire.stream = true;
    // The engine adapter places every request itself, so the client never
    // applies a policy of its own.
    wire.data_parallel_rank = Some(i64::from(rank));
    if let Some(rendezvous) = rendezvous {
        wire.bootstrap_host = Some(rendezvous.host.clone());
        wire.bootstrap_port = Some(i64::from(rendezvous.port));
        wire.bootstrap_room = Some(rendezvous.room);
    }
    Ok(wire)
}

fn sampling_params(
    request: &PreprocessedRequest,
    context_length: Option<u32>,
) -> Result<SamplingParams, DynamoError> {
    let sampling = &request.sampling_options;
    let stop = &request.stop_conditions;
    if sampling.n.is_some_and(|n| n > 1) {
        return Err(invalid_argument(
            "TokenSpeed serves one choice per request (n=1)",
        ));
    }
    // The wire refuses stop strings: the frontend owns detokenization and
    // matches them itself, so only token ids are forwarded.
    let mut params = SamplingParams::default();
    if let Some(value) = sampling.temperature {
        params.temperature = f64::from(value);
    }
    if let Some(value) = sampling.top_p {
        params.top_p = f64::from(value);
    }
    if let Some(value) = sampling.top_k {
        params.top_k = i64::from(value);
    }
    if let Some(value) = sampling.min_p {
        params.min_p = f64::from(value);
    }
    if let Some(value) = sampling.frequency_penalty {
        params.frequency_penalty = f64::from(value);
    }
    if let Some(value) = sampling.presence_penalty {
        params.presence_penalty = f64::from(value);
    }
    if let Some(value) = sampling.repetition_penalty {
        params.repetition_penalty = f64::from(value);
    }
    params.seed = sampling.seed;
    if let Some(bias) = sampling.logit_bias.as_ref().filter(|bias| !bias.is_empty()) {
        params.logit_bias = Some(Dict(
            bias.iter()
                .map(|(token, bias)| (token.to_string(), f64::from(*bias)))
                .collect(),
        ));
    }
    if let Some(guided) = &sampling.guided_decoding {
        let regex = guided.regex.clone().or_else(|| {
            guided
                .choice
                .as_ref()
                .filter(|c| !c.is_empty())
                .map(|choices| {
                    let escaped: Vec<String> = choices.iter().map(|c| escape_regex(c)).collect();
                    format!("({})", escaped.join("|"))
                })
        });
        params.json_schema = guided.json.as_ref().map(json_text);
        params.regex = regex;
        params.ebnf = guided.grammar.clone();
        params.structural_tag = guided.structural_tag.as_ref().map(json_text);
        let active = [
            params.json_schema.is_some(),
            params.regex.is_some(),
            params.ebnf.is_some(),
            params.structural_tag.is_some(),
        ];
        if active.iter().filter(|set| **set).count() > 1 {
            return Err(invalid_argument(
                "TokenSpeed guided decoding supports one constraint at a time",
            ));
        }
    }
    params.max_new_tokens = match (stop.max_tokens, context_length) {
        (Some(max_tokens), _) => Some(i64::from(max_tokens)),
        (None, Some(context)) => Some((i64::from(context) - request.token_ids.len() as i64).max(1)),
        (None, None) => None,
    };
    if let Some(min_tokens) = stop.min_tokens {
        params.min_new_tokens = i64::from(min_tokens);
    }
    if let Some(ignore_eos) = stop.ignore_eos {
        params.ignore_eos = ignore_eos;
    }
    params.thinking_budget = stop.max_thinking_tokens.map(i64::from);
    let mut stop_ids: Vec<i64> = Vec::new();
    for ids in [&stop.stop_token_ids_hidden, &stop.stop_token_ids]
        .into_iter()
        .flatten()
    {
        for id in ids {
            let id = i64::from(*id);
            if !stop_ids.contains(&id) {
                stop_ids.push(id);
            }
        }
    }
    if !stop_ids.is_empty() {
        params.stop_token_ids = Some(stop_ids);
    }
    Ok(params)
}

fn json_text(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

fn escape_regex(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for c in text.chars() {
        if r"\.+*?()|[]{}^$#&-~".contains(c) {
            escaped.push('\\');
        }
        escaped.push(c);
    }
    escaped
}

/// One wire chunk as a Dynamo chunk. `cancelled` says this request's caller
/// asked for the abort a terminal `"abort"` chunk reports.
pub(crate) fn convert_chunk(
    chunk: OutputChunk,
    cancelled: bool,
) -> Result<LLMEngineOutput, DynamoError> {
    let tokens: Vec<u32> = chunk.output_ids.iter().map(|&id| id as u32).collect();
    let Some(finish_reason) = chunk.finish_reason.as_deref() else {
        return Ok(LLMEngineOutput::default().with_tokens(tokens));
    };
    let terminal = match finish_reason {
        "length" => LLMEngineOutput::length(),
        "abort" => {
            let (status, message) = abort_details(chunk.finish_details.as_ref());
            if status == Some(CLIENT_ERROR_STATUS) {
                return Err(invalid_argument(format!(
                    "TokenSpeed rejected the request: {message}"
                )));
            }
            if !cancelled {
                return Err(backend_error(
                    BackendError::EngineShutdown,
                    format!("TokenSpeed generation aborted: {message}"),
                ));
            }
            LLMEngineOutput::cancelled()
        }
        _ => LLMEngineOutput::stop(),
    };
    let prompt_tokens = chunk.prompt_tokens.max(0) as u32;
    let completion_tokens = chunk.completion_tokens.max(0) as u32;
    let usage = CompletionUsage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens.saturating_add(completion_tokens),
        prompt_tokens_details: (chunk.cached_tokens > 0).then(|| PromptTokensDetails {
            cached_tokens: Some(chunk.cached_tokens as u32),
            ..Default::default()
        }),
        completion_tokens_details: None,
    };
    Ok(terminal.with_tokens(tokens).with_usage(usage))
}

fn abort_details(details: Option<&Dict<String, Value>>) -> (Option<i64>, String) {
    let mut status = None;
    let mut message = "unknown backend error".to_owned();
    for (key, value) in details.map(|d| d.0.as_slice()).unwrap_or_default() {
        match (key.as_str(), value) {
            ("status_code", Value::Int(Integer::Signed(code))) => status = Some(*code),
            ("status_code", Value::Int(Integer::Unsigned(code))) => status = Some(*code as i64),
            ("message", Value::Str(text)) => message = text.clone(),
            _ => {}
        }
    }
    (status, message)
}

#[cfg(test)]
mod placement_tests {
    use super::{Rendezvous, room_for_rank};

    #[test]
    fn a_minted_room_names_its_rank_and_fits_a_signed_field() {
        for (rank, size) in [(0, 1), (3, 4), (15, 16), (31, 32)] {
            for random in [0, 1, u64::MAX / 3, u64::MAX] {
                let room = room_for_rank(rank, size, random);
                assert_eq!(room % u64::from(size), u64::from(rank));
                assert!(room <= i64::MAX as u64);
            }
        }
    }

    #[test]
    fn a_handoff_reads_back_as_the_rendezvous_it_was_written_from() {
        let rendezvous = Rendezvous {
            host: "10.0.0.9".to_string(),
            port: 8998,
            room: 41,
        };
        assert_eq!(
            Rendezvous::from_json(&rendezvous.to_json()).unwrap(),
            rendezvous
        );
        let missing = serde_json::json!({"bootstrap_host": "10.0.0.9", "bootstrap_room": 41});
        assert!(Rendezvous::from_json(&missing).is_err());
    }
}
