// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Disaggregated handoff: what the prefill role stamps into `KvSessionRef` and
//! what the decode role demands back.
//!
//! The decode checks are stricter than a real engine's on purpose. The sidecar
//! relays this payload through a JSON codec (`session_to_json` /
//! `session_from_json`), whose failure modes are dropped fields defaulting to
//! empty, coerced number types, and flattened lists — each of which still yields
//! a *plausible* session. The four attributes below exist so that each of those
//! is caught: a string, a whole-valued double, a fractional double, and a list.

use prost_types_v14 as prost_types;
use tonic_v14 as tonic;

use dynamo_trtllm::proto as pb;
use prost_types::{ListValue, Struct, Value, value::Kind};
use tonic::Status;

use super::{BoxedStatusResult, DP_RANK, MockerServerConfig};

pub(super) const TRANSFER_BACKEND: &str = "MOCKER";
pub(super) const KV_PROTOCOL: &str = "mocker";
pub(super) const SESSION_PREFIX: &str = "mocker-prefill-";

/// Opaque attributes the prefill role stamps into every handoff. The decode role
/// cannot reconstruct any of them, so requiring them proves the sidecar
/// forwarded `attributes_struct` verbatim rather than rebuilding it from the
/// fields it happens to understand.
pub(super) const ATTR_REQUEST_ID: &str = "mocker_request_id";
pub(super) const ATTR_PROMPT_TOKENS: &str = "mocker_prompt_tokens";
pub(super) const ATTR_TTFT_MS: &str = "mocker_ttft_ms";
pub(super) const ATTR_FIRST_GEN_TOKENS: &str = "first_gen_tokens";
/// Present only when the context request asked for logprobs, mirroring the real
/// server's `first_gen_log_probs`. The decode leg replays the context phase's
/// first token, so that token's logprob exists only if the context phase
/// computed it; a client that asks the decode leg for logprobs after a context
/// leg that did not gets a token with none.
pub(super) const ATTR_FIRST_GEN_LOG_PROBS: &str = "first_gen_log_probs";

/// Deliberately fractional: a codec that rounded Struct numbers to integers
/// would round-trip every other numeric attribute unnoticed.
const TTFT_MS: f64 = 12.5;

fn invalid<T>(message: impl Into<String>) -> BoxedStatusResult<T> {
    Err(Box::new(Status::invalid_argument(message)))
}

pub(super) fn session_id(uuid: uuid::Uuid) -> String {
    format!("{SESSION_PREFIX}{uuid}")
}

pub(super) fn build_session(
    config: &MockerServerConfig,
    session_id: String,
    request_id: &str,
    prompt_tokens: usize,
    first_token: &pb::TokenInfo,
) -> pb::KvSessionRef {
    let mut attributes = vec![
        // Location and identity fields TensorRT-LLM's context server stamps.
        ("ctx_dp_rank", number_value(f64::from(DP_RANK))),
        (
            "ctx_info_endpoint",
            string_value(&format!("tcp://{}:{}", config.kv_host, config.kv_port)),
        ),
        ("disagg_request_id", string_value(request_id)),
        (ATTR_REQUEST_ID, string_value(request_id)),
        (ATTR_PROMPT_TOKENS, number_value(prompt_tokens as f64)),
        (ATTR_TTFT_MS, number_value(TTFT_MS)),
        (
            ATTR_FIRST_GEN_TOKENS,
            Value {
                kind: Some(Kind::ListValue(ListValue {
                    values: vec![number_value(f64::from(first_token.token_id))],
                })),
            },
        ),
    ];
    if let Some(logprob) = first_token.logprob {
        let selected = pb::LogProb {
            token_id: first_token.token_id,
            logprob,
            rank: first_token.rank,
            token: String::new(),
        };
        let entries = std::iter::once(&selected)
            .chain(
                first_token
                    .candidates
                    .iter()
                    .filter(|candidate| candidate.token_id != selected.token_id),
            )
            .map(|candidate| {
                list_value(vec![
                    number_value(f64::from(candidate.token_id)),
                    number_value(candidate.logprob),
                    candidate
                        .rank
                        .map(|rank| number_value(f64::from(rank)))
                        .unwrap_or(Value {
                            kind: Some(Kind::NullValue(0)),
                        }),
                ])
            })
            .collect();
        // TensorRT-LLM disagg.py serializes each position as [token_id, logprob, rank] triples.
        attributes.push((
            ATTR_FIRST_GEN_LOG_PROBS,
            list_value(vec![list_value(entries)]),
        ));
    }

    pb::KvSessionRef {
        session_id,
        transfer_backend: TRANSFER_BACKEND.to_string(),
        endpoints: vec![pb::KvEndpoint {
            host: config.kv_host.clone(),
            port: u32::from(config.kv_port),
            protocol: KV_PROTOCOL.to_string(),
        }],
        dp_rank: DP_RANK,
        attributes_struct: Some(Struct {
            fields: attributes
                .into_iter()
                .map(|(key, value)| (key.to_string(), value))
                .collect(),
        }),
    }
}

pub(super) fn first_gen_logprobs(
    session: &pb::KvSessionRef,
) -> BoxedStatusResult<Option<Vec<pb::LogProb>>> {
    let Some(value) = session
        .attributes_struct
        .as_ref()
        .and_then(|attributes| attributes.fields.get(ATTR_FIRST_GEN_LOG_PROBS))
    else {
        return Ok(None);
    };
    let malformed = || {
        Box::new(Status::invalid_argument(
            "first_gen_log_probs must contain positions of [token_id, logprob, rank] triples",
        ))
    };
    let Some(Kind::ListValue(positions)) = &value.kind else {
        return Err(malformed());
    };
    let Some(position) = positions.values.first() else {
        return Err(malformed());
    };
    if let Some(Kind::NumberValue(logprob)) = position.kind {
        if !logprob.is_finite() {
            return Err(malformed());
        }
        return Ok(Some(vec![pb::LogProb {
            token_id: first_gen_token(session).ok_or_else(malformed)?,
            logprob,
            rank: None,
            token: String::new(),
        }]));
    }
    let Some(Kind::ListValue(entries)) = &position.kind else {
        return Err(malformed());
    };
    let mut logprobs = Vec::with_capacity(entries.values.len());
    for entry in &entries.values {
        let Some(Kind::ListValue(triple)) = &entry.kind else {
            return Err(malformed());
        };
        let [token_id, logprob, rank] = triple.values.as_slice() else {
            return Err(malformed());
        };
        let token_id = whole_number(token_id).ok_or_else(malformed)?;
        let Some(Kind::NumberValue(logprob)) = logprob.kind else {
            return Err(malformed());
        };
        if !logprob.is_finite() {
            return Err(malformed());
        }
        let rank = match rank.kind {
            Some(Kind::NullValue(_)) => None,
            _ => Some(whole_number(rank).ok_or_else(malformed)?),
        };
        logprobs.push(pb::LogProb {
            token_id,
            logprob,
            rank,
            token: String::new(),
        });
    }
    Ok(Some(logprobs))
}

fn whole_number(value: &Value) -> Option<u32> {
    match value.kind {
        Some(Kind::NumberValue(number))
            if number.fract() == 0.0 && number >= 0.0 && number <= f64::from(u32::MAX) =>
        {
            Some(number as u32)
        }
        _ => None,
    }
}

/// The first token the context phase produced, which a real generation worker
/// replays as the decode leg's first output.
pub(super) fn first_gen_token(session: &pb::KvSessionRef) -> Option<u32> {
    let attributes = session.attributes_struct.as_ref()?;
    let Some(Kind::ListValue(list)) = attributes.fields.get(ATTR_FIRST_GEN_TOKENS)?.kind.as_ref()
    else {
        return None;
    };
    whole_number(list.values.first()?)
}

pub(super) fn validate_session(session: &pb::KvSessionRef) -> BoxedStatusResult<()> {
    if !session.session_id.starts_with(SESSION_PREFIX) {
        return invalid(format!(
            "kv_session.session_id must start with '{SESSION_PREFIX}', got '{}'",
            session.session_id
        ));
    }
    if session.transfer_backend != TRANSFER_BACKEND {
        return invalid(format!(
            "kv_session.transfer_backend must be '{TRANSFER_BACKEND}', got '{}'",
            session.transfer_backend
        ));
    }
    let [endpoint] = session.endpoints.as_slice() else {
        return invalid(format!(
            "kv_session.endpoints must carry exactly one endpoint, got {}",
            session.endpoints.len()
        ));
    };
    if endpoint.protocol != KV_PROTOCOL {
        return invalid(format!(
            "kv_session.endpoints[0].protocol must be '{KV_PROTOCOL}', got '{}'",
            endpoint.protocol
        ));
    }
    // The prefill worker's endpoint is its own; only its survival is checkable
    // here, not its value.
    if endpoint.host.is_empty() || endpoint.port == 0 {
        return invalid(format!(
            "kv_session.endpoints[0] lost its address, got '{}':{}",
            endpoint.host, endpoint.port
        ));
    }
    if session.dp_rank != DP_RANK {
        return invalid(format!(
            "kv_session.dp_rank must be {DP_RANK}, got {}",
            session.dp_rank
        ));
    }

    let attributes = session
        .attributes_struct
        .as_ref()
        .ok_or_else(|| Box::new(Status::invalid_argument("kv_session carries no attributes")))?;

    attribute_string(attributes, ATTR_REQUEST_ID)?;
    let prompt_tokens = attribute_number(attributes, ATTR_PROMPT_TOKENS)?;
    if prompt_tokens.fract() != 0.0 || prompt_tokens < 0.0 {
        return invalid(format!(
            "kv_session attribute '{ATTR_PROMPT_TOKENS}' must be a whole count, got {prompt_tokens}"
        ));
    }
    let ttft_ms = attribute_number(attributes, ATTR_TTFT_MS)?;
    if ttft_ms != TTFT_MS {
        return invalid(format!(
            "kv_session attribute '{ATTR_TTFT_MS}' must survive as {TTFT_MS}, got {ttft_ms}"
        ));
    }
    if first_gen_token(session).is_none() {
        let received = match attributes.fields.get(ATTR_FIRST_GEN_TOKENS) {
            None => "missing attribute".to_string(),
            Some(value) => match value.kind.as_ref() {
                Some(Kind::ListValue(list)) => match list.values.first() {
                    None => "empty list".to_string(),
                    Some(value) => match value.kind.as_ref() {
                        Some(Kind::NumberValue(value)) => value.to_string(),
                        kind => format!("first token {kind:?}"),
                    },
                },
                kind => format!("{kind:?}"),
            },
        };
        return invalid(format!(
            "kv_session attribute '{ATTR_FIRST_GEN_TOKENS}' must be a non-empty list whose first token is an integer in 0..={}, got {received}",
            u32::MAX
        ));
    }
    Ok(())
}

fn attribute_string<'a>(attributes: &'a Struct, key: &str) -> BoxedStatusResult<&'a str> {
    match attributes.fields.get(key).map(|value| &value.kind) {
        Some(Some(Kind::StringValue(value))) => Ok(value),
        Some(_) => invalid(format!("kv_session attribute '{key}' must be a string")),
        None => invalid(format!("kv_session is missing attribute '{key}'")),
    }
}

fn attribute_number(attributes: &Struct, key: &str) -> BoxedStatusResult<f64> {
    match attributes.fields.get(key).map(|value| &value.kind) {
        Some(Some(Kind::NumberValue(value))) => Ok(*value),
        Some(_) => invalid(format!("kv_session attribute '{key}' must be a number")),
        None => invalid(format!("kv_session is missing attribute '{key}'")),
    }
}

fn string_value(value: &str) -> Value {
    Value {
        kind: Some(Kind::StringValue(value.to_string())),
    }
}

fn number_value(value: f64) -> Value {
    Value {
        kind: Some(Kind::NumberValue(value)),
    }
}

fn list_value(values: Vec<Value>) -> Value {
    Value {
        kind: Some(Kind::ListValue(ListValue { values })),
    }
}
