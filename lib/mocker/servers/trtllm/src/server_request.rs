// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use prost_types_v14 as prost_types;
use tonic_v14 as tonic;

use std::collections::BTreeSet;

use dynamo_mocker::common::protocols::DirectRequest;
use dynamo_mocker::live::{DeterministicTokenGenerator, stable_request_uuid};
use dynamo_trtllm::proto as pb;
use prost_types::{Struct, Value, value::Kind};
use tonic::Status;
use uuid::Uuid;

use super::handoff;
use super::{BoxedStatusResult, MockerServerConfig, ServerMode};

/// Spelled out rather than imported from the sidecar: this pair is the one part
/// of the contract the real TensorRT-LLM servicer binds by literal string, so
/// sharing the constant with the code under test would let a rename pass the
/// whole integration suite and fail against a real engine.
const REQUEST_TYPE_KEY: &str = "request_type";
const CONTEXT_ONLY: &str = "context_only";
/// TensorRT-LLM's token-only switch, spelled out for the same reason.
const DETOKENIZE_KEY: &str = "detokenize";

pub(super) const DEFAULT_MAX_NEW_TOKENS: u32 = 20;
// Bound the synthetic token plan and full-response delivery buffer.
pub(super) const MAX_NEW_TOKENS: u32 = 1_000_000;
pub(super) const MAX_CANDIDATES: usize = 20;

#[derive(Debug)]
pub(super) struct PreparedRequest {
    pub(super) uuid: Uuid,
    pub(super) request_id: String,
    pub(super) has_kv_session: bool,
    output_tokens: DeterministicTokenGenerator,
    /// The context phase's first token, replayed as this leg's first output —
    /// what a real generation worker does with the handoff. The sidecar drops
    /// the prefill leg's tokens, so the token is delivered to the client once.
    replayed_first_token: Option<u32>,
    /// Selected and candidate logprobs from the context phase, absent if not requested.
    replayed_first_logprobs: Option<Vec<pb::LogProb>>,
    prompt_tokens: Vec<u32>,
    prompt_len: usize,
    pub(super) max_output_tokens: usize,
    /// Token IDs that end the request with `STOP` instead of `LENGTH`. Stop
    /// *strings* are accepted and never match: this server has no tokenizer, so
    /// it has no text to match them against.
    stop_token_ids: BTreeSet<u32>,
    include_stop_in_output: bool,
    min_output_tokens: usize,
    return_output_logprobs: bool,
    return_prompt_logprobs: bool,
    needs_text: bool,
    output_candidates: Option<pb::CandidateTokenSelection>,
    prompt_candidates: Option<pb::CandidateTokenSelection>,
}

impl PreparedRequest {
    pub(super) fn new(
        request: pb::GenerateRequest,
        config: &MockerServerConfig,
        max_num_tokens: Option<usize>,
    ) -> BoxedStatusResult<Self> {
        if request.request_id.is_empty() {
            return Err(Box::new(Status::invalid_argument(
                "request_id must be non-empty",
            )));
        }
        // Only emptiness is rejected. A real TensorRT-LLM server loads one
        // model and serves it under whatever non-empty name the request names
        // -- verified against 1.3.0rc26, which answers `Generate` and
        // `GetModelInfo` for an unrelated name with the loaded model's info.
        // Rejecting a mismatch here would fail requests the real engine serves,
        // which is the one thing this mocker must never do.
        if request.model.is_empty() {
            return Err(Box::new(Status::invalid_argument(
                "model must be non-empty",
            )));
        }
        reject_unsupported(&request)?;

        let prompt_tokens = match request.input {
            Some(pb::generate_request::Input::TokenIds(ids)) => ids.ids,
            Some(pb::generate_request::Input::Prompt(_)) => {
                return Err(Box::new(Status::unimplemented(
                    "the Mocker server has no tokenizer; send token_ids instead of prompt",
                )));
            }
            None => {
                return Err(Box::new(Status::invalid_argument(
                    "request carries no input",
                )));
            }
        };
        if prompt_tokens.is_empty() {
            return Err(Box::new(Status::invalid_argument(
                "token_ids must not be empty",
            )));
        }

        let kv = request.kv.unwrap_or_default();
        validate_role(
            is_context_only(request.extra.as_ref()),
            kv.session.as_ref(),
            config.mode,
        )?;
        if let Some(session) = kv.session.as_ref() {
            handoff::validate_session(session)?;
        }

        let stopping = request.stopping.unwrap_or_default();
        let max_output_tokens = max_output_tokens(&stopping, config.mode)?;
        // TensorRT-LLM checks a prompt against max_num_tokens unless the
        // request is generation-only, which on the wire means it carries a
        // KV session. Context-only requests are checked.
        if kv.session.is_none()
            && let Some(max_num_tokens) = max_num_tokens
            && prompt_tokens.len()
                > max_num_tokens.saturating_mul(config.context_parallel_size as usize)
        {
            // `{:?}` matches Python's float formatting, as in `513.0`.
            return Err(Box::new(Status::internal(format!(
                "The prompt length ({:?}) should not exceed max_num_tokens ({max_num_tokens})",
                prompt_tokens.len() as f64 / f64::from(config.context_parallel_size)
            ))));
        }
        if prompt_tokens.len() > config.context_length as usize {
            // TensorRT-LLM reports an overlong prompt as INTERNAL, not INVALID_ARGUMENT.
            return Err(Box::new(Status::internal(format!(
                "The prompt length ({}) should not exceed the context length ({})",
                prompt_tokens.len(),
                config.context_length
            ))));
        }
        let remaining_tokens = (config.context_length as usize).saturating_sub(prompt_tokens.len());
        if remaining_tokens == 0 {
            return Err(Box::new(Status::invalid_argument(format!(
                "prompt ({}) leaves no output tokens within the context length of {}",
                prompt_tokens.len(),
                config.context_length
            ))));
        }
        let max_output_tokens = max_output_tokens.min(remaining_tokens);

        let request_id = request.request_id;
        let uuid = stable_request_uuid(config.seed, &request_id);
        let response = request.response.unwrap_or_default();

        Ok(Self {
            uuid,
            has_kv_session: kv.session.is_some(),
            output_tokens: DeterministicTokenGenerator::new(config.seed, &request_id),
            replayed_first_token: kv.session.as_ref().and_then(handoff::first_gen_token),
            replayed_first_logprobs: kv
                .session
                .as_ref()
                .map(handoff::first_gen_logprobs)
                .transpose()?
                .flatten(),
            request_id,
            prompt_len: prompt_tokens.len(),
            prompt_tokens,
            max_output_tokens,
            stop_token_ids: stopping
                .conditions
                .iter()
                .filter_map(|condition| match condition.condition {
                    Some(pb::stop_condition::Condition::StopTokenId(id)) => Some(id),
                    _ => None,
                })
                .collect(),
            include_stop_in_output: stopping.include_stop_in_output == Some(true),
            min_output_tokens: stopping.min_tokens.unwrap_or(0) as usize,
            return_output_logprobs: response.return_output_logprobs == Some(true),
            return_prompt_logprobs: response.return_prompt_logprobs == Some(true),
            needs_text: needs_text(request.extra.as_ref())?,
            output_candidates: response.output_candidates,
            prompt_candidates: response.prompt_candidates,
        })
    }

    pub(super) fn direct_request(&mut self) -> DirectRequest {
        DirectRequest {
            tokens: if self.return_prompt_logprobs {
                self.prompt_tokens.clone()
            } else {
                std::mem::take(&mut self.prompt_tokens)
            },
            max_output_tokens: self.max_output_tokens,
            uuid: Some(self.uuid),
            dp_rank: super::DP_RANK,
            output_token_ids: Some(
                (0..self.max_output_tokens)
                    .map(|position| self.output_token(position))
                    .collect(),
            ),
            ..Default::default()
        }
    }

    /// Whether this token ends the request. A real engine keeps generating
    /// until `min_tokens`, so a stop condition before that does not fire.
    pub(super) fn is_stop_token(&self, token_id: u32, generated: usize) -> bool {
        generated >= self.min_output_tokens && self.stop_token_ids.contains(&token_id)
    }

    /// Whether a matched stop token is streamed before the terminal.
    pub(super) fn streams_stop_token(&self) -> bool {
        self.include_stop_in_output
    }

    /// The terminal a stop condition produces. The matched token is reported;
    /// it is streamed only with `include_stop_in_output`.
    pub(super) fn stopped(
        &self,
        token_id: u32,
        generated: usize,
        cached_tokens: Option<usize>,
    ) -> pb::GenerateResponse {
        let mut response = self.finished(pb::FinishReason::Stop, generated, cached_tokens);
        if let Some(pb::generate_response::Event::Finished(finished)) = response.event.as_mut() {
            finished.stop_match = Some(pb::StopMatch {
                r#match: Some(pb::stop_match::Match::StopTokenId(token_id)),
            });
        }
        response
    }

    pub(super) fn prompt_len(&self) -> usize {
        self.prompt_len
    }

    pub(super) fn output_token(&self, position: usize) -> u32 {
        match (position, self.replayed_first_token) {
            (0, Some(token_id)) => token_id,
            _ => self.output_tokens.token_id(position),
        }
    }

    /// `selection` is the candidate setting for the stream this token belongs
    /// to: output tokens and prompt tokens are configured separately, and using
    /// one for the other silently returns nothing when only the other was asked
    /// for.
    fn token_info(
        &self,
        token_id: u32,
        with_logprobs: bool,
        selection: Option<&pb::CandidateTokenSelection>,
    ) -> pb::TokenInfo {
        // The real servicer decodes token strings only for logprob display.
        if !with_logprobs {
            return pb::TokenInfo {
                token_id,
                ..Default::default()
            };
        }
        pb::TokenInfo {
            token_id,
            token: token_text(token_id),
            logprob: Some(selected_logprob(token_id)),
            rank: Some(1),
            candidates: candidates(token_id, selection),
        }
    }

    /// Reports the logprobs the context phase handed off rather than
    /// regenerating them.
    fn replayed_token_info(&self, token_id: u32, logprobs: &[pb::LogProb]) -> pb::TokenInfo {
        let selected = logprobs.iter().find(|entry| entry.token_id == token_id);
        let selection = self
            .output_candidates
            .as_ref()
            .and_then(|selection| selection.selection.as_ref());
        let mut candidates: Vec<_> = logprobs
            .iter()
            .filter(|entry| match selection {
                Some(pb::candidate_token_selection::Selection::TopN(count)) => {
                    entry.rank.is_some_and(|rank| rank <= *count)
                }
                Some(pb::candidate_token_selection::Selection::TokenIds(ids)) => {
                    ids.ids.contains(&entry.token_id)
                }
                Some(pb::candidate_token_selection::Selection::All(_)) => true,
                None => false,
            })
            .map(|entry| pb::LogProb {
                token_id: entry.token_id,
                logprob: entry.logprob,
                token: token_text(entry.token_id),
                rank: entry.rank,
            })
            .collect();
        candidates.sort_by_key(|entry| entry.rank);
        pb::TokenInfo {
            token_id,
            token: token_text(token_id),
            logprob: selected.map(|entry| entry.logprob),
            rank: selected.and_then(|entry| entry.rank),
            candidates,
        }
    }

    pub(super) fn token_output(&self, token_id: u32, position: usize) -> pb::TokenOutput {
        let is_replayed = position == 0 && self.replayed_first_token == Some(token_id);
        let info = match &self.replayed_first_logprobs {
            Some(logprobs) if is_replayed && self.return_output_logprobs => {
                self.replayed_token_info(token_id, logprobs)
            }
            _ => self.token_info(
                token_id,
                self.return_output_logprobs && !is_replayed,
                self.output_candidates.as_ref(),
            ),
        };
        pb::TokenOutput {
            output_index: Some(0),
            text: if self.needs_text {
                token_text(token_id)
            } else {
                String::new()
            },
            tokens: vec![info],
        }
    }

    pub(super) fn prompt_output(&self) -> Option<pb::PromptOutput> {
        self.return_prompt_logprobs.then(|| pb::PromptOutput {
            tokens: self
                .prompt_tokens
                .iter()
                .map(|token_id| self.token_info(*token_id, true, self.prompt_candidates.as_ref()))
                .collect(),
        })
    }

    pub(super) fn usage(
        &self,
        completion_tokens: usize,
        cached_tokens: Option<usize>,
    ) -> pb::Usage {
        let prompt_tokens = self.prompt_len() as u32;
        let completion_tokens = completion_tokens as u32;
        pb::Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            // A real engine always recomputes the last prompt token, so a fully
            // cached prompt reports `prompt_len - 1`, never `prompt_len`
            // (measured against 1.3.0rc26: 95 of 96 on a repeated prompt).
            // Reporting the whole prompt would make a 100% hit rate look
            // reachable when it is not.
            cached_prompt_tokens: cached_tokens
                .map(|tokens| (tokens as u32).min(prompt_tokens.saturating_sub(1))),
            reasoning_tokens: None,
        }
    }

    /// The terminal event an aggregated or decode request ends with.
    pub(super) fn finished(
        &self,
        reason: pb::FinishReason,
        generated: usize,
        cached_tokens: Option<usize>,
    ) -> pb::GenerateResponse {
        super::response_with_usage(
            &self.request_id,
            pb::generate_response::Event::Finished(pb::GenerationFinished {
                output_index: Some(0),
                reason: reason as i32,
                message: String::new(),
                stop_match: None,
            }),
            Some(self.usage(generated, cached_tokens)),
        )
    }

    /// The terminal event a context request ends with instead of `finished`.
    pub(super) fn prefill_ready(&self, config: &MockerServerConfig) -> pb::PrefillReady {
        let first_token = self.output_token(0);
        pb::PrefillReady {
            kv_session: Some(handoff::build_session(
                config,
                handoff::session_id(self.uuid),
                &self.request_id,
                self.prompt_len(),
                &self.token_info(
                    first_token,
                    self.return_output_logprobs,
                    self.output_candidates.as_ref(),
                ),
            )),
        }
    }
}

fn max_output_tokens(stopping: &pb::StoppingOptions, mode: ServerMode) -> BoxedStatusResult<usize> {
    if mode == ServerMode::Prefill {
        // The client is expected to ask for exactly one token on a context
        // request. Forcing it instead of checking would hide a client that
        // stopped doing so, which is the behaviour this leg exists to test.
        if stopping.max_tokens != Some(1) {
            return Err(Box::new(Status::invalid_argument(format!(
                "a context_only request must ask for exactly one token, got {:?}",
                stopping.max_tokens
            ))));
        }
        return Ok(1);
    }
    let requested = match stopping.max_tokens {
        // The field is `optional`, so an explicit zero is a real request rather
        // than "unset", and asking for no tokens is not satisfiable.
        Some(0) => {
            return Err(Box::new(Status::invalid_argument(
                "max_tokens must be greater than zero",
            )));
        }
        Some(max_tokens) => max_tokens,
        None => DEFAULT_MAX_NEW_TOKENS,
    };
    if requested > MAX_NEW_TOKENS {
        return Err(Box::new(Status::invalid_argument(format!(
            "max_tokens {requested} exceeds the Mocker limit of {MAX_NEW_TOKENS}"
        ))));
    }
    if stopping.min_tokens.unwrap_or(0) > requested {
        return Err(Box::new(Status::invalid_argument(
            "min_tokens must not exceed max_tokens",
        )));
    }
    Ok(requested as usize)
}

fn reject_unsupported(request: &pb::GenerateRequest) -> BoxedStatusResult<()> {
    fn unsupported(what: &str) -> BoxedStatusResult<()> {
        Err(Box::new(Status::unimplemented(format!(
            "{what} is not simulated by the Mocker server"
        ))))
    }
    if !request.media.is_empty() {
        return unsupported("multimodal media");
    }
    if request.encoded_media.is_some() {
        return unsupported("encoder handoffs");
    }
    if !request.lora_name.is_empty() {
        return unsupported("LoRA selection");
    }
    if request
        .sampling
        .as_ref()
        .is_some_and(|sampling| !matches!(sampling.num_sequences, None | Some(0) | Some(1)))
    {
        return unsupported("num_sequences greater than one");
    }
    // The Mocker samples from its own scheduler, so it cannot honour a grammar.
    // Answering an unconstrained completion would look like success and quietly
    // invalidate whatever the caller was asserting -- the same reason the
    // features above are refused rather than ignored. The sidecar always sends
    // this field when the request carries a constraint
    // (`convert::guided_decoding`), so an unsimulated one is always visible here.
    if request.guided.is_some() {
        return unsupported("guided decoding");
    }
    if let Some(kv) = request.kv.as_ref() {
        if kv.bypass_prefix_cache == Some(true) {
            return unsupported("prefix cache bypass");
        }
        if kv.cache_salt.as_ref().is_some_and(|salt| !salt.is_empty()) {
            return unsupported("cache_salt");
        }
    }
    Ok(())
}

fn is_context_only(extra: Option<&Struct>) -> bool {
    extra
        .and_then(|extra| extra.fields.get(REQUEST_TYPE_KEY))
        .and_then(|value| value.kind.as_ref())
        .is_some_and(|kind| matches!(kind, Kind::StringValue(value) if value == CONTEXT_ONLY))
}

/// `extra.detokenize`, true when absent. A non-boolean is refused, as the real
/// servicer refuses it, rather than read as true.
fn needs_text(extra: Option<&Struct>) -> BoxedStatusResult<bool> {
    match extra.and_then(|extra| extra.fields.get(DETOKENIZE_KEY)) {
        None => Ok(true),
        Some(Value {
            kind: Some(Kind::BoolValue(value)),
        }) => Ok(*value),
        Some(_) => Err(Box::new(Status::invalid_argument(
            "extra.detokenize must be a boolean",
        ))),
    }
}

/// A request's disaggregation role has to agree with the role this process was
/// started as. Serving a decode request on a prefill server would "work" and
/// quietly invalidate whatever the test was asserting.
fn validate_role(
    is_context_only: bool,
    session: Option<&pb::KvSessionRef>,
    mode: ServerMode,
) -> BoxedStatusResult<()> {
    let (shape, accepted_by): (&str, &[ServerMode]) = match (is_context_only, session.is_some()) {
        (true, true) => {
            return Err(Box::new(Status::invalid_argument(
                "a request cannot be both context_only and carry a kv_session",
            )));
        }
        (true, false) => ("context_only", &[ServerMode::Prefill]),
        (false, true) => ("carrying a kv_session", &[ServerMode::Decode]),
        // Neither marker is the aggregated shape, and it is also what
        // conditional disaggregation dispatches straight to a decode worker
        // when it bypasses prefill -- the decode engine is then expected to run
        // the context phase itself. The sidecar builds exactly this request
        // (`convert::build_generate_request`, and the
        // `decode_without_a_prefill_result_runs_the_whole_request` test), so a
        // decode server that refused it would reject every bypassed request.
        (false, false) => (
            "neither context_only nor carrying a kv_session",
            &[ServerMode::Aggregated, ServerMode::Decode],
        ),
    };
    if !accepted_by.contains(&mode) {
        return Err(Box::new(Status::failed_precondition(format!(
            "this server runs in {mode} mode, but the request is {shape}"
        ))));
    }
    Ok(())
}

fn token_text(token_id: u32) -> String {
    format!("<token:{token_id}>")
}

fn selected_logprob(token_id: u32) -> f64 {
    -0.1 * f64::from((token_id % 10) + 1)
}

fn candidates(selected: u32, selection: Option<&pb::CandidateTokenSelection>) -> Vec<pb::LogProb> {
    let candidate = |index: usize, token_id: u32| pb::LogProb {
        token_id,
        logprob: selected_logprob(selected) - 0.1 * index as f64,
        token: token_text(token_id),
        rank: Some(index as u32 + 1),
    };
    match selection.and_then(|selection| selection.selection.as_ref()) {
        None => Vec::new(),
        Some(pb::candidate_token_selection::Selection::TopN(count)) => (0..(*count as usize)
            .min(MAX_CANDIDATES))
            .map(|index| candidate(index, selected.wrapping_add(index as u32)))
            .collect(),
        Some(pb::candidate_token_selection::Selection::TokenIds(ids)) => ids
            .ids
            .iter()
            .take(MAX_CANDIDATES)
            .enumerate()
            .map(|(index, &token_id)| candidate(index, token_id))
            .collect(),
        Some(pb::candidate_token_selection::Selection::All(_)) => (0..MAX_CANDIDATES)
            .map(|index| candidate(index, selected.wrapping_add(index as u32)))
            .collect(),
    }
}
