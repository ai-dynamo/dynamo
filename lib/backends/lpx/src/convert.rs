// SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Conversion between Dynamo's `PreprocessedRequest` / `LLMEngineOutput` and
//! the LPX engines' OpenEngine (`openengine.v1`) messages.
//!
//! Check the advertised mode before sending a guide. Reject options that
//! cannot be represented or returned to the caller. For other options the
//! engine reports its own errors through OpenEngine.

use tonic_v14 as tonic;

use std::collections::BTreeSet;
use std::sync::Arc;

use dynamo_backend_common::{
    BackendError, DynamoError, ErrorType, FinishReason, GuidedDecodingOptions, LLMEngineOutput,
    PrefillResult, PreprocessedRequest, PromptTokensDetails, StopReason, usage,
};

use crate::client::{
    engine_shutdown, invalid_argument, is_broken_stream, protocol_error, stream_incomplete,
    stream_status_to_dynamo,
};
use crate::handoff;
use crate::model::{DiscoveredEngine, engine_label};
use crate::pb;

pub(crate) fn build_generate_request(
    request: &PreprocessedRequest,
    request_id: &str,
    engine: &DiscoveredEngine,
) -> Result<pb::GenerateRequest, DynamoError> {
    let cache_salt = cache_salt(request, engine)?;
    validate_request(request)?;
    let guided = guided_decoding(request.sampling_options.guided_decoding.as_ref(), engine)?;

    let sampling = &request.sampling_options;
    let stop = &request.stop_conditions;
    let session = match request.prefill_result.as_ref() {
        Some(prefill) => Some(handoff::decode_session(prefill)?),
        None => None,
    };
    let kv = (session.is_some() || cache_salt.is_some()).then(|| pb::KvOptions {
        session,
        cache_salt,
        ..Default::default()
    });

    Ok(pb::GenerateRequest {
        request_id: request_id.to_string(),
        // An LPX engine serves one model and ignores the name.
        model: engine.served_model_name.clone(),
        input: Some(pb::generate_request::Input::TokenIds(pb::TokenIds {
            ids: request.token_ids.as_ref().clone(),
        })),
        sampling: Some(pb::SamplingParams {
            temperature: sampling.temperature.map(f64::from),
            top_p: sampling.top_p.map(f64::from),
            top_k: normalize_top_k(sampling.top_k),
            min_p: sampling.min_p.map(f64::from),
            frequency_penalty: sampling.frequency_penalty.map(f64::from),
            presence_penalty: sampling.presence_penalty.map(f64::from),
            repetition_penalty: sampling.repetition_penalty.map(f64::from),
            seed: normalize_seed(sampling.seed)?,
            num_sequences: Some(1),
        }),
        stopping: Some(pb::StoppingOptions {
            max_tokens: Some(max_tokens(request, engine.context_length)),
            // The hybrid engine holds back every stop condition, not only EOS,
            // until the minimum; the LPU-only engine rejects one.
            min_tokens: stop.min_tokens,
            conditions: stop_conditions(request),
            ignore_eos: stop.ignore_eos,
            // Both engines reject `true`. The engine withholds the matched
            // stop token and names it in the finish event, and
            // `ResponseState` returns it when the frontend keeps its text.
            include_stop_in_output: Some(false),
        }),
        // Logprobs are rejected in `validate_request`.
        response: None,
        kv,
        guided,
        media: Vec::new(),
        lora_name: request
            .routing
            .as_ref()
            .and_then(|routing| routing.lora_name.clone())
            .unwrap_or_default(),
        extra: None,
        ..Default::default()
    })
}

/// Builds a minimal one-token Generate that releases the staged KV of a decode
/// leg that is rejected or already cancelled.
pub(crate) fn build_handoff_cleanup_request(
    request: &PreprocessedRequest,
    prefill: &PrefillResult,
    request_id: &str,
    engine: &DiscoveredEngine,
) -> Result<pb::GenerateRequest, DynamoError> {
    let cache_salt = cache_salt(request, engine)?;
    if request.token_ids.is_empty() {
        return Err(invalid_argument("token_ids must not be empty"));
    }
    let session = handoff::decode_session(prefill)?;
    Ok(pb::GenerateRequest {
        request_id: request_id.to_string(),
        input: Some(pb::generate_request::Input::TokenIds(pb::TokenIds {
            ids: request.token_ids.as_ref().clone(),
        })),
        sampling: Some(pb::SamplingParams {
            num_sequences: Some(1),
            ..Default::default()
        }),
        stopping: Some(pb::StoppingOptions {
            max_tokens: Some(1),
            ..Default::default()
        }),
        kv: Some(pb::KvOptions {
            session: Some(session),
            cache_salt,
            ..Default::default()
        }),
        ..Default::default()
    })
}

/// The current span's W3C Trace Context, as `Generate` metadata.
pub(crate) fn trace_headers() -> Vec<(&'static str, String)> {
    let Some(context) = dynamo_runtime::logging::get_distributed_tracing_context() else {
        return Vec::new();
    };
    let mut headers = Vec::with_capacity(2);
    headers.push(("traceparent", context.create_traceparent()));
    if let Some(tracestate) = context.tracestate {
        headers.push(("tracestate", tracestate));
    }
    headers
}

/// -1 and 0 mean "all tokens" in Dynamo, as an unset top_k does in
/// OpenEngine. Any other value is forwarded; the engine rejects a negative
/// one.
fn normalize_top_k(top_k: Option<i32>) -> Option<i32> {
    top_k.filter(|top_k| !matches!(top_k, -1 | 0))
}

fn normalize_seed(seed: Option<i64>) -> Result<Option<u64>, DynamoError> {
    seed.map(|seed| {
        u64::try_from(seed)
            .map_err(|_| invalid_argument(format!("seed must be non-negative; got {seed}")))
    })
    .transpose()
}

/// The output budget, sent with every request because the LPU-only engine
/// rejects a request without a positive one.
///
/// An explicit budget is forwarded unchanged. An absent one is filled the way
/// the hybrid engine fills it, so it sees no difference: the rest of the
/// context window after the prompt, and at least one token. When the prompt
/// already fills the window, its scheduler allows that one boundary token; a
/// longer prompt fails the engine's own admission check.
fn max_tokens(request: &PreprocessedRequest, context_length: u32) -> u32 {
    request.stop_conditions.max_tokens.unwrap_or_else(|| {
        let prompt_tokens = u32::try_from(request.token_ids.len()).unwrap_or(u32::MAX);
        context_length.saturating_sub(prompt_tokens).max(1)
    })
}

/// Stop token IDs only. Stop strings stay with the Dynamo frontend, which
/// matches them on the detokenized stream. The LPU-only engine rejects stop
/// strings and the hybrid engine ignores them, so sending them would only fail
/// LPU-only requests.
fn stop_conditions(request: &PreprocessedRequest) -> Vec<pb::StopCondition> {
    let stop = &request.stop_conditions;
    // Every list stops generation; see `KeptStops` for which matched tokens
    // the output keeps.
    let ids: BTreeSet<u32> = [
        stop.stop_token_ids.as_ref(),
        stop.stop_token_ids_hidden.as_ref(),
        stop.stop_token_ids_visible.as_ref(),
    ]
    .into_iter()
    .flatten()
    .flatten()
    .copied()
    .collect();
    ids.into_iter()
        .map(|id| pb::StopCondition {
            condition: Some(pb::stop_condition::Condition::StopTokenId(id)),
        })
        .collect()
}

fn cache_salt(
    request: &PreprocessedRequest,
    engine: &DiscoveredEngine,
) -> Result<Option<String>, DynamoError> {
    let namespace = request
        .routing
        .as_ref()
        .and_then(|routing| routing.cache_namespace.as_deref())
        .filter(|namespace| !namespace.is_empty());
    if let Some(extra) = &request.extra_args
        && let Some(salt) = extra.get("nvext").and_then(|nvext| nvext.get("cache_salt"))
        && !(salt.is_null() || salt == "")
        && (namespace.is_none() || salt.as_str() != namespace)
    {
        return Err(invalid_argument(
            "extra_args.nvext.cache_salt must match routing.cache_salt",
        ));
    }
    if namespace.is_some() && !engine.supports_cache_salt {
        // Even a one-token cleanup could share prefix-cache entries across namespaces.
        return Err(invalid_argument(format!(
            "cache namespace isolation is not supported by {}",
            engine_label(&engine.engine_name)
        )));
    }
    Ok(namespace.map(str::to_owned))
}

fn guided_decoding(
    guided: Option<&GuidedDecodingOptions>,
    engine: &DiscoveredEngine,
) -> Result<Option<pb::GuidedDecoding>, DynamoError> {
    let Some(guided) = guided else {
        return Ok(None);
    };
    if guided.backend.is_some() {
        return Err(invalid_argument(
            "LPX does not support a guided decoding backend override",
        ));
    }
    if guided.whitespace_pattern.is_some() || guided.ebnf_full_assistant {
        return Err(invalid_argument(
            "OpenEngine guided decoding does not support whitespace_pattern or ebnf_full_assistant",
        ));
    }

    use pb::guided_decoding::Guide;
    // The common validator counts only nonempty lists as constraints.
    if guided
        .choice
        .as_ref()
        .is_some_and(|values| !values.is_empty())
        || guided.regex.is_some()
        || guided.grammar.is_some()
    {
        return Err(invalid_argument(
            "LPX guided decoding does not support choice, regex or grammar",
        ));
    }
    // Only the exact object sentinel can use JsonObject. Preserve every
    // additional field and let the engine check the requested schema or tag.
    let guide = match (&guided.json, &guided.structural_tag) {
        (None, None) => return Ok(None),
        (Some(_), Some(_)) => {
            return Err(invalid_argument(
                "LPX guided decoding cannot combine JSON Schema and structural_tag",
            ));
        }
        (Some(json), None)
            if json.as_object().is_some_and(|schema| {
                schema.len() == 1 && schema.get("type").is_some_and(|kind| kind == "object")
            }) =>
        {
            if engine.supports_json_object {
                Guide::JsonObject(pb::JsonObjectConstraint {})
            } else if engine.supports_json_schema {
                Guide::JsonSchema(json.to_string())
            } else {
                return Err(invalid_argument(
                    "engine does not advertise guided decoding mode GUIDED_DECODING_MODE_JSON_OBJECT",
                ));
            }
        }
        (Some(schema), None) => {
            if !engine.supports_json_schema {
                return Err(invalid_argument(
                    "engine does not advertise guided decoding mode GUIDED_DECODING_MODE_JSON_SCHEMA (JSON Schema)",
                ));
            }
            if !schema.is_object() {
                return Err(invalid_argument(
                    "LPX guided decoding requires a JSON Schema object",
                ));
            }
            Guide::JsonSchema(schema.to_string())
        }
        (None, Some(tag)) => {
            if !engine.supports_structural_tag {
                return Err(invalid_argument(
                    "engine does not advertise guided decoding mode GUIDED_DECODING_MODE_STRUCTURAL_TAG (structural_tag)",
                ));
            }
            if !tag.is_object() {
                return Err(invalid_argument(
                    "LPX guided decoding requires a structural_tag object",
                ));
            }
            Guide::StructuralTag(tag.to_string())
        }
    };
    Ok(Some(pb::GuidedDecoding {
        guide: Some(guide),
        backend: String::new(),
    }))
}

fn validate_request(request: &PreprocessedRequest) -> Result<(), DynamoError> {
    if request.token_ids.is_empty() {
        return Err(invalid_argument("token_ids must not be empty"));
    }
    if request.prompt_embeds.is_some() {
        return Err(invalid_argument(
            "prompt embeddings are not supported by the LPX sidecar",
        ));
    }
    if request.multi_modal_data.is_some()
        || request.mm_routing_info.is_some()
        || request.encoder_result.is_some()
    {
        return Err(invalid_argument(
            "multimodal requests are not supported by the LPX sidecar",
        ));
    }
    if request.bootstrap_info.is_some() {
        return Err(invalid_argument(
            "a bootstrap handoff is not supported by the LPX sidecar; it consumes vLLM NIXL \
             handoffs only",
        ));
    }
    let sampling = &request.sampling_options;
    if sampling.n.unwrap_or(1) != 1 {
        return Err(invalid_argument("n must be 1"));
    }
    if sampling.best_of.unwrap_or(1) != 1 {
        return Err(invalid_argument("best_of must be 1"));
    }
    if sampling.use_beam_search.unwrap_or(false) {
        return Err(invalid_argument("beam search is not supported"));
    }
    if sampling.watermarking.is_some() {
        return Err(invalid_argument(
            "watermarking is not supported by the LPX sidecar",
        ));
    }
    if sampling
        .logit_bias
        .as_ref()
        .is_some_and(|bias| !bias.is_empty())
    {
        return Err(invalid_argument(
            "logit_bias is not supported by the LPX sidecar",
        ));
    }
    if request.output_options.prompt_logprobs.is_some() {
        return Err(invalid_argument(
            "prompt logprobs are not supported by the LPX sidecar",
        ));
    }
    if request.output_options.logprobs.is_some() {
        return Err(invalid_argument(
            "logprobs are not supported by the LPX sidecar",
        ));
    }
    if let Some(extra_sampling) = request
        .extra_args
        .as_ref()
        .and_then(|extra| extra.get("sampling_options"))
    {
        // An empty allow-list allows nothing; an empty deny-list bans nothing.
        for key in ["allowed_token_ids", "logprob_token_ids"] {
            if extra_sampling.get(key).is_some() {
                return Err(invalid_argument(format!(
                    "{key} is not supported by the LPX sidecar"
                )));
            }
        }
        if extra_sampling
            .get("bad_words_token_ids")
            .and_then(|value| value.as_array())
            .is_some_and(|ids| !ids.is_empty())
        {
            return Err(invalid_argument(
                "bad_words_token_ids is not supported by the LPX sidecar",
            ));
        }
    }
    let stop = &request.stop_conditions;
    if sampling.include_stop_str_in_output == Some(true) {
        return Err(invalid_argument(
            "include_stop_str_in_output is not supported by the LPX sidecar",
        ));
    }
    if stop.max_thinking_tokens.is_some() {
        return Err(invalid_argument(
            "max_thinking_tokens is not supported by the LPX sidecar",
        ));
    }
    if let Some(routing) = request.routing.as_ref() {
        if routing.priority.is_some_and(|priority| priority != 0) {
            return Err(invalid_argument(
                "request priority is not supported by the LPX sidecar",
            ));
        }
        // The worker registers one data-parallel rank. `prefill_dp_rank`
        // targets the vLLM prefill worker, not this one, so it is ignored.
        if routing.dp_rank.is_some_and(|rank| rank != 0) {
            return Err(invalid_argument(
                "nonzero data-parallel rank targeting is not supported by the LPX sidecar",
            ));
        }
    }
    Ok(())
}

/// Streaming response reducer: the engine streams `token` events and ends
/// with a `finished` event carrying authoritative usage.
pub(crate) struct ResponseState {
    /// Names the engine in protocol and engine errors.
    engine_name: Arc<str>,
    prompt_tokens: u32,
    completion_tokens: u32,
    /// `Some` on a decode leg: the prefill worker's cache-hit count, which is
    /// the only meaningful one there. The decode engine would count the
    /// transferred blocks, a different quantity reported under the same name.
    handoff_cached_tokens: Option<Option<u32>>,
    kept_stops: KeptStops,
    immediate_json: bool,
}

/// The matched stop tokens the frontend decodes: a visible one, such as
/// gpt-oss's `<|call|>`, and any one under `no_stop_trim` or
/// `retain_model_stop_token_text`. They are sent as a bare ID. Every other
/// matched stop is sent with empty pre-decoded text, so it is counted, not shown.
enum KeptStops {
    All,
    Visible(Vec<u32>),
}

impl KeptStops {
    fn new(request: &PreprocessedRequest) -> Self {
        let output = &request.output_options;
        if output.no_stop_trim == Some(true) || output.retain_model_stop_token_text == Some(true) {
            Self::All
        } else {
            Self::Visible(
                request
                    .stop_conditions
                    .stop_token_ids_visible
                    .clone()
                    .unwrap_or_default(),
            )
        }
    }

    fn contains(&self, id: u32) -> bool {
        match self {
            Self::All => true,
            Self::Visible(ids) => ids.contains(&id),
        }
    }
}

impl ResponseState {
    pub(crate) fn new(request: &PreprocessedRequest, engine: &DiscoveredEngine) -> Self {
        Self {
            engine_name: Arc::clone(&engine.engine_name),
            prompt_tokens: request.token_ids.len() as u32,
            completion_tokens: 0,
            handoff_cached_tokens: request.prefill_result.as_ref().map(|prefill| {
                prefill
                    .prompt_tokens_details
                    .as_ref()
                    .and_then(|details| details.cached_tokens)
            }),
            kept_stops: KeptStops::new(request),
            // Bare JSON starts at token zero. Tags keep their reasoning and tool parsers.
            immediate_json: request
                .sampling_options
                .guided_decoding
                .as_ref()
                .is_some_and(|guide| guide.json.is_some()),
        }
    }

    pub(crate) fn protocol_error(&self, message: impl Into<String>) -> DynamoError {
        protocol_error(engine_label(&self.engine_name), message)
    }

    pub(crate) fn stream_incomplete(&self, message: &str) -> DynamoError {
        stream_incomplete(format!("{} {message}", engine_label(&self.engine_name)))
    }

    pub(crate) fn prompt_tokens(&self) -> u32 {
        self.prompt_tokens
    }

    pub(crate) fn completion_tokens(&self) -> u32 {
        self.completion_tokens
    }

    pub(crate) fn convert(
        &mut self,
        response: pb::GenerateResponse,
    ) -> Result<Option<LLMEngineOutput>, DynamoError> {
        let pb::GenerateResponse { event, usage, .. } = response;
        let Some(event) = event else {
            return Err(self.protocol_error("response carried no event"));
        };
        match event {
            pb::generate_response::Event::Token(token) => self.convert_token(token),
            pb::generate_response::Event::Finished(finished) => {
                self.convert_finished(finished, usage).map(Some)
            }
            pb::generate_response::Event::Error(error) => {
                Err(engine_error(error, engine_label(&self.engine_name)))
            }
            pb::generate_response::Event::PrefillReady(_) => Err(self.protocol_error(
                "received a prefill_ready event; this sidecar serves aggregated and decode \
                 requests only",
            )),
            pb::generate_response::Event::Prompt(_) => Err(self.protocol_error(
                "received an unexpected prompt event; prompt logprobs are not requested",
            )),
        }
    }

    fn convert_token(
        &mut self,
        token: pb::TokenOutput,
    ) -> Result<Option<LLMEngineOutput>, DynamoError> {
        self.check_output_index(token.output_index)?;
        let token_ids: Vec<u32> = token.tokens.into_iter().map(|info| info.token_id).collect();
        if token_ids.is_empty() {
            return Ok(None);
        }
        // Python response processors do not have the selected worker's
        // runtime config. Report the boundary once, with the first token.
        let extra_args = (self.immediate_json && self.completion_tokens == 0)
            .then(|| Box::new(serde_json::json!({"immediate_json": true})));
        self.completion_tokens = self
            .completion_tokens
            .saturating_add(token_ids.len() as u32);
        Ok(Some(LLMEngineOutput {
            token_ids,
            extra_args,
            index: Some(0),
            ..Default::default()
        }))
    }

    fn convert_finished(
        &mut self,
        finished: pb::GenerationFinished,
        reported: Option<pb::Usage>,
    ) -> Result<LLMEngineOutput, DynamoError> {
        self.check_output_index(finished.output_index)?;
        let finish_reason = match pb::FinishReason::try_from(finished.reason).map_err(|_| {
            self.protocol_error(format!("unknown finish reason {}", finished.reason))
        })? {
            pb::FinishReason::Stop => FinishReason::Stop,
            pb::FinishReason::Length => FinishReason::Length,
            pb::FinishReason::Cancelled => FinishReason::Cancelled,
            pb::FinishReason::Unspecified => {
                return Err(
                    self.protocol_error("terminal response has an unspecified finish reason")
                );
            }
        };
        let matched = finished
            .stop_match
            .and_then(|stop_match| stop_match.r#match);
        // An engine withholds only a stop token it names: the hybrid engine
        // names none when its final batch is empty.
        let matched_token = match &matched {
            Some(
                pb::stop_match::Match::StopTokenId(id) | pb::stop_match::Match::EosTokenId(id),
            ) => Some(*id),
            Some(pb::stop_match::Match::StopText(_)) | None => None,
        };
        let kept = matched_token.filter(|id| self.kept_stops.contains(*id));
        if matched_token.is_some() {
            self.completion_tokens = self.completion_tokens.saturating_add(1);
        }
        // Every matched stop is sent so the frontend counts it. A hidden one
        // carries empty text: a bare ID would show at the `min_tokens` boundary.
        let (token_ids, text) = match (kept, matched_token) {
            (Some(id), _) => (vec![id], None),
            (None, Some(id)) => (vec![id], Some(String::new())),
            (None, None) => (Vec::new(), None),
        };
        let mut cached_tokens = self.handoff_cached_tokens.flatten();
        // The final usage is authoritative over the streamed counts, but never
        // counts fewer tokens than the output carries: the hybrid engine counts
        // the stop token it withholds and the LPU-only engine does not.
        if let Some(reported) = &reported {
            if reported.prompt_tokens != 0 {
                self.prompt_tokens = reported.prompt_tokens;
            }
            if reported.completion_tokens != 0 {
                self.completion_tokens = reported.completion_tokens.max(self.completion_tokens);
            }
            if self.handoff_cached_tokens.is_none() {
                cached_tokens = reported.cached_prompt_tokens;
            }
        }
        let mut completion_usage = usage(self.prompt_tokens, self.completion_tokens);
        completion_usage.prompt_tokens_details = cached_tokens.map(|cached| PromptTokensDetails {
            cached_tokens: Some(cached.min(self.prompt_tokens)),
            ..Default::default()
        });
        // Reasoning tokens are part of completion usage. Leave a missing or
        // zero count to the frontend estimator.
        let reasoning_tokens = reported
            .and_then(|usage| usage.reasoning_tokens)
            .unwrap_or_default()
            .min(self.completion_tokens);
        if reasoning_tokens > 0 {
            completion_usage
                .completion_tokens_details
                .get_or_insert_default()
                .reasoning_tokens = Some(reasoning_tokens);
        }
        Ok(LLMEngineOutput {
            token_ids,
            text,
            index: Some(0),
            finish_reason: Some(finish_reason),
            stop_reason: matched.map(|matched| match matched {
                pb::stop_match::Match::StopTokenId(id) | pb::stop_match::Match::EosTokenId(id) => {
                    StopReason::Int(i64::from(id))
                }
                pb::stop_match::Match::StopText(text) => StopReason::String(text),
            }),
            completion_usage: Some(completion_usage),
            ..Default::default()
        })
    }

    /// The engine streams one sequence and must name it, as the contract
    /// requires.
    fn check_output_index(&self, index: Option<u32>) -> Result<(), DynamoError> {
        match index {
            Some(0) => Ok(()),
            Some(index) => {
                Err(self.protocol_error(format!("received unsupported output index {index}")))
            }
            None => Err(self.protocol_error(
                "response carried no output index; the OpenEngine contract requires one",
            )),
        }
    }
}

/// How a `Generate` status received before the response stream opened
/// reaches the frontend.
pub(crate) enum DispatchFailure {
    /// Returned as an error from `generate`. The frontend may migrate it,
    /// which re-runs prefill on another pair of workers.
    Retryable(DynamoError),
    /// Delivered as the stream's first item, which the frontend never
    /// migrates: another worker would reject the request the same way.
    Rejected(DynamoError),
}

/// Only UNAVAILABLE (the engine starting, paused, full or draining, or the
/// transport down) or a broken connection can succeed elsewhere. Every other
/// status rejects this request itself.
pub(crate) fn dispatch_failure(status: tonic::Status) -> DispatchFailure {
    let retryable = status.code() == tonic::Code::Unavailable || is_broken_stream(&status);
    let error = stream_status_to_dynamo("Generate", status);
    if retryable {
        DispatchFailure::Retryable(error)
    } else {
        DispatchFailure::Rejected(error)
    }
}

/// A status that ended an open response stream. An engine ends open streams
/// with UNAVAILABLE when it restarts, drains or shuts down; the request can
/// succeed elsewhere, so it is reported as a migratable engine shutdown. A
/// broken connection is migratable too.
pub(crate) fn stream_status(status: tonic::Status) -> DynamoError {
    if status.code() == tonic::Code::Unavailable {
        engine_shutdown(format!(
            "Generate: {} ({:?})",
            status.message(),
            status.code()
        ))
    } else {
        stream_status_to_dynamo("Generate", status)
    }
}

/// An in-band failure of a request the engine had accepted. Only the hybrid
/// engine sends these; the LPU-only engine reports every failure as a gRPC
/// status.
fn engine_error(error: pb::EngineError, engine: &str) -> DynamoError {
    let code = pb::ErrorCode::try_from(error.code).unwrap_or(pb::ErrorCode::Unspecified);
    let message = if error.message.trim().is_empty() {
        format!("{engine} reported engine error {code:?}")
    } else {
        format!("{engine} engine error: {}", error.message)
    };
    if error.retryable {
        return engine_shutdown(message);
    }
    match code {
        pb::ErrorCode::InvalidArgument
        | pb::ErrorCode::UnsupportedFeature
        | pb::ErrorCode::DuplicateRequest
        | pb::ErrorCode::RoleMismatch => invalid_argument(message),
        // A decode engine reports a failed KV pull as INTERNAL with a "KV
        // transfer failed: …" message, which passes through.
        _ => unknown(message),
    }
}

fn unknown(message: String) -> DynamoError {
    DynamoError::builder()
        .error_type(ErrorType::Backend(BackendError::Unknown))
        .message(message)
        .build()
}
