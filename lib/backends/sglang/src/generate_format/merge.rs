// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SGLang `/generate` as a [`GenerateFormat`].
//!
//! With incremental streaming, each chunk holds only the new part of `text`,
//! `output_ids` and the output-side lists; prompt-side values come in full on
//! the first chunk, and routed experts arrive on the final one. In P/D decode
//! never runs the prompt: input logprobs come from prefill, and prefill's
//! `routed_experts` rows replace decode's stale prompt rows
//! (sgl-project/sglang#44002).
//!
//! The rules live in `merge_rules.json` and mirror SGLang code. When bumping
//! SGLang, re-check these upstream sources and update the file:
//!
//! - `python/sglang/srt/managers/tokenizer_manager.py`:
//!   `_INCREMENTAL_STREAMING_META_INFO_KEYS` and `_coalesce_streaming_chunks`
//!   (`delta`), `_handle_batch_output` and `add_logprob_to_meta_info` (every
//!   `meta_info` key), `_build_flat_input_top_logprobs_fields*` (flat input
//!   top-logprob keys).
//! - `python/sglang/srt/managers/io_struct.py`: `GenerateReqInput` (the
//!   `return_*` request flags).
//! - `python/sglang/srt/managers/scheduler_components/output_streamer.py`:
//!   decode servers send no input logprobs (`prompt`).
//! - `python/sglang/srt/managers/scheduler_components/batch_result_processor.py`
//!   (`_maybe_collect_routed_experts`) and `disaggregation/prefill.py`: which
//!   server reports which `routed_experts` rows (`sequence_final`).
//! - `python/sglang/srt/sampling/sampling_params.py` and `GenerateReqInput`:
//!   fields whose engine state a retry cannot rebuild (`block_unless_default`).
//! - `batch_result_processor._maybe_update_reasoning_tokens`: after a
//!   migration inside a reasoning span, `reasoning_tokens` is a lower bound,
//!   because a retry's think-start tag is in its prompt.
//! - `tokenizer_manager._validate_one_request` and
//!   `rust/sglang-server/src/tokenizer_manager/to_scheduler_validation.rs`
//!   (`check_total_tokens`):
//!   an input that fills the context window, or a stated budget that
//!   overruns it, is rejected. A preferred budget is clamped. See `migrate.rs`.
//! - `rust/sglang-server/src/api_server/core/frame.rs`: `weight_versions`
//!   spans count from the attempt's first output token. After a migration
//!   they describe only the last attempt.
//! - `rust/sglang-server/src/api_server/core/frame.rs`: `CoreOutput::meta_info`
//!   (which frames carry input logprobs) and `append_delta` (the Rust server's
//!   own unary join keeps the last non-empty input logprobs).
//!
//! `components/src/dynamo/sglang/tests/test_sglang_generate_merge_contract.py`
//! checks the file against the installed SGLang and fails on unclassified
//! fields.

use std::borrow::Cow;
use std::sync::{Arc, LazyLock};

use dynamo_runtime::error::DynamoError;
use serde_json::{Map, Value, json};

use super::generate::SglangGenerateRequest;
use super::migrate::{Continuation, RequestRules};
use super::{CAPABILITY, PAYLOAD_KEY, RESPONSE_KEY};
use axum::http::StatusCode;
use axum::response::IntoResponse;

use crate::generate_format::response_merge::{Assembler, RuleSet};
use dynamo_frontend_protocols::response_merge::{
    PREFILL_OUTPUT_ANNOTATION, PREFILL_OUTPUT_FIRST_ANNOTATION, prefill_annotations,
};
use dynamo_frontend_protocols::worker::llm_backend::{LLMEngineOutput, PreprocessedRequest};
use dynamo_frontend_protocols::worker::preprocessor::{
    MultimodalData, MultimodalDataMap, RoutingHints,
};
use dynamo_frontend_protocols::worker::{OutputOptions, SamplingOptions, StopConditions};
use dynamo_generate_format::{
    Bound, ClientError, ClientRequest, GenerateExchange, GenerateFormat, Opened,
};
use dynamo_model_card::media_config::MediaFetcher;
use dynamo_preprocessor::media::{MediaFetcherPolicy, max_data_url_bytes};

/// Shared with the SGLang contract test.
pub(super) const RULES_JSON: &str = include_str!("merge_rules.json");
const X_REQUEST_ID_HEADER: &str = "x-request-id";
const X_DATA_PARALLEL_RANK_HEADER: &str = "x-data-parallel-rank";

static RULES: LazyLock<Arc<RuleSet>> =
    LazyLock::new(|| Arc::new(RuleSet::from_json(RULES_JSON).expect("valid merge_rules.json")));
pub(super) static REQUEST_RULES: LazyLock<RequestRules> =
    LazyLock::new(|| RequestRules::from_json(RULES_JSON).expect("valid merge_rules.json"));

/// The response join table.
pub fn rules() -> Arc<RuleSet> {
    RULES.clone()
}

/// The client-facing half of the format; the default is SGLang's own body
/// and response. Formats that only reshape what clients send and receive
/// implement this and keep SGLang's joining, P/D, and migration. A codec
/// that adds a `return_*` request flag classifies it in its [`RuleSet`]
/// (`extend` or `with_request_flags`), or requests that set it do not migrate.
pub trait ClientCodec: Send + Sync + 'static {
    /// Response field semantics; extend the native rules to add engine fields.
    fn rules(&self) -> Arc<RuleSet> {
        rules()
    }

    /// Join a sequence value at the P/D seam: `prefix` is prefill's value and
    /// `target` decode's. The result keeps `target`'s length, even when
    /// `prefix` is longer, as on a zero-budget retry. Aggregated values pass
    /// through. Return false to omit an unusable field rather than expose
    /// stale rows.
    fn overlay_sequence(&self, _path: &str, prefix: &Value, target: &mut Value) -> bool {
        match (prefix, target) {
            (Value::String(prefix), Value::String(target)) => {
                crate::generate_format::response_merge::overlay_base64_prefix(prefix, target)
            }
            _ => false,
        }
    }

    /// The client's body as an SGLang `/generate` body; `None` when it is one.
    fn decode_request(&self, _body: &[u8]) -> Result<Option<Value>, ClientError> {
        Ok(None)
    }

    /// The client response for one joined SGLang response: a streamed chunk,
    /// or the unary response. Invalid backend data may return an error; the
    /// frontend applies its normal HTTP/SSE error handling.
    fn encode_response(&self, _response: &Value) -> Result<Encoded, DynamoError> {
        Ok(Encoded::Native)
    }

    fn error_body(&self, message: &str) -> Value {
        json!({"error": {"message": message}})
    }

    /// Malformed JSON or request fields; defaults to the codec's error shape.
    fn parse_error_body(&self, message: &str) -> Value {
        self.error_body(message)
    }
}

/// What a [`ClientCodec`] sends for one SGLang response.
pub enum Encoded {
    /// SGLang's response unchanged, without a copy.
    Native,
    Replace(Value),
    /// Nothing, for a streamed chunk.
    Skip,
}

/// SGLang's native client shape.
pub struct Native;

impl ClientCodec for Native {
    fn parse_error_body(&self, message: &str) -> Value {
        json!({
            "object": "error", "message": message, "type": "Bad Request",
            "param": null, "code": 400,
        })
    }
}

pub struct SglangFormat<C: ClientCodec = Native> {
    name: String,
    codec: Arc<C>,
    rules: Arc<RuleSet>,
}

impl SglangFormat {
    pub fn native() -> Self {
        Self::with_codec(super::NAME, Native)
    }
}

impl<C: ClientCodec> SglangFormat<C> {
    fn parse_error(&self, message: String) -> ClientError {
        ClientError {
            status: StatusCode::BAD_REQUEST,
            response: Some(Box::new(
                (
                    StatusCode::BAD_REQUEST,
                    axum::Json(self.codec.parse_error_body(&message)),
                )
                    .into_response(),
            )),
            message,
        }
    }

    pub fn with_codec(name: impl Into<String>, codec: C) -> Self {
        Self {
            name: name.into(),
            rules: codec.rules(),
            codec: Arc::new(codec),
        }
    }
}

/// Move the body's media sources to the request's media, which Dynamo's
/// encoder router sends to an encode worker. Each modality keeps its source
/// order; the native token IDs preserve how media items are interleaved in the
/// prompt.
fn take_encoder_media(
    body: &mut Map<String, Value>,
) -> Result<Option<MultimodalDataMap>, ClientError> {
    let nonempty = |key: &str| {
        body.get(key)
            .is_some_and(|v| !v.is_null() && v.as_array().is_none_or(|items| !items.is_empty()))
    };
    if !nonempty("image_data") && !nonempty("video_data") && !nonempty("audio_data") {
        return Ok(None);
    }
    // SGLang's per-request media options, which the encoder is not given, and
    // the caller's media hashes, which SGLang ignores beside an encoder handoff.
    for field in [
        "images_config",
        "video_config",
        "mm_processor_kwargs",
        "modalities",
        "mm_hashes",
    ] {
        if body.get(field).is_some_and(|v| !v.is_null()) {
            return Err(ClientError::new(format!(
                "{field} is unsupported with an external SGLang encoder"
            )));
        }
    }
    let policy = MediaFetcher::from_env();
    let max_data_url = max_data_url_bytes();
    let mut media = MultimodalDataMap::new();
    for (field, key) in [
        ("image_data", "image_url"),
        ("video_data", "video_url"),
        ("audio_data", "audio_url"),
    ] {
        let sources = match body.remove(field) {
            None | Some(Value::Null) => continue,
            Some(Value::Array(items)) if items.is_empty() => continue,
            Some(Value::Array(items)) => items,
            Some(source) => vec![source],
        };
        let mut items = Vec::with_capacity(sources.len());
        for value in sources {
            let Value::String(source) = value else {
                return Err(ClientError::new(format!(
                    "{field} must be a URL string or a flat list of URL strings with an encoder"
                )));
            };
            if source.starts_with("data:") {
                if source.len() > max_data_url {
                    return Err(ClientError::new(format!(
                        "{field} exceeds DYN_MM_MAX_DATA_URL_MB"
                    )));
                }
                items.push(MultimodalData::RawUrl(source));
            } else {
                let url: url::Url = source
                    .parse()
                    .map_err(|_| ClientError::new(format!("invalid URL in {field}")))?;
                // The parser also reads `DATA:` as a data URL.
                if url.scheme() == "data" && source.len() > max_data_url {
                    return Err(ClientError::new(format!(
                        "{field} exceeds DYN_MM_MAX_DATA_URL_MB"
                    )));
                }
                policy
                    .check_if_url_allowed(&url)
                    .map_err(|err| ClientError::new(err.to_string()))?;
                items.push(MultimodalData::Url(url));
            }
        }
        media.insert(key.to_owned(), items);
    }
    Ok(Some(media))
}

impl<C: ClientCodec> GenerateFormat for SglangFormat<C> {
    fn name(&self) -> &str {
        &self.name
    }

    fn capability(&self) -> &'static str {
        CAPABILITY
    }

    fn open(&self, client: ClientRequest<'_>) -> Result<Opened, ClientError> {
        let request: SglangGenerateRequest = match self.codec.decode_request(client.body)? {
            None => client
                .json()
                .map_err(|error| self.parse_error(error.body_text())),
            Some(body) => serde_json::from_value(body).map_err(|error| {
                self.parse_error(format!("Failed to deserialize the JSON body: {error}"))
            }),
        }?;
        let validation = request.validate().map_err(ClientError::new);
        let input_tokens = request.input_ids.len();
        let header = |name| client.headers.get(name).and_then(|v| v.to_str().ok());
        let request_id = request
            .rid
            .clone()
            .or_else(|| header(X_REQUEST_ID_HEADER).map(ToOwned::to_owned))
            .unwrap_or_else(|| client.default_request_id.to_string());
        let dp_rank = header(X_DATA_PARALLEL_RANK_HEADER).and_then(|v| v.trim().parse().ok());
        let limits = (|| {
            Ok::<_, String>(StopConditions {
                max_tokens: request.max_new_tokens()?,
                min_tokens: request.min_new_tokens()?,
                ignore_eos: request.ignore_eos()?,
                ..Default::default()
            })
        })()
        .map_err(ClientError::new);
        let priority = request.priority.unwrap_or_default();
        let cache_namespace = request.cache_namespace().map(str::to_owned);
        let stream = request.stream;
        let (input_ids, mut body) = request.into_worker_envelope(&request_id);
        let rules = self.rules.clone();
        let prefill_need = rules.prefill_need(&body);
        let codec = self.codec.clone();
        Ok(Opened {
            model: None,
            request_id: request_id.clone(),
            stream,
            input_tokens,
            validation,
            bind: Box::new(move |worker| {
                // A retry runs the encode hop again from the request's media.
                let media = if worker.requires_encoder_result {
                    take_encoder_media(&mut body)?
                } else {
                    None
                };
                let mut limits = limits?;
                let continuation = Continuation::new(
                    &REQUEST_RULES,
                    &rules,
                    &body,
                    input_tokens,
                    worker.engine_info,
                );
                if let Ok(continuation) = &continuation {
                    // The canonical replay rebases these on a retry.
                    (limits.max_tokens, limits.min_tokens) = continuation.budgets();
                }
                // Admission runs even without retries, since the budgets above
                // come from it; only the migration state is skipped.
                let continuation = match continuation {
                    Ok(continuation) if worker.can_migrate => Ok(continuation),
                    Ok(_) => Err(Cow::Borrowed("the frontend never retries this request")),
                    Err(reason) => Err(Cow::Owned(reason)),
                };
                let request = PreprocessedRequest::builder()
                    .model(worker.model.to_string())
                    .token_ids(input_ids)
                    .multi_modal_data(media)
                    .stop_conditions(limits)
                    .sampling_options(SamplingOptions {
                        n: Some(1),
                        ..Default::default()
                    })
                    .output_options(OutputOptions {
                        return_tokens_as_token_ids: Some(true),
                        ..Default::default()
                    })
                    .routing(Some(RoutingHints {
                        dp_rank,
                        priority_jump: Some(priority.max(0) as f64),
                        priority: Some(priority),
                        cache_namespace,
                        ..Default::default()
                    }))
                    .extra_args(Some(Value::Object(Map::from_iter([(
                        PAYLOAD_KEY.to_owned(),
                        Value::Object(body),
                    )]))))
                    // Hold decode output for prefill's even when unary if the request
                    // can migrate: a retry after a decode failure would lose a late
                    // prefill output.
                    .annotations(prefill_annotations(
                        prefill_need,
                        stream || continuation.is_ok(),
                    ))
                    .build()
                    .map_err(|error| ClientError::new(error.to_string()))?;
                Ok(Bound {
                    request,
                    exchange: Box::new(Exchange {
                        assembler: Assembler::with_codec(
                            rules,
                            continuation.is_ok(),
                            codec.clone(),
                        ),
                        continuation,
                        codec,
                        delivered: 0,
                        request_id,
                        stream,
                    }),
                })
            }),
        })
    }

    fn ambiguous_model_message(&self) -> &'static str {
        "multiple SGLang models are registered; configure a model-specific generate endpoint"
    }

    fn body_error(
        &self,
        error: axum::extract::rejection::BytesRejection,
        headers: &axum::http::HeaderMap,
    ) -> ClientError {
        self.parse_error(dynamo_generate_format::json_body_error(headers, error).body_text())
    }

    fn worker_error(
        &self,
        error: &(dyn std::error::Error + 'static),
        phase: dynamo_generate_format::ErrorPhase,
    ) -> dynamo_generate_format::WorkerError {
        crate::generate_format::errors::classify(error, phase)
    }

    fn error_body(&self, _status: StatusCode, message: &str) -> Value {
        self.codec.error_body(message)
    }
}

struct Exchange<C: ClientCodec> {
    codec: Arc<C>,
    assembler: Assembler<C>,
    continuation: Result<Continuation, Cow<'static, str>>,
    /// Generated tokens seen across attempts.
    delivered: usize,
    request_id: String,
    stream: bool,
}

impl<C: ClientCodec> GenerateExchange for Exchange<C> {
    fn chunk(
        &mut self,
        output: LLMEngineOutput,
        prefill: bool,
        emit: &mut dyn FnMut(&Value),
    ) -> Result<(), DynamoError> {
        let response = output
            .engine_data
            .and_then(|mut data| data.as_object_mut()?.remove(RESPONSE_KEY));
        let mut response = match response {
            Some(response) => response,
            // An older prefill worker sends none; joining nothing drops stale fields.
            None if prefill => Value::Object(Default::default()),
            None => {
                return Err(DynamoError::builder()
                    .class(dynamo_runtime::error::ErrorClass::BackendProtocol)
                    .message("missing opaque SGLang response")
                    .build());
            }
        };
        super::errors::sanitize_native_response(&mut response);
        if prefill {
            self.assembler.set_prefill(response);
            return Ok(());
        }
        if self.continuation.is_ok() {
            self.delivered += response
                .get("output_ids")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
        }
        // Workers submit a private SGLang request ID; the client sees its own.
        if let Some(meta) = response.get_mut("meta_info").and_then(Value::as_object_mut)
            && meta.contains_key("id")
        {
            meta.insert("id".into(), Value::String(self.request_id.clone()));
        }
        if !self.stream {
            self.assembler.push(response);
            return Ok(());
        }
        let codec = &self.codec;
        self.assembler.render(response, |joined| {
            match codec.encode_response(joined)? {
                Encoded::Native => emit(joined),
                Encoded::Replace(value) => emit(&value),
                Encoded::Skip => {}
            }
            Ok(())
        })
    }

    fn migration(&self) -> Result<(), String> {
        self.continuation
            .as_ref()
            .map(|_| ())
            .map_err(|reason| reason.to_string())
    }

    fn migrate(
        &mut self,
        delivered_tokens: usize,
        request: &mut PreprocessedRequest,
    ) -> Result<(), String> {
        let continuation = self
            .continuation
            .as_ref()
            .map_err(|reason| reason.to_string())?;
        if delivered_tokens != self.delivered {
            return Err(format!(
                "Dynamo delivered {delivered_tokens} tokens but SGLang reported {}",
                self.delivered
            ));
        }
        let body = request
            .extra_args
            .as_mut()
            .and_then(|args| args.get_mut(PAYLOAD_KEY))
            .and_then(Value::as_object_mut)
            .ok_or("the request has no SGLang body")?;
        continuation.retry(
            &REQUEST_RULES,
            &request.stop_conditions,
            self.assembler.has_delivered_prompt(),
            body,
        )?;
        // A retry that asks for fewer prompt outputs waits less for prefill.
        let need = self.assembler.prefill_need(body);
        request
            .annotations
            .retain(|a| a != PREFILL_OUTPUT_ANNOTATION && a != PREFILL_OUTPUT_FIRST_ANNOTATION);
        request.annotations.extend(prefill_annotations(need, true));
        self.assembler.migrate(delivered_tokens as u64);
        Ok(())
    }

    fn finish(&mut self) -> Result<Option<Value>, DynamoError> {
        if self.stream {
            return Ok(None);
        }
        let response = self
            .assembler
            .finish()
            .ok_or_else(|| DynamoError::msg("SGLang stream ended without a response"))?;
        match self.codec.encode_response(&response)? {
            Encoded::Native => Ok(Some(response)),
            Encoded::Replace(value) => Ok(Some(value)),
            Encoded::Skip => Err(DynamoError::msg("the client codec skipped the response")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate_format::response_merge::FieldClass;
    use crate::generate_format::testkit::laws::Harness;

    #[test]
    fn sglang_native_format_passes_every_law() {
        Harness::native(Arc::new(SglangFormat::native())).check_all();
    }

    /// Streams and unary responses recorded from SGLang v0.5.21 (Qwen3-0.6B,
    /// greedy), one request shape per line.
    fn fixtures() -> Vec<Value> {
        include_str!("../../tests/data/qwen3-0.6b.jsonl")
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    #[test]
    fn recorded_fields_are_all_classified() {
        let classified: Vec<&str> = RULES.fields().map(|(path, _)| path).collect();
        for fixture in fixtures() {
            let responses = fixture["stream"].as_array().unwrap().iter();
            for response in responses.chain([&fixture["unary"]]) {
                let meta = response["meta_info"].as_object().unwrap().keys();
                let top = response
                    .as_object()
                    .unwrap()
                    .keys()
                    .filter(|k| *k != "meta_info");
                for path in meta
                    .map(|k| format!("/meta_info/{k}"))
                    .chain(top.map(|k| format!("/{k}")))
                {
                    assert!(
                        classified.contains(&path.as_str()),
                        "{path} is unclassified"
                    );
                }
            }
        }
    }

    /// `fixture` as SGLang's Rust server streams it: input logprobs on the
    /// first chunk only, then an empty `input_token_logprobs`.
    fn as_rust_server(mut fixture: Value) -> Value {
        fixture["name"] = format!("{} (Rust server)", fixture["name"].as_str().unwrap()).into();
        for chunk in fixture["stream"].as_array_mut().unwrap().iter_mut().skip(1) {
            let meta = chunk["meta_info"].as_object_mut().unwrap();
            if let Some(logprobs) = meta.get_mut("input_token_logprobs") {
                *logprobs = json!([]);
            }
            meta.remove("input_top_logprobs");
        }
        fixture
    }

    #[test]
    fn recorded_streams_join_into_sglangs_unary_response() {
        let rust_server = fixtures().into_iter().map(as_rust_server);
        for fixture in fixtures().into_iter().chain(rust_server) {
            let body = Value::Object(fixture["request"].as_object().unwrap().clone());
            let Opened { bind, .. } = SglangFormat::native()
                .open(ClientRequest {
                    body: body.to_string().as_bytes(),
                    headers: &axum::http::HeaderMap::from_iter([(
                        axum::http::header::CONTENT_TYPE,
                        axum::http::HeaderValue::from_static("application/json"),
                    )]),
                    default_request_id: "id",
                })
                .unwrap();
            let mut exchange = bind(&crate::generate_format::testkit::worker())
                .unwrap()
                .exchange;
            for chunk in fixture["stream"].as_array().unwrap() {
                let output = LLMEngineOutput {
                    engine_data: Some(Box::new(json!({ RESPONSE_KEY: chunk }))),
                    ..Default::default()
                };
                exchange.chunk(output, false, &mut |_| {}).unwrap();
            }
            let joined = exchange.finish().unwrap().unwrap();
            // Timing, identity, and cache hits differ between the two requests.
            for (path, class) in RULES.fields() {
                if matches!(class, FieldClass::Attempt) || path.contains("cached_tokens") {
                    continue;
                }
                let name = fixture["name"].as_str().unwrap();
                assert_eq!(
                    joined.pointer(path),
                    fixture["unary"].pointer(path),
                    "{name} {path}"
                );
            }
        }
    }

    #[test]
    fn simulator_sends_each_field_the_way_sglang_does() {
        use crate::generate_format::testkit::sim::{self, Role, Truth};
        for fixture in fixtures() {
            let (request, unary, recorded) =
                (&fixture["request"], &fixture["unary"], &fixture["stream"]);
            let ids: Vec<u32> = serde_json::from_value(unary["output_ids"].clone()).unwrap();
            let lp = |entries: &Value, i: usize| entries[i][0].as_f64().unwrap_or(0.0);
            let prompt: Vec<u32> = serde_json::from_value(request["input_ids"].clone()).unwrap();
            let mut cuts = Vec::new();
            for chunk in recorded.as_array().unwrap() {
                let len = chunk["output_ids"].as_array().unwrap().len();
                cuts.push(cuts.last().copied().unwrap_or(0) + len);
            }
            let truth = Truth {
                prompt_logprobs: (0..prompt.len())
                    .map(|i| lp(&unary["meta_info"]["input_token_logprobs"], i))
                    .collect(),
                output: ids
                    .iter()
                    .enumerate()
                    .map(|(i, &id)| (id, lp(&unary["meta_info"]["output_token_logprobs"], i)))
                    .collect(),
                stop: unary["meta_info"]["finish_reason"]["type"] == "stop",
                row_bytes: 1,
                experts: Vec::new(),
                cuts,
                cached_tokens: 0,
                prompt,
            };
            let simulated = sim::stream(
                &truth,
                request.as_object().unwrap(),
                &truth.prompt,
                Role::Aggregated,
                &Value::Null,
            );
            assert_eq!(simulated.len(), recorded.as_array().unwrap().len());
            for (sim, real) in simulated.iter().zip(recorded.as_array().unwrap()) {
                for (path, class) in RULES.fields() {
                    if matches!(class, FieldClass::Attempt | FieldClass::Cumulative)
                        || path.contains("cached_tokens")
                    {
                        continue;
                    }
                    let (sim, real) = (sim.pointer(path), real.pointer(path));
                    let shape = |v: Option<&Value>| v.map(|v| v.as_array().map(Vec::len));
                    assert_eq!(shape(sim), shape(real), "{} {path}", fixture["name"]);
                }
                assert_eq!(sim["output_ids"], real["output_ids"]);
            }
        }
    }
}
