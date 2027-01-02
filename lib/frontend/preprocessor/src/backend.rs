// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Backend
//!
//! An [`Backend`] is the final stage of the pipeline. It represents the execution of the LLM
//! on some processing hardware.
//!
//! At minimum, the Backend is split into two components, the [`Backend`] itself and a downstream [`ExecutionContext`].
//!
//! The [`ExecutionContext`] can be thought of as the core driver of the forward pass, whereas the [`Backend`] is the
//! manager of all resources and concurrent tasks surrounding the LLM execution context / forward pass.
//!
//! For almost every known scenario, detokenization and initial post processing must happen in the Backend.
//! Further post-processing can happen in the response stream. One example is the jailing mechanism for partial
//! hidden stop condition matches, which can be handled in the response stream rather than the backend.

use std::{
    collections::{HashMap, HashSet},
    pin::Pin,
    sync::Arc,
    task::{Context as TaskContext, Poll, ready},
    time::Instant,
};

use anyhow::Result;
use futures::stream::{Stream, StreamExt};

use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_runtime::dynamo_nvtx_keyed_range;
use dynamo_runtime::{
    error::{DynamoError, ErrorClass},
    pipeline::{
        AsyncEngineContextProvider, ManyOut, Operator, ResponseStream, ServerStreamingEngine,
        SingleIn, async_trait,
    },
    protocols::{annotated::Annotated, maybe_error::MaybeError},
};

use dynamo_frontend_protocols::{
    TokenIdType,
    request_state::tracker::RequestTracker,
    worker::{
        StopConditions,
        llm_backend::{
            BackendOutput, DecoderCheckpoint, EmbeddingsEngineOutput, FinishReason,
            LLMEngineOutput, PreprocessedRequest, TopLogprobs,
        },
        preprocessor::PreprocessedEmbeddingRequest,
    },
};
use dynamo_protocols::types::StopReason;
use dynamo_tokenizers::{DecodeStream, Tokenizer};

/// Represents the output stream from the execution engine
type ExecutionOutputStream = Annotated<LLMEngineOutput>;

/// Context for executing LLM inference, engine consumes backend input and produces execution output stream
pub type ExecutionContext = ServerStreamingEngine<PreprocessedRequest, ExecutionOutputStream>;

/// Backend handles resource management and orchestrates LLM execution
pub struct Backend {
    pub tokenizer: Option<Tokenizer>, // Handles token encoding/decoding
    validate_engine_decode: bool,     // Enable validation of engine decoding
    worker_configs: Option<WorkerRuntimeConfigs>,
}

type RuntimeConfigWatch = tokio::sync::watch::Receiver<
    HashMap<u64, dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig>,
>;

/// Runtime configs by worker, with a static fallback for unknown workers.
struct WorkerRuntimeConfigs {
    fallback: dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig,
    per_worker: Option<RuntimeConfigWatch>,
}

/// Inputs and one-shot state for deciding whether this attempt's grammar suppresses
/// channel markers (see `exemption_suppressed_by_grammar`). Resolved once on the
/// first data chunk, when the decode worker's identity is finally available: the
/// tracker's dispatch-time recording first, then the chunk's forwarded `routing_data`
/// on split topologies. If neither names a worker, the static card config decides.
/// The decision is one-shot and not revisited. Waiting for an ID that may never
/// arrive was judged worse than a bounded static decision.
struct MarkerSuppression {
    fallback_config: dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig,
    worker_configs: Option<RuntimeConfigWatch>,
    tracker: Option<Arc<RequestTracker>>,
    bare_json_installed: bool,
    require_reasoning: bool,
    resolved: bool,
}

impl MarkerSuppression {
    /// One-shot check on the first data chunk; true when markers are suppressed.
    fn check(&mut self, data: &LLMEngineOutput) -> bool {
        if self.resolved {
            return false;
        }
        self.resolved = true;
        if !self.bare_json_installed {
            return false;
        }
        let routing_id = data
            .routing_data
            .as_ref()
            .and_then(|rd| rd.worker_id.as_ref()?.decode_worker_id);
        let tracker_id = self.tracker.as_ref().and_then(|t| t.decode_worker_id());
        exemption_suppressed_by_grammar(
            self.worker_configs.as_ref(),
            &self.fallback_config,
            [tracker_id, routing_id],
            self.require_reasoning,
        )
    }
}

/// Whether the engine still needs telling to stop: every requested choice has
/// ended, and at least one ended here, which the engine cannot know about. Only
/// indices below `choices` count, so a finish for a choice the request never
/// asked for cannot end the stream.
fn needs_engine_stop(
    locally_finished: &HashSet<u32>,
    engine_finished: &HashSet<u32>,
    choices: usize,
) -> bool {
    let mut ended_here = false;
    for idx in (0u32..).take(choices) {
        match (
            locally_finished.contains(&idx),
            engine_finished.contains(&idx),
        ) {
            (false, false) => return false,
            (true, false) => ended_here = true,
            _ => {}
        }
    }
    ended_here
}

/// Internal state for managing token decoding and stream processing
/// Supports n>1 (multiple choices) by maintaining per-choice decoders.
struct DecoderState<S> {
    stream: S,
    decoders: HashMap<u32, Decoder>,
    finished_choices: HashSet<u32>,
    /// Choices the engine finished itself. `finished_choices` also drops a choice's
    /// later chunks, so of these it holds only the ones finished with decoded text.
    engine_finished_choices: HashSet<u32>,
    validate_engine_decode: bool,
    no_stop_trim: bool,
    retain_model_stop_token_text: bool,
    /// Set to true when every expected choice has ended and at least one ended locally,
    /// causing the stream to end
    finished: bool,
    /// Tokenizer used to decode top-logprob token_ids when the backend omits text
    /// (e.g. SGLang with --skip-tokenizer-init forcibly drops it).
    tokenizer: Tokenizer,
    skip_special_tokens: bool,
    /// Text flushed from a choice's decoder because the underlying engine stream ended
    /// without ever sending that choice a terminal `finish_reason`, queued here so each
    /// flushed choice can be emitted as its own synthetic final chunk.
    pending_flush: Vec<Annotated<LLMEngineOutput>>,
    /// Set once `stream` has yielded `None`, so it is never polled again -- a `Stream` is
    /// not guaranteed to be safely pollable past its first `None`.
    stream_ended: bool,
    /// Whether this request could still be migrated (see `DecoderParams::migration_possible`).
    /// When `false`, `jailed_text` is left unset on every chunk rather than snapshotting the
    /// decoder's withheld state for a checkpoint nothing can ever consume.
    migration_possible: bool,
    marker_suppression: Option<MarkerSuppression>,
}

/// Decodes one vocabulary ID for per-token logprob metadata.
///
/// This intentionally uses single-ID decode rather than incremental content decode: the
/// latter may release contextual or byte-fallback backlog belonging to earlier IDs. Partial
/// byte tokens retain the tokenizer's standalone representation (typically U+FFFD); the
/// tokenizer API does not expose their original vocabulary bytes.
fn decode_token_text(
    tokenizer: &Tokenizer,
    token_id: TokenIdType,
    skip_special_tokens: bool,
) -> Option<String> {
    tokenizer
        .decode(&[token_id], skip_special_tokens)
        .ok()
        .map(String::from)
}

/// Fills missing candidate metadata only from complete, lossless single-ID decodes.
fn fill_missing_top_logprob_text(
    tokenizer: &Tokenizer,
    top_logprobs: &mut TopLogprobs,
    skip_special_tokens: bool,
) {
    for position in top_logprobs.iter_mut() {
        for entry in position.iter_mut() {
            if entry.token.is_none()
                && let Ok(decoded) = tokenizer.decode(&[entry.token_id], skip_special_tokens)
                && decoded.is_complete()
                && !decoded.as_str().contains('\u{fffd}')
            {
                let token: String = decoded.into();
                if entry.bytes.is_none() && !token.is_empty() {
                    entry.bytes = Some(token.as_bytes().to_vec());
                }
                entry.token = Some(token);
            }
        }
    }
}

struct DecoderParams {
    prompt_token_ids: Arc<Vec<TokenIdType>>,
    bare_json_installed: bool,
    require_reasoning: bool,
    stop_conditions: StopConditions,
    skip_special_tokens: bool,
    include_stop_str_in_output: bool,
    no_stop_trim: bool,
    retain_model_stop_token_text: bool,
    tracker: Option<Arc<RequestTracker>>,
    n: u32,
    // In-process decoder checkpoint carried from a migrated attempt's last known-good
    // chunk (see `PreprocessedRequest::jail_seed`). `None` on a first attempt.
    jail_seed: Option<DecoderCheckpoint>,
    // Whether this request could still be migrated to another worker (i.e. a `RetryManager`
    // sits in front of this `Backend` and has retries configured). When `false`, no chunk
    // this Backend emits can ever be reseeded into a retry, so there is no point snapshotting
    // the decoder's withheld state onto every chunk via `jailed_text`.
    migration_possible: bool,
    // Request key for the per-token `detokenize` NVTX range; set by the caller, which
    // holds the request context.
    nvtx_key: Option<u64>,
}

impl DecoderParams {
    fn from_request(request: &PreprocessedRequest) -> Self {
        Self {
            prompt_token_ids: Arc::clone(&request.token_ids),
            bare_json_installed: request
                .sampling_options
                .guided_decoding
                .as_ref()
                .is_some_and(|gd| gd.json.is_some() && gd.structural_tag.is_none()),
            require_reasoning: request.require_reasoning,
            stop_conditions: request.stop_conditions.clone(),
            // Default to true to match upstream framework behavior:
            //   vLLM/sgLang/TRT-LLM: SamplingParams.skip_special_tokens defaults True
            // Without this, models that occasionally emit a special token id
            // (e.g. DeepSeek-V4 producing token id 0 = `<｜begin▁of▁sentence｜>`
            // mid-output) leak the token's text into `content` / `reasoning_content`.
            skip_special_tokens: request.output_options.skip_special_tokens.unwrap_or(true),
            no_stop_trim: request.output_options.no_stop_trim.unwrap_or(false),
            retain_model_stop_token_text: request
                .output_options
                .retain_model_stop_token_text
                .unwrap_or(false),
            include_stop_str_in_output: request
                .sampling_options
                .include_stop_str_in_output
                .unwrap_or(false),
            tracker: request.tracker.clone(),
            n: request.sampling_options.n.unwrap_or(1) as u32,
            jail_seed: request.jail_seed.clone(),
            migration_possible: request.migration_state.is_some(),
            nvtx_key: None,
        }
    }
}

impl Backend {
    pub fn from_tokenizer(tokenizer: Tokenizer) -> Arc<Self> {
        Arc::new(Self {
            tokenizer: Some(tokenizer),
            validate_engine_decode: false,
            worker_configs: None,
        })
    }

    pub fn from_tokenizer_with_worker_configs(
        tokenizer: Tokenizer,
        fallback_config: dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig,
        per_worker: Option<RuntimeConfigWatch>,
    ) -> Arc<Self> {
        Arc::new(Self {
            tokenizer: Some(tokenizer),
            validate_engine_decode: false,
            worker_configs: Some(WorkerRuntimeConfigs {
                fallback: fallback_config,
                per_worker,
            }),
        })
    }
}

/// Whether a bare-JSON grammar suppresses channel markers for this attempt. Resolved
/// against the selected decode worker. The tracker's dispatch-time recording first,
/// then the first chunk's forwarded `routing_data` on split-topology paths, where the
/// worker ID is not recorded until the router's first data chunk, and falling back
/// to the static card config when no worker entry is known.
fn exemption_suppressed_by_grammar(
    worker_configs: Option<&RuntimeConfigWatch>,
    fallback_config: &dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig,
    worker_ids: [Option<u64>; 2],
    require_reasoning: bool,
) -> bool {
    let worker_config = worker_ids
        .into_iter()
        .flatten()
        .find_map(|id| worker_configs.and_then(|watch| watch.borrow().get(&id).cloned()));
    let config = worker_config.as_ref().unwrap_or(fallback_config);
    crate::OpenAIPreprocessor::json_grammar_is_immediate(config, require_reasoning)
}

impl Backend {
    pub fn from_mdc(mdc: &ModelDeploymentCard) -> Arc<Self> {
        match mdc.tokenizer() {
            Ok(tokenizer) => Self::from_tokenizer(tokenizer),
            Err(err) => {
                tracing::warn!(%err, "error loading tokenizer from ModelDeploymentCard");
                Arc::new(Self {
                    tokenizer: None,
                    validate_engine_decode: false,
                    worker_configs: None,
                })
            }
        }
    }

    fn decoder<S>(&self, stream: S, params: DecoderParams) -> anyhow::Result<DecoderState<S>> {
        let Some(tokenizer) = self.tokenizer.as_ref() else {
            anyhow::bail!("Backend built from blank ModelDeploymentCard, no tokenizer");
        };

        // Pre-create one decoder per expected choice so interleaved n>1
        // responses do not share tokenizer state.
        let n = params.n.max(1);
        let mut decoders = HashMap::with_capacity(n as usize);
        for idx in 0..n {
            let mut decoder = Decoder::new_with_checkpoint(tokenizer.clone(), &params)?;
            decoder.nvtx_key = params.nvtx_key;
            decoders.insert(idx, decoder);
        }

        Ok(DecoderState {
            stream,
            decoders,
            finished_choices: HashSet::new(),
            engine_finished_choices: HashSet::new(),
            validate_engine_decode: self.validate_engine_decode,
            no_stop_trim: params.no_stop_trim,
            retain_model_stop_token_text: params.retain_model_stop_token_text,
            finished: false,
            tokenizer: tokenizer.clone(),
            skip_special_tokens: params.skip_special_tokens,
            pending_flush: Vec::new(),
            stream_ended: false,
            migration_possible: params.migration_possible,
            marker_suppression: self
                .worker_configs
                .as_ref()
                .map(|configs| MarkerSuppression {
                    fallback_config: configs.fallback.clone(),
                    worker_configs: configs.per_worker.clone(),
                    tracker: params.tracker.clone(),
                    bare_json_installed: params.bare_json_installed,
                    require_reasoning: params.require_reasoning,
                    resolved: false,
                }),
        })
    }
}

#[async_trait]
impl
    Operator<
        SingleIn<PreprocessedRequest>,
        ManyOut<Annotated<BackendOutput>>,
        SingleIn<PreprocessedRequest>,
        ManyOut<Annotated<LLMEngineOutput>>,
    > for Backend
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedRequest>,
        next: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>>,
    ) -> Result<ManyOut<Annotated<BackendOutput>>> {
        let mut decoder_params = DecoderParams::from_request(&request);
        decoder_params.nvtx_key = dynamo_runtime::nvtx::request_key(request.id());

        let next_stream = next.generate(request).await?;

        let context = next_stream.context();
        let state = self.decoder(next_stream, decoder_params)?;

        Ok(ResponseStream::new(
            Box::pin(DecoderStream { state: Some(state) }),
            context,
        ))
    }
}

/// Backend's response stream: detokenizes each item of `S` in place and converts it to a
/// [`BackendOutput`] once, on its way out.
///
/// The stream owns its state and edits each item through `&mut`, so an item (1 KB) moves only
/// where it changes type.
struct DecoderStream<S> {
    /// `None` once the stream has ended, so the stream below and the decoders drop when this
    /// stream ends.
    state: Option<DecoderState<S>>,
}

impl<S> Stream for DecoderStream<S>
where
    S: Stream<Item = Annotated<LLMEngineOutput>> + AsyncEngineContextProvider + Unpin,
{
    type Item = Annotated<BackendOutput>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        let Some(state) = self.state.as_mut() else {
            return Poll::Ready(None);
        };
        match ready!(state.poll_step(cx)) {
            Some(output) => Poll::Ready(Some(backend_output(output))),
            None => {
                self.state = None;
                Poll::Ready(None)
            }
        }
    }
}

impl<S> DecoderState<S>
where
    S: Stream<Item = Annotated<LLMEngineOutput>> + AsyncEngineContextProvider + Unpin,
{
    /// The next item, detokenized in place, or `None` when the stream has ended.
    fn poll_step(&mut self, cx: &mut TaskContext<'_>) -> Poll<Option<Annotated<LLMEngineOutput>>> {
        // If we've already detected a local stop condition, end the stream
        if self.finished {
            return Poll::Ready(None);
        }

        // `stream` already yielded `None` once; do not poll it again (unspecified
        // behavior for most `Stream` impls). Only drain the flush queue from here on.
        if self.stream_ended {
            return Poll::Ready(self.pending_flush.pop());
        }

        let output = loop {
            let output = ready!(self.stream.poll_next_unpin(cx));
            let choice_already_finished = output.as_ref().is_some_and(|output| {
                !output.is_event()
                    && output.data.as_ref().is_some_and(|data| {
                        self.finished_choices
                            .contains(&data.index.unwrap_or_default())
                    })
            });
            if !choice_already_finished {
                break output;
            }
        };

        match output {
            Some(mut output) => {
                // events are pass thru
                if output.is_event() || output.data.is_none() {
                    // A genuine stream-level error ends generation for every choice at
                    // once -- `Annotated::from_err` carries no per-choice `index` the
                    // way `LLMEngineOutput` does, so there is no narrower target than
                    // "all of them". Mark them finished so the bare-EOF flush loop below
                    // does not synthesize a spurious successful `Stop` for any choice
                    // after a real error, the same hardening already applied to decode
                    // errors and the decoded-text bypass path.
                    if output.is_error() {
                        self.finished_choices.extend(self.decoders.keys().copied());
                    }
                    return Poll::Ready(Some(output));
                }

                if let Some(marker_suppression) = &mut self.marker_suppression
                    && let Some(data) = output.data.as_ref()
                    && marker_suppression.check(data)
                {
                    for decoder in self.decoders.values_mut() {
                        if decoder.stop_exempt_until.is_some() {
                            decoder.stop_exempt_until = None;
                            decoder.in_reasoning = false;
                        }
                    }
                }

                // Top-logprob text is independent of the selected token text. An engine may
                // decode the selected token while still omitting candidate text, so repair the
                // candidates before the decoded-text fast path below.
                //
                // Per-entry decode is O(positions * top_k) per delta. Bounded in
                // practice (streaming: 1 * top_k <= 20) and dwarfed by serialization
                // on the same path, so we ship the simple version. Revisit if a
                // streaming flamegraph with top_logprobs=20 puts this above ~1%:
                // the cheapest win is a shared LRU on the Tokenizer keyed by
                // (token_id, skip_special_tokens) — top-k entries repeat heavily
                // across positions and requests. Do NOT batch as a single
                // decode(&[ids..]) call: BPE merge / leading-space rules differ
                // between single-token and sequence decode and will corrupt strings.
                if let Some(top_logprobs) = output
                    .data
                    .as_mut()
                    .and_then(|data| data.top_logprobs.as_mut())
                {
                    fill_missing_top_logprob_text(
                        &self.tokenizer,
                        top_logprobs,
                        self.skip_special_tokens,
                    );
                }

                // A worker may send already-trimmed text alongside the raw
                // IDs. Re-decode those IDs when stop-token text must survive
                // (no_stop_trim, or a parser that needs the model's terminator)
                // instead of using the text fast path. Text-only output cannot
                // honor these options; don't silently return trimmed or empty
                // content. Empty stop trailers are valid after this choice emitted IDs.
                if (self.no_stop_trim || self.retain_model_stop_token_text)
                    && let Some(data) = &output.data
                    && data.token_ids.is_empty()
                    && (data.text.as_ref().is_some_and(|text| !text.is_empty())
                        || data
                            .tokens
                            .as_ref()
                            .is_some_and(|tokens| !tokens.is_empty())
                        || (data.finish_reason == Some(FinishReason::Stop)
                            && self
                                .decoders
                                .get(&data.index.unwrap_or(0))
                                .is_none_or(|decoder| decoder.generated_tokens == 0)))
                {
                    self.stream.context().stop_generating();
                    self.finished = true;
                    let error = DynamoError::builder()
                        .class(ErrorClass::BackendProtocol)
                        .message("no_stop_trim requires backend token IDs through the matched stop; the backend omitted them (also required when a parser retains the model's stop token text)")
                        .build();
                    return Poll::Ready(Some(Annotated::from_err(error)));
                }

                // if we have a data field without an event, then we might need to update the data
                if let Some(data) = &mut output.data
                    && data.text.is_some()
                    && !self.validate_engine_decode
                    && !(self.no_stop_trim || self.retain_model_stop_token_text)
                {
                    if data.log_probs.is_some() && data.tokens.is_none() {
                        data.tokens = Some(
                            data.token_ids
                                .iter()
                                .map(|token_id| {
                                    self.tokenizer
                                        .decode(&[*token_id], self.skip_special_tokens)
                                        .ok()
                                        // Lossy text cannot recover the original token bytes.
                                        .filter(|decoded| {
                                            decoded.is_complete()
                                                && !decoded.as_str().contains('\u{fffd}')
                                        })
                                        .map(Into::into)
                                })
                                .collect(),
                        );
                    }
                    // Text already decoded; track finish for this choice
                    let choice_idx = data.index.unwrap_or(0);
                    let has_finish = data.finish_reason.is_some();
                    if has_finish {
                        self.finished_choices.insert(choice_idx);
                        self.engine_finished_choices.insert(choice_idx);
                        if needs_engine_stop(
                            &self.finished_choices,
                            &self.engine_finished_choices,
                            self.decoders.len(),
                        ) {
                            self.stream.context().stop_generating();
                            self.finished = true;
                        }
                    }
                    // This path bypasses the decoder entirely (the engine pre-decoded
                    // its own text for this chunk), but the decoder for this choice is
                    // still alive across chunks and may be holding text withheld by a
                    // *previous* chunk that did go through it. Losing track of that here
                    // would either drop it silently (on a terminal chunk) or make a
                    // migration checkpoint captured from this chunk (see `jail_seed`)
                    // look falsely resolved, so:
                    if let Some(decoder) = self.decoders.get_mut(&choice_idx) {
                        // On a terminal chunk, flush it and put it *before* this chunk's
                        // own text -- it is strictly older -- rather than appending,
                        // which would reorder output (e.g. "there" + withheld "o" must
                        // come out as "othere", not "thereo").
                        if has_finish && let Some(data) = &mut output.data {
                            match decoder.finish() {
                                Ok(result) => {
                                    if let Some(trigger) = result.stop_trigger {
                                        data.text = result.released_text;
                                        if !matches!(
                                            data.finish_reason,
                                            Some(FinishReason::Error(_))
                                        ) {
                                            let (reason, stop) = trigger.reasons();
                                            data.finish_reason = Some(reason);
                                            data.stop_reason = stop;
                                        }
                                    } else if let Some(flushed) = result.released_text {
                                        let newer = data.text.take().unwrap_or_default();
                                        data.text = Some(flushed + &newer);
                                    }
                                }
                                Err(error) => {
                                    data.finish_reason =
                                        Some(FinishReason::Error(format!("decode error: {error}")));
                                }
                            }
                        }
                        // Mirror the decoder's current withheld state on every chunk
                        // (terminal or not), even though this chunk didn't change it, so
                        // a checkpoint captured here reflects reality instead of always
                        // reading as resolved. Skipped entirely when migration can't
                        // happen -- nothing will ever read this checkpoint, so there is
                        // no reason to allocate a snapshot of it.
                        if self.migration_possible
                            && let Some(data) = &mut output.data
                        {
                            data.jailed_text = decoder.checkpoint();
                        }
                    }
                    return Poll::Ready(Some(output));
                }

                let data = output.data.as_mut().unwrap();
                let choice_idx = data.index.unwrap_or(0);
                // Snapshot the choice count before borrowing a specific decoder mutably
                // below: that borrow stays alive until this choice's `checkpoint()` call
                // near the end of this arm, so `self.decoders` can't be read again
                // (even just its length) in between. The count itself never changes
                // after `Backend::decoder()` creates the map, so this is safe to cache.
                let decoders_count = self.decoders.len();

                let Some(decoder) = self.decoders.get_mut(&choice_idx) else {
                    tracing::error!(
                        "engine emitted choice index {choice_idx}, but only {decoders_count} choices were requested"
                    );
                    data.finish_reason = Some(FinishReason::Error(format!(
                        "invalid choice index {choice_idx}"
                    )));
                    return Poll::Ready(Some(output));
                };

                // Per-token text is read only with this chunk's logprobs (`create_logprobs`).
                let needs_token_text = data.log_probs.is_some();
                let result = decoder
                    .process_token_ids_with_token_text(&data.token_ids, needs_token_text)
                    .and_then(|mut result| {
                        if result.stop_trigger.is_none() && data.finish_reason.is_some() {
                            let final_step = decoder.finish()?;
                            if let Some(text) = final_step.released_text {
                                result.text.get_or_insert_default().push_str(&text);
                            }
                            result.stop_trigger = final_step.stop_trigger;
                        }
                        Ok(result)
                    });
                let result = match result {
                    Ok(result) => result,
                    Err(e) => {
                        tracing::error!("Failed to process token_ids for choice {choice_idx}: {e}");
                        self.finished_choices.insert(choice_idx);
                        if needs_engine_stop(
                            &self.finished_choices,
                            &self.engine_finished_choices,
                            decoders_count,
                        ) {
                            self.stream.context().stop_generating();
                            self.finished = true;
                        }
                        data.finish_reason =
                            Some(FinishReason::Error(format!("decode error: {e}")));
                        return Poll::Ready(Some(output));
                    }
                };

                // NOTE: the `finish_reason` is computed from the generated `token_ids` alone.
                // The `data` field can have a `finish_reason` set, coming from the underlying
                // LLM inference `Engine`, and empty `token_ids`. See comment below for more details.
                //
                // stop_reason is only set for user-provided stop sequences, not for system
                // EOS tokens (HiddenStopTokenDetected). This matches OpenAI API behavior where
                // stop_reason is only present when a user-specified stop sequence is matched.
                let (finish_reason, stop_reason) = result
                    .stop_trigger
                    .as_ref()
                    .map(|trigger| {
                        let (mut reason, stop) = trigger.reasons();
                        // A stop string can win over the EOS token's trigger.
                        // Only the consumed prefix supplies evidence of model EOS.
                        if self.retain_model_stop_token_text
                            && data.token_ids[..result.tokens.len()]
                                .last()
                                .is_some_and(|id| decoder.system_stop_ids.contains(id))
                        {
                            reason = FinishReason::EoS;
                        }
                        (Some(reason), stop)
                    })
                    .unwrap_or((None, None));

                if finish_reason.is_some() || data.finish_reason.is_some() {
                    if data.finish_reason.is_some() {
                        self.engine_finished_choices.insert(choice_idx);
                    } else {
                        self.finished_choices.insert(choice_idx);
                    }
                    if needs_engine_stop(
                        &self.finished_choices,
                        &self.engine_finished_choices,
                        decoders_count,
                    ) {
                        self.stream.context().stop_generating();
                        self.finished = true;
                    }
                }

                let text = result.text;
                let tokens = result.tokens;

                if self.validate_engine_decode {
                    if data.finish_reason != finish_reason {
                        tracing::warn!(
                            "finish reason mismatch: expected {:?}, got {:?}",
                            data.finish_reason,
                            finish_reason
                        );
                    }

                    if data.text.is_some() && data.text != text {
                        tracing::warn!("text mismatch: expected {:?}, got {:?}", data.text, text);
                    }
                }

                // NOTE: If `finish_reason.is_some()`, then one of the stop conditions was triggered
                // by the token generation. We should update the `data.finish_reason` in that case.
                // However, if `finish_reason.is_none()`, it is possible that we are in the case where
                // `data.token_ids` is empty, and `data.finish_reason` is already correctly set.
                // In that case, `process_token_ids` above will rewrite `finish_reason` to `None`,
                // which we don't want to propagate to `data.finish_reason`.
                // A failed generation may carry EOS in its final token batch.
                // Local stop detection must not turn the worker's error into success.
                if finish_reason.is_some()
                    && !matches!(data.finish_reason, Some(FinishReason::Error(_)))
                    && !(self.retain_model_stop_token_text
                        && matches!(
                            data.finish_reason,
                            Some(FinishReason::Length | FinishReason::Cancelled)
                        ))
                {
                    data.finish_reason = finish_reason;
                    data.stop_reason = stop_reason.or(data.stop_reason.take());
                }
                data.text = text;

                // A tokenizer-free engine can return tokens past a local
                // stop in the same chunk. Keep its per-token fields aligned
                // with the prefix the decoder consumed.
                let consumed = tokens.len();
                if consumed < data.token_ids.len() {
                    data.token_ids.truncate(consumed);
                    if let Some(log_probs) = data.log_probs.as_mut() {
                        log_probs.truncate(consumed);
                    }
                    if let Some(top_logprobs) = data.top_logprobs.as_mut() {
                        top_logprobs.truncate(consumed);
                    }
                }
                data.tokens = Some(tokens);
                // Snapshot of whatever this choice's decoder is still withholding as a
                // possible hidden-stop-sequence prefix after this step -- `None` once
                // resolved (matched, ruled out, or flushed). Carried so a migration
                // retry's fresh decoder can be reseeded from the last known-good chunk
                // instead of silently losing it (see `PreprocessedRequest::jail_seed`).
                // Skipped when migration can't happen: nothing will ever read this
                // checkpoint, so there is no reason to allocate a snapshot of it.
                if self.migration_possible {
                    data.jailed_text = decoder.checkpoint();
                }

                Poll::Ready(Some(output))
            }

            None => {
                // The engine's stream ended without ever sending a terminal
                // `finish_reason` to some choice -- no more tokens are coming for any
                // of them, so flush whatever each decoder still holds back as an
                // incomplete hidden-stop-sequence match before the decoders are
                // dropped, and drain the flushed choices one synthetic chunk at a time.
                self.stream_ended = true;
                for (idx, decoder) in self.decoders.iter_mut() {
                    // A choice that already finished -- successfully or with an error --
                    // was already given its chance to flush (see the decoder-driven and
                    // decoded-text-passthrough paths above). Synthesizing another chunk
                    // for it here would, at best, be redundant and, at worst, turn a
                    // choice that ended in an error into a spurious extra `Stop`.
                    if self.finished_choices.contains(idx) {
                        continue;
                    }
                    let data = match decoder.finish() {
                        Ok(result)
                            if result.released_text.is_some() || result.stop_trigger.is_some() =>
                        {
                            let (reason, stop) = result
                                .stop_trigger
                                .as_ref()
                                .map(StopTrigger::reasons)
                                .unwrap_or((FinishReason::Stop, None));
                            LLMEngineOutput {
                                index: Some(*idx),
                                text: result.released_text,
                                finish_reason: Some(reason),
                                stop_reason: stop,
                                ..Default::default()
                            }
                        }
                        Ok(_) => continue,
                        Err(error) => LLMEngineOutput {
                            index: Some(*idx),
                            finish_reason: Some(FinishReason::Error(format!(
                                "decode error: {error}"
                            ))),
                            ..Default::default()
                        },
                    };
                    self.pending_flush.push(Annotated::from_data(data));
                }
                Poll::Ready(self.pending_flush.pop())
            }
        }
    }
}

/// `output` as Backend's output: the same annotations, and its data as a [`BackendOutput`].
fn backend_output(output: Annotated<LLMEngineOutput>) -> Annotated<BackendOutput> {
    let Annotated {
        data,
        id,
        event,
        comment,
        error,
    } = output;
    Annotated {
        data: data.map(|data| BackendOutput {
            token_ids: data.token_ids,
            tokens: data.tokens.unwrap_or_default(),
            text: data.text,
            cum_log_probs: data.cum_log_probs,
            log_probs: data.log_probs,
            top_logprobs: data.top_logprobs,
            finish_reason: data.finish_reason,
            stop_reason: data.stop_reason,
            index: data.index,
            completion_usage: data.completion_usage,
            disaggregated_params: data.disaggregated_params,
            encoder_result: data.encoder_result,
            worker_trace_link: data.worker_trace_link,
            engine_data: data.engine_data,
            routing_data: data.routing_data,
            jailed_text: data.jailed_text,
        }),
        id,
        event,
        comment,
        error,
    }
}

#[async_trait]
impl
    Operator<
        SingleIn<PreprocessedEmbeddingRequest>,
        ManyOut<Annotated<EmbeddingsEngineOutput>>,
        SingleIn<PreprocessedEmbeddingRequest>,
        ManyOut<Annotated<EmbeddingsEngineOutput>>,
    > for Backend
{
    async fn generate(
        &self,
        request: SingleIn<PreprocessedEmbeddingRequest>,
        next: ServerStreamingEngine<
            PreprocessedEmbeddingRequest,
            Annotated<EmbeddingsEngineOutput>,
        >,
    ) -> Result<ManyOut<Annotated<EmbeddingsEngineOutput>>> {
        // For embeddings, we mostly pass through since no detokenization is needed
        // But we could add validation, logging, or other post-processing here
        let response_stream = next.generate(request).await?;

        // Could add embedding-specific post-processing here:
        // - Validation of embedding dimensions
        // - Normalization if requested
        // - Usage statistics validation

        Ok(response_stream)
    }
}

/// The [`Decoder`] object could be a member of either the internal LLM engine or part of the
/// postprocessor. If in the postprocessor, should be minimally in the same process or at very minimum
/// on the same physical machine connected by an IPC.
pub struct Decoder {
    tokenizer: Option<Tokenizer>,
    decode_stream: DecodeStream,
    skip_special_tokens: bool,
    // Generated token IDs accepted by `DecodeStream::step` but not emitted yet. These
    // must be replayed after migration because moving them into the engine prompt alone
    // would make a fresh incremental decoder treat them as already-consumed context.
    pending_token_ids: Vec<TokenIdType>,
    tracker: Option<Arc<RequestTracker>>,
    // Request key for the `detokenize` NVTX range; `None` leaves it unkeyed.
    nvtx_key: Option<u64>,

    // do not trigger stop conditions until at least this many tokens have been generated
    min_tokens: u32,

    // single tokens that if found in the response will trigger a stop condition after the
    // minimum number of tokens have been generated
    hidden_stop_ids: HashSet<TokenIdType>,

    // single tokens that if found in the response will trigger a stop condition and be returned
    visible_stop_ids: HashSet<TokenIdType>,

    // user-provided token stop IDs, kept separate from system/EOS stop IDs so
    // stop_reason can report user-triggered token stops without reporting EOS.
    user_stop_ids: HashSet<TokenIdType>,
    system_stop_ids: HashSet<TokenIdType>,

    // Include matched stop token text while preserving its stopping reason.
    no_stop_trim: bool,
    // Include only the MODEL's hidden stop token text (system/EOS ids); user stop ids and
    // user stop strings keep their normal trimming. A parser that needs the turn
    // terminator sets this; `no_stop_trim` is the caller's broader opt-in.
    retain_model_stop_token_text: bool,

    // text sequences that if found in the response will trigger a stop condition after the
    // minimum number of tokens have been generated (excluded from output)
    hidden_stop_sequences: Vec<String>,

    // text sequences that if found in the response will trigger a stop condition after the
    // minimum number of tokens have been generated (included in output)
    visible_stop_sequences: Vec<String>,

    // number of generated tokens
    generated_tokens: u32,

    // content jailed by partial hidden stop matches
    jail: String,

    // maximum number of bytes for the largest stop sequence
    jail_max_bytes: usize,

    // the number of bytes currently jailed
    jailed_bytes: usize,

    // Scratch buffers reused across `longest_hidden_prefix_suffix` calls (one per decoded
    // token, for the lifetime of the request) instead of allocating fresh ones every step.
    kmp_scratch: Vec<u8>,
    kmp_pi_scratch: Vec<usize>,

    // kimi_k3 emits its reasoning channel inline, so user stop strings must not
    // match while the model is still in reasoning. Until this marker (the reasoning
    // closer) appears in the decoded stream, stop strings are ignored and text is
    // released verbatim; afterwards normal matching resumes. `None` disables the
    // exemption.
    stop_exempt_until: Option<String>,
    // Whether the decoded stream is still inside the reasoning channel. Starts true
    // when `stop_exempt_until` is set; flips to false at the closer and never returns.
    in_reasoning: bool,
    // Rolling window of decoded text (`TAIL_WINDOW_BYTES`), so a channel header
    // split across decoded chunks is still detected.
    reasoning_tail: String,
}

#[derive(Debug)]
pub enum StopTrigger {
    HiddenStopTokenDetected(TokenIdType),
    UserStopTokenDetected(TokenIdType),
    VisibleStopTokenDetected(TokenIdType),
    HiddenStopSequenceDetected(String),
    VisibleStopSequenceDetected(String),
}

impl StopTrigger {
    fn reasons(&self) -> (FinishReason, Option<StopReason>) {
        match self {
            Self::HiddenStopTokenDetected(_) => (FinishReason::Stop, None),
            Self::UserStopTokenDetected(id) | Self::VisibleStopTokenDetected(id) => {
                (FinishReason::Stop, Some(StopReason::Int((*id).into())))
            }
            Self::HiddenStopSequenceDetected(text) | Self::VisibleStopSequenceDetected(text) => {
                (FinishReason::Stop, Some(StopReason::String(text.clone())))
            }
        }
    }
}

pub struct StepResult {
    /// This step's own decoded text, independent of any stop-sequence withholding.
    /// `SeqResult.tokens[i]` must equal the text of `token_ids[i]` so that consumers
    /// zipping `tokens` with per-token logprobs (e.g. `create_logprobs`) stay aligned --
    /// logprobs describe what the model generated and must not change because a hidden
    /// stop sequence also happens to be in flight. `None` when the caller did not ask for
    /// per-token text (see `Decoder::step_with_token_text`).
    pub token: Option<String>,
    /// Text to append to the caller-visible `text`/content this step. May be `None` on a
    /// step whose text is being withheld as a possible hidden-stop-sequence prefix, and may
    /// carry more than one prior step's worth of text on the step that releases a withheld
    /// backlog.
    pub released_text: Option<String>,
    pub stop_trigger: Option<StopTrigger>,
}

impl StepResult {
    fn ok(released_text: Option<String>) -> Self {
        Self {
            token: None,
            released_text,
            stop_trigger: None,
        }
    }

    fn with_stop_trigger(released_text: Option<String>, stop_trigger: StopTrigger) -> Self {
        Self {
            token: None,
            released_text,
            stop_trigger: Some(stop_trigger),
        }
    }
}

/// Result of processing a sequence of tokens
pub struct SeqResult {
    pub tokens: Vec<Option<String>>,       // Individual decoded tokens
    pub text: Option<String>,              // Combined decoded text
    pub stop_trigger: Option<StopTrigger>, // Reason for stopping generation, if any
}

/// How a channel header matches in the decoded tail.
/// Marker separating a channel header from its content.
const CHANNEL_SEP: &str = "<|sep|>";

/// Whitespace tolerated inside a channel header (between the control token and the
/// channel word, and between the word and `<|sep|>`). The bound keeps the longest
/// header provably inside the detection window.
const MAX_CHANNEL_HEADER_WHITESPACE: usize = 16;

/// Longest channel header: control token + whitespace + longest channel word +
/// whitespace + `<|sep|>`. Must stay below `TAIL_WINDOW_BYTES` (asserted in tests).
const MAX_CHANNEL_HEADER_BYTES: usize = "<|close|>".len()
    + MAX_CHANNEL_HEADER_WHITESPACE
    + "response".len()
    + MAX_CHANNEL_HEADER_WHITESPACE
    + CHANNEL_SEP.len();

/// Byte length of the rolling detection window (`Decoder::reasoning_tail`).
const TAIL_WINDOW_BYTES: usize = 64;

const _: () = assert!(
    MAX_CHANNEL_HEADER_BYTES < TAIL_WINDOW_BYTES,
    "detection window must hold the longest channel header"
);

/// Offset in `s` just past whitespace starting at `from`, skipping at most `max`
/// bytes (`from` on a char boundary; the result is too).
fn skip_ws_bounded(s: &str, from: usize, max: usize) -> usize {
    let mut end = from;
    for c in s[from..].chars() {
        if !c.is_whitespace() || end - from + c.len_utf8() > max {
            break;
        }
        end += c.len_utf8();
    }
    end
}

/// Scan for a channel header: `control` + bounded whitespace + channel word + bounded
/// whitespace + `<|sep|>`. Mirrors the parser's `kimi_channel_marker_position` with
/// one deliberate deviation: both header kinds require `<|sep|>` (the parser treats
/// it as optional on `<|close|>` defensively; the K3 encoder always emits it, and
/// supporting its absence needs state this hot path deliberately avoids).
/// Returns the offset just past the full header (`<|sep|>` included).
fn match_channel_header(tail: &str, header: &str) -> Option<usize> {
    let split = header.find('>').map(|index| index + 1)?;
    let (control, channel) = header.split_at(split);
    let mut offset = 0;
    while let Some(found) = tail[offset..].find(control) {
        let after_control = offset + found + control.len();
        let word_start = skip_ws_bounded(tail, after_control, MAX_CHANNEL_HEADER_WHITESPACE);
        if tail[word_start..].starts_with(channel) {
            let sep_start = skip_ws_bounded(
                tail,
                word_start + channel.len(),
                MAX_CHANNEL_HEADER_WHITESPACE,
            );
            if tail[sep_start..].starts_with(CHANNEL_SEP) {
                return Some(sep_start + CHANNEL_SEP.len());
            }
        }
        offset = after_control;
    }
    None
}

fn match_headers<'a>(tail: &'a str, closer: &'a str) -> impl Iterator<Item = usize> + 'a {
    (!closer.is_empty())
        .then(|| match_channel_header(tail, closer))
        .flatten()
        .into_iter()
        .chain(match_channel_header(tail, "<|open|>response"))
}

impl Decoder {
    /// Creates a decoder around an already-initialized stream.
    ///
    /// This compatibility constructor can restore hidden-stop text but has no tokenizer
    /// handle with which to decode selected-token metadata independently. Production
    /// `Backend` callers should use [`Self::new_with_checkpoint`].
    pub fn new(
        decode_stream: DecodeStream,
        stop_condition: StopConditions,
        include_stop_str_in_output: bool,
        no_stop_trim: bool,
        retain_model_stop_token_text: bool,
        tracker: Option<Arc<RequestTracker>>,
        jail_seed: Option<String>,
    ) -> Self {
        Self::from_state(
            None,
            decode_stream,
            false,
            stop_condition,
            include_stop_str_in_output,
            no_stop_trim,
            retain_model_stop_token_text,
            tracker,
            jail_seed.unwrap_or_default(),
            Vec::new(),
            None,
            String::new(),
        )
    }

    /// Creates a production decoder, restoring an optional in-process migration checkpoint.
    ///
    /// `prompt_token_ids` is the full engine prompt, including generated IDs replayed by
    /// migration. When the checkpoint contains pending IDs, they must be its exact suffix;
    /// the constructor removes that suffix from decoder context and replays it through
    /// `DecodeStream::step`. A mismatch or an unexpectedly emitted replay chunk is rejected
    /// because continuing would duplicate or lose caller-visible text.
    fn new_with_checkpoint(tokenizer: Tokenizer, params: &DecoderParams) -> Result<Self> {
        // Every choice starts from the same carried-over checkpoint. This only matters for
        // `n == 1` migration retries in practice; a fresh decoder starts unseeded.
        let (jail, pending_token_ids, checkpoint_in_reasoning, checkpoint_tail) = params
            .jail_seed
            .clone()
            .map(DecoderCheckpoint::into_parts)
            .unwrap_or_default();
        let decoder_prompt_len = params
            .prompt_token_ids
            .len()
            .checked_sub(pending_token_ids.len())
            .filter(|&len| params.prompt_token_ids[len..] == pending_token_ids)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "migration decoder checkpoint token IDs are not a suffix of the prompt"
                )
            })?;
        let mut decode_stream = tokenizer.decode_stream(
            &params.prompt_token_ids[..decoder_prompt_len],
            params.skip_special_tokens,
        );
        for &token_id in &pending_token_ids {
            if decode_stream.step(token_id)?.is_some() {
                anyhow::bail!("migration decoder checkpoint replay unexpectedly emitted text");
            }
        }

        Ok(Self::from_state(
            Some(tokenizer),
            decode_stream,
            params.skip_special_tokens,
            params.stop_conditions.clone(),
            params.include_stop_str_in_output,
            params.no_stop_trim,
            params.retain_model_stop_token_text,
            params.tracker.clone(),
            jail,
            pending_token_ids,
            checkpoint_in_reasoning,
            checkpoint_tail,
        ))
    }

    /// Builds decoder state after its incremental stream and migration state are ready.
    #[allow(clippy::too_many_arguments)]
    fn from_state(
        tokenizer: Option<Tokenizer>,
        decode_stream: DecodeStream,
        skip_special_tokens: bool,
        stop_condition: StopConditions,
        include_stop_str_in_output: bool,
        no_stop_trim: bool,
        retain_model_stop_token_text: bool,
        tracker: Option<Arc<RequestTracker>>,
        jail: String,
        pending_token_ids: Vec<TokenIdType>,
        checkpoint_in_reasoning: Option<bool>,
        mut checkpoint_tail: String,
    ) -> Self {
        let user_stop_ids: HashSet<TokenIdType> = stop_condition
            .stop_token_ids
            .unwrap_or_default()
            .iter()
            .copied()
            .collect();
        let system_stop_ids: HashSet<TokenIdType> = stop_condition
            .stop_token_ids_hidden
            .unwrap_or_default()
            .iter()
            .copied()
            .collect();
        let visible_stop_ids: HashSet<TokenIdType> = stop_condition
            .stop_token_ids_visible
            .unwrap_or_default()
            .iter()
            .copied()
            .collect();
        let hidden_stop_ids = user_stop_ids.union(&system_stop_ids).copied().collect();

        // Categorize stop sequences based on include_stop_str_in_output:
        // - When true: user-provided stop sequences go to visible (included in output)
        // - When false: user-provided stop sequences go to hidden (excluded from output)
        let (hidden_stop_sequences, visible_stop_sequences) =
            if include_stop_str_in_output || no_stop_trim {
                (Vec::new(), stop_condition.stop.unwrap_or_default())
            } else {
                (stop_condition.stop.unwrap_or_default(), Vec::new())
            };

        // Calculate jail_max_bytes considering both hidden and visible stop sequences
        let jail_max_bytes = hidden_stop_sequences
            .iter()
            .chain(visible_stop_sequences.iter())
            .map(|x| x.len())
            .max()
            .unwrap_or(0);

        // The entire text seed is, by construction, text a prior attempt withheld as a partial
        // hidden-stop-sequence match that had not yet resolved -- treat all of it as still
        // jailed so this attempt can either complete the match or release it exactly as the
        // original attempt would have, rather than leaking it or re-checking it as new text.
        let jailed_bytes = jail.len();

        // Fresh requests start exempt; a migrated decoder resumes the checkpointed phase.
        let starts_exempt = stop_condition.stop_exempt_until.is_some();
        let in_reasoning = starts_exempt && checkpoint_in_reasoning.unwrap_or(true);
        Self::maybe_drain_to_max_bytes(&mut checkpoint_tail, 64);

        Self {
            tokenizer,
            decode_stream,
            skip_special_tokens,
            pending_token_ids,
            tracker,
            nvtx_key: None,
            hidden_stop_ids,
            visible_stop_ids,
            user_stop_ids,
            system_stop_ids,
            no_stop_trim,
            retain_model_stop_token_text,
            hidden_stop_sequences,
            visible_stop_sequences,
            min_tokens: stop_condition.min_tokens.unwrap_or(0),
            generated_tokens: 0,
            jail,
            jail_max_bytes,
            jailed_bytes,
            kmp_scratch: Vec::new(),
            kmp_pi_scratch: Vec::new(),
            in_reasoning,
            stop_exempt_until: stop_condition.stop_exempt_until,
            reasoning_tail: checkpoint_tail,
        }
    }

    /// Minimum amount of work to determine if a given generated/decoded sequence should be stopped
    /// This method can be called by the inner most loop of the LLM engine or minimally in the same
    /// process as the LLM engine.
    ///
    /// In the future, this method may kick off async cpu/tokio tasks and or async cuda tasks to
    /// handle logits post-processing and/or other tasks.
    pub fn step(&mut self, token_id: TokenIdType) -> Result<StepResult> {
        self.step_with_token_text(token_id, true)
    }

    /// Like [`Self::step`], but leaves `StepResult::token` as `None` when `needs_token_text`
    /// is false.
    fn step_with_token_text(
        &mut self,
        token_id: TokenIdType,
        needs_token_text: bool,
    ) -> Result<StepResult> {
        let below_min_tokens = self.generated_tokens < self.min_tokens;
        // increment the generated tokens
        self.generated_tokens += 1;

        // The model's own stop token text stays visible when the route asked for it
        // (`retain_model_stop_token_text`); user stop ids keep their normal trimming.
        let retains_model_stop_text =
            self.retain_model_stop_token_text && self.system_stop_ids.contains(&token_id);
        // Finalize older text before dropping a hidden stop token.
        if !below_min_tokens
            && self.hidden_stop_ids.contains(&token_id)
            && !self.visible_stop_ids.contains(&token_id)
            && !self.no_stop_trim
            && !retains_model_stop_text
        {
            let mut result = self.finish()?;
            result.stop_trigger.get_or_insert_with(|| {
                if self.user_stop_ids.contains(&token_id) {
                    StopTrigger::UserStopTokenDetected(token_id)
                } else {
                    StopTrigger::HiddenStopTokenDetected(token_id)
                }
            });
            return Ok(result);
        }

        // Decode caller-visible content. Track IDs retained by the incremental decoder so
        // a migration checkpoint can replay them instead of losing buffered byte fallback.
        let detokenize_start = self.tracker.as_ref().map(|_| Instant::now());
        self.pending_token_ids.push(token_id);
        let mut decoded_text = {
            let _nvtx = dynamo_nvtx_keyed_range!("detokenize", self.nvtx_key);
            self.decode_stream.step(token_id)?
        };
        if decoded_text.is_some() {
            self.pending_token_ids.clear();
        }
        if let (Some(start), Some(tracker)) = (detokenize_start, &self.tracker) {
            tracker.record_detokenize_latency(start.elapsed());
        }

        // Decode the selected token independently for per-token metadata. Incremental
        // decoding may release a backlog of earlier byte-fallback IDs on this step; using
        // that backlog as this ID's token string would attach it to the wrong logprob.
        let selected_token = if needs_token_text {
            self.tokenizer
                .as_ref()
                .and_then(|tokenizer| {
                    decode_token_text(tokenizer, token_id, self.skip_special_tokens)
                })
                .or_else(|| decoded_text.clone())
        } else {
            None
        };

        // stop conditions to not apply until the minimum number of tokens have been generated
        if below_min_tokens {
            // Stops stay suppressed, but the exemption phase must still advance.
            let _ = self.track_reasoning_exit(&decoded_text);
            return Ok(StepResult {
                token: selected_token,
                ..StepResult::ok(decoded_text)
            });
        }

        if self.visible_stop_ids.contains(&token_id) || self.hidden_stop_ids.contains(&token_id) {
            let tail = self.decode_stream.finish()?;
            self.pending_token_ids.clear();
            if let Some(tail) = tail {
                decoded_text.get_or_insert_default().push_str(&tail);
            }
        }

        // Stop strings are evaluated before stop-token IDs so a configured string ending
        // at a visible stop token cannot leak through the token-stop fast path.
        let mut decoded = self.process_decoded_text(decoded_text)?;
        decoded.token = selected_token;
        if decoded.stop_trigger.is_some() {
            return Ok(decoded);
        }

        // Check token stops. Visible token IDs are included in output. User-provided token
        // IDs take precedence over system/EOS IDs so stop_reason only reports stops the
        // caller requested. A hidden ID only reaches here under no_stop_trim or when the
        // route retains the model's stop token text.
        let trigger = if self.visible_stop_ids.contains(&token_id) {
            StopTrigger::VisibleStopTokenDetected(token_id)
        } else if self.user_stop_ids.contains(&token_id) {
            StopTrigger::UserStopTokenDetected(token_id)
        } else if self.hidden_stop_ids.contains(&token_id) {
            StopTrigger::HiddenStopTokenDetected(token_id)
        } else {
            return Ok(decoded);
        };
        // Any text still withheld as a partial hidden-stop-sequence match can never
        // complete now, so it goes out ahead of this token's own text -- otherwise it would
        // be silently dropped and, if it were released later, would come out of order.
        if let Some(flushed) = self.flush_jailed() {
            decoded
                .released_text
                .get_or_insert_default()
                .push_str(&flushed);
        }
        decoded.stop_trigger = Some(trigger);
        Ok(decoded)
    }

    /// Advances the exemption phase from decoded channel markers, evaluating no stops.
    /// Returns `None` while still exempt; otherwise returns `(header, answer)` where
    /// `header` is this fragment's share of the channel header (release verbatim for
    /// the parser) and `answer` is the remaining answer text to pass through the stop
    /// filter. A fragment with no decoded text (`None`) leaves the phase untouched.
    fn track_reasoning_exit(&mut self, decoded_text: &Option<String>) -> Option<(String, String)> {
        if !self.in_reasoning || self.stop_exempt_until.is_none() {
            return None;
        }
        let token_text = decoded_text.as_ref()?;
        let fragment_start = self.reasoning_tail.len();
        self.reasoning_tail.push_str(token_text);
        let closer = self.stop_exempt_until.as_deref().unwrap_or("");
        let header_end = match_headers(&self.reasoning_tail, closer).min();
        if let Some(end) = header_end {
            // Everything before this fragment was already released verbatim, so the
            // header share is at most this fragment's bytes (a marker split across
            // fragments re-releases nothing).
            let header = self
                .reasoning_tail
                .get(fragment_start..end)
                .unwrap_or("")
                .to_string();
            let answer = self.reasoning_tail.get(end..).unwrap_or("").to_string();
            self.in_reasoning = false;
            self.reasoning_tail.clear();
            return Some((header, answer));
        }
        // Decoded text arrives in chunks and a marker may be split across them;
        // keep the detection window so the whole marker sits in the tail once its
        // final piece arrives.
        Self::maybe_drain_to_max_bytes(&mut self.reasoning_tail, TAIL_WINDOW_BYTES);
        None
    }

    fn process_decoded_text(&mut self, decoded_text: Option<String>) -> Result<StepResult> {
        // kimi_k3 emits reasoning inline, so a user stop string quoted in the reasoning
        // channel must not end generation. While `in_reasoning`, release text verbatim
        // and skip stop matching; resume once the reasoning closer (`stop_exempt_until`)
        // or the `<|open|>response` content opener (no-think fallback) appears.
        if self.in_reasoning && self.stop_exempt_until.is_some() {
            match self.track_reasoning_exit(&decoded_text) {
                None => return Ok(StepResult::ok(decoded_text)),
                Some((header, answer)) => {
                    let mut result = self.filter_answer_text(Some(answer))?;
                    if !header.is_empty() {
                        result.released_text = Some(match result.released_text.take() {
                            Some(rest) => format!("{header}{rest}"),
                            None => header,
                        });
                    }
                    return Ok(result);
                }
            }
        }
        self.filter_answer_text(decoded_text)
    }

    fn filter_answer_text(&mut self, decoded_text: Option<String>) -> Result<StepResult> {
        // check stop sequences - the jail will always hold at least the largest stop sequence
        // if jail_max_bytes is 0, then there are no stop sequences
        if self.jail_max_bytes > 0
            && let Some(token_text) = &decoded_text
        {
            // bytes at the tail of `jail` withheld by a previous step because they could
            // still grow into a complete hidden stop sequence; everything before this point
            // has already been released to the caller.
            let release_start = self.jail.len() - self.jailed_bytes;
            self.jail.push_str(token_text);

            // Check hidden stop sequences first (excluded from output)
            for seq in &self.hidden_stop_sequences {
                if let Some(offset) = galil_seiferas::gs_find(self.jail.as_bytes(), seq.as_bytes())
                {
                    // return only new bytes after release_start .. offset (excluding stop sequence)
                    // example: seq = "ox", token = "boxes", return "b"
                    //
                    // we might have returned a partial match, if so, then offset < release_start
                    // in that case, we return no text
                    let partial_token = (offset >= release_start)
                        .then(|| self.jail[release_start..offset].to_string())
                        .filter(|s| !s.is_empty());
                    self.jailed_bytes = 0;
                    return Ok(StepResult::with_stop_trigger(
                        partial_token,
                        StopTrigger::HiddenStopSequenceDetected(seq.to_string()),
                    ));
                }
            }

            // Check visible stop sequences (included in output)
            for seq in &self.visible_stop_sequences {
                if let Some(offset) = galil_seiferas::gs_find(self.jail.as_bytes(), seq.as_bytes())
                {
                    // For visible stop sequences, include the stop string in the output
                    // Return all text from release_start up to and including the stop sequence
                    let stop_end = offset + seq.len();
                    let token_with_stop = (stop_end > release_start)
                        .then(|| self.jail[release_start..stop_end].to_string())
                        .filter(|s| !s.is_empty());
                    self.jailed_bytes = 0;
                    return Ok(StepResult::with_stop_trigger(
                        token_with_stop,
                        StopTrigger::VisibleStopSequenceDetected(seq.to_string()),
                    ));
                }
            }

            // No complete match. Withhold the longest tail of `jail` that is still a viable
            // prefix of some hidden stop sequence -- a later token could complete it into a
            // full match. Everything else since the last release is now safe to hand back:
            // it cannot be part of a hidden stop sequence, complete or partial.
            self.jailed_bytes = self.longest_hidden_prefix_suffix();
            let release_end = self.jail.len() - self.jailed_bytes;
            let released = (release_end > release_start)
                .then(|| self.jail[release_start..release_end].to_string());

            Self::maybe_drain_to_max_bytes(&mut self.jail, self.jail_max_bytes);
            return Ok(StepResult::ok(released));
        }

        Ok(StepResult::ok(decoded_text))
    }

    /// Finalize tokenizer bytes through the same stop-string filter as ordinary tokens.
    fn finish(&mut self) -> Result<StepResult> {
        let tail = self.decode_stream.finish()?;
        self.pending_token_ids.clear();
        let mut result = if self.generated_tokens <= self.min_tokens {
            StepResult::ok(tail)
        } else {
            self.process_decoded_text(tail)?
        };
        if result.stop_trigger.is_none()
            && let Some(jailed) = self.flush_jailed()
        {
            result
                .released_text
                .get_or_insert_default()
                .push_str(&jailed);
        }
        Ok(result)
    }

    /// Releases any text still withheld as a partial hidden-stop-sequence match. Call this
    /// once it is known no further tokens are coming (e.g. the engine reports completion
    /// without `Decoder` having detected a local stop condition) so a stop sequence that
    /// never completed is not silently dropped from the output.
    pub fn flush_jailed(&mut self) -> Option<String> {
        let flushed = self.jailed_string();
        self.jailed_bytes = 0;
        flushed
    }

    /// Snapshots stop-filter text, the inline-reasoning exemption phase (only when an
    /// exemption is configured; the phase records whether it is still active, which the
    /// retry cannot rederive), and incremental token IDs without consuming either.
    ///
    /// A streaming caller can attach this to a chunk so [`Self::new_with_checkpoint`] can
    /// reconstruct the decoder if the attempt is abandoned and retried elsewhere. Returns
    /// `None` when neither layer has buffered state.
    pub(crate) fn checkpoint(&self) -> Option<DecoderCheckpoint> {
        let jailed_text = self.jailed_string().unwrap_or_default();
        (!jailed_text.is_empty()
            || !self.pending_token_ids.is_empty()
            || self.stop_exempt_until.is_some())
        .then(|| {
            if self.stop_exempt_until.is_some() {
                DecoderCheckpoint::with_reasoning_phase(
                    jailed_text,
                    self.pending_token_ids.clone(),
                    self.in_reasoning,
                    self.reasoning_tail.clone(),
                )
            } else {
                DecoderCheckpoint::new(jailed_text, self.pending_token_ids.clone())
            }
        })
    }

    /// Returns the length, in bytes, of the longest suffix of `self.jail` that is also a
    /// strict prefix of some hidden stop sequence -- text that might still grow into a
    /// complete hidden stop sequence and so must not be released to the caller yet. Only
    /// considers byte offsets that land on a `jail` char boundary, so the result is always
    /// safe to slice with. Reuses `self.kmp_scratch`/`self.kmp_pi_scratch` across calls
    /// (one per decoded token) instead of allocating fresh buffers every step.
    fn longest_hidden_prefix_suffix(&mut self) -> usize {
        let jail_bytes = self.jail.as_bytes();
        let mut best = 0;
        for seq in &self.hidden_stop_sequences {
            let seq_bytes = seq.as_bytes();
            // A full-length match would already have been caught as a complete stop;
            // only strictly shorter prefixes are candidates here. Sequences that cannot
            // possibly beat the current best are skipped outright.
            let max_k = seq_bytes.len().saturating_sub(1).min(jail_bytes.len());
            if max_k <= best {
                continue;
            }
            let pattern = &seq_bytes[..max_k];
            let tail_len = pattern.len().min(jail_bytes.len());
            let tail = &jail_bytes[jail_bytes.len() - tail_len..];

            // Longest suffix of `tail` that is also a prefix of `pattern`, found in
            // O(pattern.len() + tail.len()) via the standard KMP-border trick: build the
            // prefix (failure) function of `pattern + sep + tail` (`sep` = 0xFF, which
            // cannot occur in valid UTF-8, so no border can bridge across it) and read the
            // border length back from its last entry. Borders of `pattern + sep + tail`
            // strictly decrease along the classic `pi[k - 1]` chain, which is walked here
            // only as far as needed to find one that also lands on a `jail` char boundary.
            self.kmp_scratch.clear();
            self.kmp_scratch.extend_from_slice(pattern);
            self.kmp_scratch.push(0xFF);
            self.kmp_scratch.extend_from_slice(tail);
            Self::kmp_prefix_function_into(&self.kmp_scratch, &mut self.kmp_pi_scratch);

            let mut k = *self.kmp_pi_scratch.last().unwrap_or(&0);
            while k > best {
                if self.jail.is_char_boundary(jail_bytes.len() - k) {
                    best = k;
                    break;
                }
                k = self.kmp_pi_scratch[k - 1];
            }
        }
        best
    }

    /// Standard KMP prefix (failure) function, written into `pi` (cleared and reused
    /// rather than allocated fresh every call): `pi[i]` is the length of the longest
    /// proper prefix of `s[..=i]` that is also a suffix of it.
    fn kmp_prefix_function_into(s: &[u8], pi: &mut Vec<usize>) {
        pi.clear();
        pi.resize(s.len(), 0);
        let mut k = 0usize;
        for i in 1..s.len() {
            while k > 0 && s[i] != s[k] {
                k = pi[k - 1];
            }
            if s[i] == s[k] {
                k += 1;
            }
            pi[i] = k;
        }
    }

    pub fn process_token_ids(&mut self, token_ids: &[TokenIdType]) -> Result<SeqResult> {
        self.process_token_ids_with_token_text(token_ids, true)
    }

    /// Like [`Self::process_token_ids`], but every `tokens[i]` is `None` when
    /// `needs_token_text` is false. `tokens` still has one entry per consumed ID.
    fn process_token_ids_with_token_text(
        &mut self,
        token_ids: &[TokenIdType],
        needs_token_text: bool,
    ) -> Result<SeqResult> {
        let mut text: Option<String> = None;
        let mut tokens = Vec::with_capacity(token_ids.len());

        for token_id in token_ids {
            let StepResult {
                token,
                released_text,
                stop_trigger,
            } = self.step_with_token_text(*token_id, needs_token_text)?;

            // `text` accumulates the caller-visible content, which can lag behind and later
            // release more than one step's worth at once. `tokens[i]` always reports
            // token_ids[i]'s own decoded text, independent of that withholding, so per-token
            // consumers (logprobs) stay aligned with token_ids.
            if let Some(released_text) = &released_text {
                text.get_or_insert_with(|| String::with_capacity(token_ids.len()))
                    .push_str(released_text);
            }
            tokens.push(token);

            if let Some(stop_trigger) = stop_trigger {
                return Ok(SeqResult {
                    tokens,
                    text,
                    stop_trigger: Some(stop_trigger),
                });
            }
        }

        Ok(SeqResult {
            tokens,
            text,
            stop_trigger: None,
        })
    }

    fn jailed_string(&self) -> Option<String> {
        if self.jailed_bytes > 0 {
            // get the last jailed_bytes from the jail
            Some(self.jail[self.jail.len() - self.jailed_bytes..].to_string())
        } else {
            None
        }
    }

    fn maybe_drain_to_max_bytes(s: &mut String, max_bytes: usize) {
        if s.len() > max_bytes {
            let mut drain_len = s.len() - max_bytes;
            while !s.is_char_boundary(drain_len) {
                drain_len -= 1;
            }
            s.drain(0..drain_len);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_frontend_protocols::openai::{
        DeltaGeneratorExt, chat_completions::DeltaGenerator, delta_common::DeltaGeneratorOptions,
    };
    use dynamo_frontend_protocols::worker::llm_backend::TopLogprob;
    use dynamo_frontend_protocols::worker::{OutputOptions, SamplingOptions};
    use dynamo_runtime::pipeline::{AsyncEngine, Error, ResponseStream};
    use dynamo_tokenizers::traits;
    use futures::StreamExt;
    use std::sync::Arc;

    #[test]
    fn decoder_params_share_prompt_and_preserve_request_copy_on_write() {
        let mut request = jailing_request(2);
        request.token_ids = Arc::new(vec![1, 2, 3]);
        let params = DecoderParams::from_request(&request);

        assert!(Arc::ptr_eq(&params.prompt_token_ids, &request.token_ids));
        Arc::make_mut(&mut request.token_ids).push(4);
        assert_eq!(params.prompt_token_ids.as_slice(), &[1, 2, 3]);
        assert_eq!(request.token_ids.as_slice(), &[1, 2, 3, 4]);
    }

    #[test]
    fn test_char_boundary_drain() {
        let mut s = String::from("helloñworld"); // 12 bytes total ñ is 2 bytes
        let max_bytes = 6; // 12 - 6 = 6 which is inside ñ
        assert!(!s.is_char_boundary(s.len() - max_bytes)); // initially we are not on a char boundary
        Decoder::maybe_drain_to_max_bytes(&mut s, max_bytes);
        assert!(s.is_char_boundary(0)); // front of jail string on valid char boundary
        assert_eq!(s, "ñworld");
    }

    /// A mock tokenizer that always returns Err from decode().
    /// Used to test the error propagation path in Decoder::process_token_ids().
    struct FailingDecoder;

    impl traits::Encoder for FailingDecoder {
        fn encode(&self, _input: &str) -> anyhow::Result<dynamo_tokenizers::Encoding> {
            Ok(dynamo_tokenizers::Encoding::Sp(vec![]))
        }
        fn encode_batch(
            &self,
            _inputs: &[&str],
        ) -> anyhow::Result<Vec<dynamo_tokenizers::Encoding>> {
            Ok(vec![])
        }
    }

    impl traits::Decoder for FailingDecoder {
        fn decode(
            &self,
            _token_ids: &[TokenIdType],
            _skip_special_tokens: bool,
        ) -> anyhow::Result<traits::DecodeResult> {
            Err(anyhow::anyhow!(
                "Unable to decode into a valid UTF-8 string: incomplete utf-8 byte sequence from index 6"
            ))
        }
    }

    impl traits::Tokenizer for FailingDecoder {}

    struct CandidateDecoder;

    impl traits::Encoder for CandidateDecoder {
        fn encode(&self, _input: &str) -> anyhow::Result<dynamo_tokenizers::Encoding> {
            Ok(dynamo_tokenizers::Encoding::Sp(vec![]))
        }

        fn encode_batch(
            &self,
            _inputs: &[&str],
        ) -> anyhow::Result<Vec<dynamo_tokenizers::Encoding>> {
            Ok(vec![])
        }
    }

    impl traits::Decoder for CandidateDecoder {
        fn decode(
            &self,
            token_ids: &[TokenIdType],
            _skip_special_tokens: bool,
        ) -> anyhow::Result<traits::DecodeResult> {
            let token = match token_ids {
                [] => "",
                [101] => "Okay",
                [102] => " Okay",
                [103] => "<|user|>",
                [101, 103] => "Okay<|user|>",
                [101, 103, 102] => "Okay<|user|> Okay",
                [104] => "<|return|>",
                [105] => "<|ghissue|>",
                [101, 104] => "Okay<|return|>",
                [101, 105] => "Okay<|ghissue|>",
                _ => anyhow::bail!("unexpected token IDs: {token_ids:?}"),
            };
            Ok(traits::DecodeResult::Complete(token.to_string()))
        }
    }

    impl traits::Tokenizer for CandidateDecoder {}

    struct FragmentDecoder;

    impl traits::Encoder for FragmentDecoder {
        fn encode(&self, _input: &str) -> anyhow::Result<dynamo_tokenizers::Encoding> {
            Ok(dynamo_tokenizers::Encoding::Sp(vec![]))
        }

        fn encode_batch(
            &self,
            _inputs: &[&str],
        ) -> anyhow::Result<Vec<dynamo_tokenizers::Encoding>> {
            Ok(vec![])
        }
    }

    impl traits::Decoder for FragmentDecoder {
        fn decode(
            &self,
            token_ids: &[TokenIdType],
            _skip_special_tokens: bool,
        ) -> anyhow::Result<traits::DecodeResult> {
            let mut text = String::new();
            for &id in token_ids {
                text.push_str(match id {
                    1 => "<|open|>think<|sep|>",
                    2 => "still reasoning about ",
                    3 => "</block>",
                    4 => "<|close|>think<|sep|>",
                    5 => "<|open|>response<|sep|>",
                    6 => "the answer ",
                    7 => "<|close|>th",
                    other => anyhow::bail!("unexpected token id: {other}"),
                });
            }
            Ok(traits::DecodeResult::Complete(text))
        }
    }

    impl traits::Tokenizer for FragmentDecoder {}

    #[tokio::test]
    async fn backend_finalizes_byte_fallback_at_each_terminal_boundary() {
        // `<0xNN>` is id NN: the Hugging Face reader requires every byte token of a
        // byte-fallback vocabulary.
        const A: u32 = 0x61;
        const EOS: u32 = 256;
        let mut vocab: serde_json::Map<String, serde_json::Value> = (0..256u32)
            .map(|byte| (format!("<0x{byte:02X}>"), byte.into()))
            .collect();
        vocab.insert("<eos>".to_string(), EOS.into());
        let config = serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [{"id": EOS, "content": "<eos>", "special": true,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}],
            "normalizer": null, "pre_tokenizer": null, "post_processor": null,
            "decoder": {"type": "Sequence", "decoders": [
                {"type": "ByteFallback"}, {"type": "Fuse"}]},
            "model": {"type": "BPE", "vocab": vocab, "merges": [], "byte_fallback": true}
        });
        let tokenizer: Arc<dyn traits::Tokenizer> =
            Arc::new(dynamo_tokenizers::HuggingFaceTokenizer::from_json(config).unwrap());

        for boundary in ["length", "eof", "text", "hidden_token", "visible_token"] {
            for stop in [None, Some("a")] {
                let backend = Backend::from_tokenizer(Tokenizer::from(tokenizer.clone()));
                let mut request = jailing_request(1);
                request.output_options.skip_special_tokens = Some(false);
                request.stop_conditions = StopConditions {
                    stop: stop.map(|text| vec![text.to_string()]),
                    ..Default::default()
                };
                // Per-token text is only decoded for chunks that carry logprobs.
                let mut outputs = vec![LLMEngineOutput {
                    token_ids: vec![A],
                    log_probs: Some(vec![0.0]),
                    ..Default::default()
                }];
                match boundary {
                    "eof" => {}
                    "hidden_token" => {
                        request.stop_conditions.stop_token_ids_hidden = Some(vec![EOS]);
                        outputs.push(LLMEngineOutput {
                            token_ids: vec![EOS],
                            ..Default::default()
                        });
                    }
                    "visible_token" => {
                        request.stop_conditions.stop_token_ids_visible = Some(vec![EOS]);
                        request.stop_conditions.stop_token_ids_hidden = Some(vec![EOS]);
                        outputs.push(LLMEngineOutput {
                            token_ids: vec![EOS],
                            ..Default::default()
                        });
                    }
                    _ => outputs.push(LLMEngineOutput {
                        text: (boundary == "text").then(|| "!".to_string()),
                        finish_reason: Some(FinishReason::Length),
                        ..Default::default()
                    }),
                }
                let engine: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
                    Arc::new(SyntheticSglangStopEngine {
                        outputs: Some(outputs),
                    });
                let outputs: Vec<_> =
                    Operator::generate(backend.as_ref(), SingleIn::new(request), engine)
                        .await
                        .unwrap()
                        .collect()
                        .await;
                let text: String = outputs
                    .iter()
                    .filter_map(|item| item.data.as_ref()?.text.as_deref())
                    .collect();
                let attributed_tokens: Vec<_> = outputs
                    .iter()
                    .filter_map(|item| item.data.as_ref())
                    .flat_map(|data| data.token_ids.iter().copied().zip(data.tokens.iter()))
                    .collect();
                assert_eq!(
                    attributed_tokens
                        .first()
                        .map(|(id, token)| (*id, token.as_deref())),
                    Some((A, Some("a"))),
                    "buffered text must remain attributed to its generating token"
                );
                let expected = if stop.is_some() {
                    ""
                } else if boundary == "visible_token" {
                    "a<eos>"
                } else if boundary == "text" {
                    "a!"
                } else {
                    "a"
                };
                assert_eq!(text, expected, "boundary={boundary}, stop={stop:?}");
                let terminal: Vec<_> = outputs
                    .iter()
                    .filter_map(|item| item.data.as_ref())
                    .filter(|data| data.finish_reason.is_some())
                    .collect();
                assert_eq!(terminal.len(), 1, "boundary={boundary}, stop={stop:?}");
                assert!(!matches!(
                    terminal[0].finish_reason,
                    Some(FinishReason::Error(_))
                ));
                if stop.is_some() {
                    assert_eq!(
                        terminal[0].stop_reason,
                        Some(StopReason::String("a".into()))
                    );
                }
            }
        }
    }

    struct SyntheticSglangEngine {
        engine_decodes_text: bool,
    }

    #[derive(Default)]
    struct SyntheticSglangStopEngine {
        outputs: Option<Vec<LLMEngineOutput>>,
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for SyntheticSglangStopEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            let output = |index, token_ids: Vec<TokenIdType>| {
                let len = token_ids.len();
                Annotated::from_data(LLMEngineOutput {
                    token_ids,
                    log_probs: Some(vec![-0.1; len]),
                    top_logprobs: Some(vec![vec![]; len]),
                    index: Some(index),
                    ..Default::default()
                })
            };
            let outputs = if let Some(outputs) = &self.outputs {
                outputs.iter().cloned().map(Annotated::from_data).collect()
            } else {
                vec![
                    // Choice 0 stops inside this chunk; its suffix must be removed.
                    output(0, vec![101, 103, 102]),
                    // It keeps generating while choice 1 is unfinished; drop this chunk.
                    output(0, vec![102]),
                    output(1, vec![101, 103]),
                ]
            };

            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter(outputs)),
                request.context(),
            ))
        }
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for SyntheticSglangEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            let output = LLMEngineOutput {
                token_ids: vec![102],
                text: self
                    .engine_decodes_text
                    .then(|| "Engine-decoded text".to_string()),
                log_probs: Some(vec![-0.125]),
                top_logprobs: Some(vec![vec![
                    TopLogprob {
                        rank: 1,
                        token_id: 102,
                        token: None,
                        logprob: -0.125,
                        bytes: None,
                    },
                    TopLogprob {
                        rank: 2,
                        token_id: 101,
                        token: None,
                        logprob: -1.5,
                        bytes: None,
                    },
                ]]),
                index: Some(0),
                ..Default::default()
            };

            Ok(ResponseStream::new(
                Box::pin(futures::stream::once(async move {
                    Annotated::from_data(output)
                })),
                request.context(),
            ))
        }
    }

    #[test]
    fn test_fill_missing_top_logprob_text_without_worker_tokenizer() {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
        let tokenizer = Tokenizer::from(tokenizer);
        let mut top_logprobs = vec![vec![
            TopLogprob {
                rank: 1,
                token_id: 101,
                token: None,
                logprob: -0.1,
                bytes: None,
            },
            TopLogprob {
                rank: 2,
                token_id: 102,
                token: None,
                logprob: -0.2,
                bytes: None,
            },
        ]];

        fill_missing_top_logprob_text(&tokenizer, &mut top_logprobs, true);

        assert_eq!(top_logprobs[0][0].token.as_deref(), Some("Okay"));
        assert_eq!(top_logprobs[0][0].bytes, Some(b"Okay".to_vec()));
        assert_eq!(top_logprobs[0][1].token.as_deref(), Some(" Okay"));
        assert_eq!(top_logprobs[0][1].bytes, Some(b" Okay".to_vec()));
        assert_eq!(top_logprobs[0][0].logprob, -0.1);
        assert_eq!(top_logprobs[0][1].logprob, -0.2);
    }

    async fn assert_sglang_top_logprobs_are_decoded_in_openai_response(engine_decodes_text: bool) {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
        let backend = Backend::from_tokenizer(Tokenizer::from(tokenizer));
        let request = PreprocessedRequest::builder()
            .model("test-model".to_string())
            .token_ids(vec![])
            .stop_conditions(StopConditions::default())
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions {
                logprobs: Some(2),
                ..Default::default()
            })
            .build()
            .expect("valid preprocessed request");
        let engine: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
            Arc::new(SyntheticSglangEngine {
                engine_decodes_text,
            });

        let mut stream = Operator::generate(backend.as_ref(), SingleIn::new(request), engine)
            .await
            .expect("backend generation succeeds");
        let output = stream
            .next()
            .await
            .expect("backend emits a response")
            .data
            .expect("response contains backend output");

        assert_eq!(
            output.text.as_deref(),
            Some(if engine_decodes_text {
                "Engine-decoded text"
            } else {
                " Okay"
            })
        );

        let options = DeltaGeneratorOptions::new(None, None, true, None);
        let mut generator = DeltaGenerator::new(
            "test-model".to_string(),
            options,
            "test-request".to_string(),
        );
        let response = generator
            .choice_from_postprocessor(output)
            .expect("OpenAI response conversion succeeds");
        let content = response.inner.choices[0]
            .logprobs
            .as_ref()
            .expect("client-visible logprobs")
            .content
            .as_ref()
            .expect("client-visible logprob content");
        assert_eq!(content.len(), 1);
        assert_eq!(content[0].token_id, Some(102));
        assert_eq!(content[0].token, " Okay");
        assert_eq!(content[0].bytes, Some(b" Okay".to_vec()));
        assert_eq!(content[0].logprob, -0.125);
        let candidates = &content[0].top_logprobs;

        assert_eq!(candidates[0].token, " Okay");
        assert_eq!(candidates[0].bytes, Some(b" Okay".to_vec()));
        assert_eq!(candidates[0].logprob, -0.125);
        assert_eq!(candidates[1].token, "Okay");
        assert_eq!(candidates[1].bytes, Some(b"Okay".to_vec()));
        assert_eq!(candidates[1].logprob, -1.5);
    }

    #[tokio::test]
    async fn test_sglang_top_logprobs_are_decoded_in_openai_response() {
        assert_sglang_top_logprobs_are_decoded_in_openai_response(false).await;
    }

    #[tokio::test]
    async fn test_sglang_top_logprobs_are_decoded_before_engine_text_fast_path() {
        assert_sglang_top_logprobs_are_decoded_in_openai_response(true).await;
    }

    #[tokio::test]
    async fn test_engine_text_logprobs_do_not_fabricate_lossy_token_bytes() {
        let mut config: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../llm/tests/data/sample-models/TinyLlama_v1.1/tokenizer.json"
            ))
            .unwrap(),
        )
        .unwrap();
        // The tokenizer numbers a new added token after the vocabulary; the id here is unused.
        config["added_tokens"].as_array_mut().unwrap().push(
            serde_json::json!({"id": 0, "content": "\u{fffd}suffix", "special": false,
                "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}),
        );
        let tokenizer: Arc<dyn traits::Tokenizer> =
            Arc::new(dynamo_tokenizers::HuggingFaceTokenizer::from_json(config).unwrap());
        let replacement_id = tokenizer.token_to_id("\u{fffd}suffix").unwrap().unwrap();
        let backend = Backend::from_tokenizer(Tokenizer::from(tokenizer));
        // TinyLlama's byte-fallback IDs for E2 82 AC encode the euro sign together.
        let token_ids = vec![229, 133, 175, replacement_id];
        let engine_text = "€\u{fffd}suffix";
        let request = PreprocessedRequest::builder()
            .model("test-model".to_string())
            .token_ids(vec![])
            .stop_conditions(StopConditions::default())
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions {
                logprobs: Some(1),
                ..Default::default()
            })
            .build()
            .unwrap();
        let engine: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
            Arc::new(SyntheticSglangStopEngine {
                outputs: Some(vec![LLMEngineOutput {
                    token_ids: token_ids.clone(),
                    text: Some(engine_text.to_string()),
                    log_probs: Some(vec![-0.125; token_ids.len()]),
                    top_logprobs: Some(
                        token_ids
                            .iter()
                            .enumerate()
                            .map(|(index, &token_id)| {
                                vec![TopLogprob {
                                    rank: 1,
                                    token_id,
                                    token: None,
                                    logprob: -0.125,
                                    bytes: (index == 0).then(|| vec![0xe2]),
                                }]
                            })
                            .collect(),
                    ),
                    finish_reason: Some(FinishReason::Length),
                    ..Default::default()
                }]),
            });
        let mut stream = Operator::generate(backend.as_ref(), SingleIn::new(request), engine)
            .await
            .unwrap();
        let output = stream.next().await.unwrap().data.unwrap();
        assert_eq!(output.text.as_deref(), Some(engine_text));
        assert_eq!(output.tokens, vec![None; token_ids.len()]);

        for is_token_id_mode in [false, true] {
            let options = DeltaGeneratorOptions::new(None, Some(is_token_id_mode), true, None);
            let mut generator =
                DeltaGenerator::new("test-model".to_string(), options, "unicode".to_string());
            let response = generator.choice_from_postprocessor(output.clone()).unwrap();
            let choice = &response.inner.choices[0];
            assert_eq!(
                choice.delta.content,
                Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(
                    engine_text.to_string()
                ))
            );
            let content = choice.logprobs.as_ref().unwrap().content.as_ref().unwrap();
            assert_eq!(content.len(), token_ids.len());
            for (index, (entry, token_id)) in content.iter().zip(&token_ids).enumerate() {
                let token = if is_token_id_mode {
                    format!("token_id:{token_id}")
                } else {
                    String::new()
                };
                let bytes = is_token_id_mode.then(|| token.as_bytes().to_vec());
                assert_eq!(entry.token_id, Some(*token_id));
                assert_eq!(entry.token, token);
                assert_eq!(entry.logprob, -0.125);
                assert_eq!(entry.bytes, bytes);
                assert_eq!(entry.top_logprobs[0].token, token);
                assert_eq!(
                    entry.top_logprobs[0].bytes,
                    if is_token_id_mode {
                        bytes
                    } else {
                        (index == 0).then(|| vec![0xe2])
                    }
                );
            }
        }
    }

    #[tokio::test]
    async fn test_token_text_only_decoded_for_chunks_with_logprobs() {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
        let backend = Backend::from_tokenizer(Tokenizer::from(tokenizer));
        let request = PreprocessedRequest::builder()
            .model("test-model".to_string())
            .token_ids(vec![])
            .stop_conditions(StopConditions::default())
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .build()
            .unwrap();
        let engine: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
            Arc::new(SyntheticSglangStopEngine {
                outputs: Some(vec![
                    LLMEngineOutput {
                        token_ids: vec![101],
                        log_probs: Some(vec![-0.1]),
                        ..Default::default()
                    },
                    LLMEngineOutput {
                        token_ids: vec![103],
                        ..Default::default()
                    },
                ]),
            });
        let outputs: Vec<_> = Operator::generate(backend.as_ref(), SingleIn::new(request), engine)
            .await
            .unwrap()
            .filter_map(|item| async move { item.data })
            .map(|data| (data.text, data.tokens))
            .collect()
            .await;

        assert_eq!(
            outputs,
            vec![
                (Some("Okay".to_string()), vec![Some("Okay".to_string())]),
                (Some("<|user|>".to_string()), vec![None]),
            ]
        );
    }

    #[tokio::test]
    async fn test_sglang_local_stop_discards_all_suffix_tokens() {
        use dynamo_frontend_protocols::nvext::NvExt;

        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
        let backend = Backend::from_tokenizer(Tokenizer::from(tokenizer));
        let request = PreprocessedRequest::builder()
            .model("test-model".to_string())
            .token_ids(vec![])
            .stop_conditions(StopConditions {
                stop_token_ids_hidden: Some(vec![103]),
                ..Default::default()
            })
            .sampling_options(SamplingOptions {
                n: Some(2),
                ..Default::default()
            })
            .output_options(OutputOptions::default())
            .build()
            .expect("valid preprocessed request");
        let engine: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
            Arc::new(SyntheticSglangStopEngine::default());

        let stream = Operator::generate(backend.as_ref(), SingleIn::new(request), engine)
            .await
            .expect("backend generation succeeds");
        let mut outputs = stream.collect::<Vec<_>>().await;
        assert_eq!(
            outputs.len(),
            2,
            "chunks after a local stop must be dropped"
        );
        let output = outputs
            .remove(0)
            .data
            .expect("response contains backend output");
        let second = outputs
            .remove(0)
            .data
            .expect("response contains backend output");

        assert_eq!(output.index, Some(0));
        assert_eq!(output.text.as_deref(), Some("Okay"));
        assert_eq!(output.tokens, vec![Some("Okay".to_string()), None]);
        assert_eq!(output.token_ids, vec![101, 103]);
        assert_eq!(output.log_probs, Some(vec![-0.1; 2]));
        assert_eq!(output.top_logprobs.as_ref().map(Vec::len), Some(2));
        assert_eq!(output.finish_reason, Some(FinishReason::Stop));
        assert_eq!(second.index, Some(1));
        assert_eq!(second.text.as_deref(), Some("Okay"));
        assert_eq!(second.token_ids, vec![101, 103]);
        assert_eq!(second.finish_reason, Some(FinishReason::Stop));

        let nvext = NvExt::builder()
            .extra_fields(vec!["completion_token_ids".to_string()])
            .build()
            .expect("valid nvext selection");
        let options = DeltaGeneratorOptions::new(None, None, false, Some(&nvext));
        let mut generator = DeltaGenerator::new(
            "test-model".to_string(),
            options,
            "test-request".to_string(),
        );
        let response = generator
            .choice_from_postprocessor(output)
            .expect("OpenAI response conversion succeeds");

        assert_eq!(
            response
                .nvext
                .as_ref()
                .and_then(|fields| fields.get("completion_token_ids")),
            Some(&serde_json::json!([101, 103]))
        );
        assert_eq!(generator.get_usage().completion_tokens, 2);
    }

    #[tokio::test]
    async fn test_no_stop_trim_raw_completion_output() {
        use dynamo_frontend_protocols::openai::completions::NvCreateCompletionRequest;
        use dynamo_frontend_protocols::worker::{
            OutputOptionsProvider, SamplingOptionsProvider, StopConditionsProvider,
        };

        for no_stop_trim in [Some(false), Some(true)] {
            for user_stop in [false, true] {
                for (ids, worker_text, finish, unsupported) in [
                    (vec![101, 103], None, Some(FinishReason::Stop), false),
                    (
                        vec![101, 103],
                        Some("Okay"),
                        Some(FinishReason::Stop),
                        false,
                    ),
                    (vec![], Some("Okay"), Some(FinishReason::Stop), true),
                    (vec![], Some(""), Some(FinishReason::Stop), true),
                    // Empty length/usage trailers and heartbeats need no detokenization.
                    (vec![], Some(""), Some(FinishReason::Length), false),
                    (vec![], Some(""), None, false),
                ] {
                    let mut body = serde_json::json!({
                        "model": "test-model", "prompt": "hi", "skip_special_tokens": false,
                        "nvext": {"extra_fields": ["completion_token_ids", "stop_reason"]}
                    });
                    if let Some(value) = no_stop_trim {
                        body["no_stop_trim"] = value.into();
                    }
                    if user_stop {
                        body["stop_token_ids"] = serde_json::json!([103]);
                    }
                    let request: NvCreateCompletionRequest = serde_json::from_value(body).unwrap();
                    let mut stops = request.extract_stop_conditions().unwrap();
                    stops.stop_token_ids_hidden = Some(vec![103]);
                    let input = PreprocessedRequest::builder()
                        .model("test-model".to_string())
                        .token_ids(vec![])
                        .stop_conditions(stops)
                        .sampling_options(request.extract_sampling_options().unwrap())
                        .output_options(request.extract_output_options().unwrap())
                        .build()
                        .unwrap();
                    let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
                    let backend = Backend::from_tokenizer(Tokenizer::from(tokenizer));
                    let engine: ServerStreamingEngine<
                        PreprocessedRequest,
                        Annotated<LLMEngineOutput>,
                    > = Arc::new(SyntheticSglangStopEngine {
                        outputs: Some(vec![LLMEngineOutput {
                            token_ids: ids.clone(),
                            text: worker_text.map(str::to_string),
                            stop_reason: (worker_text.is_some() && user_stop && !ids.is_empty())
                                .then_some(StopReason::Int(103)),
                            finish_reason: finish.clone(),
                            index: Some(0),
                            ..Default::default()
                        }]),
                    });
                    let mut stream =
                        Operator::generate(backend.as_ref(), SingleIn::new(input), engine)
                            .await
                            .unwrap();
                    let output = stream.next().await.unwrap();
                    if no_stop_trim == Some(true) && unsupported {
                        let error = output.error.expect("missing IDs must be rejected");
                        assert_eq!(error.class(), ErrorClass::BackendProtocol);
                        assert!(matches!(
                            dynamo_error::http::http_action_for_error(&error),
                            dynamo_error::http::ClientErrorAction::Respond {
                                status: axum::http::StatusCode::BAD_GATEWAY,
                                ..
                            }
                        ));
                        assert!(
                            error
                                .to_string()
                                .contains("no_stop_trim requires backend token IDs")
                        );
                        assert!(stream.next().await.is_none());
                        continue;
                    }
                    let output = output.data.unwrap();
                    assert_eq!(output.token_ids, ids);
                    assert_eq!(output.finish_reason, finish);
                    assert_eq!(
                        output.stop_reason,
                        (user_stop && !ids.is_empty()).then_some(StopReason::Int(103))
                    );
                    let mut generator = request.response_generator("raw-test".to_string());
                    let response = generator.choice_from_postprocessor(output).unwrap();
                    let expected = if ids.is_empty() {
                        worker_text.unwrap_or_default()
                    } else if no_stop_trim == Some(true) {
                        "Okay<|user|>"
                    } else {
                        "Okay"
                    };
                    assert_eq!(response.inner.choices[0].text, expected);
                    assert_eq!(
                        response.nvext.as_ref().unwrap()["completion_token_ids"],
                        serde_json::json!(ids)
                    );
                    assert_eq!(generator.get_usage().completion_tokens, ids.len() as u32);
                }
            }
        }
    }

    #[tokio::test]
    async fn test_no_stop_trim_terminal_trailers_require_ids_per_choice() {
        for (index, text, tokens, should_fail) in [
            (0, None, None, false),
            (1, None, None, true),
            (0, Some("trimmed"), None, true),
            (0, None, Some(vec![Some("trimmed".to_string())]), true),
        ] {
            let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
            let backend = Backend::from_tokenizer(Tokenizer::from(tokenizer));
            let request = PreprocessedRequest::builder()
                .model("test-model".to_string())
                .token_ids(vec![])
                .stop_conditions(StopConditions::default())
                .sampling_options(SamplingOptions {
                    n: Some(2),
                    ..Default::default()
                })
                .output_options(OutputOptions {
                    no_stop_trim: Some(true),
                    ..Default::default()
                })
                .build()
                .unwrap();
            let engine: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
                Arc::new(SyntheticSglangStopEngine {
                    outputs: Some(vec![
                        LLMEngineOutput {
                            token_ids: vec![101],
                            index: Some(0),
                            ..Default::default()
                        },
                        LLMEngineOutput {
                            index: Some(index),
                            text: text.map(str::to_string),
                            tokens,
                            finish_reason: Some(FinishReason::Stop),
                            ..Default::default()
                        },
                    ]),
                });
            let mut stream = Operator::generate(backend.as_ref(), SingleIn::new(request), engine)
                .await
                .unwrap();
            let first = stream.next().await.unwrap().data.unwrap();
            assert_eq!(first.index, Some(0));
            assert_eq!(first.text.as_deref(), Some("Okay"));
            assert_eq!(first.token_ids, vec![101]);
            assert!(first.finish_reason.is_none());

            let trailer = stream.next().await.unwrap();
            if should_fail {
                assert_eq!(
                    trailer.error.expect("missing IDs must be rejected").class(),
                    ErrorClass::BackendProtocol
                );
            } else {
                assert!(trailer.error.is_none());
                let trailer = trailer.data.unwrap();
                assert_eq!(trailer.index, Some(0));
                assert!(trailer.token_ids.is_empty());
                assert!(trailer.text.as_deref().unwrap_or_default().is_empty());
                assert_eq!(trailer.finish_reason, Some(FinishReason::Stop));
            }
            assert!(stream.next().await.is_none());
        }
    }

    #[tokio::test]
    async fn test_user_stop_preserves_overlapping_model_eos() {
        for (kind, system_eos) in [
            ("token", false),
            ("token", true),
            ("hidden_string", true),
            ("visible_string", true),
            ("earlier_string", true),
        ] {
            let stop_string = if kind == "earlier_string" {
                "Okay"
            } else {
                "<|return|>"
            };
            let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
            let backend = Backend::from_tokenizer(Tokenizer::from(tokenizer));
            let request = PreprocessedRequest::builder()
                .model("test-model".to_string())
                .token_ids(vec![])
                .stop_conditions(StopConditions {
                    stop_token_ids: (kind == "token").then_some(vec![104]),
                    stop_token_ids_hidden: system_eos.then_some(vec![104]),
                    stop: (kind != "token").then(|| vec![stop_string.to_string()]),
                    ..Default::default()
                })
                .sampling_options(SamplingOptions {
                    include_stop_str_in_output: Some(kind == "visible_string"),
                    ..Default::default()
                })
                .output_options(OutputOptions {
                    retain_model_stop_token_text: Some(true),
                    ..Default::default()
                })
                .build()
                .unwrap();
            let engine: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
                Arc::new(SyntheticSglangStopEngine {
                    outputs: Some(vec![LLMEngineOutput {
                        token_ids: vec![101, 104],
                        ..Default::default()
                    }]),
                });
            let mut stream = Operator::generate(backend.as_ref(), SingleIn::new(request), engine)
                .await
                .unwrap();
            let output = stream.next().await.unwrap().data.unwrap();
            assert_eq!(
                output.finish_reason,
                Some(if system_eos && kind != "earlier_string" {
                    FinishReason::EoS
                } else {
                    FinishReason::Stop
                })
            );
            assert_eq!(
                output.stop_reason,
                Some(if kind == "token" {
                    StopReason::Int(104)
                } else {
                    StopReason::String(stop_string.to_string())
                })
            );
            assert_eq!(
                output.token_ids,
                if kind == "earlier_string" {
                    vec![101]
                } else {
                    vec![101, 104]
                }
            );
        }
    }

    #[test]
    fn test_no_stop_trim_marker_stops_in_unary_and_chunked_output() {
        let (stop_id, marker) = (104, "<|return|>");
        for kind in ["eos", "user", "string"] {
            for no_stop_trim in [false, true] {
                for streaming in [false, true] {
                    let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
                    let stops = StopConditions {
                        stop_token_ids: (kind == "user").then_some(vec![stop_id]),
                        stop_token_ids_hidden: (kind == "eos").then_some(vec![stop_id]),
                        stop: (kind == "string").then(|| vec![marker.to_string()]),
                        ..Default::default()
                    };
                    // include_stop_str_in_output alone must not expose EOS IDs;
                    // no_stop_trim must retain strings even when it is false.
                    let mut decoder = Decoder::new(
                        dynamo_tokenizers::DecodeStream::new(tokenizer, &[], false),
                        stops,
                        kind != "string",
                        no_stop_trim,
                        false,
                        None,
                        None,
                    );
                    let mut text = if streaming {
                        decoder.process_token_ids(&[101]).unwrap().text.unwrap()
                    } else {
                        String::new()
                    };
                    let ids = if streaming {
                        vec![stop_id, 999]
                    } else {
                        vec![101, stop_id, 999]
                    };
                    let result = decoder.process_token_ids(&ids).unwrap();
                    text.push_str(result.text.as_deref().unwrap_or_default());
                    assert_eq!(
                        text,
                        if no_stop_trim {
                            format!("Okay{marker}")
                        } else {
                            "Okay".to_string()
                        }
                    );
                    match (kind, result.stop_trigger.unwrap()) {
                        ("user", StopTrigger::UserStopTokenDetected(id))
                        | ("eos", StopTrigger::HiddenStopTokenDetected(id)) => {
                            assert_eq!(id, stop_id)
                        }
                        ("string", StopTrigger::VisibleStopSequenceDetected(seq))
                            if no_stop_trim =>
                        {
                            assert_eq!(seq, marker)
                        }
                        ("string", StopTrigger::HiddenStopSequenceDetected(seq))
                            if !no_stop_trim =>
                        {
                            assert_eq!(seq, marker)
                        }
                        other => panic!("unexpected stop: {other:?}"),
                    }
                }
            }
        }
    }

    #[test]
    fn test_retain_model_stop_token_text_keeps_only_the_models_eos_text() {
        let (stop_id, marker) = (104, "<|return|>");
        for kind in ["eos", "user", "both", "string"] {
            for streaming in [false, true] {
                let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
                let stops = StopConditions {
                    stop_token_ids: matches!(kind, "user" | "both").then_some(vec![stop_id]),
                    stop_token_ids_hidden: matches!(kind, "eos" | "both").then_some(vec![stop_id]),
                    stop: (kind == "string").then(|| vec![marker.to_string()]),
                    ..Default::default()
                };
                let mut decoder = Decoder::new(
                    dynamo_tokenizers::DecodeStream::new(tokenizer, &[], false),
                    stops,
                    false,
                    false,
                    true,
                    None,
                    None,
                );
                let mut text = if streaming {
                    decoder.process_token_ids(&[101]).unwrap().text.unwrap()
                } else {
                    String::new()
                };
                let ids = if streaming {
                    vec![stop_id, 999]
                } else {
                    vec![101, stop_id, 999]
                };
                let result = decoder.process_token_ids(&ids).unwrap();
                text.push_str(result.text.as_deref().unwrap_or_default());
                let expected = if matches!(kind, "eos" | "both") {
                    format!("Okay{marker}")
                } else {
                    "Okay".to_string()
                };
                assert_eq!(text, expected, "{kind} streaming={streaming}");
                match (kind, result.stop_trigger.unwrap()) {
                    ("eos", StopTrigger::HiddenStopTokenDetected(id))
                    | ("user" | "both", StopTrigger::UserStopTokenDetected(id)) => {
                        assert_eq!(id, stop_id)
                    }
                    ("string", StopTrigger::HiddenStopSequenceDetected(seq)) => {
                        assert_eq!(seq, marker)
                    }
                    other => panic!("unexpected stop: {other:?}"),
                }
            }
        }
    }

    /// When the tokenizer's decode() returns Err, Decoder::process_token_ids()
    /// should propagate the error. In Backend's response stream, this error
    /// gets caught and converted to FinishReason::Error.
    #[test]
    fn test_decoder_process_token_ids_propagates_decode_error() {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(FailingDecoder);
        let decode_stream = dynamo_tokenizers::DecodeStream::new(tokenizer, &[], false);
        let stop_conditions = StopConditions::default();

        let mut decoder = Decoder::new(
            decode_stream,
            stop_conditions,
            false,
            false,
            false,
            None,
            None,
        );

        let result = decoder.process_token_ids(&[42]);
        assert!(
            result.is_err(),
            "process_token_ids should propagate decode errors"
        );

        let err_msg = result.err().unwrap().to_string();
        assert!(
            err_msg.contains("incomplete utf-8 byte sequence"),
            "error should contain the original decode error message, got: {err_msg}"
        );
    }

    /// Verify that the error message format matches what Backend's response
    /// stream would wrap into FinishReason::Error.
    #[test]
    fn test_decoder_error_message_format_for_finish_reason() {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(FailingDecoder);
        let decode_stream = dynamo_tokenizers::DecodeStream::new(tokenizer, &[], false);
        let stop_conditions = StopConditions::default();

        let mut decoder = Decoder::new(
            decode_stream,
            stop_conditions,
            false,
            false,
            false,
            None,
            None,
        );

        let result = decoder.process_token_ids(&[42]);
        let err = result.err().expect("should be Err");

        // This is what Backend's response stream does:
        let finish_reason = FinishReason::Error(format!("decode error: {err}"));
        match &finish_reason {
            FinishReason::Error(msg) => {
                assert!(
                    msg.starts_with("decode error:"),
                    "FinishReason::Error should have 'decode error:' prefix, got: {msg}"
                );
                assert!(
                    msg.contains("incomplete utf-8 byte sequence"),
                    "FinishReason::Error should contain original error, got: {msg}"
                );
            }
            other => panic!("Expected FinishReason::Error, got: {:?}", other),
        }
    }

    /// A tokenizer whose per-token fragments are chosen so `1` then `2` leaves a partial
    /// hidden-stop-sequence match ("STOP", a strict prefix of the configured stop
    /// sequence "STOPPED") jailed, and `99` fails to decode -- used to exercise
    /// EOF-time flushing and error/EOF interaction at the `Backend` (not just `Decoder`)
    /// level, across multiple choices.
    struct JailingTokenizer;

    impl traits::Encoder for JailingTokenizer {
        fn encode(&self, _input: &str) -> anyhow::Result<dynamo_tokenizers::Encoding> {
            Ok(dynamo_tokenizers::Encoding::Sp(vec![]))
        }
        fn encode_batch(
            &self,
            _inputs: &[&str],
        ) -> anyhow::Result<Vec<dynamo_tokenizers::Encoding>> {
            Ok(vec![])
        }
    }

    impl traits::Decoder for JailingTokenizer {
        // `DecodeStream::step` (the real, pinned `dynamo-tokenizers` implementation) does
        // not call `decode` with a single fresh id at a time: it calls it once with the
        // previously-read slice and once with that slice plus the newest id, then diffs the
        // two to find the newly emitted text. Both calls must therefore accept *any*
        // contextual slice of already-seen ids, not just a single one, so this decodes
        // compositionally (concatenating each id's own fragment) instead of matching whole
        // slices -- except token 99, which fails deliberately wherever it appears, to give
        // tests a controlled decode-error boundary.
        fn decode(
            &self,
            token_ids: &[TokenIdType],
            _skip_special_tokens: bool,
        ) -> anyhow::Result<traits::DecodeResult> {
            if token_ids.contains(&99) {
                anyhow::bail!("simulated decode failure");
            }
            let mut text = String::new();
            for &id in token_ids {
                match id {
                    1 => text.push_str("abc"),
                    2 => text.push_str("STOP"),
                    other => anyhow::bail!("unexpected token id: {other}"),
                }
            }
            Ok(traits::DecodeResult::Complete(text))
        }
    }

    impl traits::Tokenizer for JailingTokenizer {}

    #[test]
    fn test_inline_reasoning_stop_exemption() {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
        let stops = StopConditions {
            stop: Some(vec!["</block>".to_string()]),
            stop_exempt_until: Some("<|close|>think".to_string()),
            ..Default::default()
        };
        let mut decoder = Decoder::new(
            dynamo_tokenizers::DecodeStream::new(tokenizer, &[], false),
            stops,
            false,
            false,
            false,
            None,
            None,
        );
        let step = decoder
            .process_decoded_text(Some("Now reply with exactly <block>no</block>".to_string()))
            .unwrap();
        assert!(step.stop_trigger.is_none());
        assert_eq!(
            step.released_text.as_deref(),
            Some("Now reply with exactly <block>no</block>")
        );
        let step = decoder
            .process_decoded_text(Some("<|close|>think<|sep|>".to_string()))
            .unwrap();
        assert!(step.stop_trigger.is_none());
        // A stop string in the content channel now terminates as usual.
        let step = decoder
            .process_decoded_text(Some("answer </block> tail".to_string()))
            .unwrap();
        assert!(matches!(
            step.stop_trigger,
            Some(StopTrigger::HiddenStopSequenceDetected(_))
        ));
    }

    /// Fallback: when no think channel was opened, the content opener ends the exemption.
    #[test]
    fn test_inline_reasoning_content_opener_ends_exemption() {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
        let stops = StopConditions {
            stop: Some(vec!["</block>".to_string()]),
            stop_exempt_until: Some("<|close|>think".to_string()),
            ..Default::default()
        };
        let mut decoder = Decoder::new(
            dynamo_tokenizers::DecodeStream::new(tokenizer, &[], false),
            stops,
            false,
            false,
            false,
            None,
            None,
        );
        let step = decoder
            .process_decoded_text(Some("<|open|>response<|sep|>hi".to_string()))
            .unwrap();
        assert!(step.stop_trigger.is_none());
        let step = decoder
            .process_decoded_text(Some("hi </block> tail".to_string()))
            .unwrap();
        assert!(matches!(
            step.stop_trigger,
            Some(StopTrigger::HiddenStopSequenceDetected(_))
        ));
    }

    /// Builds a migration retry decoder from the last checkpoint of `attempt`.
    fn migrate(attempt: &Decoder, stops: StopConditions) -> Decoder {
        let checkpoint = attempt
            .checkpoint()
            .expect("exemption state must be captured even with no jailed text");
        let tokenizer = Tokenizer::from(Arc::new(CandidateDecoder) as Arc<dyn traits::Tokenizer>);
        let params = DecoderParams {
            prompt_token_ids: Arc::new(vec![]),
            bare_json_installed: false,
            require_reasoning: true,
            stop_conditions: stops,
            skip_special_tokens: false,
            include_stop_str_in_output: false,
            no_stop_trim: false,
            retain_model_stop_token_text: false,
            tracker: None,
            n: 1,
            jail_seed: Some(checkpoint),
            migration_possible: true,
            nvtx_key: None,
        };
        Decoder::new_with_checkpoint(tokenizer, &params).expect("checkpoint restores")
    }

    struct OneShotWorkerIdEngine;

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for OneShotWorkerIdEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            let chunks = vec![
                Annotated::from_data(LLMEngineOutput {
                    token_ids: vec![1],
                    index: Some(0),
                    ..Default::default()
                }),
                Annotated::from_data(LLMEngineOutput {
                    token_ids: vec![2],
                    index: Some(0),
                    routing_data: Some(Box::new(
                        dynamo_frontend_protocols::worker::timing::RoutingData {
                            worker_id: Some(
                                dynamo_frontend_protocols::worker::timing::WorkerIdInfo {
                                    decode_worker_id: Some(2),
                                    prefill_worker_id: None,
                                    prefill_dp_rank: None,
                                    decode_dp_rank: None,
                                },
                            ),
                            ..Default::default()
                        },
                    )),
                    ..Default::default()
                }),
            ];
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter(chunks)),
                request.context(),
            ))
        }
    }

    #[tokio::test]
    async fn test_marker_suppression_resolves_once_on_first_chunk() {
        use dynamo_model_card::local_model::runtime_config::{
            ModelRuntimeConfig, TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY,
        };

        let mut immediate_cfg = ModelRuntimeConfig::default();
        immediate_cfg
            .set_engine_specific(
                TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY,
                false,
            )
            .unwrap();
        let mut gated_cfg = ModelRuntimeConfig::default();
        gated_cfg
            .set_engine_specific(
                TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY,
                true,
            )
            .unwrap();
        let configs = HashMap::from([(2u64, gated_cfg)]);
        let (_tx, watch) = tokio::sync::watch::channel(configs);

        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(JailingTokenizer);
        let backend = Backend::from_tokenizer_with_worker_configs(
            Tokenizer::from(tokenizer),
            immediate_cfg,
            Some(watch),
        );
        let request = PreprocessedRequest::builder()
            .model("test-model".to_string())
            .token_ids(vec![])
            .stop_conditions(StopConditions {
                stop: Some(vec!["STOP".to_string()]),
                stop_exempt_until: Some("<|close|>think".to_string()),
                ..Default::default()
            })
            .sampling_options(SamplingOptions {
                guided_decoding: Some(dynamo_frontend_protocols::worker::GuidedDecodingOptions {
                    json: Some(serde_json::json!({})),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .output_options(OutputOptions::default())
            .require_reasoning(true)
            .build()
            .expect("valid preprocessed request");
        let engine: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
            Arc::new(OneShotWorkerIdEngine);

        let stream = Operator::generate(backend.as_ref(), SingleIn::new(request), engine)
            .await
            .expect("backend generation succeeds");
        let outputs: Vec<_> = stream.collect().await;

        assert!(
            outputs.iter().any(|o| {
                o.data
                    .as_ref()
                    .is_some_and(|d| d.finish_reason == Some(FinishReason::Stop))
            }),
            "the static-card decision on the first chunk must stand even though a later chunk names a gated worker: {outputs:?}"
        );
    }

    #[test]
    fn test_migration_restores_reasoning_exemption() {
        let stops = StopConditions {
            stop: Some(vec!["</block>".to_string()]),
            stop_exempt_until: Some("<|close|>think".to_string()),
            ..Default::default()
        };
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
        let mut attempt = Decoder::new(
            dynamo_tokenizers::DecodeStream::new(tokenizer, &[], false),
            stops.clone(),
            false,
            false,
            false,
            None,
            None,
        );
        attempt
            .process_decoded_text(Some(
                "reasoning quotes </block> and ends <|close|>th".to_string(),
            ))
            .unwrap();
        let mut retry = migrate(&attempt, stops);
        // The closer split across the boundary completes from the restored tail.
        let step = retry
            .process_decoded_text(Some("ink<|sep|>".to_string()))
            .unwrap();
        assert!(step.stop_trigger.is_none());
        // The exemption then ends: stop strings in the answer channel match as usual.
        let step = retry
            .process_decoded_text(Some("answer </block> tail".to_string()))
            .unwrap();
        assert!(matches!(
            step.stop_trigger,
            Some(StopTrigger::HiddenStopSequenceDetected(_))
        ));
    }

    #[test]
    fn test_migration_after_reasoning_closer_stops_exempting() {
        let stops = StopConditions {
            stop: Some(vec!["</block>".to_string()]),
            stop_exempt_until: Some("<|close|>think".to_string()),
            ..Default::default()
        };
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
        let mut attempt = Decoder::new(
            dynamo_tokenizers::DecodeStream::new(tokenizer, &[], false),
            stops.clone(),
            false,
            false,
            false,
            None,
            None,
        );
        attempt
            .process_decoded_text(Some("reasoning quotes </block>".to_string()))
            .unwrap();
        attempt
            .process_decoded_text(Some("<|close|>think<|sep|>".to_string()))
            .unwrap();
        let mut retry = migrate(&attempt, stops);
        let step = retry
            .process_decoded_text(Some("answer </block> tail".to_string()))
            .unwrap();
        assert!(matches!(
            step.stop_trigger,
            Some(StopTrigger::HiddenStopSequenceDetected(_))
        ));
    }

    #[test]
    fn test_exemption_resolved_from_selected_decode_worker() {
        use dynamo_model_card::local_model::runtime_config::{
            ModelRuntimeConfig, TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY,
        };

        let mut immediate_cfg = ModelRuntimeConfig::default();
        immediate_cfg
            .set_engine_specific(
                TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY,
                false,
            )
            .unwrap();
        let mut gated_cfg = ModelRuntimeConfig::default();
        gated_cfg
            .set_engine_specific(
                TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY,
                true,
            )
            .unwrap();

        // Representative card advertises immediate JSON; worker 1 is immediate,
        // worker 2 is gated.
        let configs = HashMap::from([(1u64, immediate_cfg.clone()), (2u64, gated_cfg.clone())]);
        let (_tx, watch) = tokio::sync::watch::channel(configs);

        for (label, tracker_id, routing_id, expect_exempt) in [
            (
                "tracker worker is gated, card is immediate",
                Some(2u64),
                None,
                true,
            ),
            ("tracker worker is immediate", Some(1u64), None, false),
            (
                "unknown tracker worker falls back to card",
                Some(99u64),
                None,
                false,
            ),
            (
                "split topology: routing_data worker is gated",
                None,
                Some(2u64),
                true,
            ),
            (
                "split topology: routing_data worker is immediate",
                None,
                Some(1u64),
                false,
            ),
            ("no worker known anywhere", None, None, false),
        ] {
            assert_eq!(
                !exemption_suppressed_by_grammar(
                    Some(&watch),
                    &immediate_cfg,
                    [tracker_id, routing_id],
                    true,
                ),
                expect_exempt,
                "{label}"
            );
        }
    }

    #[test]
    fn test_short_closer_resolved_in_later_fragment_does_not_underflow() {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
        let mut decoder = Decoder::new(
            dynamo_tokenizers::DecodeStream::new(tokenizer, &[], false),
            StopConditions {
                stop: Some(vec!["</block>".to_string()]),
                stop_exempt_until: Some("<|close|>think".to_string()),
                ..Default::default()
            },
            false,
            false,
            false,
            None,
            None,
        );

        let mut released = String::new();
        for fragment in [
            "<|close|>think",
            "\n",
            "<|open|>",
            "response<|sep|>answer ",
            "</block> tail",
        ] {
            let step = decoder
                .process_decoded_text(Some(fragment.to_string()))
                .unwrap();
            if let Some(text) = step.released_text {
                released.push_str(&text);
            }
            if fragment == "</block> tail" {
                assert!(step.stop_trigger.is_some(), "stop fires in answer");
            } else {
                assert!(step.stop_trigger.is_none(), "no early stop on {fragment}");
            }
        }
        assert_eq!(released, "<|close|>think\n<|open|>response<|sep|>answer ");
    }

    #[test]
    fn test_answer_suffix_in_transition_fragment_is_stop_filtered() {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
        let mut decoder = Decoder::new(
            dynamo_tokenizers::DecodeStream::new(tokenizer.clone(), &[], false),
            StopConditions {
                stop: Some(vec!["hi".to_string()]),
                stop_exempt_until: Some("<|close|>think".to_string()),
                ..Default::default()
            },
            false,
            false,
            false,
            None,
            None,
        );
        let step = decoder
            .process_decoded_text(Some("<|open|>response<|sep|>hi there".to_string()))
            .unwrap();
        assert!(matches!(
            step.stop_trigger,
            Some(StopTrigger::HiddenStopSequenceDetected(_))
        ));
        assert_eq!(
            step.released_text.as_deref(),
            Some("<|open|>response<|sep|>"),
            "the channel header must survive for the parser"
        );

        let mut decoder = Decoder::new(
            dynamo_tokenizers::DecodeStream::new(tokenizer, &[], false),
            StopConditions {
                stop: Some(vec!["hi".to_string()]),
                stop_exempt_until: Some("<|close|>think".to_string()),
                ..Default::default()
            },
            false,
            false,
            false,
            None,
            None,
        );
        decoder
            .process_decoded_text(Some("reasoning done ".to_string()))
            .unwrap();
        let step = decoder
            .process_decoded_text(Some("<|close|>think<|sep|> answer hi there".to_string()))
            .unwrap();
        assert!(matches!(
            step.stop_trigger,
            Some(StopTrigger::HiddenStopSequenceDetected(_))
        ));
        assert_eq!(
            step.released_text.as_deref(),
            Some("<|close|>think<|sep|> answer "),
            "the earlier reasoning chunk was already released verbatim"
        );
    }

    #[test]
    fn test_channel_separator_stays_in_header_for_parser() {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
        let new_decoder = |stops: Vec<String>| {
            Decoder::new(
                dynamo_tokenizers::DecodeStream::new(tokenizer.clone(), &[], false),
                StopConditions {
                    stop: Some(stops),
                    stop_exempt_until: Some("<|close|>think".to_string()),
                    ..Default::default()
                },
                false,
                false,
                false,
                None,
                None,
            )
        };

        let mut decoder = new_decoder(vec!["sep".to_string()]);
        let step = decoder
            .process_decoded_text(Some("<|open|>response<|sep|>hi".to_string()))
            .unwrap();
        assert!(step.stop_trigger.is_none());
        assert_eq!(
            step.released_text.as_deref(),
            Some("<|open|>response<|sep|>hi")
        );
        let step = decoder
            .process_decoded_text(Some(" sep".to_string()))
            .unwrap();
        assert!(step.stop_trigger.is_some());
    }

    #[test]
    fn test_spaced_channel_headers_end_reasoning_exemption() {
        let stops = || StopConditions {
            stop: Some(vec!["</block>".to_string()]),
            stop_exempt_until: Some("<|close|>think".to_string()),
            ..Default::default()
        };
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);

        let mut decoder = Decoder::new(
            dynamo_tokenizers::DecodeStream::new(tokenizer.clone(), &[], false),
            stops(),
            false,
            false,
            false,
            None,
            None,
        );
        let step = decoder
            .process_decoded_text(Some("reasoning </block> done <|close|> th".to_string()))
            .unwrap();
        assert!(step.stop_trigger.is_none());
        let step = decoder
            .process_decoded_text(Some("ink <|sep|>".to_string()))
            .unwrap();
        assert!(step.stop_trigger.is_none());
        let step = decoder
            .process_decoded_text(Some("answer </block> tail".to_string()))
            .unwrap();
        assert!(matches!(
            step.stop_trigger,
            Some(StopTrigger::HiddenStopSequenceDetected(_))
        ));

        let mut decoder = Decoder::new(
            dynamo_tokenizers::DecodeStream::new(tokenizer, &[], false),
            stops(),
            false,
            false,
            false,
            None,
            None,
        );
        let step = decoder
            .process_decoded_text(Some("<|open|> resp".to_string()))
            .unwrap();
        assert!(step.stop_trigger.is_none());
        let step = decoder
            .process_decoded_text(Some("onse <|sep|>".to_string()))
            .unwrap();
        assert!(step.stop_trigger.is_none());
        let step = decoder
            .process_decoded_text(Some("hi </block> tail".to_string()))
            .unwrap();
        assert!(matches!(
            step.stop_trigger,
            Some(StopTrigger::HiddenStopSequenceDetected(_))
        ));
    }

    #[test]
    fn test_min_tokens_still_tracks_reasoning_exit() {
        let stops = StopConditions {
            stop: Some(vec!["</block>".to_string()]),
            stop_exempt_until: Some("<|close|>think".to_string()),
            min_tokens: Some(1),
            ..Default::default()
        };
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(FragmentDecoder);
        let mut decoder = Decoder::new(
            dynamo_tokenizers::DecodeStream::new(tokenizer, &[], false),
            stops,
            false,
            false,
            false,
            None,
            None,
        );
        // Token 4 is the closer, decoded while below the min_tokens threshold.
        let step = decoder.step(4).unwrap();
        assert!(step.stop_trigger.is_none());
        // Past the threshold, the stop string in the answer channel triggers.
        let step = decoder.step(3).unwrap();
        assert!(matches!(
            step.stop_trigger,
            Some(StopTrigger::HiddenStopSequenceDetected(_))
        ));
    }

    #[test]
    fn test_quoted_closer_example_exits_exemption_early() {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
        let mut decoder = Decoder::new(
            dynamo_tokenizers::DecodeStream::new(tokenizer, &[], false),
            StopConditions {
                stop: Some(vec!["</block>".to_string()]),
                stop_exempt_until: Some("<|close|>think".to_string()),
                ..Default::default()
            },
            false,
            false,
            false,
            None,
            None,
        );
        decoder
            .process_decoded_text(Some("the format is ".to_string()))
            .unwrap();
        let step = decoder
            .process_decoded_text(Some("\"<|close|>think<|sep|>\"".to_string()))
            .unwrap();
        assert!(step.stop_trigger.is_none());
        let step = decoder
            .process_decoded_text(Some(" and then </block> appears".to_string()))
            .unwrap();
        assert!(
            step.stop_trigger.is_some(),
            "stop fires in reasoning after a quoted closer example (known parser divergence)"
        );
    }

    #[test]
    fn test_checkpoint_omits_phase_when_exemption_inactive() {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(JailingTokenizer);
        let mut decoder = Decoder::new(
            dynamo_tokenizers::DecodeStream::new(tokenizer, &[], false),
            StopConditions {
                stop: Some(vec!["STOP".to_string()]),
                ..Default::default()
            },
            false,
            false,
            false,
            None,
            None,
        );
        decoder
            .process_decoded_text(Some("abcST".to_string()))
            .unwrap();
        let checkpoint = decoder
            .checkpoint()
            .expect("jailed text requires a checkpoint");
        let (_, _, phase, _) = checkpoint.into_parts();
        assert_eq!(
            phase, None,
            "an inactive exemption carries a derivable phase"
        );
    }

    #[test]
    fn test_none_decoded_text_leaves_pending_header_untouched() {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
        let mut decoder = Decoder::new(
            dynamo_tokenizers::DecodeStream::new(tokenizer, &[], false),
            StopConditions {
                stop: Some(vec!["</block>".to_string()]),
                stop_exempt_until: Some("<|close|>think".to_string()),
                ..Default::default()
            },
            false,
            false,
            false,
            None,
            None,
        );
        for _ in 0..2 {
            let step = decoder.process_decoded_text(None).unwrap();
            assert!(step.stop_trigger.is_none());
            assert_eq!(step.released_text, None);
        }
        decoder
            .process_decoded_text(Some("reasoning ".to_string()))
            .unwrap();
        for _ in 0..2 {
            let step = decoder.process_decoded_text(None).unwrap();
            assert!(step.stop_trigger.is_none());
            assert_eq!(step.released_text, None);
        }
        let step = decoder
            .process_decoded_text(Some("<|close|>th".to_string()))
            .unwrap();
        assert!(step.stop_trigger.is_none());
        let step = decoder.process_decoded_text(None).unwrap();
        assert!(step.stop_trigger.is_none());
        let step = decoder
            .process_decoded_text(Some("ink<|sep|>answer </block> tail".to_string()))
            .unwrap();
        assert!(matches!(
            step.stop_trigger,
            Some(StopTrigger::HiddenStopSequenceDetected(_))
        ));
    }

    #[test]
    fn test_header_whitespace_tolerance_bound() {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
        let mut decoder = Decoder::new(
            dynamo_tokenizers::DecodeStream::new(tokenizer, &[], false),
            StopConditions {
                stop: Some(vec!["</block>".to_string()]),
                stop_exempt_until: Some("<|close|>think".to_string()),
                ..Default::default()
            },
            false,
            false,
            false,
            None,
            None,
        );
        let header = format!(
            "<|close|>{}think{}<|sep|>answer </block>",
            " ".repeat(MAX_CHANNEL_HEADER_WHITESPACE),
            " ".repeat(MAX_CHANNEL_HEADER_WHITESPACE)
        );
        let step = decoder.process_decoded_text(Some(header)).unwrap();
        assert!(matches!(
            step.stop_trigger,
            Some(StopTrigger::HiddenStopSequenceDetected(_))
        ));
    }

    #[test]
    fn test_exemption_exit_is_lossless_for_all_fragment_splits() {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
        let samples = [
            "<|close|>think<|sep|>answer </block> tail",
            "<|close|>think\n<|open|>response<|sep|>answer </block> tail",
            "<|close|>think answer </block> tail",
            "<|close|> think <|sep|>answer </block>",
            "<|close|>think<|open|>response<|sep|>ok</block>",
            "<|close|>think\n中文答案 </block>",
        ];
        let stops_configs = [
            vec!["</block>".to_string()],
            vec!["sep".to_string()],
            vec![" answer".to_string()],
        ];
        for sample in samples {
            let bounds: Vec<usize> = std::iter::once(0)
                .chain(sample.char_indices().map(|(i, _)| i))
                .chain(std::iter::once(sample.len()))
                .collect();
            for stops in &stops_configs {
                let run = |parts: &[&str]| -> (String, bool) {
                    let mut decoder = Decoder::new(
                        dynamo_tokenizers::DecodeStream::new(tokenizer.clone(), &[], false),
                        StopConditions {
                            stop: Some(stops.clone()),
                            stop_exempt_until: Some("<|close|>think".to_string()),
                            ..Default::default()
                        },
                        false,
                        false,
                        false,
                        None,
                        None,
                    );
                    let mut released = String::new();
                    let mut stopped = false;
                    for part in parts {
                        let step = decoder
                            .process_decoded_text(Some((*part).to_string()))
                            .unwrap();
                        if let Some(t) = &step.released_text {
                            released.push_str(t);
                        }
                        if step.stop_trigger.is_some() {
                            stopped = true;
                            break;
                        }
                    }
                    (released, stopped)
                };
                let (expected, expected_stopped) = run(&[sample]);
                for &i in &bounds {
                    for &j in &bounds {
                        if i > j {
                            continue;
                        }
                        let parts = [&sample[..i], &sample[i..j], &sample[j..]];
                        let (released, stopped) = run(&parts);
                        assert!(
                            sample.starts_with(&released),
                            "corrupted stream for {sample:?} parts {parts:?} stops {stops:?}: {released:?}"
                        );
                        assert_eq!(
                            stopped, expected_stopped,
                            "stop visibility changed by chunking for {sample:?} parts {parts:?} stops {stops:?}"
                        );
                        assert_eq!(
                            released, expected,
                            "chunking changed output for {sample:?} parts {parts:?} stops {stops:?}\n got: {released:?}\nwant: {expected:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_stop_string_unaffected_without_reasoning_exemption() {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
        let stops = StopConditions {
            stop: Some(vec!["</block>".to_string()]),
            ..Default::default()
        };
        let mut decoder = Decoder::new(
            dynamo_tokenizers::DecodeStream::new(tokenizer, &[], false),
            stops,
            false,
            false,
            false,
            None,
            None,
        );
        let step = decoder
            .process_decoded_text(Some("echo </block> here".to_string()))
            .unwrap();
        assert!(matches!(
            step.stop_trigger,
            Some(StopTrigger::HiddenStopSequenceDetected(_))
        ));
    }

    fn jailing_request(n: u8) -> PreprocessedRequest {
        PreprocessedRequest::builder()
            .model("test-model".to_string())
            .token_ids(vec![])
            .stop_conditions(StopConditions {
                stop: Some(vec!["STOPPED".to_string()]),
                ..Default::default()
            })
            .sampling_options(SamplingOptions {
                n: Some(n),
                ..Default::default()
            })
            .output_options(OutputOptions::default())
            .build()
            .expect("valid preprocessed request")
    }

    struct ScriptedChoicesEngine {
        chunks: std::sync::Mutex<Vec<Annotated<LLMEngineOutput>>>,
        yielded: Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for ScriptedChoicesEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            let chunks = std::mem::take(&mut *self.chunks.lock().unwrap());
            let yielded = self.yielded.clone();
            let chunks = futures::stream::iter(chunks).inspect(move |_| {
                yielded.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            });
            Ok(ResponseStream::new(Box::pin(chunks), request.context()))
        }
    }

    /// Runs `n=2` with a stop string. Token 2 matches it.
    /// Returns (engine told to stop, chunks read from the engine, chunks sent on).
    async fn run_scripted(chunks: Vec<Annotated<LLMEngineOutput>>) -> (bool, usize, usize) {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(JailingTokenizer);
        let backend = Backend::from_tokenizer(Tokenizer::from(tokenizer));
        let mut request = jailing_request(2);
        request.stop_conditions.stop = Some(vec!["STOP".to_string()]);
        let yielded = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let engine: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
            Arc::new(ScriptedChoicesEngine {
                chunks: std::sync::Mutex::new(chunks),
                yielded: yielded.clone(),
            });
        let stream = Operator::generate(backend.as_ref(), SingleIn::new(request), engine)
            .await
            .expect("backend generation succeeds");
        let context = stream.context();
        let outputs: Vec<_> = stream.collect().await;
        (
            context.is_stopped(),
            yielded.load(std::sync::atomic::Ordering::SeqCst),
            outputs.len(),
        )
    }

    fn scripted(
        token: u32,
        index: u32,
        finish: Option<FinishReason>,
    ) -> Annotated<LLMEngineOutput> {
        Annotated::from_data(LLMEngineOutput {
            token_ids: vec![token],
            finish_reason: finish,
            index: Some(index),
            ..Default::default()
        })
    }

    fn decoded_text_finish(index: u32) -> Annotated<LLMEngineOutput> {
        Annotated::from_data(LLMEngineOutput {
            text: Some("done".into()),
            finish_reason: Some(FinishReason::Stop),
            index: Some(index),
            ..Default::default()
        })
    }

    #[rstest::rstest]
    #[case::engine_finish_then_local_stop(vec![
        scripted(1, 0, Some(FinishReason::Stop)),
        scripted(2, 1, None),
    ])]
    #[case::local_stop_then_engine_finish(vec![
        scripted(2, 1, None),
        scripted(1, 0, Some(FinishReason::Stop)),
    ])]
    #[case::every_choice_stops_locally(vec![scripted(2, 0, None), scripted(2, 1, None)])]
    #[case::local_stop_then_decoded_text_finish(vec![
        scripted(2, 1, None),
        decoded_text_finish(0),
    ])]
    #[tokio::test]
    async fn backend_stops_engine_once_every_choice_has_finished(
        #[case] finishes: Vec<Annotated<LLMEngineOutput>>,
    ) {
        let mut chunks = finishes;
        chunks.extend((0..50).map(|_| scripted(1, 1, None)));
        assert_eq!(run_scripted(chunks).await, (true, 2, 2));
    }

    #[rstest::rstest]
    #[case::token_ids(scripted(1, 0, Some(FinishReason::Stop)))]
    #[case::decoded_text(decoded_text_finish(0))]
    #[tokio::test]
    async fn backend_leaves_engine_alone_when_it_finishes_every_choice(
        #[case] first_finish: Annotated<LLMEngineOutput>,
    ) {
        let chunks = vec![first_finish, scripted(1, 1, Some(FinishReason::Stop))];
        assert_eq!(run_scripted(chunks).await, (false, 2, 2));
    }

    /// A finish for choice 2, which `n=2` never requested, is not counted, so
    /// choice 1 keeps streaming until it stops too.
    #[rstest::rstest]
    #[case::after_a_local_stop(vec![scripted(2, 0, None), decoded_text_finish(2)])]
    #[case::before_a_local_stop(vec![decoded_text_finish(2), scripted(2, 0, None)])]
    #[tokio::test]
    async fn backend_ignores_finish_for_unrequested_choice(
        #[case] first: Vec<Annotated<LLMEngineOutput>>,
    ) {
        let mut chunks = first;
        chunks.extend((0..3).map(|_| scripted(1, 1, None)));
        chunks.push(scripted(2, 1, None));
        chunks.extend((0..50).map(|_| scripted(1, 1, None)));
        assert_eq!(run_scripted(chunks).await, (true, 6, 6));
    }

    /// Wraps an inner stream and flips a shared flag if it is ever polled again after
    /// already returning `None` once -- used to verify the backend's `stream_ended` guard
    /// actually prevents re-polling `stream`, which most `Stream` impls do not guarantee
    /// is safe. Another flag records when the stream is dropped.
    struct EndGuardStream {
        inner: std::pin::Pin<Box<dyn futures::Stream<Item = Annotated<LLMEngineOutput>> + Send>>,
        ended: bool,
        overpolled: Arc<std::sync::atomic::AtomicBool>,
        dropped: Arc<std::sync::atomic::AtomicBool>,
    }

    impl futures::Stream for EndGuardStream {
        type Item = Annotated<LLMEngineOutput>;

        fn poll_next(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Self::Item>> {
            if self.ended {
                self.overpolled
                    .store(true, std::sync::atomic::Ordering::SeqCst);
            }
            let poll = self.inner.as_mut().poll_next(cx);
            if matches!(poll, std::task::Poll::Ready(None)) {
                self.ended = true;
            }
            poll
        }
    }

    impl Drop for EndGuardStream {
        fn drop(&mut self) {
            self.dropped
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Sends `chunks`, then ends, through an [`EndGuardStream`]. With `pending`, the stream
    /// returns `Pending` once before each chunk.
    #[derive(Default)]
    struct GuardedEngine {
        chunks: Vec<Annotated<LLMEngineOutput>>,
        pending: bool,
        overpolled: Arc<std::sync::atomic::AtomicBool>,
        dropped: Arc<std::sync::atomic::AtomicBool>,
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for GuardedEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            let chunks = futures::stream::iter(self.chunks.clone());
            let inner: std::pin::Pin<Box<dyn futures::Stream<Item = _> + Send>> = if self.pending {
                Box::pin(chunks.then(|chunk| async move {
                    tokio::task::yield_now().await;
                    chunk
                }))
            } else {
                Box::pin(chunks)
            };
            let guarded = EndGuardStream {
                inner,
                ended: false,
                overpolled: self.overpolled.clone(),
                dropped: self.dropped.clone(),
            };
            Ok(ResponseStream::new(Box::pin(guarded), request.context()))
        }
    }

    /// Backend's response to `request`, from `engine`.
    async fn guarded_response(
        request: PreprocessedRequest,
        engine: GuardedEngine,
    ) -> ManyOut<Annotated<BackendOutput>> {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(JailingTokenizer);
        let backend = Backend::from_tokenizer(Tokenizer::from(tokenizer));
        let engine: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
            Arc::new(engine);
        Operator::generate(backend.as_ref(), SingleIn::new(request), engine)
            .await
            .expect("backend generation succeeds")
    }

    /// Both choices withhold "STOP" as a never-completed partial match against "STOPPED",
    /// then the stream ends with no `finish_reason` ever sent for either -- a "bare EOF", as
    /// from an engine that simply drops the connection.
    fn bare_eof_multi_choice_chunks() -> Vec<Annotated<LLMEngineOutput>> {
        [(1, 0), (2, 0), (1, 1), (2, 1)]
            .into_iter()
            .map(|(token, index)| {
                Annotated::from_data(LLMEngineOutput {
                    token_ids: vec![token],
                    index: Some(index),
                    ..Default::default()
                })
            })
            .collect()
    }

    #[tokio::test]
    async fn backend_flushes_multiple_jailed_choices_on_bare_eof_without_repolling() {
        let overpolled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stream = guarded_response(
            jailing_request(2),
            GuardedEngine {
                chunks: bare_eof_multi_choice_chunks(),
                overpolled: overpolled.clone(),
                ..Default::default()
            },
        )
        .await;
        let outputs: Vec<_> = stream.collect().await;

        // 2 normal chunks per choice (releasing "abc", withholding "STOP") + one
        // synthetic EOF-flush chunk per choice releasing the withheld "STOP".
        assert_eq!(outputs.len(), 6, "unexpected output count: {outputs:?}");

        let mut flushed_by_index = std::collections::HashMap::new();
        for output in &outputs {
            let data = output.data.as_ref().expect("every chunk carries data");
            if data.finish_reason.is_some() {
                flushed_by_index.insert(data.index, data.text.clone());
            }
        }
        assert_eq!(
            flushed_by_index.get(&Some(0)).cloned().flatten().as_deref(),
            Some("STOP"),
            "choice 0's withheld text must be flushed on bare EOF"
        );
        assert_eq!(
            flushed_by_index.get(&Some(1)).cloned().flatten().as_deref(),
            Some("STOP"),
            "choice 1's withheld text must be flushed on bare EOF"
        );

        assert!(
            !overpolled.load(std::sync::atomic::Ordering::SeqCst),
            "backend must not poll the underlying stream again after it yields None"
        );
    }

    /// Backend's response, from an engine that sends `chunks` for `request`, and the flag that
    /// says the engine's stream was dropped.
    async fn drop_flag_response(
        request: PreprocessedRequest,
        chunks: Vec<Annotated<LLMEngineOutput>>,
    ) -> (
        ManyOut<Annotated<BackendOutput>>,
        Arc<std::sync::atomic::AtomicBool>,
    ) {
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let engine = GuardedEngine {
            chunks,
            dropped: dropped.clone(),
            ..Default::default()
        };
        (guarded_response(request, engine).await, dropped)
    }

    /// Backend lets go of the engine's stream when its own stream ends, not when its caller
    /// drops it, and it stays ended. A caller may hold an ended stream for a while (an HTTP
    /// response still being written); the stages below must see their stream end at once.
    #[tokio::test]
    async fn backend_drops_the_engine_stream_when_its_stream_ends() {
        let chunk = |token| {
            Annotated::from_data(LLMEngineOutput {
                token_ids: vec![token],
                index: Some(0),
                ..Default::default()
            })
        };

        // The engine's stream ends on its own.
        let (mut stream, dropped) = drop_flag_response(jailing_request(1), vec![chunk(1)]).await;
        let first = stream.next().await.expect("one chunk");
        assert_eq!(
            first.data.and_then(|data| data.text).as_deref(),
            Some("abc")
        );
        assert!(!dropped.load(std::sync::atomic::Ordering::SeqCst));
        assert!(stream.next().await.is_none());
        assert!(
            dropped.load(std::sync::atomic::Ordering::SeqCst),
            "the engine's stream must be dropped when Backend's stream ends"
        );
        assert!(stream.next().await.is_none(), "an ended stream stays ended");

        // Backend stops it: a local stop string ends the stream before the engine's ends.
        let mut request = jailing_request(1);
        request.stop_conditions.stop = Some(vec!["abc".to_string()]);
        let (mut stream, dropped) = drop_flag_response(request, vec![chunk(1), chunk(1)]).await;
        let first = stream.next().await.expect("the stopping chunk");
        assert!(first.data.is_some_and(|data| data.finish_reason.is_some()));
        assert!(!dropped.load(std::sync::atomic::Ordering::SeqCst));
        assert!(stream.next().await.is_none());
        assert!(
            dropped.load(std::sync::atomic::Ordering::SeqCst),
            "the engine's stream must be dropped when a local stop ends Backend's stream"
        );
        assert!(stream.next().await.is_none(), "an ended stream stays ended");
    }

    /// An engine stream that returns `Pending` before each chunk gives the same output as one
    /// that is always ready.
    #[tokio::test]
    async fn backend_output_is_the_same_when_the_engine_is_pending_between_chunks() {
        async fn outputs(
            pending: bool,
        ) -> Vec<(Option<u32>, Option<String>, Option<FinishReason>)> {
            let engine = GuardedEngine {
                chunks: bare_eof_multi_choice_chunks(),
                pending,
                ..Default::default()
            };
            guarded_response(jailing_request(2), engine)
                .await
                .map(|output| {
                    let data = output.data.expect("every chunk carries data");
                    (data.index, data.text, data.finish_reason)
                })
                .collect()
                .await
        }

        // The bare-EOF flush walks the per-choice decoder map, whose order is random, so
        // compare its chunks by choice index. The four streamed chunks keep their order.
        let sorted_flush = |mut outputs: Vec<_>| {
            outputs[4..].sort_by_key(|(index, _, _)| *index);
            outputs
        };
        let ready = outputs(false).await;
        assert_eq!(ready.len(), 6, "{ready:?}");
        assert_eq!(sorted_flush(outputs(true).await), sorted_flush(ready));
    }

    struct ErrorThenBareEofEngine;

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for ErrorThenBareEofEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            // Choice 0 withholds "STOP" (same as choice 1) and *then* hits a decode
            // error -- so it still has jailed text outstanding at the moment it
            // terminates via the error path rather than a real stop. Choice 1 withholds
            // "STOP" too but never gets a `finish_reason` -- the stream just ends (bare
            // EOF). Without excluding already-finished choices from the EOF flush, choice
            // 0's leftover jailed text would be flushed into a second, spurious `Stop`
            // chunk after its error.
            let chunks = vec![
                Annotated::from_data(LLMEngineOutput {
                    token_ids: vec![1],
                    index: Some(0),
                    ..Default::default()
                }),
                Annotated::from_data(LLMEngineOutput {
                    token_ids: vec![2],
                    index: Some(0),
                    ..Default::default()
                }),
                Annotated::from_data(LLMEngineOutput {
                    token_ids: vec![99],
                    index: Some(0),
                    ..Default::default()
                }),
                Annotated::from_data(LLMEngineOutput {
                    token_ids: vec![1],
                    index: Some(1),
                    ..Default::default()
                }),
                Annotated::from_data(LLMEngineOutput {
                    token_ids: vec![2],
                    index: Some(1),
                    ..Default::default()
                }),
            ];
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter(chunks)),
                request.context(),
            ))
        }
    }

    /// A choice that already ended in a decode error must not be given a second,
    /// synthetic `Stop` chunk by the bare-EOF flush loop -- that would turn a genuine
    /// error into what looks like a normal completion downstream.
    #[tokio::test]
    async fn backend_does_not_synthesize_stop_after_choice_decode_error() {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(JailingTokenizer);
        let backend = Backend::from_tokenizer(Tokenizer::from(tokenizer));
        let request = jailing_request(2);
        let engine: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
            Arc::new(ErrorThenBareEofEngine);

        let stream = Operator::generate(backend.as_ref(), SingleIn::new(request), engine)
            .await
            .expect("backend generation succeeds");
        let outputs: Vec<_> = stream.collect().await;

        let choice0_finishes: Vec<_> = outputs
            .iter()
            .filter_map(|o| o.data.as_ref())
            .filter(|d| d.index == Some(0) && d.finish_reason.is_some())
            .collect();
        assert_eq!(
            choice0_finishes.len(),
            1,
            "choice 0 must finish exactly once (its decode error), not again via EOF flush: {choice0_finishes:?}"
        );
        assert!(
            matches!(
                choice0_finishes[0].finish_reason,
                Some(FinishReason::Error(_))
            ),
            "choice 0's only finish must be its decode error, got: {:?}",
            choice0_finishes[0].finish_reason
        );

        let choice1_flush = outputs
            .iter()
            .filter_map(|o| o.data.as_ref())
            .find(|d| d.index == Some(1) && d.finish_reason.is_some());
        assert_eq!(
            choice1_flush.and_then(|d| d.text.as_deref()),
            Some("STOP"),
            "choice 1's withheld text must still be flushed on the same bare EOF"
        );
    }

    /// A tokenizer whose only token (`1`) decodes to `"o"` -- paired with hidden stop `"ozzy"`,
    /// this lets a single decoder-driven chunk withhold "o" before later chunks switch to the
    /// engine-pre-decoded-text fast path, which never calls back into this tokenizer.
    struct SingleOTokenizer;

    impl traits::Encoder for SingleOTokenizer {
        fn encode(&self, _input: &str) -> anyhow::Result<dynamo_tokenizers::Encoding> {
            Ok(dynamo_tokenizers::Encoding::Sp(vec![]))
        }
        fn encode_batch(
            &self,
            _inputs: &[&str],
        ) -> anyhow::Result<Vec<dynamo_tokenizers::Encoding>> {
            Ok(vec![])
        }
    }

    impl traits::Decoder for SingleOTokenizer {
        fn decode(
            &self,
            token_ids: &[TokenIdType],
            _skip_special_tokens: bool,
        ) -> anyhow::Result<traits::DecodeResult> {
            Ok(traits::DecodeResult::Complete(
                token_ids.iter().map(|_| "o").collect(),
            ))
        }
    }

    impl traits::Tokenizer for SingleOTokenizer {}

    struct MixedBypassEngine;

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for MixedBypassEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            let chunks = vec![
                // Token-only: goes through the decoder, which withholds "o" as a viable
                // prefix of the hidden stop "ozzy".
                Annotated::from_data(LLMEngineOutput {
                    token_ids: vec![1],
                    index: Some(0),
                    ..Default::default()
                }),
                // Engine-pre-decoded, non-terminal: takes the fast bypass path entirely
                // (never touches the decoder to produce this text), but must not make the
                // withheld "o" look resolved.
                Annotated::from_data(LLMEngineOutput {
                    token_ids: vec![],
                    index: Some(0),
                    text: Some(String::new()),
                    ..Default::default()
                }),
                // Engine-pre-decoded, terminal: the withheld "o" must be flushed ahead of
                // this chunk's own (newer) text, not appended after it.
                Annotated::from_data(LLMEngineOutput {
                    token_ids: vec![],
                    index: Some(0),
                    text: Some("there".to_string()),
                    finish_reason: Some(FinishReason::Length),
                    ..Default::default()
                }),
            ];
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter(chunks)),
                request.context(),
            ))
        }
    }

    /// Regression test for two related bugs in the engine-pre-decoded-text fast path: it
    /// must not silently erase a checkpoint of the decoder's still-withheld text just
    /// because a given chunk skipped the decoder (P2, `jailed_text` erasure), and when it
    /// does flush withheld text into a terminal chunk, that older text must come first, not
    /// be appended after the chunk's own (newer) text (P2, terminal ordering).
    #[tokio::test]
    async fn backend_bypass_path_preserves_and_orders_withheld_text() {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(SingleOTokenizer);
        let backend = Backend::from_tokenizer(Tokenizer::from(tokenizer));
        let request = PreprocessedRequest::builder()
            .model("test-model".to_string())
            .token_ids(vec![])
            .stop_conditions(StopConditions {
                stop: Some(vec!["ozzy".to_string()]),
                ..Default::default()
            })
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            // `jailed_text` is only populated when migration is possible (see
            // `DecoderParams::migration_possible`); this test asserts on it.
            .migration_state(Some(
                dynamo_frontend_protocols::request_state::migration::MigrationState::default(),
            ))
            .build()
            .expect("valid preprocessed request");
        let engine: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
            Arc::new(MixedBypassEngine);

        let stream = Operator::generate(backend.as_ref(), SingleIn::new(request), engine)
            .await
            .expect("backend generation succeeds");
        let outputs: Vec<_> = stream.collect().await;
        assert_eq!(outputs.len(), 3, "unexpected output count: {outputs:?}");

        let data: Vec<_> = outputs
            .iter()
            .map(|o| o.data.as_ref().expect("every chunk carries data"))
            .collect();

        assert_eq!(
            data[0].jailed_text.as_deref(),
            Some("o"),
            "the decoder-driven chunk must publish what it withheld"
        );

        // The non-terminal bypass chunk did not touch the decoder, so the checkpoint must
        // still reflect the still-withheld "o" -- not look resolved just because this
        // particular chunk skipped the decoder.
        assert_eq!(
            data[1].jailed_text.as_deref(),
            Some("o"),
            "a non-terminal bypass chunk must not erase the withheld-text checkpoint"
        );
        assert_eq!(data[1].text.as_deref(), Some(""));

        // The terminal bypass chunk flushes the withheld "o" ahead of its own "there",
        // producing "othere" -- not "thereo" -- and resolves the checkpoint.
        assert_eq!(
            data[2].text.as_deref(),
            Some("othere"),
            "withheld text must be flushed before, not after, this chunk's own newer text"
        );
        assert_eq!(data[2].finish_reason, Some(FinishReason::Length));
        assert_eq!(data[2].jailed_text, None);
    }

    struct AnnotatedErrorThenBareEofEngine;

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for AnnotatedErrorThenBareEofEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            // Withholds "STOP" (same jailing setup as the other Backend-level tests), then
            // the stream reports a request-level error via `Annotated::from_error` --
            // unlike a decode failure, this carries no `data` and so no per-choice
            // `index` -- before ending.
            let chunks = vec![
                Annotated::from_data(LLMEngineOutput {
                    token_ids: vec![1],
                    index: Some(0),
                    ..Default::default()
                }),
                Annotated::from_data(LLMEngineOutput {
                    token_ids: vec![2],
                    index: Some(0),
                    ..Default::default()
                }),
                Annotated::from_error("engine reported a fatal error"),
            ];
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter(chunks)),
                request.context(),
            ))
        }
    }

    /// Regression test for the `Annotated`-error counterpart of
    /// `backend_does_not_synthesize_stop_after_choice_decode_error`: a request-level error
    /// annotation (no `data`, hence no per-choice `index`) must also mark every choice
    /// finished, not just choices that fail through a decode error, so the bare-EOF flush
    /// loop does not turn it into a spurious successful `Stop` afterward.
    #[tokio::test]
    async fn backend_does_not_synthesize_stop_after_annotated_error() {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(JailingTokenizer);
        let backend = Backend::from_tokenizer(Tokenizer::from(tokenizer));
        let request = jailing_request(1);
        let engine: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
            Arc::new(AnnotatedErrorThenBareEofEngine);

        let stream = Operator::generate(backend.as_ref(), SingleIn::new(request), engine)
            .await
            .expect("backend generation succeeds");
        let outputs: Vec<_> = stream.collect().await;

        let finishes: Vec<_> = outputs.iter().filter(|o| o.is_error()).collect();
        assert_eq!(
            finishes.len(),
            1,
            "the error must be reported exactly once, not again via EOF flush: {outputs:?}"
        );

        let synthetic_stops: Vec<_> = outputs
            .iter()
            .filter(|o| {
                o.data
                    .as_ref()
                    .is_some_and(|d| d.finish_reason == Some(FinishReason::Stop))
            })
            .collect();
        assert!(
            synthetic_stops.is_empty(),
            "no choice may receive a synthetic successful Stop after a request-level error: {outputs:?}"
        );
    }

    struct ErrorWithEosEngine;

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<LLMEngineOutput>>, Error>
        for ErrorWithEosEngine
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, Error> {
            // The worker reports an error in the same chunk that ends with EOS (103).
            let chunks = vec![Annotated::from_data(LLMEngineOutput {
                token_ids: vec![101, 103],
                index: Some(0),
                finish_reason: Some(FinishReason::Error("worker failed".to_string())),
                ..Default::default()
            })];
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter(chunks)),
                request.context(),
            ))
        }
    }

    /// Local EOS detection must not overwrite a worker error that arrives in the same chunk.
    #[tokio::test]
    async fn backend_keeps_worker_error_when_chunk_also_hits_eos() {
        let tokenizer: Arc<dyn traits::Tokenizer> = Arc::new(CandidateDecoder);
        let backend = Backend::from_tokenizer(Tokenizer::from(tokenizer));
        let request = PreprocessedRequest::builder()
            .model("test-model".to_string())
            .token_ids(vec![])
            .stop_conditions(StopConditions {
                stop_token_ids_hidden: Some(vec![103]),
                ..Default::default()
            })
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .build()
            .expect("valid preprocessed request");
        let engine: ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>> =
            Arc::new(ErrorWithEosEngine);

        let stream = Operator::generate(backend.as_ref(), SingleIn::new(request), engine)
            .await
            .expect("backend generation succeeds");
        let outputs: Vec<_> = stream.collect().await;

        let finishes: Vec<_> = outputs
            .iter()
            .filter_map(|o| o.data.as_ref())
            .filter_map(|d| d.finish_reason.clone())
            .collect();
        assert_eq!(
            finishes,
            vec![FinishReason::Error("worker failed".to_string())],
            "the worker's error must survive a local EOS stop in the same chunk: {outputs:?}"
        );
    }
}
