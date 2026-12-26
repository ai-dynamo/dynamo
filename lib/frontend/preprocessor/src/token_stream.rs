// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Token-aware response ingestion, coordinating decoding, stops and parser events.
//!
//! The decoder owns byte decoding and stop trimming. Only admitted text and
//! ordered control IDs reach the protocol parser.

use std::{
    collections::{HashMap, VecDeque},
    pin::Pin,
    sync::Arc,
};

use anyhow::{Result, ensure};
use dynamo_parsers_v2::{UnifiedParser, UnifiedParserOutput};
use dynamo_runtime::{engine::AsyncEngineContext, protocols::annotated::Annotated};
use dynamo_tokenizers::{Tokenizer, traits::Tokenizer as TokenizerTrait};
use futures::{Stream, StreamExt};

use crate::backend::{Decoder, StopTrigger};
use dynamo_frontend_protocols::{
    request_state::{token_parser::TokenParserOutput, tracker::RequestTracker},
    worker::{
        StopConditions,
        llm_backend::{BackendOutput, FinishReason, PreprocessedRequest},
    },
};

/// Per-request protocol state. Dispatch once when wrapping the response,
/// keeping the decoder and parser concrete throughout the token loop.
pub(super) trait TokenProtocol: Send + Sync + 'static {
    type Parser: UnifiedParser;
    fn new_parser(&self) -> Result<Self::Parser>;
    fn is_boundary(&self, id: u32) -> bool;
    fn is_end(&self, id: u32) -> bool;
    fn control(parser: &mut Self::Parser, id: u32, out: &mut UnifiedParserOutput) -> Result<()>;
    fn text(parser: &mut Self::Parser, text: &str, out: &mut UnifiedParserOutput) -> Result<()>;
}

pub(super) struct TokenStreamConfig<P> {
    tokenizer: Tokenizer,
    protocol: P,
    stops: StopConditions,
    include_stop: bool,
    no_stop_trim: bool,
    skip_special_tokens: bool,
    streaming: bool,
    choices: usize,
    tracker: Option<Arc<RequestTracker>>,
}

impl<P: TokenProtocol> TokenStreamConfig<P> {
    pub(super) fn prepare(
        protocol: P,
        tokenizer: Arc<dyn TokenizerTrait>,
        original_stream_flag: bool,
        common: &mut PreprocessedRequest,
        tracker: Option<Arc<RequestTracker>>,
    ) -> Self {
        let config = Self {
            tokenizer: tokenizer.into(),
            protocol,
            stops: common.stop_conditions.clone(),
            include_stop: common
                .sampling_options
                .include_stop_str_in_output
                .unwrap_or(false),
            no_stop_trim: common.output_options.no_stop_trim.unwrap_or(false),
            skip_special_tokens: common.output_options.skip_special_tokens.unwrap_or(false),
            streaming: original_stream_flag,
            choices: common.sampling_options.n.unwrap_or(1) as usize,
            tracker,
        };
        // Workers still receive prompt IDs with their tokenizer initialized.
        // String stops belong to the frontend decoder so worker-side text
        // trimming cannot remove or resurrect a partial token's bytes.
        common.stop_conditions.stop = None;
        // The frontend decoder applies the caller's text-decoding option while
        // CONTROL IDs reach the parser independently of decoded worker text.
        common.output_options.skip_special_tokens = Some(false);
        common.token_id_parsing = true;
        config
    }

    fn choice(&self) -> Result<Choice<P>> {
        let decoder = Decoder::new(
            self.tokenizer.decode_stream(&[], self.skip_special_tokens),
            self.stops.clone(),
            self.include_stop,
            self.no_stop_trim,
            false,
            self.tracker.clone(),
            None,
        );
        Ok(Choice {
            decoder,
            parser: self.protocol.new_parser()?,
            pending: VecDeque::new(),
            finished: false,
            engine_finished: false,
        })
    }
}

enum Piece {
    Text(String),
    Control(u32),
}

struct Choice<P: TokenProtocol> {
    decoder: Decoder,
    parser: P::Parser,
    pending: VecDeque<Piece>,
    finished: bool,
    engine_finished: bool,
}

impl<P: TokenProtocol> Choice<P> {
    fn enqueue(&mut self, source: Option<String>, control: Option<u32>) {
        if let Some(text) = source.filter(|text| !text.is_empty()) {
            self.pending.push_back(Piece::Text(text));
        }
        if let Some(id) = control {
            self.pending.push_back(Piece::Control(id));
        }
    }

    /// Admit only the exact prefix released by the canonical stop filter.
    /// A CONTROL behind a withheld stop prefix waits with that prefix.
    fn admit(&mut self, admitted: Option<&str>, out: &mut UnifiedParserOutput) -> Result<()> {
        let mut remaining = admitted.unwrap_or("");
        while let Some(piece) = self.pending.pop_front() {
            match piece {
                Piece::Control(id) => P::control(&mut self.parser, id, out)?,
                Piece::Text(mut text) => {
                    let count = text.len().min(remaining.len());
                    ensure!(
                        text.is_char_boundary(count) && remaining.is_char_boundary(count),
                        "Token stop filter split UTF-8"
                    );
                    ensure!(
                        text[..count] == remaining[..count],
                        "Token decoder and stop-filter prefixes differ"
                    );
                    if count != 0 {
                        P::text(&mut self.parser, &text[..count], out)?;
                    }
                    remaining = &remaining[count..];
                    if count < text.len() {
                        self.pending.push_front(Piece::Text(text.split_off(count)));
                        break;
                    }
                }
            }
        }
        ensure!(
            remaining.is_empty(),
            "Token stop filter released bytes without token provenance"
        );
        Ok(())
    }

    fn finish(
        &mut self,
        flush_decoder: bool,
        suppress_unterminated_call: bool,
        out: &mut UnifiedParserOutput,
    ) -> Result<Option<StopTrigger>> {
        let mut trigger = None;
        if flush_decoder {
            let (step, source) = self.decoder.finish_with_decoded_text()?;
            self.enqueue(source, None);
            self.admit(step.released_text.as_deref(), out)?;
            trigger = step.stop_trigger;
        }
        // On a matched stop, queued bytes are deliberately unadmitted. Finishing
        // flushes an incomplete call as ordinary text without decoding its ID.
        self.pending.clear();
        // Unary length cutoffs suppress unfinished tool payloads using CONTROL
        // provenance. Resolve decoder stops first and preserve the parser's
        // default EOF policy for streaming and other finish reasons.
        let suppress_call_tail = suppress_unterminated_call
            && trigger.is_none()
            && self.parser.has_pending_native_tool_call();
        out.events
            .extend(self.parser.finish()?.events.into_iter().filter(|event| {
                !suppress_call_tail
                    || !matches!(event, dynamo_parsers_v2::UnifiedParserEvent::Text(_))
            }));
        self.finished = true;
        Ok(trigger)
    }

    fn process(&mut self, data: &mut BackendOutput, config: &TokenStreamConfig<P>) -> Result<()> {
        // Preserve the engine's finish before decoding can synthesize a local stop.
        self.engine_finished |= data.finish_reason.is_some();
        if self.finished {
            // Late accounting still belongs to the response, but a completed
            // choice must not replay its content, parser, or normal finish.
            data.token_ids.clear();
            data.tokens.clear();
            data.text = None;
            data.log_probs = None;
            data.top_logprobs = None;
            if !matches!(
                &data.finish_reason,
                Some(
                    FinishReason::Error(_) | FinishReason::Cancelled | FinishReason::ContentFilter
                )
            ) {
                data.finish_reason = None;
            }
            data.stop_reason = None;
            data.token_parser_output = Some(Box::new(TokenParserOutput { events: Vec::new() }));
            return Ok(());
        }
        ensure!(
            data.text.as_deref().is_none_or(str::is_empty) || !data.token_ids.is_empty(),
            "Token parsing requires generated token IDs; a text-only worker chunk cannot preserve CONTROL framing"
        );
        let mut out = UnifiedParserOutput::default();
        let mut consumed = 0;
        let mut stop = None;
        for &id in &data.token_ids {
            let boundary = config.protocol.is_boundary(id);
            let (step, source) = if boundary {
                self.decoder.step_control_with_decoded_text(
                    id,
                    &config.tokenizer,
                    config.skip_special_tokens,
                )?
            } else {
                self.decoder.step_with_decoded_text(id)?
            };
            consumed += 1;
            // Ignoring an end token must also keep the native parser open.
            let ignored_end =
                config.stops.ignore_eos.unwrap_or(false) && config.protocol.is_end(id);
            self.enqueue(source, (boundary && !ignored_end).then_some(id));
            self.admit(step.released_text.as_deref(), &mut out)?;
            if step.stop_trigger.is_some() {
                stop = step.stop_trigger;
                break;
            }
        }
        data.token_ids.truncate(consumed);
        data.tokens.clear();
        data.text = None;
        if let Some(logprobs) = data.log_probs.as_mut() {
            logprobs.truncate(consumed);
        }
        if let Some(top) = data.top_logprobs.as_mut() {
            top.truncate(consumed);
        }
        if stop.is_some() || data.finish_reason.is_some() {
            let locally_stoppable = !matches!(
                data.finish_reason,
                Some(
                    FinishReason::Error(_) | FinishReason::Cancelled | FinishReason::ContentFilter
                )
            );
            let flush_decoder = !matches!(
                data.finish_reason,
                Some(FinishReason::Error(_) | FinishReason::Cancelled)
            );
            let suppress_unterminated_call = !config.streaming
                && stop.is_none()
                && matches!(data.finish_reason, Some(FinishReason::Length));
            let flush_stop = self.finish(
                stop.is_none() && flush_decoder,
                suppress_unterminated_call,
                &mut out,
            )?;
            if stop.is_none() {
                stop = flush_stop;
            }
            // A local stop must not hide the worker's failure or cancellation.
            if let Some(stop) = stop.filter(|_| locally_stoppable) {
                let (reason, detail) = stop.reasons();
                data.finish_reason = Some(reason);
                data.stop_reason = detail;
            } else if data.finish_reason.is_none() {
                data.finish_reason = Some(FinishReason::Stop);
            }
        }
        data.token_parser_output = Some(Box::new(TokenParserOutput { events: out.events }));
        Ok(())
    }
}

pub(super) fn parse_stream<S, P: TokenProtocol>(
    stream: S,
    config: TokenStreamConfig<P>,
    context: Arc<dyn AsyncEngineContext>,
) -> Pin<Box<dyn Stream<Item = Annotated<BackendOutput>> + Send>>
where
    S: Stream<Item = Annotated<BackendOutput>> + Send + 'static,
{
    Box::pin(async_stream::stream! {
        let mut stream = Box::pin(stream);
        let mut choices: HashMap<u32, Choice<P>> = HashMap::new();
        let mut failed = false;
        while let Some(mut response) = stream.next().await {
            if response.error.is_some() { failed = true; yield response; break; }
            if let Some(data) = response.data.as_mut() {
                let index = data.index.unwrap_or(0);
                if index as usize >= config.choices {
                    context.stop_generating();
                    failed = true;
                    yield Annotated::from_error("Worker returned an out-of-range choice index");
                    break;
                }
                let result = (|| -> Result<()> {
                    if let std::collections::hash_map::Entry::Vacant(entry) = choices.entry(index) { entry.insert(config.choice()?); }
                    let choice = choices.get_mut(&index).expect("choice initialized");
                    choice.process(data, &config)
                })();
                if let Err(error) = result {
                    context.stop_generating();
                    failed = true;
                    yield Annotated::from_error(error.to_string());
                    break;
                }
            }
            yield response;
            // Drain normal worker completion through transport EOF. Only a
            // local finish can require stopping an engine that is still running.
            if choices.len() == config.choices
                && choices.values().all(|choice| choice.finished)
                && choices.values().any(|choice| !choice.engine_finished)
            {
                context.stop_generating();
                break;
            }
        }
        if !failed {
            // Preserve buffered text on transport EOF, but do not invent a
            // successful terminal reason; the outer stream handles missing EOF.
            for (index, choice) in &mut choices {
                if !choice.finished {
                    let mut out = UnifiedParserOutput::default();
                    match choice.finish(true, false, &mut out) {
                        Ok(_) => yield Annotated::from_data(BackendOutput {
                            index: Some(*index),
                            token_parser_output: Some(Box::new(TokenParserOutput { events: out.events })),
                            ..Default::default()
                        }),
                        Err(error) => yield Annotated::from_error(error.to_string()),
                    }
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_protocol::ergo::ErgoRequest;
    use dynamo_frontend_protocols::openai::chat_completions::{
        NvCreateChatCompletionRequest, unified_parser::ergo_tokens,
    };
    use dynamo_frontend_protocols::worker::{OutputOptions, SamplingOptions};
    use dynamo_parsers_v2::UnifiedParserEvent;
    use dynamo_parsers_v2::unified::ergo::ErgoProtocol;
    use dynamo_tokenizers::{Encoding, traits};
    use serde_json::json;

    // The production checkpoint's `boxes` is one ID. This small decoder lets
    // stop/pipeline tests exercise that boundary without shipping vendor data.
    struct TestTokenizer;
    impl traits::Encoder for TestTokenizer {
        fn encode(&self, text: &str) -> Result<Encoding> {
            Ok(Encoding::Sp(ids(text)))
        }
        fn encode_batch(&self, texts: &[&str]) -> Result<Vec<Encoding>> {
            texts.iter().map(|text| self.encode(text)).collect()
        }
    }
    impl traits::Decoder for TestTokenizer {
        fn decode(&self, ids: &[u32], _: bool) -> Result<traits::DecodeResult> {
            Ok(traits::DecodeResult::Complete(
                ids.iter()
                    .filter_map(|id| match id {
                        35791 => Some("boxes".to_owned()),
                        1 | 7 | 8 | 9 | 10 | 11 | 248 => None,
                        id => char::from_u32(id - 1000).map(|ch| ch.to_string()),
                    })
                    .collect(),
            ))
        }
    }
    impl traits::Tokenizer for TestTokenizer {
        fn token_to_id(&self, piece: &str) -> Result<Option<u32>> {
            Ok(match piece {
                "<eos>" => Some(1),
                "<ctrl0>" => Some(7),
                "<ctrl1>" => Some(8),
                "<ctrl2>" => Some(9),
                "<ctrl3>" => Some(10),
                "<ctrl4>" => Some(11),
                "<ctrl100>" => Some(248),
                _ => None,
            })
        }
        fn special_token_ids(&self) -> Result<Vec<u32>> {
            Ok(vec![1, 7, 8, 9, 10, 11, 248])
        }
    }

    #[derive(Default)]
    struct CountingTokenizer {
        decoded_ids: std::sync::atomic::AtomicUsize,
        vocabulary_reads: std::sync::atomic::AtomicUsize,
    }

    impl traits::Encoder for CountingTokenizer {
        fn encode(&self, text: &str) -> Result<Encoding> {
            TestTokenizer.encode(text)
        }

        fn encode_batch(&self, texts: &[&str]) -> Result<Vec<Encoding>> {
            TestTokenizer.encode_batch(texts)
        }
    }

    impl traits::Decoder for CountingTokenizer {
        fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<traits::DecodeResult> {
            self.decoded_ids
                .fetch_add(ids.len(), std::sync::atomic::Ordering::Relaxed);
            TestTokenizer.decode(ids, skip_special_tokens)
        }
    }

    impl traits::Tokenizer for CountingTokenizer {
        fn token_to_id(&self, piece: &str) -> Result<Option<u32>> {
            self.vocabulary_reads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            TestTokenizer.token_to_id(piece)
        }

        fn special_token_ids(&self) -> Result<Vec<u32>> {
            self.vocabulary_reads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            TestTokenizer.special_token_ids()
        }
    }

    fn native_byte_fixture() -> (Tokenizer, ErgoProtocol, Vec<u32>) {
        let native: Arc<dyn traits::Tokenizer> = Arc::new(
            dynamo_tokenizers::ErgoTokenizer::from_serialized(include_bytes!(
                "../../llm/tests/data/sample-models/mock-ergo/tokenizer.model"
            ))
            .unwrap(),
        );
        let protocol = ergo_tokens(native.as_ref()).unwrap().protocol;
        // The vendor replay [475, 9, 379, 421] has the same byte/CONTROL shape.
        // Resolve the byte pieces in the checked-in synthetic tokenizer instead.
        let token = |piece| native.token_to_id(piece).unwrap().unwrap();
        let tokens = vec![
            token("<0xE2>"),
            protocol.reasoning_close,
            token("<0x82>"),
            token("<0xAC>"),
        ];
        (native.into(), protocol, tokens)
    }
    fn ids(text: &str) -> Vec<u32> {
        text.chars().map(|ch| ch as u32 + 1000).collect()
    }
    fn requests(
        extra: serde_json::Value,
        stops: &[&str],
    ) -> (NvCreateChatCompletionRequest, PreprocessedRequest) {
        let mut request = json!({"model":"neutral-name", "messages":[{"role":"user", "content":"go"}], "tools":[{"type":"function", "function":{"name":"f", "parameters":{"type":"object"}}}], "chat_template_kwargs":{"thinking":false}});
        request
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let request: NvCreateChatCompletionRequest = serde_json::from_value(request).unwrap();
        let common = PreprocessedRequest::builder()
            .model("neutral-name".into())
            .token_ids(vec![])
            .stop_conditions(StopConditions {
                stop: Some(stops.iter().map(|stop| (*stop).into()).collect()),
                ignore_eos: request.common.ignore_eos,
                ..Default::default()
            })
            .sampling_options(SamplingOptions::default())
            .output_options(OutputOptions::default())
            .build()
            .unwrap();
        (request, common)
    }

    #[test]
    fn ergo_grammar_and_stream_share_one_vocabulary_binding() {
        use crate::chat_protocol::ChatProtocol;
        use dynamo_frontend_protocols::openai::GuidedToolConstraint;
        use std::sync::atomic::Ordering;

        let counter = Arc::new(CountingTokenizer::default());
        let tokenizer: Arc<dyn traits::Tokenizer> = counter.clone();
        let protocol =
            ChatProtocol::bind(&mut Default::default(), Some("ergo"), tokenizer.as_ref()).unwrap();
        let reads = counter.vocabulary_reads.load(Ordering::Relaxed);
        assert!(reads > 0);
        for streaming in [false, true] {
            let (request, mut common) = requests(json!({}), &[]);
            assert!(
                protocol
                    .prepare_token_stream(&tokenizer, &request, streaming, &mut common, None)
                    .unwrap()
                    .is_some()
            );
            let tools = request.validated_effective_tools().unwrap();
            assert!(matches!(
                protocol
                    .apply_tool_grammar(&request, tools.as_ref(), None, &mut common)
                    .unwrap(),
                Some(GuidedToolConstraint::StructuralTag)
            ));
        }
        assert_eq!(counter.vocabulary_reads.load(Ordering::Relaxed), reads);
    }

    fn setup(
        extra: serde_json::Value,
        stops: &[&str],
    ) -> (TokenStreamConfig<ErgoRequest>, PreprocessedRequest) {
        let (request, mut common) = requests(extra, stops);
        let ids = ergo_tokens(&TestTokenizer).unwrap().protocol;
        let protocol = ErgoRequest::prepare(ids, &request, &mut common).unwrap();
        let config = TokenStreamConfig::prepare(
            protocol,
            Arc::new(TestTokenizer),
            request.inner.stream.unwrap_or(false),
            &mut common,
            None,
        );
        (config, common)
    }
    fn process(
        config: &TokenStreamConfig<ErgoRequest>,
        tokens: &[u32],
        chunk_size: usize,
    ) -> (Vec<UnifiedParserEvent>, BackendOutput) {
        let mut choice = config.choice().unwrap();
        let mut events = Vec::new();
        let mut last = BackendOutput::default();
        for chunk in tokens.chunks(chunk_size) {
            last = BackendOutput {
                token_ids: chunk.to_vec(),
                ..Default::default()
            };
            choice.process(&mut last, config).unwrap();
            events.extend(last.token_parser_output.as_ref().unwrap().events.clone());
            if choice.finished {
                break;
            }
        }
        if !choice.finished {
            last = BackendOutput {
                finish_reason: Some(FinishReason::Length),
                ..Default::default()
            };
            choice.process(&mut last, config).unwrap();
            events.extend(last.token_parser_output.as_ref().unwrap().events.clone());
        }
        (events, last)
    }
    fn text(events: &[UnifiedParserEvent]) -> String {
        events
            .iter()
            .filter_map(|event| {
                if let UnifiedParserEvent::Text(text) = event {
                    Some(text.as_str())
                } else {
                    None
                }
            })
            .collect()
    }
    fn reasoning(events: &[UnifiedParserEvent]) -> String {
        events
            .iter()
            .filter_map(|event| {
                if let UnifiedParserEvent::Reasoning(text) = event {
                    Some(text.as_str())
                } else {
                    None
                }
            })
            .collect()
    }

    #[tokio::test]
    async fn worker_finishes_keep_context_live_and_drain_transport_eof() {
        use dynamo_runtime::{engine::AsyncEngineContextProvider, pipeline::Context};
        use std::sync::atomic::{AtomicBool, Ordering};

        for streaming in [false, true] {
            for (ending, reason) in [
                (Some(1), FinishReason::Stop),
                (Some(248), FinishReason::Stop),
                (Some(1), FinishReason::EoS),
                (None, FinishReason::Length),
            ] {
                let (config, _) = setup(json!({"stream":streaming}), &[]);
                let context = Context::new(()).context();
                let eof = Arc::new(AtomicBool::new(false));
                let saw_eof = eof.clone();
                let mut frames = [Annotated::from_data(BackendOutput {
                    token_ids: ids("hi").into_iter().chain(ending).collect(),
                    finish_reason: Some(reason.clone()),
                    ..Default::default()
                })]
                .into_iter();
                let source = futures::stream::iter(std::iter::from_fn(move || {
                    let item = frames.next();
                    if item.is_none() {
                        saw_eof.store(true, Ordering::SeqCst);
                    }
                    item
                }));
                let output: Vec<_> = parse_stream(source, config, context.clone())
                    .collect()
                    .await;
                assert!(
                    !context.is_stopped(),
                    "stream={streaming}, worker={reason:?}"
                );
                assert!(
                    eof.load(Ordering::SeqCst),
                    "normal completion must consume EOF"
                );
                let data = output[0].data.as_ref().unwrap();
                assert_eq!(
                    text(&data.token_parser_output.as_ref().unwrap().events),
                    "hi"
                );
                assert_eq!(
                    data.finish_reason,
                    Some(if ending.is_some() {
                        FinishReason::Stop
                    } else {
                        reason
                    })
                );
            }
        }
    }

    #[tokio::test]
    async fn worker_finish_preserves_trailing_usage_and_annotations_without_reparsing() {
        use dynamo_protocols::types::CompletionUsage;
        use dynamo_runtime::{engine::AsyncEngineContextProvider, pipeline::Context};

        let (config, _) = setup(json!({"stream":true}), &[]);
        let context = Context::new(()).context();
        let usage = CompletionUsage {
            prompt_tokens: 3,
            completion_tokens: 2,
            total_tokens: 5,
            prompt_tokens_details: None,
            completion_tokens_details: None,
        };
        let source = futures::stream::iter([
            Annotated::from_data(BackendOutput {
                token_ids: [ids("hi"), vec![1]].concat(),
                finish_reason: Some(FinishReason::Stop),
                ..Default::default()
            }),
            Annotated::from_annotation("trailer", &json!({"finished":true})).unwrap(),
            Annotated::from_data(BackendOutput {
                completion_usage: Some(usage.clone()),
                engine_data: Some(Box::new(json!({"marker":"preserved"}))),
                ..Default::default()
            }),
        ]);
        let output: Vec<_> = parse_stream(source, config, context.clone())
            .collect()
            .await;
        assert_eq!(output.len(), 3);
        assert_eq!(output[1].event.as_deref(), Some("trailer"));
        let terminal = output[0].data.as_ref().unwrap();
        assert_eq!(
            text(&terminal.token_parser_output.as_ref().unwrap().events),
            "hi"
        );
        let trailer = output[2].data.as_ref().unwrap();
        assert_eq!(trailer.completion_usage.as_ref(), Some(&usage));
        assert_eq!(
            trailer.engine_data.as_deref(),
            Some(&json!({"marker":"preserved"}))
        );
        assert!(
            trailer
                .token_parser_output
                .as_ref()
                .unwrap()
                .events
                .is_empty()
        );
        assert!(trailer.finish_reason.is_none());
        assert!(!context.is_stopped());
    }

    #[tokio::test]
    async fn frontend_stop_still_stops_an_unfinished_worker() {
        use dynamo_runtime::{engine::AsyncEngineContextProvider, pipeline::Context};

        let (config, _) = setup(json!({"stream":true}), &["ox"]);
        let context = Context::new(()).context();
        let source = futures::stream::iter([Annotated::from_data(BackendOutput {
            token_ids: vec![35791],
            ..Default::default()
        })]);
        let output: Vec<_> = parse_stream(source, config, context.clone())
            .collect()
            .await;
        let data = output[0].data.as_ref().unwrap();
        assert_eq!(
            text(&data.token_parser_output.as_ref().unwrap().events),
            "b"
        );
        assert_eq!(data.finish_reason, Some(FinishReason::Stop));
        assert_eq!(
            data.stop_reason,
            Some(dynamo_protocols::types::StopReason::String("ox".into()))
        );
        assert!(context.is_stopped());
    }

    #[test]
    fn control_boundaries_keep_pending_utf8_in_its_original_channel() {
        let (tokenizer, protocol, tokens) = native_byte_fixture();
        assert_eq!(tokenizer.decode(&tokens, true).unwrap().as_str(), "€");
        for skip_special_tokens in [false, true] {
            let expected_reasoning: String = tokenizer
                .decode(&tokens[..1], skip_special_tokens)
                .unwrap()
                .into();
            let expected_content: String = tokenizer
                .decode(&tokens[2..], skip_special_tokens)
                .unwrap()
                .into();
            assert!(!expected_reasoning.contains('€'));
            assert!(!expected_content.contains('€'));
            for chunk_size in 1..=tokens.len() {
                let (mut config, _) = setup(json!({"chat_template_kwargs":{"thinking":true}}), &[]);
                config.tokenizer = tokenizer.clone();
                config.protocol.ids = protocol;
                config.skip_special_tokens = skip_special_tokens;
                let mut choice = config.choice().unwrap();
                let mut events = Vec::new();
                let mut accounted = Vec::new();
                for chunk in tokens.chunks(chunk_size) {
                    let mut frame = BackendOutput {
                        token_ids: chunk.to_vec(),
                        ..Default::default()
                    };
                    choice.process(&mut frame, &config).unwrap();
                    accounted.extend(frame.token_ids);
                    events.extend(frame.token_parser_output.unwrap().events);
                }
                let mut terminal = BackendOutput {
                    finish_reason: Some(FinishReason::Length),
                    ..Default::default()
                };
                choice.process(&mut terminal, &config).unwrap();
                events.extend(terminal.token_parser_output.unwrap().events);
                assert_eq!(reasoning(&events), expected_reasoning);
                assert_eq!(text(&events), expected_content);
                assert_eq!(accounted, tokens);
                assert_eq!(terminal.finish_reason, Some(FinishReason::Length));
            }
        }
    }

    #[test]
    fn byte_boundary_flush_keeps_cross_channel_stop_matching_active() {
        let (tokenizer, protocol, tokens) = native_byte_fixture();
        let stop = "��";
        for chunk_size in 1..=tokens.len() {
            let (mut config, _) = setup(json!({"chat_template_kwargs":{"thinking":true}}), &[stop]);
            config.tokenizer = tokenizer.clone();
            config.protocol.ids = protocol;
            config.skip_special_tokens = true;
            let (events, terminal) = process(&config, &tokens, chunk_size);
            assert!(reasoning(&events).is_empty());
            assert!(text(&events).is_empty());
            assert_eq!(terminal.finish_reason, Some(FinishReason::Stop));
            assert_eq!(
                terminal.stop_reason,
                Some(dynamo_protocols::types::StopReason::String(stop.into()))
            );
        }
    }

    #[test]
    fn repeated_control_decoding_does_linear_work_and_keeps_accounting() {
        use std::sync::atomic::Ordering;

        let mut previous_work = None;
        for count in [2048, 4096] {
            let work = Arc::new(CountingTokenizer::default());
            let tokenizer: Arc<dyn traits::Tokenizer> = work.clone();
            let (mut config, _) = setup(json!({}), &[]);
            config.tokenizer = tokenizer.into();
            let mut choice = config.choice().unwrap();
            let tokens = vec![config.protocol.ids.reasoning_open; count];
            let mut frame = BackendOutput {
                token_ids: tokens.clone(),
                finish_reason: Some(FinishReason::Length),
                ..Default::default()
            };
            choice.process(&mut frame, &config).unwrap();
            assert_eq!(frame.token_ids, tokens);
            assert!(frame.token_parser_output.unwrap().events.is_empty());
            assert_eq!(frame.finish_reason, Some(FinishReason::Length));
            let current_work = work.decoded_ids.load(Ordering::Relaxed);
            assert!(
                current_work <= count * 2,
                "decoded {current_work} IDs for {count} inputs"
            );
            if let Some(previous_work) = previous_work {
                assert!(current_work <= previous_work * 3);
            }
            previous_work = Some(current_work);
        }
    }

    #[tokio::test]
    async fn multiple_choices_stop_only_after_all_end_and_only_if_engine_needs_it() {
        use dynamo_runtime::{engine::AsyncEngineContextProvider, pipeline::Context};

        for engine_ack in [false, true] {
            let (mut config, _) = setup(json!({"stream":true}), &["ox"]);
            config.choices = 2;
            let context = Context::new(()).context();
            let mut frames = vec![Annotated::from_data(BackendOutput {
                index: Some(0),
                token_ids: vec![35791],
                ..Default::default()
            })];
            if engine_ack {
                frames.push(Annotated::from_data(BackendOutput {
                    index: Some(0),
                    token_ids: ids("must not appear"),
                    finish_reason: Some(FinishReason::Stop),
                    ..Default::default()
                }));
            }
            frames.push(Annotated::from_data(BackendOutput {
                index: Some(1),
                token_ids: [ids("hi"), vec![1]].concat(),
                finish_reason: Some(FinishReason::Stop),
                ..Default::default()
            }));
            let before_poll = context.clone();
            let source = futures::stream::iter(frames).inspect(move |_| {
                assert!(
                    !before_poll.is_stopped(),
                    "one finished choice cannot cancel another"
                );
            });
            let output: Vec<_> = parse_stream(source, config, context.clone())
                .collect()
                .await;
            let text_for = |index| {
                output
                    .iter()
                    .filter_map(|item| item.data.as_ref())
                    .filter(|data| data.index.unwrap_or(0) == index)
                    .map(|data| text(&data.token_parser_output.as_ref().unwrap().events))
                    .collect::<String>()
            };
            assert_eq!(text_for(0), "b");
            assert_eq!(text_for(1), "hi");
            assert_eq!(context.is_stopped(), !engine_ack);
        }
    }

    #[test]
    fn stop_inside_one_token_never_redecodes_removed_bytes() {
        let (config, worker) = setup(json!({}), &["ox"]);
        assert!(worker.token_id_parsing);
        assert!(worker.stop_conditions.stop.is_none());
        assert!(worker.eos_token_ids.contains(&248));
        let (events, terminal) = process(&config, &[35791, 248], 2);
        assert_eq!(text(&events), "b");
        assert_eq!(terminal.token_ids, [35791]);
        assert_eq!(terminal.finish_reason, Some(FinishReason::Stop));
        assert_eq!(
            terminal.stop_reason,
            Some(dynamo_protocols::types::StopReason::String("ox".into()))
        );
    }

    #[test]
    fn unary_length_cutoff_hides_only_the_unfinished_tool_tail() {
        let complete = r#"{"name":"f","arguments":{"x":1}}"#;
        let incomplete = r#"{"name":"f","arguments":{"x":"cut"#;
        let tokens = [
            vec![8],
            ids("reasoning"),
            vec![9],
            ids("before"),
            vec![10],
            ids(complete),
            vec![11],
            ids("after"),
            vec![10],
            ids(incomplete),
        ]
        .concat();
        for streaming in [false, true] {
            let (config, _) = setup(json!({"stream":streaming}), &[]);
            for chunk_size in 1..=tokens.len() {
                let (events, terminal) = process(&config, &tokens, chunk_size);
                assert_eq!(reasoning(&events), "reasoning");
                assert_eq!(
                    text(&events),
                    if streaming {
                        format!("beforeafter{incomplete}")
                    } else {
                        "beforeafter".into()
                    },
                    "stream={streaming}, chunk={chunk_size}"
                );
                assert_eq!(
                    events
                        .iter()
                        .filter(|event| matches!(event, UnifiedParserEvent::ToolCall(call) if call.complete))
                        .count(),
                    1
                );
                assert_eq!(terminal.finish_reason, Some(FinishReason::Length));
            }
        }
    }

    #[test]
    fn unary_cutoff_preserves_disabled_closed_and_nonlength_tool_payloads() {
        let payload = r#"{"name":"f","arguments":{"x":"cut"#;
        for (extra, tokens, expected) in [
            (json!({}), ids(payload), payload),
            (
                json!({}),
                [vec![10], ids("not json"), vec![11]].concat(),
                "not json",
            ),
            (
                json!({"tool_choice":"none"}),
                [vec![10], ids(payload)].concat(),
                payload,
            ),
        ] {
            let (config, _) = setup(extra, &[]);
            for chunk_size in [1, tokens.len()] {
                let (events, terminal) = process(&config, &tokens, chunk_size);
                assert_eq!(text(&events), expected);
                assert_eq!(terminal.finish_reason, Some(FinishReason::Length));
            }
        }
        for reason in [
            FinishReason::Stop,
            FinishReason::Cancelled,
            FinishReason::Error("worker failed".into()),
        ] {
            let (config, _) = setup(json!({}), &[]);
            let mut choice = config.choice().unwrap();
            let mut output = BackendOutput {
                token_ids: [vec![10], ids(payload)].concat(),
                finish_reason: Some(reason.clone()),
                ..Default::default()
            };
            choice.process(&mut output, &config).unwrap();
            assert_eq!(text(&output.token_parser_output.unwrap().events), payload);
            assert_eq!(output.finish_reason, Some(reason));
        }
    }

    #[tokio::test]
    async fn unary_cutoff_aggregation_keeps_literal_json_and_hides_framed_tail() {
        use dynamo_frontend_protocols::openai::{
            DeltaGeneratorExt, ParsingOptions, chat_completions::aggregator::DeltaAggregator,
        };
        use dynamo_runtime::{engine::AsyncEngineContextProvider, pipeline::Context};

        let payload = r#"{"name":"f","arguments":{"x":"cut"#;
        for framed in [false, true] {
            let (config, _) = setup(json!({"stream":false}), &[]);
            let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                "model":"neutral", "messages":[{"role":"user", "content":"go"}],
                "tools":[{"type":"function", "function":{"name":"f"}}]
            }))
            .unwrap();
            let tokens = [if framed { vec![10] } else { vec![] }, ids(payload)].concat();
            let source = futures::stream::iter([Annotated::from_data(BackendOutput {
                token_ids: tokens,
                finish_reason: Some(FinishReason::Length),
                ..Default::default()
            })]);
            let outputs: Vec<_> = parse_stream(source, config, Context::new(()).context())
                .collect()
                .await;
            let mut generator = request.response_generator("test".into());
            let parsed = outputs.into_iter().map(|item| {
                item.map_data(|data| {
                    generator
                        .choice_from_postprocessor(data)
                        .map_err(|error| error.to_string())
                })
            });
            let response = DeltaAggregator::apply(
                futures::stream::iter(parsed),
                ParsingOptions::new(Some("ergo".into()), Some("ergo".into())),
            )
            .await
            .unwrap();
            let content = match &response.inner.choices[0].message.content {
                Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(text)) => {
                    text.as_str()
                }
                None => "",
                Some(_) => panic!("text-only Ergo returned non-text content"),
            };
            assert_eq!(content, if framed { "" } else { payload });
        }
    }

    #[tokio::test]
    async fn worker_failures_survive_local_stops_in_stream_and_unary() {
        use dynamo_frontend_protocols::openai::{
            DeltaGeneratorExt, ParsingOptions, chat_completions::aggregator::DeltaAggregator,
        };
        use dynamo_runtime::{engine::AsyncEngineContextProvider, pipeline::Context};

        for reason in [
            FinishReason::Error("worker failed".into()),
            FinishReason::Cancelled,
            FinishReason::ContentFilter,
        ] {
            // Model EOS, interaction close, and a stop string inside one token.
            let completed_call = [
                vec![10],
                ids(r#"{"name":"f","arguments":{}}"#),
                vec![11, 35791],
            ]
            .concat();
            for tokens in [vec![1], vec![248], vec![35791], completed_call] {
                let (config, _) = setup(json!({}), &["ox"]);
                let source = futures::stream::iter([Annotated::from_data(BackendOutput {
                    token_ids: tokens.clone(),
                    finish_reason: Some(reason.clone()),
                    ..Default::default()
                })]);
                let outputs: Vec<_> = parse_stream(source, config, Context::new(()).context())
                    .collect()
                    .await;
                assert_eq!(outputs.len(), 1);
                let terminal = outputs[0].data.as_ref().unwrap();
                assert_eq!(terminal.finish_reason.as_ref(), Some(&reason), "{tokens:?}");
                assert!(terminal.stop_reason.is_none(), "{tokens:?}");

                if matches!(reason, FinishReason::Error(_) | FinishReason::ContentFilter) {
                    let request: NvCreateChatCompletionRequest = serde_json::from_value(json!({
                        "model":"neutral", "messages":[{"role":"user", "content":"go"}]
                    }))
                    .unwrap();
                    let mut generator = request.response_generator("test".into());
                    let parsed: Vec<_> = outputs
                        .into_iter()
                        .map(|item| {
                            item.map_data(|data| {
                                generator
                                    .choice_from_postprocessor(data)
                                    .map_err(|error| error.to_string())
                            })
                        })
                        .collect();
                    let aggregated = DeltaAggregator::apply(
                        futures::stream::iter(parsed),
                        ParsingOptions::new(Some("ergo".into()), Some("ergo".into())),
                    )
                    .await;
                    if matches!(reason, FinishReason::Error(_)) {
                        let error = aggregated.unwrap_err();
                        assert!(error.to_string().contains("worker failed"), "{error}");
                    } else {
                        let response = aggregated.unwrap();
                        assert_eq!(
                            response.inner.choices[0].finish_reason,
                            Some(dynamo_protocols::types::FinishReason::ContentFilter)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn late_content_filter_finish_is_preserved_after_a_frontend_stop() {
        let (config, _) = setup(json!({}), &["ox"]);
        let mut choice = config.choice().unwrap();
        let mut first = BackendOutput {
            token_ids: vec![35791],
            ..Default::default()
        };
        choice.process(&mut first, &config).unwrap();
        assert_eq!(first.finish_reason, Some(FinishReason::Stop));
        let mut trailer = BackendOutput {
            token_ids: ids("not output"),
            finish_reason: Some(FinishReason::ContentFilter),
            ..Default::default()
        };
        choice.process(&mut trailer, &config).unwrap();
        assert_eq!(trailer.finish_reason, Some(FinishReason::ContentFilter));
        assert!(trailer.token_ids.is_empty());
        assert!(trailer.token_parser_output.unwrap().events.is_empty());
    }

    #[test]
    fn stops_across_chunks_and_incomplete_calls_use_only_admitted_bytes() {
        let mut tokens = vec![10];
        tokens.extend(ids("{\"name\":\"f\",\"arguments\":{\"x\":\"abSTOPtail\"}}"));
        tokens.extend([11, 248]);
        let (config, _) = setup(json!({}), &["STOP"]);
        for chunk_size in 1..=tokens.len() {
            let (events, terminal) = process(&config, &tokens, chunk_size);
            assert_eq!(text(&events), "{\"name\":\"f\",\"arguments\":{\"x\":\"ab");
            assert!(
                !events
                    .iter()
                    .any(|event| matches!(event, UnifiedParserEvent::ToolCall(_)))
            );
            assert_eq!(terminal.finish_reason, Some(FinishReason::Stop));
        }
    }

    #[test]
    fn withheld_stop_prefix_keeps_reasoning_boundaries_ordered() {
        let (config, _) = setup(json!({"chat_template_kwargs":{"thinking":true}}), &["bc"]);
        let tokens = [ids("ab"), vec![9], ids("cd"), vec![248]].concat();
        for chunk_size in 1..=tokens.len() {
            let (events, _) = process(&config, &tokens, chunk_size);
            assert_eq!(reasoning(&events), "a");
            assert_eq!(text(&events), "");
        }
        let (config, _) = setup(json!({"chat_template_kwargs":{"thinking":true}}), &["bY"]);
        let (events, _) = process(&config, &tokens, 1);
        assert_eq!(reasoning(&events), "ab");
        assert_eq!(text(&events), "cd");
    }

    #[test]
    fn literal_marker_and_replacement_character_are_content() {
        let (config, _) = setup(json!({}), &[]);
        let input = "<ctrl3>�<ctrl4>";
        let tokens = [ids(input), vec![248]].concat();
        let (events, _) = process(&config, &tokens, 1);
        assert_eq!(text(&events), input);
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, UnifiedParserEvent::ToolCall(_)))
        );
    }

    #[test]
    fn a_hidden_control_stop_retains_its_identity_without_restoring_text() {
        let (mut config, _) = setup(json!({}), &[]);
        config.stops.stop_token_ids = Some(vec![11]);
        let tokens = [
            vec![10],
            ids("{\"name\":\"f\",\"arguments\":{}}"),
            vec![11, 248],
        ]
        .concat();
        let (events, terminal) = process(&config, &tokens, tokens.len());
        assert!(
            events
                .iter()
                .any(|event| matches!(event, UnifiedParserEvent::ToolCall(call) if call.complete))
        );
        assert_eq!(text(&events), "");
        assert_eq!(
            terminal.stop_reason,
            Some(dynamo_protocols::types::StopReason::Int(11))
        );
    }

    #[test]
    fn ignore_eos_preserves_text_and_accounting_after_both_end_tokens() {
        for end in [1, 248] {
            let tokens = [ids("A"), vec![end], ids("B")].concat();
            for ignore_eos in [false, true] {
                let (config, _) = setup(json!({"ignore_eos":ignore_eos}), &[]);
                for chunk_size in [1, tokens.len()] {
                    let mut choice = config.choice().unwrap();
                    let mut events = Vec::new();
                    let mut accounted = Vec::new();
                    for chunk in tokens.chunks(chunk_size) {
                        let mut data = BackendOutput {
                            token_ids: chunk.to_vec(),
                            ..Default::default()
                        };
                        choice.process(&mut data, &config).unwrap();
                        accounted.extend(data.token_ids);
                        events.extend(data.token_parser_output.unwrap().events);
                        if choice.finished {
                            assert_eq!(data.finish_reason, Some(FinishReason::Stop));
                            break;
                        }
                    }
                    assert_eq!(text(&events), if ignore_eos { "AB" } else { "A" });
                    assert_eq!(choice.finished, !ignore_eos);
                    if ignore_eos {
                        assert_eq!(accounted, tokens);
                        let mut terminal = BackendOutput {
                            finish_reason: Some(FinishReason::Length),
                            ..Default::default()
                        };
                        choice.process(&mut terminal, &config).unwrap();
                        assert!(choice.finished);
                        assert_eq!(terminal.finish_reason, Some(FinishReason::Length));
                        assert!(terminal.token_parser_output.unwrap().events.is_empty());
                    }
                }
            }
        }
    }

    #[test]
    fn native_continuation_worker_flag_matches_parser_state() {
        for args in [
            json!({}),
            json!({"thinking":true}),
            json!({"thinking":false}),
        ] {
            for continuation in [false, true] {
                let thinking = args.get("thinking") != Some(&json!(false));
                let (config, worker) = setup(
                    json!({"messages":[{"role":"assistant", "content":"history"}], "chat_template_kwargs":args, "continue_final_message":continuation, "add_generation_prompt":!continuation}),
                    &[],
                );
                assert_eq!(worker.require_reasoning, thinking && !continuation);
                let (events, _) = process(&config, &ids("prefix"), 1);
                assert_eq!(
                    reasoning(&events),
                    if thinking && !continuation {
                        "prefix"
                    } else {
                        ""
                    }
                );
                assert_eq!(
                    text(&events),
                    if thinking && !continuation {
                        ""
                    } else {
                        "prefix"
                    }
                );
            }
        }
        let (config, worker) = setup(
            json!({"continue_final_message":true, "add_generation_prompt":false, "chat_template_kwargs":{"thinking":true}}),
            &[],
        );
        assert!(worker.require_reasoning);
        let (events, _) = process(&config, &ids("new assistant"), 1);
        assert_eq!(reasoning(&events), "new assistant");
    }

    #[tokio::test]
    async fn stream_to_unary_api_preserves_calls_and_zero_call_literals() {
        use dynamo_frontend_protocols::openai::{
            DeltaGeneratorExt, ParsingOptions, chat_completions::aggregator::DeltaAggregator,
        };
        use dynamo_runtime::{engine::AsyncEngineContextProvider, pipeline::Context};
        for (tokens, expected_text, expected_calls) in [
            (
                [ids("literal <ctrl3>�"), vec![248]].concat(),
                "literal <ctrl3>�",
                0,
            ),
            (
                [
                    vec![10],
                    ids("{\"name\":\"f\",\"arguments\":{\"x\":1}}"),
                    vec![11, 248],
                ]
                .concat(),
                "",
                1,
            ),
            (vec![35791, 248], "b", 0),
        ] {
            for chunk_size in [1, tokens.len()] {
                let (config, _) = setup(json!({}), &["ox"]);
                let request: NvCreateChatCompletionRequest = serde_json::from_value(
                    json!({"model":"neutral", "messages":[{"role":"user","content":"go"}]}),
                )
                .unwrap();
                let mut generator = request.response_generator("test".into());
                let context = Context::new(()).context();
                let source = futures::stream::iter(
                    tokens
                        .chunks(chunk_size)
                        .map(|chunk| {
                            Annotated::from_data(BackendOutput {
                                token_ids: chunk.to_vec(),
                                ..Default::default()
                            })
                        })
                        .collect::<Vec<_>>(),
                );
                let parsed: Vec<_> = parse_stream(source, config, context)
                    .map(|item| {
                        item.map_data(|data| {
                            generator
                                .choice_from_postprocessor(data)
                                .map_err(|error| error.to_string())
                        })
                    })
                    .collect()
                    .await;
                let response = DeltaAggregator::apply(
                    futures::stream::iter(parsed),
                    ParsingOptions::new(Some("ergo".into()), Some("ergo".into())),
                )
                .await
                .unwrap();
                let choice = &response.inner.choices[0];
                assert_eq!(
                    choice
                        .message
                        .content
                        .as_ref()
                        .and_then(|content| match content {
                            dynamo_protocols::types::ChatCompletionMessageContent::Text(text) =>
                                Some(text.as_str()),
                            _ => None,
                        })
                        .unwrap_or(""),
                    expected_text
                );
                assert_eq!(
                    choice.message.tool_calls.as_ref().map_or(0, Vec::len),
                    expected_calls
                );
            }
        }
    }
}
