// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::pin::Pin;
use std::sync::Arc;

use dynamo_discovery::types::{
    Annotated,
    openai::completions::{NvCreateCompletionRequest, NvCreateCompletionResponse},
};
use dynamo_frontend_protocols::worker::llm_backend::{BackendOutput, PreprocessedRequest};
use dynamo_model_card::model_card::ModelDeploymentCard;
use dynamo_preprocessor::OpenAIPreprocessor;
use dynamo_preprocessor::backend::{Backend, ExecutionContext};
use dynamo_runtime::{
    engine::{AsyncEngineStream, Data},
    pipeline::{Context, ManyOut, Operator, ServiceBackend, ServiceFrontend, SingleIn, Source},
};
use dynamo_shadow::{ShadowOrigin, ShadowTaps};

pub async fn build_pipeline<Req, Resp>(
    card: &ModelDeploymentCard,
    engine: ExecutionContext,
    tokenizer: dynamo_tokenizers::Tokenizer,
    shadow_taps: Option<ShadowTaps>,
) -> anyhow::Result<Arc<ServiceFrontend<SingleIn<Req>, ManyOut<Annotated<Resp>>>>>
where
    Req: Data,
    Resp: Data,
    OpenAIPreprocessor: Operator<
            Context<Req>,
            Pin<Box<dyn AsyncEngineStream<Annotated<Resp>>>>,
            Context<PreprocessedRequest>,
            Pin<Box<dyn AsyncEngineStream<Annotated<BackendOutput>>>>,
        >,
{
    // In-process cards have no model type, so the preprocessor skips this check, yet
    // `mistral` still selects `mistral_4`, which would drop every pre-v11 tool call.
    dynamo_frontend_protocols::openai::chat_completions::unified_parser::check_family_tokens(
        card.runtime_config.tool_call_parser.as_deref(),
        card.runtime_config.reasoning_parser.as_deref(),
        tokenizer.as_ref(),
    )?;
    let preprocessor =
        OpenAIPreprocessor::new_with_model_formatter(card.clone(), tokenizer.clone(), None, None)?;
    link_pipeline(engine, tokenizer, preprocessor, shadow_taps)
}

type InputFrontend<Req, Resp> = Arc<ServiceFrontend<SingleIn<Req>, ManyOut<Annotated<Resp>>>>;

pub(crate) fn build_completions_pipeline(
    card: &ModelDeploymentCard,
    engine: ExecutionContext,
    tokenizer: dynamo_tokenizers::Tokenizer,
    shadow_taps: Option<ShadowTaps>,
) -> anyhow::Result<InputFrontend<NvCreateCompletionRequest, NvCreateCompletionResponse>> {
    let preprocessor = OpenAIPreprocessor::new_for_completions(card.clone(), tokenizer.clone())?;
    link_pipeline(engine, tokenizer, preprocessor, shadow_taps)
}

fn link_pipeline<Req, Resp>(
    engine: ExecutionContext,
    tokenizer: dynamo_tokenizers::Tokenizer,
    preprocessor: Arc<OpenAIPreprocessor>,
    shadow_taps: Option<ShadowTaps>,
) -> anyhow::Result<InputFrontend<Req, Resp>>
where
    Req: Data,
    Resp: Data,
    OpenAIPreprocessor: Operator<
            Context<Req>,
            Pin<Box<dyn AsyncEngineStream<Annotated<Resp>>>>,
            Context<PreprocessedRequest>,
            Pin<Box<dyn AsyncEngineStream<Annotated<BackendOutput>>>>,
        >,
{
    let frontend = ServiceFrontend::<SingleIn<Req>, ManyOut<Annotated<Resp>>>::new();
    let preprocessor = preprocessor.into_operator();
    let backend = Backend::from_tokenizer(tokenizer).into_operator();
    let engine = ServiceBackend::from_engine(engine);

    // The tap sits where the public APIs have become one `PreprocessedRequest`.
    let shadow_tap = shadow_taps.as_ref().map(|taps| {
        dynamo_shadow::tap_for(taps, ShadowOrigin::of_request::<Req>())
            .into_operator_for::<BackendOutput>()
    });
    let detokenize = backend.forward_edge();
    let preprocessed = frontend.link(preprocessor.forward_edge())?;
    match &shadow_tap {
        Some(tap) => preprocessed
            .link(tap.forward_edge())?
            .link(detokenize.clone())?,
        None => preprocessed.link(detokenize.clone())?,
    };
    let generated = detokenize.link(engine)?.link(backend.backward_edge())?;
    let postprocess = preprocessor.backward_edge();
    match &shadow_tap {
        Some(tap) => generated
            .link(tap.backward_edge())?
            .link(postprocess.clone())?,
        None => generated.link(postprocess.clone())?,
    };
    Ok(postprocess.link_terminal(frontend)?)
}

#[cfg(test)]
mod tests {
    use dynamo_frontend_protocols::types::openai::chat_completions::{
        NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
    };
    use dynamo_frontend_protocols::worker::{FinishReason, llm_backend::LLMEngineOutput};

    use super::*;

    struct UnusedEngine;

    #[dynamo_runtime::pipeline::async_trait]
    impl
        dynamo_runtime::pipeline::AsyncEngine<
            SingleIn<PreprocessedRequest>,
            ManyOut<Annotated<LLMEngineOutput>>,
            dynamo_runtime::pipeline::Error,
        > for UnusedEngine
    {
        async fn generate(
            &self,
            _: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<LLMEngineOutput>>, dynamo_runtime::pipeline::Error> {
            unreachable!("building a pipeline sends no request")
        }
    }

    struct TokenChunks(Vec<Vec<u32>>);

    #[dynamo_runtime::pipeline::async_trait]
    impl
        dynamo_runtime::pipeline::AsyncEngine<
            SingleIn<PreprocessedRequest>,
            ManyOut<Annotated<LLMEngineOutput>>,
            dynamo_runtime::pipeline::Error,
        > for TokenChunks
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> anyhow::Result<ManyOut<Annotated<LLMEngineOutput>>> {
            use dynamo_runtime::pipeline::{AsyncEngineContextProvider, ResponseStream};

            let mut chunks: Vec<_> = self
                .0
                .iter()
                .map(|ids| LLMEngineOutput {
                    token_ids: ids.clone(),
                    log_probs: request
                        .output_options
                        .logprobs
                        .map(|_| vec![-0.5; ids.len()]),
                    ..Default::default()
                })
                .collect();
            chunks.last_mut().unwrap().finish_reason = Some(FinishReason::Stop);
            Ok(ResponseStream::new(
                Box::pin(futures::stream::iter(
                    chunks.into_iter().map(Annotated::from_data),
                )),
                request.context(),
            ))
        }
    }

    #[tokio::test]
    async fn reasoning_usage_estimator_counts_coalesced_qwen3_opener_like_split_tokens() {
        check_qwen3_opener_usage("<think>", false).await;
    }

    #[tokio::test]
    async fn reasoning_usage_estimator_uses_decoded_opener_when_vocab_lookup_misses() {
        check_qwen3_opener_usage("[THINK]", true).await;
    }

    async fn check_qwen3_opener_usage(opener_piece: &str, logprobs: bool) {
        use dynamo_runtime::pipeline::AsyncEngine;
        use futures::StreamExt;

        let mut card = ModelDeploymentCard::load_from_disk(
            "tests/data/sample-models/mock-llama-3.1-8b-instruct",
            None,
        )
        .unwrap();
        card.runtime_config.reasoning_parser = Some("qwen3".into());
        let config = serde_json::json!({
            "version": "1.0",
            "decoder": {"type": "Replace", "pattern": {"String": "[THINK]"}, "content": "<think>"},
            "model": {"type": "WordLevel", "unk_token": "<unk>",
                      "vocab": {"<unk>": 0, (opener_piece): 1, "\n": 2, "</think>": 3, "answer": 4, "<think>\n": 5}}
        });
        let tokenizer: Arc<dyn dynamo_tokenizers::traits::Tokenizer> =
            Arc::new(dynamo_tokenizers::HuggingFaceTokenizer::from_json(config).unwrap());
        assert_eq!(
            tokenizer.token_to_id("<think>").unwrap(),
            (opener_piece == "<think>").then_some(1)
        );
        assert_eq!(
            String::from(tokenizer.decode(&[1], false).unwrap()),
            "<think>"
        );

        for (case, chunks, expected) in [
            ("split opener", vec![vec![1], vec![2], vec![3], vec![4]], 2),
            ("coalesced opener", vec![vec![1, 2], vec![3], vec![4]], 2),
            // The first token itself contains reasoning, even though the text starts with <think>.
            (
                "opener and newline in one token",
                vec![vec![5, 2], vec![3], vec![4]],
                3,
            ),
        ] {
            let pipeline = build_pipeline::<
                NvCreateChatCompletionRequest,
                NvCreateChatCompletionStreamResponse,
            >(
                &card,
                Arc::new(TokenChunks(chunks)),
                tokenizer.clone().into(),
                None,
            )
            .await
            .unwrap();
            let request = serde_json::from_value(serde_json::json!({
                "model": "test-model", "messages": [{"role": "user", "content": "hi"}],
                "logprobs": logprobs
            }))
            .unwrap();
            let responses = pipeline
                .generate(Context::new(request))
                .await
                .unwrap()
                .collect::<Vec<_>>()
                .await;
            let usage = responses
                .iter()
                .rev()
                .find_map(|chunk| chunk.data.as_ref()?.inner.usage.as_ref())
                .unwrap();
            assert_eq!(usage.completion_tokens, 4);
            assert_eq!(
                usage
                    .completion_tokens_details
                    .as_ref()
                    .unwrap()
                    .reasoning_tokens,
                Some(expected),
                "{case}"
            );
        }
    }

    // The `mistral` parser needs `[ARGS]` unless DYN_PARSER_VERSION=1 selects the v1
    // parsers, which read the pre-v11 call format.
    #[tokio::test]
    async fn in_process_pipeline_rejects_pre_v11_mistral_tokenizer() {
        const MODE: &str = "DYN_TEST_IN_PROCESS_MISTRAL_MODE";
        let Ok(mode) = std::env::var(MODE) else {
            for mode in ["auto", "1"] {
                assert!(crate::test_utils::run_isolated(
                    concat!(
                        module_path!(),
                        "::in_process_pipeline_rejects_pre_v11_mistral_tokenizer"
                    ),
                    &[("DYN_PARSER_VERSION", mode), (MODE, mode)],
                ));
            }
            return;
        };
        for (fixture, has_args) in [("TinyLlama_v1.1", false), ("mock-mistral-tekken", true)] {
            let mut card = ModelDeploymentCard::load_from_disk(
                format!("tests/data/sample-models/{fixture}"),
                None,
            )
            .unwrap();
            card.runtime_config.tool_call_parser = Some("mistral".to_string());
            card.runtime_config.reasoning_parser = Some("mistral".to_string());
            let tokenizer = card.tokenizer().unwrap();
            let result = build_pipeline::<
                NvCreateChatCompletionRequest,
                NvCreateChatCompletionStreamResponse,
            >(&card, Arc::new(UnusedEngine), tokenizer, None)
            .await;
            if has_args || mode == "1" {
                result.unwrap();
            } else {
                let error = format!("{:#}", result.err().unwrap());
                assert!(error.contains("DYN_PARSER_VERSION=1"), "{fixture}: {error}");
            }
        }
    }
}
