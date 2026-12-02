// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::pin::Pin;
use std::sync::Arc;

use dynamo_frontend_protocols::types::{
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

pub async fn build_pipeline<Req, Resp>(
    card: &ModelDeploymentCard,
    engine: ExecutionContext,
    tokenizer: dynamo_tokenizers::Tokenizer,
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
    link_pipeline(engine, tokenizer, preprocessor)
}

type InputFrontend<Req, Resp> = Arc<ServiceFrontend<SingleIn<Req>, ManyOut<Annotated<Resp>>>>;

pub(crate) fn build_completions_pipeline(
    card: &ModelDeploymentCard,
    engine: ExecutionContext,
    tokenizer: dynamo_tokenizers::Tokenizer,
) -> anyhow::Result<InputFrontend<NvCreateCompletionRequest, NvCreateCompletionResponse>> {
    let preprocessor = OpenAIPreprocessor::new_for_completions(card.clone(), tokenizer.clone())?;
    link_pipeline(engine, tokenizer, preprocessor)
}

fn link_pipeline<Req, Resp>(
    engine: ExecutionContext,
    tokenizer: dynamo_tokenizers::Tokenizer,
    preprocessor: Arc<OpenAIPreprocessor>,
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

    Ok(frontend
        .link(preprocessor.forward_edge())?
        .link(backend.forward_edge())?
        .link(engine)?
        .link(backend.backward_edge())?
        .link(preprocessor.backward_edge())?
        .link_terminal(frontend)?)
}

#[cfg(test)]
mod tests {
    use dynamo_frontend_protocols::types::openai::chat_completions::{
        NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
    };
    use dynamo_frontend_protocols::worker::llm_backend::LLMEngineOutput;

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
            >(&card, Arc::new(UnusedEngine), tokenizer)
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
