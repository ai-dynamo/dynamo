// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use crate::entrypoint::EngineConfig;
use dynamo_discovery::{ModelManager, ModelWatcher, engines::StreamingEngineAdapter};
use dynamo_frontend_protocols::types::{
    Annotated,
    openai::{
        chat_completions::{
            NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
            OpenAIChatCompletionsStreamingEngine,
        },
        completions::{NvCreateCompletionRequest, NvCreateCompletionResponse},
    },
};
use dynamo_frontend_protocols::worker::llm_backend::{BackendOutput, PreprocessedRequest};
use dynamo_metrics::request::Metrics;
use dynamo_model_card::{model_card::ModelDeploymentCard, request_template::RequestTemplate};
use dynamo_preprocessor::OpenAIPreprocessor;
use dynamo_preprocessor::backend::{Backend, ExecutionContext};
use dynamo_runtime::namespace::NamespaceFilter;
use dynamo_runtime::{
    DistributedRuntime,
    engine::{AsyncEngineStream, Data},
    pipeline::{Context, ManyOut, Operator, ServiceBackend, ServiceFrontend, SingleIn, Source},
};
use dynamo_shadow::{ShadowOrigin, ShadowTaps};

pub struct PreparedEngine {
    pub service_name: String,
    pub engine: OpenAIChatCompletionsStreamingEngine,
    pub inspect_template: bool,
    pub request_template: Option<RequestTemplate>,
}

/// Turns an EngineConfig into an OpenAI chat-completions and completions supported StreamingEngine.
pub async fn prepare_engine(
    distributed_runtime: DistributedRuntime,
    engine_config: EngineConfig,
) -> anyhow::Result<PreparedEngine> {
    // The dynamic arm builds its pipelines in a background watcher; a bad tap
    // config must fail here, not there.
    dynamo_shadow::taps(&distributed_runtime).await?;

    match engine_config {
        EngineConfig::Dynamic {
            model: local_model,
            prefill_load_estimator,
            ..
        } => {
            let model_manager = Arc::new(ModelManager::new());
            // Create metrics for migration tracking (not exposed via /metrics in Dynamic engine mode)
            let metrics = Arc::new(Metrics::new());
            let mut watcher = ModelWatcher::new(
                distributed_runtime.clone(),
                model_manager.clone(),
                local_model.router_config().clone(),
                local_model.migration_limit(),
                local_model.migration_max_seq_len(),
                None,
                prefill_load_estimator,
                metrics,
            );
            if !local_model.path().as_os_str().is_empty() {
                watcher.set_local_model_path(Some(local_model.path().to_path_buf()));
            }
            watcher.set_tokenizer_backend(local_model.runtime_config().tokenizer_backend);
            watcher.set_tokenizer_fallback_enabled(
                local_model.runtime_config().tokenizer_fallback_enabled,
            );
            let watch_obj = Arc::new(watcher);
            let namespace_filter = NamespaceFilter::from_namespace_and_prefix(
                local_model.namespace(),
                local_model.namespace_prefix(),
            );
            let discovery = distributed_runtime.discovery();
            let discovery_stream = discovery
                .list_and_watch(
                    namespace_filter.model_query(),
                    Some(distributed_runtime.primary_token().clone()),
                )
                .await?;
            let inner_watch_obj = watch_obj.clone();
            let _watcher_task = tokio::spawn(async move {
                inner_watch_obj
                    .watch(discovery_stream, namespace_filter)
                    .await;
            });
            tracing::info!("Waiting for remote model..");

            // TODO: We use the first model to appear, usually we have only one
            // We should add slash commands to text input `/model <name>` to choose,
            // '/models` to list, and notifications when models are added / removed.

            let model_service_name = watch_obj.wait_for_chat_model().await;
            tracing::info!("Connected to {model_service_name}");
            // In disaggregated deployments the model may be listed before the prefill
            // router is fully activated, causing a transient ModelUnavailable. Retry
            // with a timeout so the startup path doesn't fail during this cold-start
            // window, but also doesn't hang indefinitely on misconfiguration.
            let deadline = tokio::time::Instant::now() + Duration::from_secs(120);
            let engine = loop {
                match model_manager.get_chat_completions_engine(&model_service_name) {
                    Ok(engine) => break engine,
                    Err(dynamo_discovery::ModelManagerError::ModelUnavailable(_))
                        if tokio::time::Instant::now() < deadline =>
                    {
                        tracing::debug!(
                            model = %model_service_name,
                            "Model listed but not yet servable, waiting for prefill activation"
                        );
                        tokio::time::sleep(Duration::from_millis(500)).await;
                    }
                    Err(e) => return Err(e.into()),
                }
            };
            Ok(PreparedEngine {
                service_name: model_service_name,
                engine,
                inspect_template: false,
                request_template: local_model.request_template(),
            })
        }
        EngineConfig::InProcessText { engine, model, .. } => {
            let service_name = model.service_name().to_string();
            tracing::debug!("Model: {service_name} with engine pre-processing");
            let engine = Arc::new(StreamingEngineAdapter::new(engine));
            Ok(PreparedEngine {
                service_name,
                engine,
                inspect_template: false,
                request_template: model.request_template(),
            })
        }
        EngineConfig::InProcessTokens {
            engine: inner_engine,
            model,
            ..
        } => {
            let pipeline = build_pipeline::<
                NvCreateChatCompletionRequest,
                NvCreateChatCompletionStreamResponse,
            >(
                model.card(),
                inner_engine,
                model.card().tokenizer()?,
                dynamo_shadow::taps(&distributed_runtime).await?,
            )
            .await?;

            let service_name = model.service_name().to_string();
            tracing::debug!("Model: {service_name} with Dynamo pre-processing");
            Ok(PreparedEngine {
                service_name,
                engine: pipeline,
                inspect_template: true,
                request_template: model.request_template(),
            })
        }
    }
}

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
