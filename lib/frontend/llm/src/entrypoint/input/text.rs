// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::io::{ErrorKind, Write};
use std::time::Duration;

use async_trait::async_trait;
use dynamo_frontend_protocols::types::openai::chat_completions::{
    NvCreateChatCompletionRequest, OpenAIChatCompletionsStreamingEngine,
};
use dynamo_kv_router::plugins::host::RouterPlugins;
use dynamo_model_card::local_model::LocalModel;
use dynamo_model_card::request_template::RequestTemplate;
use dynamo_protocols::types::ChatCompletionMessageContent;
use dynamo_runtime::pipeline::Context;
use dynamo_runtime::{CancellationToken, DistributedRuntime};
use futures::StreamExt;

use crate::entrypoint::EngineConfig;
use crate::frontend_input::{
    FrontendInput, InProcessModelName, InputHost, InputSetup, run_frontend_input,
};

/// Max response tokens for each single query. Must be less than model context size.
/// TODO: Cmd line flag to overwrite this
const MAX_TOKENS: u32 = 8192;

/// How long a listed chat model may stay unservable. In a disaggregated
/// deployment a model is listed before its prefill router is active.
const ENGINE_READY_TIMEOUT: Duration = Duration::from_secs(120);

pub async fn run(
    distributed_runtime: DistributedRuntime,
    single_prompt: Option<String>,
    engine_config: EngineConfig,
) -> anyhow::Result<()> {
    run_with_plugins(
        distributed_runtime,
        single_prompt,
        engine_config,
        RouterPlugins::default(),
    )
    .await
}

pub(crate) async fn run_with_plugins(
    distributed_runtime: DistributedRuntime,
    single_prompt: Option<String>,
    engine_config: EngineConfig,
    plugins: RouterPlugins,
) -> anyhow::Result<()> {
    run_frontend_input(
        TextInput { single_prompt },
        distributed_runtime,
        engine_config,
        plugins,
        Vec::new(),
    )
    .await
}

/// Interactive chat on the terminal, or one prompt from stdin, as a frontend input.
struct TextInput {
    single_prompt: Option<String>,
}

#[async_trait]
impl FrontendInput for TextInput {
    fn name(&self) -> &'static str {
        "text"
    }

    fn configure(&self, _config: &LocalModel, setup: &mut InputSetup) -> anyhow::Result<()> {
        setup
            .in_process_model_name(InProcessModelName::Service)
            .disable_graceful_shutdown()
            .disable_frontend_load_publishing()
            .disable_rl_worker_discovery();
        Ok(())
    }

    async fn run(self: Box<Self>, host: InputHost) -> anyhow::Result<()> {
        let (service_name, engine) = chat_engine(&host).await?;
        main_loop(
            host.lifecycle().shutdown_token(),
            &service_name,
            engine,
            self.single_prompt,
            host.config().request_template(),
        )
        .await
    }
}

async fn chat_engine(
    host: &InputHost,
) -> anyhow::Result<(String, OpenAIChatCompletionsStreamingEngine)> {
    if !host.models_are_discovered() {
        let service_name = host.config().service_name().to_string();
        let engine = host.catalog().get_chat_completions_engine(&service_name)?;
        return Ok((service_name, engine));
    }

    tracing::info!("Waiting for remote model..");
    let service_name = host.wait_for_chat_model(ENGINE_READY_TIMEOUT).await?;
    tracing::info!("Connected to {service_name}");
    let engine = host.catalog().get_chat_completions_engine(&service_name)?;
    Ok((service_name, engine))
}

async fn main_loop(
    cancel_token: CancellationToken,
    service_name: &str,
    engine: OpenAIChatCompletionsStreamingEngine,
    mut initial_prompt: Option<String>,
    template: Option<RequestTemplate>,
) -> anyhow::Result<()> {
    if initial_prompt.is_none() {
        tracing::info!("Ctrl-c to exit");
    }
    let theme = dialoguer::theme::ColorfulTheme::default();

    // Initial prompt is from piped stdin.
    // We run that single prompt and exit
    let single = initial_prompt.is_some();
    let mut history = dialoguer::BasicHistory::default();
    let mut messages = vec![];
    while !cancel_token.is_cancelled() {
        // User input
        let prompt = match initial_prompt.take() {
            Some(p) => p,
            None => {
                let input_ui = dialoguer::Input::<String>::with_theme(&theme)
                    .history_with(&mut history)
                    .with_prompt("User");
                match input_ui.interact_text() {
                    Ok(prompt) => prompt,
                    Err(dialoguer::Error::IO(err)) => {
                        match err.kind() {
                            ErrorKind::Interrupted => {
                                // Ctrl-C
                                // Unfortunately I could not make dialoguer handle Ctrl-d
                            }
                            k => {
                                tracing::info!("IO error: {k}");
                            }
                        }
                        break;
                    }
                }
            }
        };

        // Construct messages
        let user_message = dynamo_protocols::types::ChatCompletionRequestMessage::User(
            dynamo_protocols::types::ChatCompletionRequestUserMessage {
                content: dynamo_protocols::types::ChatCompletionRequestUserMessageContent::Text(
                    prompt,
                ),
                name: None,
            },
        );
        messages.push(user_message);
        // Request
        let inner = dynamo_protocols::types::CreateChatCompletionRequestArgs::default()
            .messages(messages.clone())
            .model(
                template
                    .as_ref()
                    .map_or_else(|| service_name.to_string(), |t| t.model.clone()),
            )
            .stream(true)
            .max_completion_tokens(
                template
                    .as_ref()
                    .map_or(MAX_TOKENS, |t| t.max_completion_tokens),
            )
            .temperature(template.as_ref().map_or(0.7, |t| t.temperature))
            .n(1) // only generate one response
            .build()?;

        let req = NvCreateChatCompletionRequest {
            responses_tools: None,
            chat_template_tools: None,
            inner,
            common: Default::default(),
            nvext: None,
            chat_template_args: None,
            thinking: None,
            media_io_kwargs: None,
            return_tokens_as_token_ids: None,
            thinking_token_budget: None,
            preserve_thinking: None,
            unsupported_fields: Default::default(),
        };

        // Call the model
        let mut stream = match engine.generate(Context::new(req)).await {
            Ok(stream) => stream,
            Err(err) => {
                tracing::error!(%err, "Request failed.");
                continue;
            }
        };

        // Stream the output to stdout
        let mut stdout = std::io::stdout();
        let mut assistant_message = String::new();
        let mut assistant_reasoning = String::new();
        while let Some(item) = stream.next().await {
            if cancel_token.is_cancelled() {
                break;
            }
            match (item.data.as_ref(), item.event.as_deref()) {
                (Some(data), _) => {
                    // Normal case
                    let Some(chat_comp) = data.inner.choices.first() else {
                        continue;
                    };
                    if let Some(c) = &chat_comp.delta.content {
                        match c {
                            ChatCompletionMessageContent::Text(text) => {
                                let _ = stdout.write(text.as_bytes());
                                let _ = stdout.flush();
                                assistant_message += text;
                            }
                            ChatCompletionMessageContent::Parts(_) => {
                                // (ayushag) TODO: Handle multimodal content for multiturn conversations
                                // Multimodal content - for now just print a placeholder
                                let _ = stdout.write(b"[multimodal content]");
                                let _ = stdout.flush();
                            }
                        }
                    }
                    if let Some(reasoning) = &chat_comp.delta.reasoning_content {
                        assistant_reasoning += reasoning;
                    }
                    if let Some(reason) = chat_comp.finish_reason {
                        tracing::trace!("finish reason: {reason:?}");
                        break;
                    }
                }
                (None, Some("error")) => {
                    // There's only one error but we loop in case that changes
                    for err in item.comment.unwrap_or_default() {
                        tracing::error!("Engine error: {err}");
                    }
                }
                (None, Some(annotation)) => {
                    tracing::debug!("Annotation. {annotation}: {:?}", item.comment);
                }
                _ => {
                    unreachable!("Event from engine with no data, no error, no annotation.");
                }
            }
        }
        println!();

        let assistant_content =
            dynamo_protocols::types::ChatCompletionRequestAssistantMessageContent::Text(
                assistant_message,
            );

        let assistant_message = dynamo_protocols::types::ChatCompletionRequestMessage::Assistant(
            dynamo_protocols::types::ChatCompletionRequestAssistantMessage {
                content: Some(assistant_content),
                reasoning_content: (!assistant_reasoning.is_empty()).then_some(
                    dynamo_protocols::types::ReasoningContent::Text(assistant_reasoning),
                ),
                ..Default::default()
            },
        );
        messages.push(assistant_message);

        if single {
            break;
        }
    }
    println!();

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_discovery::engines::make_echo_engine;
    use dynamo_model_card::local_model::LocalModelBuilder;
    use dynamo_runtime::{Runtime, distributed::DistributedConfig};

    struct FindChatEngine {
        found: tokio::sync::oneshot::Sender<String>,
    }

    #[async_trait]
    impl FrontendInput for FindChatEngine {
        fn name(&self) -> &'static str {
            "find-chat-engine"
        }

        fn configure(&self, config: &LocalModel, setup: &mut InputSetup) -> anyhow::Result<()> {
            TextInput {
                single_prompt: None,
            }
            .configure(config, setup)
        }

        async fn run(self: Box<Self>, host: InputHost) -> anyhow::Result<()> {
            let (service_name, _engine) = chat_engine(&host).await?;
            let _ = self.found.send(service_name);
            Ok(())
        }
    }

    #[tokio::test]
    #[serial_test::serial(request_trace_lifecycle)]
    async fn the_text_input_finds_an_in_process_engine_under_its_service_name() {
        let model = LocalModelBuilder::default()
            .model_name(Some("Text Model".to_string()))
            .build()
            .await
            .unwrap();
        let service_name = model.service_name().to_string();
        let drt = DistributedRuntime::new(
            Runtime::from_current().unwrap(),
            DistributedConfig::process_local(),
        )
        .await
        .unwrap();
        let (found, name) = tokio::sync::oneshot::channel();

        run_frontend_input(
            FindChatEngine { found },
            drt,
            EngineConfig::InProcessText {
                engine: make_echo_engine(),
                model: Box::new(model),
            },
            RouterPlugins::default(),
            Vec::new(),
        )
        .await
        .unwrap();

        assert_eq!(name.await.unwrap(), service_name);
    }
}
