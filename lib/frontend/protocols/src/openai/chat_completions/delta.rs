// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::HashSet, sync::Arc};

use super::{NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse};
use crate::{
    nvext::{NvExtProvider, NvExtResponseInput},
    openai::{
        convert_backend_top_logprobs,
        delta_common::{self, DeltaGeneratorOptions, DeltaGeneratorState},
        token_to_utf8_bytes,
    },
    request_state::tracker::RequestTracker,
    types::TokenIdType,
    worker,
};

impl NvCreateChatCompletionRequest {
    pub fn enable_usage_for_nonstreaming(&mut self, original_stream_flag: bool) {
        delta_common::enable_usage_for_nonstreaming(
            &mut self.inner.stream_options,
            original_stream_flag,
        );
    }

    pub fn response_generator(&self, request_id: String) -> DeltaGenerator {
        self.generator_with(self.inner.stream_options.as_ref(), request_id)
    }

    /// The generator for a request left as the client sent it. [`Self::response_generator`]
    /// expects [`Self::enable_usage_for_nonstreaming`] to have rewritten the request first;
    /// this applies the same rule without changing the request.
    pub fn response_generator_for_client_request(&self, request_id: String) -> DeltaGenerator {
        let streaming = self.inner.stream.unwrap_or(false);
        let mut stream_options = self.inner.stream_options;
        delta_common::enable_usage_for_nonstreaming(&mut stream_options, streaming);
        let mut generator = self.generator_with(stream_options.as_ref(), request_id);
        // SSE drops the root field, so a streaming client gets prompt logprobs through `nvext`.
        generator.should_return_prompt_logprobs &= !streaming;
        generator
    }

    fn generator_with(
        &self,
        stream_options: Option<&dynamo_protocols::types::ChatCompletionStreamOptions>,
        request_id: String,
    ) -> DeltaGenerator {
        let enable_logprobs =
            self.inner.logprobs.unwrap_or(false) || self.inner.top_logprobs.unwrap_or(0) > 0;
        let options = DeltaGeneratorOptions::new(
            stream_options,
            self.return_tokens_as_token_ids,
            enable_logprobs,
            self.nvext(),
        );
        let mut generator = DeltaGenerator::new(self.inner.model.clone(), options, request_id);
        generator.suppress_top_logprobs = self.inner.top_logprobs == Some(0);
        generator.should_return_prompt_logprobs = self.common.prompt_logprobs.is_some();
        generator
    }
}

/// Generates incremental chat completion responses in a streaming fashion.
pub struct DeltaGenerator {
    /// State shared with the text completion delta generator.
    state: DeltaGeneratorState,
    /// Optional service tier information for the response.
    service_tier: Option<dynamo_protocols::types::ServiceTierResponse>,
    /// Choice indices for which the assistant role has already been emitted.
    emitted_role_choices: HashSet<u32>,
    /// Parser-local call indices are scoped to a response choice.
    token_opened_calls: HashSet<(u32, usize)>,
    token_tool_choices: HashSet<u32>,
    suppress_top_logprobs: bool,
    tool_call_eos_enabled: bool,
    /// Whether the unary response should include prompt logprobs at its root.
    should_return_prompt_logprobs: bool,
    /// Prompt logprobs may arrive before the terminal backend delta.
    prompt_logprobs: Option<worker::llm_backend::PromptLogprobs>,
}

impl DeltaGenerator {
    pub fn new(model: String, options: DeltaGeneratorOptions, request_id: String) -> Self {
        Self {
            state: DeltaGeneratorState::new(
                format!("chatcmpl-{request_id}"),
                "chat.completion.chunk".to_string(),
                model,
                options,
            ),
            service_tier: None,
            emitted_role_choices: HashSet::new(),
            token_opened_calls: HashSet::new(),
            token_tool_choices: HashSet::new(),
            suppress_top_logprobs: false,
            tool_call_eos_enabled: false,
            should_return_prompt_logprobs: false,
            prompt_logprobs: None,
        }
    }

    /// Only the installed native turn grammar permits implicit tool termination.
    pub fn enable_tool_call_eos(&mut self, enabled: bool) {
        self.tool_call_eos_enabled = enabled;
    }

    /// Returns the request tracker. Tracking is enabled. For sharing with PreprocessedRequest.
    pub fn tracker(&self) -> Arc<RequestTracker> {
        self.state.tracker()
    }

    /// Updates the prompt token usage count.
    ///
    /// # Arguments
    /// * `isl` - Input Sequence Length. The number of prompt tokens used.
    pub fn update_isl(&mut self, isl: u32) {
        self.state.update_isl(isl);
    }

    pub fn create_logprobs(
        &self,
        tokens: Vec<worker::llm_backend::TokenType>,
        token_ids: &[TokenIdType],
        logprobs: Option<worker::llm_backend::LogProbs>,
        top_logprobs: Option<worker::llm_backend::TopLogprobs>,
    ) -> Option<dynamo_protocols::types::ChatChoiceLogprobs> {
        if !self.state.options().enable_logprobs || logprobs.is_none() {
            return None;
        }

        let toks = tokens
            .into_iter()
            .zip(token_ids)
            .map(|(token, token_id)| (token.unwrap_or_default(), *token_id))
            .collect::<Vec<(String, TokenIdType)>>();
        let tok_lps = toks
            .iter()
            .zip(logprobs.unwrap())
            .map(|(_, lp)| lp as f32)
            .collect::<Vec<f32>>();

        let return_as_ids = self.state.options().return_tokens_as_token_ids;
        let content = toks
            .iter()
            .zip(tok_lps)
            .enumerate()
            .map(|(index, ((t, tid), lp))| {
                let top_lps = top_logprobs
                    .as_ref()
                    .and_then(|positions| positions.get(index))
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                let token_str = if return_as_ids {
                    format!("token_id:{}", tid)
                } else {
                    t.clone()
                };
                // Only explicit zero disables alternatives. Preserve the fallback
                // for positive or omitted counts, even if backend data is missing.
                let converted = if self.suppress_top_logprobs {
                    Vec::new()
                } else {
                    convert_backend_top_logprobs(top_lps, t, *tid, lp, return_as_ids)
                };
                dynamo_protocols::types::ChatCompletionTokenLogprob {
                    token: token_str.clone(),
                    logprob: lp,
                    token_id: Some(*tid),
                    bytes: token_to_utf8_bytes(&token_str),
                    top_logprobs: converted,
                }
            })
            .collect();

        Some(dynamo_protocols::types::ChatChoiceLogprobs {
            content: Some(content),
            refusal: None,
        })
    }

    #[allow(deprecated)]
    pub fn create_choice(
        &mut self,
        index: u32,
        text: Option<String>,
        finish_reason: Option<dynamo_protocols::types::FinishReason>,
        logprobs: Option<dynamo_protocols::types::ChatChoiceLogprobs>,
    ) -> NvCreateChatCompletionStreamResponse {
        let delta = dynamo_protocols::types::ChatCompletionStreamResponseDelta {
            content: text.map(dynamo_protocols::types::ChatCompletionMessageContent::Text),
            function_call: None,
            tool_calls: None,
            role: self
                .emitted_role_choices
                .insert(index)
                .then_some(dynamo_protocols::types::Role::Assistant),
            refusal: None,
            reasoning_content: None,
        };

        let choice = dynamo_protocols::types::ChatChoiceStream {
            index,
            delta,
            finish_reason,
            logprobs,
        };

        let choices = vec![choice];
        // According to OpenAI spec: when stream_options.include_usage is true,
        // all intermediate chunks should have usage: null
        // The final usage chunk will be sent separately with empty choices
        NvCreateChatCompletionStreamResponse {
            message_boundary: None,
            inner: dynamo_protocols::types::CreateChatCompletionStreamResponse {
                id: self.state.id().to_string(),
                object: self.state.object().to_string(),
                created: self.state.created(),
                model: self.state.model().to_string(),
                system_fingerprint: self.state.system_fingerprint().cloned(),
                choices,
                usage: if self.state.is_usage_enabled() && self.state.is_continuous_usage_enabled()
                {
                    Some(self.get_usage())
                } else {
                    None
                },
                service_tier: self.service_tier.clone(),
            },
            nvext: None, // Will be populated by router layer if needed
            prompt_logprobs: None,
            llm_metrics: None,
            tool_call_completion: Vec::new(),
            model_eos: Vec::new(),
            token_parsed_choices: Vec::new(),
        }
    }

    /// Creates a final usage-only chunk for OpenAI compliance.
    /// This should be sent after the last content chunk when stream_options.include_usage is true.
    ///
    /// # Returns
    /// * A `CreateChatCompletionStreamResponse` with empty choices and usage stats.
    pub fn create_usage_chunk(&self) -> NvCreateChatCompletionStreamResponse {
        let usage = self.get_usage();

        NvCreateChatCompletionStreamResponse {
            message_boundary: None,
            inner: dynamo_protocols::types::CreateChatCompletionStreamResponse {
                id: self.state.id().to_string(),
                object: self.state.object().to_string(),
                created: self.state.created(),
                model: self.state.model().to_string(),
                system_fingerprint: self.state.system_fingerprint().cloned(),
                choices: vec![], // Empty choices for usage-only chunk
                usage: Some(usage),
                service_tier: self.service_tier.clone(),
            },
            nvext: None,
            prompt_logprobs: None,
            llm_metrics: None,
            tool_call_completion: Vec::new(),
            model_eos: Vec::new(),
            token_parsed_choices: Vec::new(),
        }
    }

    /// Check if usage tracking is enabled
    pub fn is_usage_enabled(&self) -> bool {
        self.state.is_usage_enabled()
    }

    /// Check if continuous usage tracking is enabled
    pub fn is_continuous_usage_enabled(&self) -> bool {
        self.state.is_continuous_usage_enabled()
    }

    pub fn get_usage(&self) -> dynamo_protocols::types::CompletionUsage {
        self.state.get_usage()
    }

    /// Keep each parser event in its own choice delta so channel order survives
    /// a backend chunk containing reasoning, visible text and complete calls.
    fn project_token_output(
        &mut self,
        response: &mut NvCreateChatCompletionStreamResponse,
        output: crate::request_state::token_parser::TokenParserOutput,
    ) -> anyhow::Result<()> {
        use dynamo_parsers_v2::UnifiedParserEvent;
        use dynamo_protocols::types::{
            ChatCompletionMessageContent, ChatCompletionMessageToolCallChunk, FunctionCallStream,
            FunctionType,
        };

        let mut template = response.inner.choices.remove(0);
        let index = template.index;
        let role = template.delta.role.take();
        let mut finish_reason = template.finish_reason.take();
        response.token_parsed_choices.push(index);
        if output.has_tool_calls {
            self.token_tool_choices.insert(index);
        }
        for event in output.events {
            let mut choice = template.clone();
            match event {
                UnifiedParserEvent::Text(text) if !text.is_empty() => {
                    choice.delta.content = Some(ChatCompletionMessageContent::Text(text));
                }
                UnifiedParserEvent::Reasoning(text) if !text.is_empty() => {
                    if output.separate_reasoning {
                        choice.delta.reasoning_content = Some(text);
                    } else {
                        choice.delta.content = Some(ChatCompletionMessageContent::Text(text));
                    }
                }
                UnifiedParserEvent::ToolCall(call) => {
                    let tool_index = u32::try_from(call.tool_index)?;
                    let first = self.token_opened_calls.insert((index, call.tool_index));
                    if call.complete {
                        self.token_tool_choices.insert(index);
                    }
                    response
                        .tool_call_completion
                        .push(super::ToolCallCompletion {
                            choice_index: index,
                            tool_index,
                            complete: call.complete,
                        });
                    choice.delta.tool_calls = Some(vec![ChatCompletionMessageToolCallChunk {
                        custom: None,
                        index: tool_index,
                        id: first.then(|| format!("call-{}", uuid::Uuid::new_v4())),
                        r#type: first.then_some(FunctionType::Function),
                        function: Some(FunctionCallStream {
                            name: first.then_some(call.name).flatten(),
                            arguments: Some(call.arguments),
                        }),
                    }]);
                }
                UnifiedParserEvent::MessageStart(_) | UnifiedParserEvent::MessageEnd => {
                    anyhow::bail!(
                        "token parser message phases require a boundary-aware projection"
                    );
                }
                UnifiedParserEvent::ToolCallAbandoned { .. } => {
                    anyhow::bail!("token parser tool abandonment requires a buffering projection");
                }
                UnifiedParserEvent::Text(_) | UnifiedParserEvent::Reasoning(_) => continue,
            }
            response.inner.choices.push(choice);
        }
        if finish_reason == Some(dynamo_protocols::types::FinishReason::Stop)
            && self.token_tool_choices.contains(&index)
        {
            finish_reason = Some(dynamo_protocols::types::FinishReason::ToolCalls);
        }
        if response.inner.choices.is_empty() {
            response.inner.choices.push(template);
        }
        response.inner.choices[0].delta.role = role;
        response.inner.choices.last_mut().unwrap().finish_reason = finish_reason;
        Ok(())
    }
}

/// Implements the [`crate::openai::DeltaGeneratorExt`] trait for [`DeltaGenerator`], allowing
/// it to transform backend responses into OpenAI-style streaming responses.
impl crate::openai::DeltaGeneratorExt<NvCreateChatCompletionStreamResponse> for DeltaGenerator {
    /// Converts a backend response into a structured OpenAI-style streaming response.
    ///
    /// * `delta` - The backend response containing generated text and metadata.
    fn choice_from_postprocessor(
        &mut self,
        mut delta: crate::worker::llm_backend::BackendOutput,
    ) -> anyhow::Result<NvCreateChatCompletionStreamResponse> {
        if let Err(error) = self
            .state
            .options()
            .response_fields
            .validate_metadata_upload_result(
                delta.finish_reason.as_ref(),
                delta.engine_data.as_deref(),
            )
        {
            self.state.tracker_ref().record_finish();
            return Err(error);
        }
        self.state.update_usage_from_backend_output(&delta);

        let token_output = delta.token_parser_output.take();
        // Raw model-token scores cannot yet be attributed to parsed call and
        // reasoning events. Request admission rejects Ergo logprobs.
        let logprobs = if token_output.is_some() {
            None
        } else {
            self.create_logprobs(
                delta.tokens,
                &delta.token_ids,
                delta.log_probs,
                delta.top_logprobs,
            )
        };

        // Map backend finish reasons to OpenAI's finish reasons.
        let finish_reason = match delta.finish_reason.as_ref() {
            Some(worker::FinishReason::EoS) => Some(dynamo_protocols::types::FinishReason::Stop),
            Some(worker::FinishReason::Stop) => Some(dynamo_protocols::types::FinishReason::Stop),
            Some(worker::FinishReason::Length) => {
                Some(dynamo_protocols::types::FinishReason::Length)
            }
            Some(worker::FinishReason::Cancelled) => {
                Some(dynamo_protocols::types::FinishReason::Stop)
            }
            Some(worker::FinishReason::ContentFilter) => {
                Some(dynamo_protocols::types::FinishReason::ContentFilter)
            }
            Some(worker::FinishReason::Error(err_msg)) => {
                return Err(anyhow::anyhow!(err_msg.clone()));
            }
            None => None,
        };
        let stop_reason = delta.stop_reason.clone();

        // Create the streaming response.
        let index = delta.index.unwrap_or(0);
        let text = if token_output.is_some() {
            None
        } else {
            delta.text
        };
        let mut stream_response = self.create_choice(index, text, finish_reason, logprobs);
        if let Some(output) = token_output {
            self.project_token_output(&mut stream_response, *output)?;
        }
        if self.tool_call_eos_enabled && delta.finish_reason == Some(worker::FinishReason::EoS) {
            stream_response.model_eos.push(index);
        }

        // Record finish for timing/ITL accounting even when timing is not returned to the client.
        // Kept at call site because it's a side effect on the tracker — not a gating decision.
        if finish_reason.is_some() {
            self.state.tracker_ref().record_finish();
        }

        // Build the nvext response payload via the shared gating helper on
        // `NvExtResponseFieldSelection` (see `nvext.rs`). Both chat and
        // completions delta generators go through the same helper so the gating
        // rules stay in one place.
        let include_root_prompt_logprobs = self.should_return_prompt_logprobs;
        let include_nvext_prompt_logprobs = self.state.options().response_fields.prompt_logprobs;
        if self.prompt_logprobs.is_none()
            && (include_root_prompt_logprobs || include_nvext_prompt_logprobs)
        {
            self.prompt_logprobs = worker::llm_backend::prompt_logprobs_from_engine_data(
                delta.engine_data.as_deref(),
            )?;
        }
        let prompt_logprobs_payload = finish_reason
            .is_some()
            .then(|| self.prompt_logprobs.take())
            .flatten();
        let (root_prompt_logprobs, nvext_prompt_logprobs) =
            match (include_root_prompt_logprobs, include_nvext_prompt_logprobs) {
                (true, true) => {
                    let root = prompt_logprobs_payload.map(Arc::new);
                    let nvext = root.as_deref().cloned();
                    (root, nvext)
                }
                (true, false) => (prompt_logprobs_payload.map(Arc::new), None),
                (false, true) => (None, prompt_logprobs_payload),
                (false, false) => (None, None),
            };
        stream_response.prompt_logprobs = root_prompt_logprobs;
        let completion_token_ids_slice: &[u32] = &delta.token_ids;
        if let Some(nvext_response) =
            self.state
                .options()
                .response_fields
                .build_response_nvext(NvExtResponseInput {
                    tracker: Some(self.state.tracker_ref()),
                    finish_reason: delta.finish_reason.as_ref(),
                    engine_data: delta.engine_data.map(|data| *data),
                    stop_reason,
                    completion_token_ids: Some(completion_token_ids_slice),
                    prompt_logprobs: nvext_prompt_logprobs,
                })
            && let Ok(nvext_json) = serde_json::to_value(&nvext_response)
        {
            stream_response.nvext = Some(nvext_json);
            if let Some(ref info) = nvext_response.worker_id {
                tracing::debug!(
                    "Injected worker_id into chat completion nvext: prefill={:?}, decode={:?}",
                    info.prefill_worker_id,
                    info.decode_worker_id
                );
            }
            if let Some(ref tokens) = nvext_response.token_ids {
                tracing::debug!(
                    "Injected token_ids into chat completion nvext: {} tokens",
                    tokens.len()
                );
            }
            if let Some(ref tokens) = nvext_response.completion_token_ids {
                tracing::debug!(
                    "Injected completion_token_ids into chat completion nvext: {} tokens",
                    tokens.len()
                );
            }
        }

        Ok(stream_response)
    }

    fn get_isl(&self) -> Option<u32> {
        Some(self.state.get_isl())
    }

    fn create_usage_chunk(&self) -> NvCreateChatCompletionStreamResponse {
        DeltaGenerator::create_usage_chunk(self)
    }

    fn is_usage_enabled(&self) -> bool {
        DeltaGenerator::is_usage_enabled(self)
    }

    fn is_continuous_usage_enabled(&self) -> bool {
        DeltaGenerator::is_continuous_usage_enabled(self)
    }

    fn get_usage(&self) -> dynamo_protocols::types::CompletionUsage {
        DeltaGenerator::get_usage(self)
    }

    fn tracker(&self) -> Option<Arc<RequestTracker>> {
        Some(self.state.tracker())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn token_projection_rejects_tool_abandonment_without_sending_a_partial_response() {
        use crate::request_state::token_parser::TokenParserOutput;
        use dynamo_parsers_v2::UnifiedParserEvent;

        let mut generator = create_test_request().response_generator("token-abandon".into());
        let mut backend = final_backend_output();
        backend.token_parser_output = Some(Box::new(TokenParserOutput {
            events: vec![UnifiedParserEvent::ToolCallAbandoned { tool_index: 0 }],
            separate_reasoning: true,
            has_tool_calls: false,
        }));
        let error = generator.choice_from_postprocessor(backend).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("requires a buffering projection")
        );
    }

    #[test]
    fn token_parser_projection_preserves_event_order_and_completed_calls() {
        use crate::request_state::token_parser::TokenParserOutput;
        use dynamo_parsers_v2::{ToolCallDelta, UnifiedParserEvent};
        use dynamo_protocols::types::{ChatCompletionMessageContent, FinishReason};

        for separate_reasoning in [false, true] {
            let mut generator = create_test_request().response_generator("token-order".into());
            let mut backend = final_backend_output();
            backend.token_parser_output = Some(Box::new(TokenParserOutput {
                events: vec![
                    UnifiedParserEvent::Text("A".into()),
                    UnifiedParserEvent::Reasoning("B".into()),
                    UnifiedParserEvent::ToolCall(ToolCallDelta {
                        tool_index: 0,
                        name: Some("f".into()),
                        arguments: "{}".into(),
                        complete: true,
                    }),
                    UnifiedParserEvent::Text("C".into()),
                ],
                separate_reasoning,
                has_tool_calls: true,
            }));
            let response = generator.choice_from_postprocessor(backend).unwrap();
            assert_eq!(response.token_parsed_choices, vec![0]);
            let choices = &response.inner.choices;
            assert_eq!(choices.len(), 4);
            assert_eq!(
                choices[0].delta.content,
                Some(ChatCompletionMessageContent::Text("A".into()))
            );
            if separate_reasoning {
                assert_eq!(choices[1].delta.reasoning_content.as_deref(), Some("B"));
            } else {
                assert_eq!(
                    choices[1].delta.content,
                    Some(ChatCompletionMessageContent::Text("B".into()))
                );
            }
            let call = &choices[2].delta.tool_calls.as_ref().unwrap()[0];
            assert!(call.id.as_deref().unwrap().starts_with("call-"));
            assert_eq!(call.function.as_ref().unwrap().name.as_deref(), Some("f"));
            assert_eq!(
                response.tool_call_completion,
                vec![super::super::ToolCallCompletion {
                    choice_index: 0,
                    tool_index: 0,
                    complete: true,
                }]
            );
            assert_eq!(
                choices[3].delta.content,
                Some(ChatCompletionMessageContent::Text("C".into()))
            );
            assert_eq!(choices[3].finish_reason, Some(FinishReason::ToolCalls));
            assert!(
                choices[..3]
                    .iter()
                    .all(|choice| choice.finish_reason.is_none())
            );
            assert!(
                choices[1..]
                    .iter()
                    .all(|choice| choice.delta.role.is_none())
            );
            assert!(choices.iter().all(|choice| choice.logprobs.is_none()));

            // Clients see one choice per chunk, in channel order (SGLang's native shape).
            let mut with_usage = response.clone();
            with_usage.inner.usage = Some(
                serde_json::from_value(serde_json::json!({
                    "prompt_tokens": 1, "completion_tokens": 4, "total_tokens": 5
                }))
                .unwrap(),
            );
            with_usage.nvext = Some(serde_json::json!({"marker": true}));
            with_usage.llm_metrics = Some(Default::default());
            let parts = super::super::split_stream_choices(
                dynamo_error::annotated::Annotated::from_data(with_usage),
            )
            .collect::<Vec<_>>();
            assert_eq!(parts.len(), 4);
            let split: Vec<_> = parts
                .iter()
                .map(|part| part.data.as_ref().unwrap())
                .collect();
            assert!(split.iter().all(|data| data.inner.choices.len() == 1));
            for (data, expected) in split.iter().zip(choices) {
                assert_eq!(&data.inner.choices[0], expected);
            }
            assert!(split[..3].iter().all(|data| data.inner.usage.is_none()));
            assert!(split[..3].iter().all(|data| data.nvext.is_none()));
            assert!(split[0].llm_metrics.is_some());
            assert!(split[1..].iter().all(|data| data.llm_metrics.is_none()));
            assert!(
                split[1..]
                    .iter()
                    .all(|data| data.tool_call_completion.is_empty())
            );
            assert_eq!(split[3].inner.usage.as_ref().unwrap().total_tokens, 5);
            assert!(split[3].nvext.is_some());
            assert!(split.iter().all(|data| data.inner.id == response.inner.id));

            let mut terminal = final_backend_output();
            terminal.token_parser_output = Some(Box::new(TokenParserOutput {
                events: vec![],
                separate_reasoning,
                has_tool_calls: true,
            }));
            terminal.finish_reason = Some(worker::FinishReason::Length);
            let response = generator.choice_from_postprocessor(terminal).unwrap();
            assert_eq!(
                response.inner.choices[0].finish_reason,
                Some(FinishReason::Length)
            );
        }
    }

    #[test]
    fn token_parser_empty_call_history_keeps_stop_and_marker_is_frontend_only() {
        let mut generator = create_test_request().response_generator("token-no-calls".into());
        let mut backend = final_backend_output();
        backend.token_parser_output = Some(Box::new(
            crate::request_state::token_parser::TokenParserOutput {
                events: vec![],
                separate_reasoning: true,
                has_tool_calls: false,
            },
        ));
        assert!(
            serde_json::to_value(&backend)
                .unwrap()
                .get("token_parser_output")
                .is_none()
        );
        let response = generator.choice_from_postprocessor(backend).unwrap();
        assert_eq!(
            response.inner.choices[0].finish_reason,
            Some(dynamo_protocols::types::FinishReason::Stop)
        );
        assert!(
            serde_json::to_value(response)
                .unwrap()
                .get("token_parsed_choices")
                .is_none()
        );
    }
    use super::*;
    use crate::openai::DeltaGeneratorExt;
    use crate::{
        request_state::tracker::WORKER_TYPE_PREFILL,
        worker::{self, llm_backend::BackendOutput},
    };
    use dynamo_protocols::types::{
        ChatCompletionRequestMessage, ChatCompletionRequestUserMessage,
        ChatCompletionRequestUserMessageContent, CompletionTokensDetails, CompletionUsage,
        CreateChatCompletionRequest,
    };

    fn create_test_request() -> NvCreateChatCompletionRequest {
        let messages = vec![ChatCompletionRequestMessage::User(
            ChatCompletionRequestUserMessage {
                content: ChatCompletionRequestUserMessageContent::Text("test".to_string()),
                name: None,
            },
        )];

        NvCreateChatCompletionRequest {
            inner: CreateChatCompletionRequest {
                model: "test-model".to_string(),
                messages,
                stream: Some(false),
                stream_options: None,
                ..Default::default()
            },
            common: Default::default(),
            nvext: None,
            chat_template_args: None,
            thinking: None,
            media_io_kwargs: None,
            return_tokens_as_token_ids: None,
            unsupported_fields: Default::default(),
            ..Default::default()
        }
    }

    #[test]
    fn model_eos_requires_an_installed_turn_grammar() {
        for (enabled, reason) in [
            (false, worker::FinishReason::EoS),
            (true, worker::FinishReason::EoS),
            (true, worker::FinishReason::Stop),
            (true, worker::FinishReason::Length),
            (true, worker::FinishReason::Cancelled),
        ] {
            let mut generator = create_test_request().response_generator("eos".into());
            generator.enable_tool_call_eos(enabled);
            let mut output = final_backend_output();
            output.finish_reason = Some(reason.clone());
            let response = generator.choice_from_postprocessor(output).unwrap();
            assert_eq!(
                response.model_eos.contains(&0),
                enabled && reason == worker::FinishReason::EoS
            );
        }
    }

    #[test]
    fn test_enable_usage_for_nonstreaming_enables_usage() {
        // Test that non-streaming requests get usage enabled
        let mut request = create_test_request();
        assert!(request.inner.stream_options.is_none());

        request.enable_usage_for_nonstreaming(false); // false = non-streaming

        assert!(
            request.inner.stream_options.is_some(),
            "Non-streaming request should have stream_options created"
        );
        assert!(
            request.inner.stream_options.unwrap().include_usage,
            "Non-streaming request should have include_usage=true for OpenAI compliance"
        );
        assert!(
            !request.inner.stream_options.unwrap().continuous_usage_stats,
            "Non-streaming request should have continuous_usage_stats=false for OpenAI compliance"
        );
    }

    #[test]
    fn test_enable_usage_for_nonstreaming_ignores_streaming() {
        // Test that streaming requests are not modified
        let mut request = create_test_request();
        assert!(request.inner.stream_options.is_none());

        request.enable_usage_for_nonstreaming(true); // true = streaming

        assert!(
            request.inner.stream_options.is_none(),
            "Streaming request should not have stream_options modified"
        );
    }

    fn make_request_with_nvext(nvext: crate::nvext::NvExt) -> NvCreateChatCompletionRequest {
        let mut request = create_test_request();
        request.nvext = Some(nvext);
        request
    }

    fn final_backend_output() -> BackendOutput {
        BackendOutput {
            token_ids: vec![1],
            tokens: vec![Some("hello".to_string())],
            text: Some("hello".to_string()),
            cum_log_probs: None,
            log_probs: None,
            top_logprobs: None,
            finish_reason: Some(worker::FinishReason::Stop),
            stop_reason: None,
            index: Some(0),
            completion_usage: None,
            disaggregated_params: None,
            worker_trace_link: None,
            // routed_experts rides the engine's opaque passthrough.
            engine_data: Some(Box::new(serde_json::json!({
                "routed_experts": {"layer_0": [1, 3]}
            }))),
            encoder_result: None,
            routing_data: None,
            jailed_text: None,
            token_parser_output: None,
        }
    }

    #[test]
    fn test_response_identity_matches_chat_completion_protocol() {
        let request = create_test_request();
        let mut generator = request.response_generator("request-id".to_string());

        let response = generator.create_choice(0, None, None, None);

        assert_eq!(response.inner.id, "chatcmpl-request-id");
        assert_eq!(response.inner.object, "chat.completion.chunk");
        assert_eq!(response.inner.model, "test-model");
    }

    #[test]
    fn test_completion_token_details_are_propagated_from_backend_usage() {
        let request = create_test_request();
        let mut generator = request.response_generator("req-token-details".to_string());

        let mut backend_output = final_backend_output();
        backend_output.completion_usage = Some(CompletionUsage {
            prompt_tokens: 5,
            completion_tokens: 1,
            total_tokens: 6,
            prompt_tokens_details: None,
            completion_tokens_details: Some(CompletionTokensDetails {
                reasoning_tokens: Some(3),
                ..Default::default()
            }),
        });

        generator
            .choice_from_postprocessor(backend_output)
            .expect("choice generation");

        let usage = generator.get_usage();
        let completion_details = usage
            .completion_tokens_details
            .expect("completion token details should be propagated");

        assert_eq!(completion_details.reasoning_tokens, Some(3));
    }

    #[test]
    fn test_role_is_emitted_once_per_choice() {
        let request = create_test_request();
        let mut generator = request.response_generator("req-stream-role".to_string());

        let first_choice_zero = generator
            .choice_from_postprocessor(final_backend_output())
            .expect("first choice 0 generation");

        let mut choice_one_output = final_backend_output();
        choice_one_output.index = Some(1);
        let first_choice_one = generator
            .choice_from_postprocessor(choice_one_output)
            .expect("first choice 1 generation");

        let second_choice_zero = generator
            .choice_from_postprocessor(final_backend_output())
            .expect("second choice 0 generation");

        let mut choice_one_output = final_backend_output();
        choice_one_output.index = Some(1);
        let second_choice_one = generator
            .choice_from_postprocessor(choice_one_output)
            .expect("second choice 1 generation");

        assert_eq!(
            first_choice_zero.inner.choices[0].delta.role,
            Some(dynamo_protocols::types::Role::Assistant)
        );
        assert_eq!(
            first_choice_one.inner.choices[0].delta.role,
            Some(dynamo_protocols::types::Role::Assistant)
        );
        assert_eq!(second_choice_zero.inner.choices[0].delta.role, None);
        assert_eq!(second_choice_one.inner.choices[0].delta.role, None);
    }

    #[test]
    fn test_chat_logprobs_include_backend_token_id() {
        let mut request = create_test_request();
        request.inner.logprobs = Some(true);
        let mut generator = request.response_generator("req-logprob-token-id".to_string());
        let mut output = final_backend_output();
        output.log_probs = Some(vec![-0.5]);
        output.top_logprobs = Some(vec![vec![]]);

        let response = generator
            .choice_from_postprocessor(output)
            .expect("choice generation");

        let logprob = &response.inner.choices[0]
            .logprobs
            .as_ref()
            .expect("logprobs")
            .content
            .as_ref()
            .expect("logprob content")[0];
        assert_eq!(logprob.token_id, Some(1));

        let response_json = serde_json::to_value(response).expect("serialize response");
        assert_eq!(
            response_json["choices"][0]["logprobs"]["content"][0]["token_id"],
            1
        );
    }

    #[test]
    fn test_chat_logprobs_without_top_logprobs_include_sampled_token() {
        let mut request = create_test_request();
        request.inner.logprobs = Some(true);
        let mut generator = request.response_generator("req-sampled-logprob".to_string());
        let mut output = final_backend_output();
        output.log_probs = Some(vec![-0.5]);
        output.top_logprobs = None;

        let response = generator
            .choice_from_postprocessor(output)
            .expect("choice generation");

        let content = response.inner.choices[0]
            .logprobs
            .as_ref()
            .expect("logprobs")
            .content
            .as_ref()
            .expect("logprob content");
        assert_eq!(content.len(), 1);
        assert_eq!(content[0].token_id, Some(1));
        assert_eq!(content[0].logprob, -0.5);
    }

    #[test]
    fn test_chat_logprobs_zero_top_ignores_backend_alternatives() {
        for return_as_ids in [false, true] {
            let mut request = create_test_request();
            request.inner.logprobs = Some(true);
            request.inner.top_logprobs = Some(0);
            request.return_tokens_as_token_ids = Some(return_as_ids);
            let generator = request.response_generator("req-logprobs-mixed-top".to_string());
            let candidate = worker::llm_backend::TopLogprob {
                rank: 1,
                token_id: 1,
                token: Some("hello".to_string()),
                logprob: -0.5,
                bytes: Some(b"hello".to_vec()),
            };
            let tokens = ["hello", " world", "!"];
            let chosen_logprobs = [-0.5, -0.25, -0.125];
            let content = generator
                .create_logprobs(
                    tokens.iter().map(|token| Some((*token).into())).collect(),
                    &[1, 2, 3],
                    Some(chosen_logprobs.to_vec()),
                    Some(vec![vec![candidate], vec![]]),
                )
                .expect("chosen-token logprobs")
                .content
                .expect("chosen-token content");
            assert_eq!(content.len(), tokens.len());
            for (index, entry) in content.iter().enumerate() {
                let expected_token = if return_as_ids {
                    format!("token_id:{}", index + 1)
                } else {
                    tokens[index].to_string()
                };
                assert_eq!(entry.token, expected_token);
                assert_eq!(entry.token_id, Some(index as u32 + 1));
                assert_eq!(entry.logprob, chosen_logprobs[index] as f32);
                assert_eq!(entry.bytes, token_to_utf8_bytes(&expected_token));
                assert!(entry.top_logprobs.is_empty());
            }
        }
    }

    fn assert_chat_logprobs_missing_alternatives_keep_fallback(requested_top: Option<u8>) {
        let candidate = worker::llm_backend::TopLogprob {
            rank: 1,
            token_id: 1,
            token: Some("hello".to_string()),
            logprob: -0.5,
            bytes: Some(b"hello".to_vec()),
        };
        for top_logprobs in [
            None,
            Some(vec![]),
            Some(vec![vec![], vec![], vec![]]),
            Some(vec![vec![candidate], vec![]]),
        ] {
            for return_as_ids in [false, true] {
                let mut request = create_test_request();
                request.inner.logprobs = Some(true);
                request.inner.top_logprobs = requested_top;
                request.return_tokens_as_token_ids = Some(return_as_ids);
                let generator = request.response_generator("req-logprobs-fallback".to_string());
                let tokens = ["hello", " world", "!"];
                let chosen_logprobs = [-0.5, -0.25, -0.125];
                let content = generator
                    .create_logprobs(
                        tokens.iter().map(|token| Some((*token).into())).collect(),
                        &[1, 2, 3],
                        Some(chosen_logprobs.to_vec()),
                        top_logprobs.clone(),
                    )
                    .expect("chosen-token logprobs")
                    .content
                    .expect("chosen-token content");
                assert_eq!(content.len(), tokens.len());
                for (index, entry) in content.iter().enumerate() {
                    let expected_token = if return_as_ids {
                        format!("token_id:{}", index + 1)
                    } else {
                        tokens[index].to_string()
                    };
                    assert_eq!(entry.token, expected_token);
                    assert_eq!(entry.token_id, Some(index as u32 + 1));
                    assert_eq!(entry.logprob, chosen_logprobs[index] as f32);
                    assert_eq!(entry.bytes, token_to_utf8_bytes(&expected_token));
                    assert_eq!(entry.top_logprobs.len(), 1);
                    let fallback = &entry.top_logprobs[0];
                    assert_eq!(fallback.token, entry.token);
                    assert_eq!(fallback.logprob, entry.logprob);
                    assert_eq!(fallback.bytes, entry.bytes);
                }
            }
        }
    }

    #[test]
    fn test_chat_logprobs_positive_top_missing_alternatives_keep_fallback() {
        assert_chat_logprobs_missing_alternatives_keep_fallback(Some(1));
    }

    #[test]
    fn test_chat_logprobs_omitted_top_missing_alternatives_keep_fallback() {
        assert_chat_logprobs_missing_alternatives_keep_fallback(None);
    }

    #[test]
    fn test_chat_logprobs_nonempty_alternatives_unchanged() {
        let mut request = create_test_request();
        request.inner.logprobs = Some(true);
        request.inner.top_logprobs = Some(1);
        let generator = request.response_generator("req-logprobs-top-control".to_string());
        let candidates = vec![worker::llm_backend::TopLogprob {
            rank: 1,
            token_id: 2,
            token: Some("hi".to_string()),
            logprob: -0.25,
            bytes: Some(b"hi".to_vec()),
        }];
        let expected = convert_backend_top_logprobs(&candidates, "hello", 1, -0.5, false);
        let logprobs = generator
            .create_logprobs(
                vec![Some("hello".into())],
                &[1],
                Some(vec![-0.5]),
                Some(vec![candidates]),
            )
            .expect("chosen-token logprobs");
        let content = logprobs.content.expect("chosen-token content");
        assert_eq!(content.len(), 1);
        assert_eq!(
            serde_json::to_value(&content[0].top_logprobs).unwrap(),
            serde_json::to_value(expected).unwrap()
        );
    }

    fn create_test_request_with_extra_fields(fields: Vec<String>) -> NvCreateChatCompletionRequest {
        let messages = vec![ChatCompletionRequestMessage::User(
            ChatCompletionRequestUserMessage {
                content: ChatCompletionRequestUserMessageContent::Text("test".to_string()),
                name: None,
            },
        )];

        NvCreateChatCompletionRequest {
            inner: CreateChatCompletionRequest {
                model: "test-model".to_string(),
                messages,
                stream: Some(true),
                stream_options: None,
                ..Default::default()
            },
            common: Default::default(),
            nvext: Some(
                crate::nvext::NvExt::builder()
                    .extra_fields(fields)
                    .build()
                    .unwrap(),
            ),
            chat_template_args: None,
            thinking: None,
            media_io_kwargs: None,
            return_tokens_as_token_ids: None,
            unsupported_fields: Default::default(),
            ..Default::default()
        }
    }

    fn make_backend_output_with_engine_data() -> crate::worker::llm_backend::BackendOutput {
        crate::worker::llm_backend::BackendOutput {
            token_ids: vec![42],
            tokens: vec![Some("hello".to_string())],
            text: Some("hello".to_string()),
            cum_log_probs: None,
            log_probs: None,
            top_logprobs: None,
            finish_reason: Some(crate::worker::FinishReason::Stop),
            stop_reason: None,
            index: Some(0),
            completion_usage: None,
            disaggregated_params: None,
            encoder_result: None,
            worker_trace_link: None,
            engine_data: Some(Box::new(serde_json::json!({
                "kv_transfer_time_ms": 12.3,
                "disaggregated_kv_transfer_time_ms": 8.1,
                "prefill_compute_time_ms": 45.6
            }))),
            routing_data: None,
            jailed_text: None,
            token_parser_output: None,
        }
    }

    #[test]
    fn test_plain_request_without_extra_fields_omits_nvext() {
        let request = create_test_request();
        let mut generator = request.response_generator("req-no-nvext".to_string());
        generator
            .tracker()
            .record_worker(42, Some(0), WORKER_TYPE_PREFILL);

        let response = generator
            .choice_from_postprocessor(final_backend_output())
            .expect("choice generation");

        assert!(response.nvext.is_none());
    }

    #[test]
    fn metadata_upload_chat_result_is_opaque_and_required() {
        let nvext = serde_json::from_value(serde_json::json!({"metadata_upload": {"kind": "generation_artifact", "contents": [], "mode": "inline_base64"}})).unwrap();
        let request = make_request_with_nvext(nvext);
        let mut generator = request.response_generator("artifact-result".into());
        assert!(generator.tracker().total_time_ms().is_none());
        assert!(
            generator
                .choice_from_postprocessor(final_backend_output())
                .is_err()
        );
        assert!(generator.tracker().total_time_ms().is_some());
        let mut output = final_backend_output();
        let result = serde_json::json!({"kind": "generation_artifact", "mode": "inline_base64", "inline": {"encoding": "base64", "data": "AQI="}, "backend_specific": {"a": [1, 2]}});
        output.engine_data = Some(Box::new(serde_json::json!({"metadata_upload": result})));
        let response = generator.choice_from_postprocessor(output).unwrap();
        assert_eq!(response.nvext.unwrap()["metadata_upload"], result);

        let mut malformed = final_backend_output();
        malformed.engine_data = Some(Box::new(
            serde_json::json!({"metadata_upload": {"kind": "generation_artifact", "mode": {"inline_base64": null}}}),
        ));
        assert!(
            request
                .response_generator("artifact-malformed".into())
                .choice_from_postprocessor(malformed)
                .is_err()
        );

        let mut cancelled = final_backend_output();
        cancelled.finish_reason = Some(worker::FinishReason::Cancelled);
        cancelled.engine_data = None;
        let response = request
            .response_generator("artifact-cancelled".into())
            .choice_from_postprocessor(cancelled)
            .expect("cancellation must not require an artifact receipt");
        let wire = serde_json::to_value(response).unwrap();
        assert_eq!(wire["choices"][0]["finish_reason"], "stop");
    }

    #[tokio::test]
    async fn test_prompt_logprobs_emit_on_unary_root_with_optional_nvext() {
        let expected = serde_json::json!([
            null,
            {
                "17": {
                    "logprob": -0.25,
                    "rank": 1,
                    "decoded_token": " hello"
                }
            }
        ]);

        for (request_prompt_logprobs, include_nvext) in
            [(true, false), (true, true), (false, true), (false, false)]
        {
            let mut request = create_test_request();
            if include_nvext {
                request.nvext = Some(
                    crate::nvext::NvExt::builder()
                        .extra_fields(vec!["prompt_logprobs".to_string()])
                        .build()
                        .expect("valid nvext"),
                );
            }
            let prompt_logprobs_count = if include_nvext { 2 } else { 0 };
            request.common.prompt_logprobs =
                request_prompt_logprobs.then_some(prompt_logprobs_count);
            let mut generator = request.response_generator(format!(
                "req-prompt-logprobs-{request_prompt_logprobs}-{include_nvext}"
            ));

            let mut partial_output = final_backend_output();
            partial_output.finish_reason = None;
            partial_output.engine_data = Some(Box::new(serde_json::json!({
                "prompt_logprobs": expected.clone()
            })));
            let partial_response = generator
                .choice_from_postprocessor(partial_output)
                .expect("partial choice generation");
            assert!(partial_response.prompt_logprobs.is_none());

            let stream_response = generator
                .choice_from_postprocessor(final_backend_output())
                .expect("choice generation");

            assert_eq!(
                serde_json::to_value(&stream_response)
                    .expect("serialize stream response")
                    .get("prompt_logprobs"),
                None,
                "internal prompt logprobs must not leak into SSE chunks"
            );

            let response = crate::openai::chat_completions::DeltaAggregator::apply(
                futures::stream::iter(vec![crate::Annotated::from_data(stream_response)]),
                crate::openai::ParsingOptions::default(),
            )
            .await
            .expect("aggregate response");

            if request_prompt_logprobs {
                let cloned = response.clone();
                assert!(Arc::ptr_eq(
                    response.prompt_logprobs.as_ref().expect("prompt logprobs"),
                    cloned
                        .prompt_logprobs
                        .as_ref()
                        .expect("cloned prompt logprobs")
                ));
            }
            let response_json = serde_json::to_value(response).expect("serialize unary response");

            if request_prompt_logprobs {
                assert_eq!(response_json["prompt_logprobs"], expected);
            } else {
                assert!(response_json.get("prompt_logprobs").is_none());
            }
            if include_nvext {
                assert_eq!(response_json["nvext"]["prompt_logprobs"], expected);
            } else {
                assert!(response_json.get("nvext").is_none());
            }
        }
    }

    #[test]
    fn test_prompt_logprobs_distinguishes_absent_from_invalid() {
        let mut request = create_test_request();
        request.common.prompt_logprobs = Some(1);

        let absent = request
            .response_generator("req-prompt-logprobs-absent".to_string())
            .choice_from_postprocessor(final_backend_output())
            .expect("absent prompt logprobs remain optional");
        assert!(absent.prompt_logprobs.is_none());

        let mut invalid_output = final_backend_output();
        invalid_output.engine_data =
            Some(Box::new(serde_json::json!({"prompt_logprobs": "invalid"})));
        let error = request
            .response_generator("req-prompt-logprobs-invalid".to_string())
            .choice_from_postprocessor(invalid_output)
            .expect_err("malformed prompt logprobs must fail");
        assert!(
            error
                .to_string()
                .contains("invalid prompt_logprobs payload")
        );
    }

    /// The generator for a client's own request returns root prompt logprobs only when the
    /// client did not ask for a stream.
    #[test]
    fn test_client_request_generator_skips_root_prompt_logprobs_when_streaming() {
        for streaming in [false, true] {
            let mut request = create_test_request();
            request.inner.stream = Some(streaming);
            request.common.prompt_logprobs = Some(1);
            let mut output = final_backend_output();
            output.engine_data = Some(Box::new(serde_json::json!({"prompt_logprobs": [
                null,
                {"17": {"logprob": -0.25, "rank": 1, "decoded_token": " hello"}}
            ]})));

            let response = request
                .response_generator_for_client_request("req-client-stream".to_string())
                .choice_from_postprocessor(output)
                .expect("valid prompt logprobs");
            assert_eq!(response.prompt_logprobs.is_some(), !streaming);
        }
    }

    #[tokio::test]
    async fn test_python_prompt_logprobs_survive_aggregation_but_not_sse() {
        let payload = serde_json::json!([
            null,
            {"17": {"logprob": -0.25, "rank": 1, "decoded_token": " hello"}}
        ]);
        let mut wire = serde_json::json!({
            "data": {
                "id": "python-chat",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "test-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
            }
        });

        for include_payload in [false, true] {
            if include_payload {
                wire["data"]["prompt_logprobs"] = payload.clone();
            }
            let chunk: crate::Annotated<NvCreateChatCompletionStreamResponse> =
                serde_json::from_value(wire.clone()).expect("deserialize Python chunk");
            let data = chunk.data.as_ref().expect("chunk data");
            assert_eq!(data.prompt_logprobs.is_some(), include_payload);
            assert!(
                serde_json::to_value(data)
                    .expect("serialize SSE chunk")
                    .get("prompt_logprobs")
                    .is_none()
            );

            let response = crate::openai::chat_completions::DeltaAggregator::apply(
                futures::stream::iter(vec![chunk]),
                crate::openai::ParsingOptions::default(),
            )
            .await
            .expect("aggregate Python chunk");
            let response = serde_json::to_value(response).expect("serialize unary response");
            if include_payload {
                assert_eq!(response["prompt_logprobs"], payload);
            } else {
                assert!(response.get("prompt_logprobs").is_none());
            }
        }

        for invalid in [
            serde_json::json!("invalid"),
            serde_json::json!([{"not-a-token": {"logprob": -0.25}}]),
            serde_json::json!([{"-1": {"logprob": -0.25}}]),
            serde_json::json!([{"4294967296": {"logprob": -0.25}}]),
        ] {
            wire["data"]["prompt_logprobs"] = invalid;
            assert!(
                serde_json::from_value::<crate::Annotated<NvCreateChatCompletionStreamResponse>>(
                    wire.clone()
                )
                .is_err()
            );
        }
    }

    #[test]
    fn test_backend_choice_index_is_preserved() {
        let request = create_test_request();
        let mut generator = request.response_generator("req-choice-index".to_string());
        let mut output = final_backend_output();
        output.index = Some(2);

        let response = generator
            .choice_from_postprocessor(output)
            .expect("choice generation");

        assert_eq!(response.inner.choices[0].index, 2);
    }

    #[test]
    fn test_stop_reason_emits_in_nvext_when_requested() {
        let request = create_test_request_with_extra_fields(vec!["stop_reason".to_string()]);
        let mut generator = request.response_generator("req-stop-reason-nvext".to_string());
        let mut output = final_backend_output();
        output.stop_reason = Some(dynamo_protocols::types::StopReason::String(
            "END".to_string(),
        ));

        let response = generator
            .choice_from_postprocessor(output)
            .expect("choice generation");

        let response_json = serde_json::to_value(&response).expect("serialize response");
        assert!(response_json["choices"][0].get("stop_reason").is_none());
        assert_eq!(response_json["nvext"]["stop_reason"], "END");
    }

    #[test]
    fn test_cancelled_detailed_finish_reason_preserves_openai_finish_reason() {
        let request =
            create_test_request_with_extra_fields(vec!["detailed_finish_reason".to_string()]);
        let mut generator = request.response_generator("req-cancelled-nvext".to_string());
        let mut output = final_backend_output();
        output.finish_reason = Some(worker::FinishReason::Cancelled);

        let response = generator
            .choice_from_postprocessor(output)
            .expect("choice generation");
        let response_json = serde_json::to_value(response).expect("serialize response");

        assert_eq!(response_json["choices"][0]["finish_reason"], "stop");
        assert_eq!(
            response_json["nvext"]["detailed_finish_reason"],
            "cancelled"
        );
    }

    #[test]
    fn test_timing_extra_field_emits_timing_on_final_chunk() {
        use crate::nvext::NvExt;
        let nvext = NvExt::builder()
            .extra_fields(vec!["timing".to_string()])
            .build()
            .unwrap();
        let mut generator =
            make_request_with_nvext(nvext).response_generator("req-timing".to_string());

        let response = generator
            .choice_from_postprocessor(final_backend_output())
            .expect("choice generation");

        let nvext_json = response.nvext.expect("nvext present for timing request");
        assert!(
            nvext_json.get("timing").is_some(),
            "timing should be emitted when extra_fields=[\"timing\"]"
        );
        assert!(nvext_json.get("worker_id").is_none());
        assert!(nvext_json.get("token_ids").is_none());
        assert!(nvext_json.get("routed_experts").is_none());
    }

    #[test]
    fn test_query_instance_id_emits_worker_id_and_token_ids() {
        use crate::nvext::NvExt;
        let nvext = NvExt::builder()
            .annotations(vec!["query_instance_id:abc".to_string()])
            .build()
            .unwrap();
        let mut generator =
            make_request_with_nvext(nvext).response_generator("req-qid".to_string());
        generator
            .tracker()
            .record_worker(42, Some(0), WORKER_TYPE_PREFILL);
        // The query-only tokenized prompt reaches the delta generator via the tracker,
        // mirroring the standalone-router round-trip the preprocessor drains.
        generator
            .tracker()
            .set_external_query_token_ids(vec![11, 22, 33]);

        let response = generator
            .choice_from_postprocessor(final_backend_output())
            .expect("choice generation");

        let nvext_json = response
            .nvext
            .expect("nvext present for query_instance_id flow");
        assert!(nvext_json.get("worker_id").is_some());
        assert_eq!(
            nvext_json.get("token_ids"),
            Some(&serde_json::json!([11, 22, 33]))
        );
        // timing is NOT auto-enabled for query_instance_id — it is gated by `extra_fields: ["timing"]`.
        assert!(nvext_json.get("timing").is_none());
        assert!(nvext_json.get("routed_experts").is_none());
    }

    #[test]
    fn test_routed_experts_extra_field_emits_routed_experts() {
        use crate::nvext::NvExt;
        let nvext = NvExt::builder()
            .extra_fields(vec!["routed_experts".to_string()])
            .build()
            .unwrap();
        let mut generator =
            make_request_with_nvext(nvext).response_generator("req-experts".to_string());

        let response = generator
            .choice_from_postprocessor(final_backend_output())
            .expect("choice generation");

        let nvext_json = response
            .nvext
            .expect("nvext present for routed_experts request");
        assert_eq!(
            nvext_json.get("routed_experts"),
            Some(&serde_json::json!({"layer_0": [1, 3]}))
        );
        assert!(nvext_json.get("worker_id").is_none());
        assert!(nvext_json.get("timing").is_none());
        assert!(nvext_json.get("token_ids").is_none());
    }

    #[test]
    fn test_engine_data_included_when_requested_via_extra_fields() {
        let request = create_test_request_with_extra_fields(vec!["engine_data".to_string()]);
        let mut generator = request.response_generator("req-engine-1".to_string());

        let backend_output = make_backend_output_with_engine_data();
        let response = generator
            .choice_from_postprocessor(backend_output)
            .expect("should produce a response");

        let nvext = response.nvext.expect("nvext should be present");
        let engine_data = nvext
            .get("engine_data")
            .expect("engine_data should be present");
        assert_eq!(engine_data["kv_transfer_time_ms"], 12.3);
        assert_eq!(engine_data["prefill_compute_time_ms"], 45.6);
    }

    #[test]
    fn test_engine_data_excluded_when_not_requested() {
        let request = create_test_request();
        let mut generator = request.response_generator("req-engine-2".to_string());

        let backend_output = make_backend_output_with_engine_data();
        let response = generator
            .choice_from_postprocessor(backend_output)
            .expect("should produce a response");

        // nvext may or may not be present (tracker may inject worker_id),
        // but engine_data specifically must be absent
        if let Some(nvext) = &response.nvext {
            assert!(
                nvext.get("engine_data").is_none() || nvext.get("engine_data").unwrap().is_null(),
                "engine_data should not be present when not requested"
            );
        }
    }

    #[test]
    fn test_engine_data_excluded_when_other_extra_fields_requested() {
        let request = create_test_request_with_extra_fields(vec!["timing".to_string()]);
        let mut generator = request.response_generator("req-engine-3".to_string());

        let backend_output = make_backend_output_with_engine_data();
        let response = generator
            .choice_from_postprocessor(backend_output)
            .expect("should produce a response");

        if let Some(nvext) = &response.nvext {
            assert!(
                nvext.get("engine_data").is_none() || nvext.get("engine_data").unwrap().is_null(),
                "engine_data should not be present when only timing is requested"
            );
        }
    }

    #[test]
    fn test_engine_data_none_from_backend_no_nvext_noise() {
        let request = create_test_request_with_extra_fields(vec!["engine_data".to_string()]);
        let mut generator = request.response_generator("req-engine-4".to_string());

        let backend_output = crate::worker::llm_backend::BackendOutput {
            token_ids: vec![42],
            tokens: vec![Some("hello".to_string())],
            text: Some("hello".to_string()),
            cum_log_probs: None,
            log_probs: None,
            top_logprobs: None,
            finish_reason: Some(crate::worker::FinishReason::Stop),
            stop_reason: None,
            index: Some(0),
            completion_usage: None,
            disaggregated_params: None,
            encoder_result: None,
            worker_trace_link: None,
            engine_data: None, // engine didn't provide any data
            routing_data: None,
            jailed_text: None,
            token_parser_output: None,
        };

        let response = generator
            .choice_from_postprocessor(backend_output)
            .expect("should produce a response");

        // engine_data is None from backend, so nvext.engine_data should be absent
        if let Some(nvext) = &response.nvext {
            assert!(
                nvext.get("engine_data").is_none() || nvext.get("engine_data").unwrap().is_null(),
                "engine_data should not appear when backend provides None"
            );
        }
    }
}
