// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request dispatch, encoder-result release, and cancellation settlement.

use std::sync::Arc;
use std::time::Duration;

use dynamo_backend_common::{
    AsyncEngineContext, DynamoError, GenerateContext, LLMEngineOutput, LLMEngineOutputExt,
    PreprocessedRequest, usage,
};
use futures::stream::BoxStream;
use tokio::time::Instant;
use tracing::Instrument;

use super::TrtllmEngine;
use crate::client::{self, TrtllmClient};
use crate::convert::{
    ResponseState, build_encode_request, build_generate_request_with_routing,
    validate_remote_media_urls,
};
use crate::proto as pb;

struct EncoderHandoffCleanup {
    client: client::TrtllmClient,
    handoff: Option<pb::EncodedMediaRef>,
    context: Option<Arc<dyn AsyncEngineContext>>,
}

impl EncoderHandoffCleanup {
    async fn release(&mut self) -> Result<(), DynamoError> {
        if let Some(handoff) = self.handoff.as_ref() {
            self.client.release_encoder_handoff(handoff.clone()).await?;
            self.handoff = None;
        }
        Ok(())
    }
}

impl Drop for EncoderHandoffCleanup {
    fn drop(&mut self) {
        if self.context.as_ref().is_some_and(|ctx| !ctx.is_stopped()) {
            return;
        }
        let Some(handoff) = self.handoff.take() else {
            return;
        };
        let client = self.client.clone();
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(
                async move {
                    if let Err(error) = client.release_encoder_handoff(handoff).await {
                        tracing::warn!(error = %error.to_string().escape_debug(), "Unable to release encoder handoff");
                    }
                }
                .in_current_span(),
            );
        } else {
            tracing::warn!("Runtime stopped before encoder handoff release");
        }
    }
}

/// Terminal output emitted when a request is cancelled, carrying the usage
/// accumulated so far.
fn cancelled(state: &ResponseState) -> LLMEngineOutput {
    LLMEngineOutput::cancelled().with_usage(usage(state.prompt_tokens(), state.completion_tokens()))
}

async fn drain_expired(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => std::future::pending().await,
    }
}

/// Abort a cancelled handoff decode request TensorRT-LLM never answered. The
/// adapter sends no abort before a first token, so this is the engine's only one.
/// Shutdown interrupts the abort.
async fn abort_undrained_decode(
    client: &TrtllmClient,
    request_id: &str,
    timeout: Duration,
    shutdown: impl std::future::Future<Output = ()>,
) {
    tracing::warn!(
        request_id,
        ?timeout,
        "Cancelled TensorRT-LLM decode request produced no first token before the drain deadline; forcing abort"
    );
    tokio::select! {
        biased;
        _ = shutdown => {}
        result = client.abort(request_id.to_string()) => {
            if let Err(error) = result {
                // Escaped: the message embeds the engine's gRPC status text.
                tracing::warn!(
                    request_id,
                    error = %error.to_string().escape_debug(),
                    "TensorRT-LLM Control.Abort failed"
                );
            }
        }
    }
}

impl TrtllmEngine {
    pub(super) async fn generate_request(
        &self,
        request: PreprocessedRequest,
        ctx: GenerateContext,
    ) -> Result<BoxStream<'static, Result<LLMEngineOutput, DynamoError>>, DynamoError> {
        let (client, info) = self
            .connection
            .get()
            .filter(|_| self.started.initialized())
            .ok_or_else(|| client::engine_shutdown("TensorRT-LLM sidecar is not started"))?;
        let request_id = ctx.id().to_string();
        if self.mode.is_encode()
            && request.is_encoder_result_release()
            && let Some(result) = request.encoder_result.as_ref()
        {
            client
                .release_encoder_handoff(crate::encoder_handoff::from_result(result)?)
                .await?;
            ctx.notify_first_token();
            return Ok(Box::pin(futures::stream::once(async {
                Ok(LLMEngineOutput {
                    finish_reason: Some(dynamo_backend_common::FinishReason::Stop),
                    ..Default::default()
                })
            })));
        }
        if self.mode.is_encode() {
            let client = client.clone();
            let model = self.model.source.clone();
            let limits = info.limits;
            let shutdown = self.cancel.child_token();
            let probe = request.is_probe;
            validate_remote_media_urls(&request, self.allow_remote_media_urls)?;
            let request = build_encode_request(request, &request_id, &model, Some(limits))?;
            return Ok(Box::pin(async_stream::stream! {
                if ctx.is_stopped() || shutdown.is_cancelled() {
                    yield Ok(LLMEngineOutput::cancelled());
                    return;
                }
                let encoded = tokio::select! {
                    biased;
                    // Retain an already-ready reference even when cancellation is ready too.
                    encoded = client.encode(request) => encoded,
                    _ = ctx.stopped() => {
                        yield Ok(LLMEngineOutput::cancelled());
                        return;
                    },
                    _ = shutdown.cancelled() => {
                        yield Ok(LLMEngineOutput::cancelled());
                        return;
                    },
                };
                let response = match encoded {
                    Ok(response) => response,
                    Err(_) if ctx.is_stopped() || shutdown.is_cancelled() => {
                        yield Ok(LLMEngineOutput::cancelled());
                        return;
                    }
                    Err(error) => { yield Err(error); return; }
                };
                if response.request_id != request_id {
                    yield Err(client::protocol_error("Encode returned a different request_id"));
                    return;
                }
                let Some(handoff) = response.encoded_media else {
                    yield Err(client::protocol_error("Encode returned no encoded_media reference"));
                    return;
                };
                let result = match crate::encoder_handoff::to_result(&handoff) {
                    Ok(result) => result,
                    Err(error) => { yield Err(client::protocol_error(error.to_string())); return; }
                };
                let mut cleanup = EncoderHandoffCleanup {
                    client,
                    handoff: Some(handoff),
                    context: None,
                };
                if ctx.is_stopped() || shutdown.is_cancelled() {
                    yield Ok(LLMEngineOutput::cancelled());
                    return;
                }
                let output = if probe {
                    if let Err(error) = cleanup.release().await {
                        yield Err(error);
                        return;
                    }
                    if ctx.is_stopped() || shutdown.is_cancelled() {
                        LLMEngineOutput::cancelled()
                    } else {
                        LLMEngineOutput { finish_reason: Some(dynamo_backend_common::FinishReason::Stop), ..Default::default() }
                    }
                } else {
                    let mut output = LLMEngineOutput::encode_terminal(result);
                    output.extra_args = Some(Box::new(serde_json::json!({
                        dynamo_frontend_protocols::worker::preprocessor::ENCODER_RESULT_RELEASE_SUPPORTED: true
                    })));
                    output
                };
                cleanup.context = Some(ctx.inner_arc());
                yield Ok(output);
            }));
        }
        // A single-rank engine needs no hint, even when it advertises the
        // capability. Suppress it and the associated anonymous conversation ID
        // to avoid retaining one-shot per-conversation cache state.
        let use_dp_targeting = self
            .routing
            .get()
            .is_some_and(|routing| routing.dp_targeting && routing.dp_size > 1);
        let target_dp_rank = request.routing.as_ref().and_then(|routing| {
            if self.mode.is_prefill() {
                routing.prefill_dp_rank.or(routing.dp_rank)
            } else {
                routing.dp_rank
            }
        });
        if let Some(rank) = target_dp_rank {
            let dp_size = self.routing.get().map_or(1, |routing| routing.dp_size);
            if rank >= dp_size {
                return Err(client::invalid_argument(format!(
                    "data-parallel rank {rank} is outside the engine range 0..{dp_size}",
                )));
            }
        }
        let target_dp_rank = target_dp_rank.filter(|_| use_dp_targeting);
        let parent_affinity = if self.mode.is_prefill() && self.subagent_affinity_auth_key.is_some()
        {
            request.agent_context.as_ref().and_then(|agent| {
                agent
                    .parent_session_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|parent| !parent.is_empty() && *parent != agent.session_id.trim())
                    .map(str::to_owned)
            })
        } else {
            None
        };
        if parent_affinity.is_some()
            && request
                .agent_context
                .as_ref()
                .is_none_or(|agent| agent.session_id.trim().is_empty())
        {
            return Err(client::invalid_argument(
                "subagent affinity requires a stable child session ID",
            ));
        }
        let mut state = ResponseState::new(&request, self.mode);
        let needs_cancellation_deferral = self.mode.is_decode() && request.prefill_result.is_some();
        let stopped_ctx = ctx.inner_arc();
        // Hoisted: `stopped()` is an async-trait method, so re-creating it per
        // streamed chunk costs a boxed future and a waker registration on every
        // token.
        let mut request_cancellation = Box::pin(async move { stopped_ctx.stopped().await });
        let shutdown = self.cancel.child_token();
        let mut shutdown_cancellation = Box::pin(async move { shutdown.cancelled().await });

        // Dispatch and response headers need the same protection as streaming.
        // One deadline, set at the first deferred cancellation, bounds the header
        // and first-token waits; a silent engine then gets `Control.Abort`.
        let drain_timeout = self.decode_cancel_drain_timeout;
        let mut drain_deadline: Option<Instant> = None;
        // Scoped so the dispatch, and its borrow of `request_id`, ends here.
        let stream = {
            let dispatch = async {
                validate_remote_media_urls(&request, self.allow_remote_media_urls)?;
                let proto_request = build_generate_request_with_routing(
                    request,
                    &request_id,
                    &self.model.source,
                    Some(info.limits),
                    self.mode,
                    use_dp_targeting,
                )?;
                client
                    .generate(
                        proto_request,
                        target_dp_rank,
                        parent_affinity
                            .as_deref()
                            .zip(self.subagent_affinity_auth_key.as_deref()),
                    )
                    .await
            };
            tokio::pin!(dispatch);
            loop {
                tokio::select! {
                    biased;
                    _ = &mut request_cancellation, if drain_deadline.is_none() => {
                        if !needs_cancellation_deferral {
                            break None;
                        }
                        drain_deadline = Some(Instant::now() + drain_timeout);
                    }
                    _ = &mut shutdown_cancellation => break None,
                    _ = drain_expired(drain_deadline) => {
                        abort_undrained_decode(
                            client,
                            &request_id,
                            drain_timeout,
                            &mut shutdown_cancellation,
                        )
                        .await;
                        break None;
                    }
                    result = &mut dispatch => break Some(result?),
                }
            }
        };
        let Some(mut stream) = stream else {
            let output = cancelled(&state);
            return Ok(Box::pin(futures::stream::once(async move { Ok(output) })));
        };
        let abort_client = needs_cancellation_deferral.then(|| client.clone());

        let max_message_size = self.transport.max_message_size_bytes.get();
        Ok(Box::pin(async_stream::stream! {
            let mut is_transfer_settled = false;
            loop {
                if drain_deadline.is_some() && is_transfer_settled {
                    yield Ok(cancelled(&state));
                    break;
                }
                tokio::select! {
                    biased;
                    _ = &mut request_cancellation, if drain_deadline.is_none() => {
                        if needs_cancellation_deferral && !is_transfer_settled {
                            drain_deadline = Some(Instant::now() + drain_timeout);
                            continue;
                        }
                        yield Ok(cancelled(&state));
                        break;
                    }
                    _ = &mut shutdown_cancellation => {
                        yield Ok(cancelled(&state));
                        break;
                    }
                    _ = drain_expired(drain_deadline), if drain_deadline.is_some() => {
                        if let Some(client) = &abort_client {
                            abort_undrained_decode(
                                client,
                                &request_id,
                                drain_timeout,
                                &mut shutdown_cancellation,
                            )
                            .await;
                        }
                        yield Ok(cancelled(&state));
                        break;
                    }
                    message = stream.message() => {
                        match message {
                            Ok(Some(response)) => {
                                let output = match state.convert(response) {
                                    Ok(Some(output)) => output,
                                    Ok(None) => continue,
                                    Err(error) => {
                                        yield Err(error);
                                        break;
                                    }
                                };
                                is_transfer_settled |= !output.token_ids.is_empty();
                                let terminal = output.finish_reason.is_some();
                                yield Ok(output);
                                if terminal {
                                    break;
                                }
                            },
                            Ok(None) => {
                                yield Err(client::stream_incomplete(
                                    "TensorRT-LLM Generate ended before a terminal response",
                                ));
                                break;
                            }
                            Err(status) => {
                                let status = dynamo_backend_common::transport::v14::response_status(status, max_message_size);
                                yield Err(client::stream_status_to_dynamo("Generate", status));
                                break;
                            }
                        }
                    }
                }
            }
        }))
    }
}
