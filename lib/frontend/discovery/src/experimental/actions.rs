// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Robot action-policy sessions.

use dynamo_runtime::pipeline::BidirectionalStreamingEngine;

pub use dynamo_frontend_protocols::types::experimental::actions::{
    ActionFrame, ActionFrameKind, ActionResponse,
};

/// A [`BidirectionalStreamingEngine`] for robot action policies: one stream per
/// client connection. The frontend forwards each client message as an
/// [`ActionFrame`] and writes each frame the engine yields back to the client.
/// Engines can own the session protocol or use frontend-managed OpenPI prediction routing.
pub type ActionBidirectionalEngine = BidirectionalStreamingEngine<ActionFrame, ActionResponse>;

use dynamo_frontend_protocols::experimental::policy::{
    PolicyOperation, policy_replies, tagged_policy_reply,
};
use dynamo_runtime::pipeline::{
    AsyncEngine, AsyncEngineContextProvider, ManyIn, ManyOut, ResponseStream, SingleIn,
    network::egress::push_router::PushRouter,
};
use futures::StreamExt;
use std::sync::Arc;
use std::time::Instant;

// Poll through EOF so the route is recorded as completed and releases its occupancy permit.
async fn unary_reply(mut stream: ManyOut<ActionResponse>) -> Option<ActionFrame> {
    let reply = stream.next().await?.0.data;
    stream.next().await.is_none().then_some(reply).flatten()
}

fn is_fast_retryable_reject(frame: &ActionFrame) -> bool {
    if frame.kind != ActionFrameKind::Text {
        return false;
    }
    matches!(
        frame.data.as_ref(),
        b"policy scheduler: deadline_exceeded"
            | b"policy scheduler: busy"
            | b"policy scheduler: unavailable"
    )
}

/// The frontend owns the OpenPI connection. Only individual operations reserve a worker.
pub(crate) struct PolicySessions(pub Arc<PushRouter<PolicyOperation, ActionResponse>>);

#[async_trait::async_trait]
impl AsyncEngine<ManyIn<ActionFrame>, ManyOut<ActionResponse>, anyhow::Error> for PolicySessions {
    async fn generate(
        &self,
        frames: ManyIn<ActionFrame>,
    ) -> anyhow::Result<ManyOut<ActionResponse>> {
        let context = frames.context();
        let input = frames
            .into_parts()
            .0
            .take()
            .ok_or_else(|| anyhow::anyhow!("session has no input"))?;
        let router = self.0.clone();
        let reply = router
            .generate(SingleIn::new(PolicyOperation::Metadata))
            .await?;
        let Some(metadata) = unary_reply(reply)
            .await
            .filter(|reply| reply.kind == ActionFrameKind::Binary)
        else {
            anyhow::bail!("policy scheduler returned no metadata");
        };
        let session = context.id().to_owned();
        let stop = context.clone();
        let stream = async_stream::stream! {
            yield ActionResponse::from_data(metadata);
            let replies = policy_replies(input, session, |mut observation| {
                let router = &router;
                async move {
                    let request_id = observation.tagged.then(|| observation.request_id.clone());
                    let started = Instant::now();
                    for attempt in 0..2 {
                        let op = SingleIn::new(PolicyOperation::Predict(observation.clone()));
                        if let Ok(replies) = router.generate(op).await
                            && let Some(frame) = unary_reply(replies).await
                        {
                            let elapsed_ms = started.elapsed().as_millis() as u32;
                            if attempt == 0
                                && elapsed_ms < 25
                                && is_fast_retryable_reject(&frame)
                            {
                                let can_retry = match observation.remaining_ms {
                                    Some(rem) => {
                                        let left = rem.saturating_sub(elapsed_ms);
                                        if left >= 40 {
                                            observation.remaining_ms = Some(left);
                                            true
                                        } else {
                                            false
                                        }
                                    }
                                    None => true,
                                };
                                if can_retry {
                                    continue;
                                }
                            }
                            return frame;
                        }
                        break;
                    }
                    match request_id {
                        Some(id) => tagged_policy_reply(&id, "unavailable", &[]),
                        None => ActionFrame::text("policy scheduler: unavailable"),
                    }
                }
            });
            let stopped = stop.stopped();
            futures::pin_mut!(replies, stopped);
            loop {
                let reply = tokio::select! {
                    biased;
                    _ = &mut stopped => break,
                    reply = replies.next() => match reply { Some(reply) => reply, None => break },
                };
                let closed = reply.kind == ActionFrameKind::Close;
                yield ActionResponse::from_data(reply);
                if closed { break; }
            }
        };
        Ok(ResponseStream::new(Box::pin(stream), context))
    }
}
