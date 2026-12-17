// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adapt the typed plugin call to the router's two streams. Only the router
//! sees the envelopes. No control messages enter the plugin's payload stream.

use anyhow::{Context as _, Result};
use dynamo_frontend_protocols::types::experimental::frames::StreamItem;
use dynamo_runtime::pipeline::{
    BidirectionalStreamingEngine, Context, ManyIn, ManyOut, RequestStream, ResponseStream,
};
use futures::{StreamExt, future::ready, stream};

use super::{Frame, FrameResponse, RequestHead, RequestItem, ResponseHead, ResponseItem};
use crate::error::{invalid_argument, stream_incomplete};

/// Start a call without polling the first payload. The worker may speak first.
pub async fn call(
    engine: &BidirectionalStreamingEngine<RequestItem, ResponseItem>,
    head: RequestHead,
    input: ManyIn<Frame>,
) -> Result<(ResponseHead, ManyOut<FrameResponse>)> {
    let output = engine.generate(join_request(head, input)?).await?;
    split_response(output).await
}

pub(crate) fn join_request(head: RequestHead, input: ManyIn<Frame>) -> Result<ManyIn<RequestItem>> {
    let (frames, ctx) = input.into_parts();
    let frames = frames.take().context("missing frame request stream")?;
    let items = stream::once(ready(RequestItem::Head(head))).chain(frames.map(RequestItem::Frame));
    Ok(Context::rejoin(RequestStream::new(items.boxed()), ctx))
}

pub async fn split_request(input: ManyIn<RequestItem>) -> Result<(RequestHead, ManyIn<Frame>)> {
    let (items, ctx) = input.into_parts();
    let mut items = items.take().context("missing frame request stream")?;
    let Some(RequestItem::Head(head)) = items.next().await else {
        return Err(invalid_argument("expected a frame request head").into());
    };
    let frames = async_stream::stream! {
        while let Some(item) = items.next().await {
            match item {
                RequestItem::Frame(frame) => yield frame,
                RequestItem::Head(_) => {
                    yield Frame::close(Some(1002), Some("duplicate request head".into()));
                    break;
                }
            }
        }
    };
    Ok((
        head,
        Context::rejoin(RequestStream::new(frames.boxed()), ctx),
    ))
}

pub fn join_response(head: ResponseHead, output: ManyOut<FrameResponse>) -> ManyOut<ResponseItem> {
    let ctx = output.context();
    let items =
        stream::once(ready(ResponseItem::head(head))).chain(output.map(ResponseItem::frame));
    ResponseStream::new(items.boxed(), ctx)
}

pub(crate) async fn split_response(
    mut output: ManyOut<ResponseItem>,
) -> Result<(ResponseHead, ManyOut<FrameResponse>)> {
    let first = output
        .next()
        .await
        .ok_or_else(|| stream_incomplete("missing frame response head"))?;
    let Some(StreamItem::Head(head)) = first.0.into_data()? else {
        return Err(stream_incomplete("expected a frame response head").into());
    };
    let ctx = output.context();
    let frames = output.map(ResponseItem::into_frame);
    Ok((head, ResponseStream::new(frames.boxed(), ctx)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::cannot_connect;
    use dynamo_runtime::pipeline::AsyncEngineContextProvider;
    use dynamo_runtime::protocols::maybe_error::MaybeError;

    #[tokio::test]
    async fn rejects_empty_or_payload_first_requests() {
        for items in [vec![], vec![RequestItem::Frame(Frame::text("hello"))]] {
            let input = Context::new(RequestStream::new(stream::iter(items).boxed()));
            assert!(split_request(input).await.is_err());
        }
    }

    #[tokio::test]
    async fn preserves_a_transport_error_before_the_reply_head() {
        let failure = cannot_connect("replica unavailable");
        let ctx = Context::new(());
        let stream = ResponseStream::new(
            stream::iter([ResponseItem::from_err(failure.clone())]).boxed(),
            ctx.context(),
        );
        let Err(error) = split_response(stream).await else {
            panic!("accepted a missing reply head")
        };
        assert_eq!(
            error
                .downcast_ref::<crate::DynamoError>()
                .unwrap()
                .error_type(),
            failure.error_type()
        );
    }
}
