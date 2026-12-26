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
use crate::error::{DynamoError, ErrorType, invalid_argument, stream_incomplete};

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
    let ctx = output.context();
    let Some(first) = output.next().await else {
        // Both dispatch paths can return an empty stream when setup was cancelled.
        if ctx.is_stopped() || ctx.is_killed() {
            return Err(DynamoError::builder()
                .class(ErrorType::Cancelled)
                .message("frame setup cancelled")
                .build()
                .into());
        }
        return Err(stream_incomplete("missing frame response head").into());
    };
    // A Python worker can set the error field without setting the error event.
    if let Some(error) = first.0.error {
        return Err(error.into());
    }
    let Some(StreamItem::Head(head)) = first.0.into_data()? else {
        return Err(stream_incomplete("expected a frame response head").into());
    };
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
    async fn explicit_error_overrides_a_reply_head_without_an_error_event() {
        let mut reply = ResponseItem::head(ResponseHead::switching_protocols());
        let failure = cannot_connect("replica unavailable");
        reply.0.error = Some(failure.clone());
        let routed = reply.err();
        let stream = ResponseStream::new(stream::iter([reply]).boxed(), Context::new(()).context());
        let Err(error) = split_response(stream).await else {
            panic!("accepted a failed upgrade")
        };
        assert_eq!(error.downcast_ref::<DynamoError>(), Some(&failure));
        assert_eq!(routed, Some(failure));
    }

    #[tokio::test]
    async fn missing_reply_head_distinguishes_cancellation_from_an_incomplete_stream() {
        use crate::error::BackendError;

        for stopped in [false, true] {
            let ctx = Context::new(()).context();
            if stopped {
                ctx.stop_generating();
            }
            let stream = ResponseStream::new(stream::empty().boxed(), ctx);
            let Err(error) = split_response(stream).await else {
                panic!("accepted an empty response")
            };
            let expected = if stopped {
                ErrorType::Cancelled
            } else {
                ErrorType::Backend(BackendError::StreamIncomplete)
            };
            assert_eq!(
                error.downcast_ref::<DynamoError>().unwrap().error_type(),
                expected
            );
        }
    }

    #[tokio::test]
    async fn refused_upgrade_is_visible_to_the_router_and_preserves_the_response() {
        let head = ResponseHead {
            status: 403,
            headers: vec![("content-type".into(), "text/plain".into())],
        };
        let body = Frame::text("forbidden");
        let items = [
            ResponseItem::head(head.clone()),
            ResponseItem::frame(FrameResponse::from_data(body.clone())),
        ];
        assert_eq!(
            items[0].err().unwrap().error_type(),
            ErrorType::PermissionDenied
        );
        let stream = ResponseStream::new(stream::iter(items).boxed(), Context::new(()).context());
        let (reply, mut frames) = split_response(stream).await.unwrap();
        assert_eq!(reply, head);
        assert_eq!(frames.next().await.unwrap().0.data, Some(body));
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
            error.downcast_ref::<DynamoError>().unwrap().error_type(),
            failure.error_type()
        );
    }
}
