// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub(crate) mod admission;

use dynamo_frontend_protocols::openai::chat_completions::NvCreateChatCompletionStreamResponse;
use dynamo_frontend_protocols::openai::completions::NvCreateCompletionResponse;
use dynamo_frontend_protocols::types::Annotated;
use dynamo_runtime::error::{DynamoError, ErrorType};
use futures::{Stream, StreamExt};

pub(crate) fn chat<S>(
    source: S,
    required: bool,
) -> impl Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send
where
    S: Stream<Item = Annotated<NvCreateChatCompletionStreamResponse>> + Send,
{
    require_handle(source, required, |data| {
        (
            &data.nvext,
            data.inner
                .choices
                .iter()
                .any(|choice| choice.finish_reason.is_some()),
        )
    })
}

pub(crate) fn text<S>(
    source: S,
    required: bool,
) -> impl Stream<Item = Annotated<NvCreateCompletionResponse>> + Send
where
    S: Stream<Item = Annotated<NvCreateCompletionResponse>> + Send,
{
    require_handle(source, required, |data| {
        (
            &data.nvext,
            data.inner
                .choices
                .iter()
                .any(|choice| choice.finish_reason.is_some()),
        )
    })
}

/// Older workers can ignore unknown fields. Check once at completion so a
/// buffered handle can arrive on any chunk and backend errors keep their cause.
fn require_handle<S, T>(
    source: S,
    required: bool,
    fields: fn(&T) -> (&Option<serde_json::Value>, bool),
) -> impl futures::Stream<Item = dynamo_frontend_protocols::types::Annotated<T>> + Send
where
    S: futures::Stream<Item = dynamo_frontend_protocols::types::Annotated<T>> + Send,
    T: Send,
{
    use dynamo_frontend_protocols::types::Annotated;
    if !required {
        return futures::future::Either::Left(source);
    }
    futures::future::Either::Right(async_stream::stream! {
        futures::pin_mut!(source);
        let mut seen = false;
        while let Some(frame) = source.next().await {
            if !frame.is_ok() || frame.error.is_some() {
                yield frame;
                return;
            }
            if !seen && let Some(data) = &frame.data {
                let (nvext, finished) = fields(data);
                seen = nvext.as_ref().and_then(|ext| ext.get("monitor_scores_handle"))
                    .is_some_and(|h| ["owner", "rid"].iter().all(|k|
                        h[*k].as_str().is_some_and(|v| !v.is_empty())));
                if finished && !seen {
                    break;
                }
            }
            yield frame;
        }
        if !seen {
            const MESSAGE: &str = "The selected worker did not return the requested monitor_scores_handle";
            let mut frame = Annotated::from_error(MESSAGE);
            frame.error = Some(DynamoError::builder().error_type(ErrorType::InvalidArgument).message(MESSAGE).public_message(MESSAGE).build());
            yield frame;
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn explicit_handle_allows_late_delivery_and_rejects_legacy_workers() {
        use dynamo_frontend_protocols::types::Annotated;
        use serde_json::{Value, json};
        let source = |values: Vec<(Option<Value>, bool)>| {
            futures::stream::iter(values.into_iter().map(Annotated::from_data))
        };
        let handle = json!({"monitor_scores_handle": {"owner":"zone-a", "rid":"r1"}});
        fn fields(frame: &(Option<Value>, bool)) -> (&Option<Value>, bool) {
            (&frame.0, frame.1)
        }
        let delivered = require_handle(
            source(vec![(None, false), (Some(handle), true)]),
            true,
            fields,
        )
        .collect::<Vec<_>>()
        .await;
        assert_eq!(delivered.len(), 2);
        assert!(delivered.iter().all(Annotated::is_ok));
        for terminal in [false, true] {
            let legacy = || source(vec![(None, terminal)]);
            let frames = require_handle(legacy(), true, fields)
                .collect::<Vec<_>>()
                .await;
            assert!(!frames.last().unwrap().is_ok());
            assert!(
                require_handle(legacy(), false, fields)
                    .collect::<Vec<_>>()
                    .await[0]
                    .is_ok()
            );
        }
    }
}
