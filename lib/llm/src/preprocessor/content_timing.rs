// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Frontend-observed first text content, shared by native and Python chat processors.

use dynamo_frontend_protocols::nvext::NvExtResponseFieldSelection;
use dynamo_frontend_protocols::openai::chat_completions::{
    NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse,
};
use dynamo_frontend_protocols::request_state::tracker::RequestTracker;
use dynamo_protocols::types::ChatCompletionMessageContent;
use dynamo_runtime::pipeline::{
    AsyncEngineContextProvider, Context, Data, ManyOut, ResponseStream,
};
use dynamo_runtime::protocols::annotated::Annotated;

pub fn is_enabled<T: Data>(context: &Context<T>, request: &NvCreateChatCompletionRequest) -> bool {
    context
        .get_optional::<bool>(super::CLIENT_STREAMING_CONTEXT_KEY)
        .ok()
        .flatten()
        .map_or(request.inner.stream.unwrap_or(false), |streaming| {
            *streaming
        })
        && request.inner.n.unwrap_or(1) == 1
        && NvExtResponseFieldSelection::from_nvext(request.nvext.as_ref()).timing
}

pub(super) fn annotate(
    tracker: &RequestTracker,
    first_content_time: &mut Option<f64>,
    saw_finish: &mut bool,
    create_timing: bool,
    response: &mut Annotated<NvCreateChatCompletionStreamResponse>,
) {
    let Some(chunk) = response.data.as_mut() else {
        return;
    };
    if first_content_time.is_none()
        && chunk.inner.choices.iter().any(|choice| {
            matches!(&choice.delta.content, Some(ChatCompletionMessageContent::Text(text)) if !text.is_empty())
        })
    {
        tracker.record_first_content_token();
        *first_content_time = tracker.time_to_first_content_token_ms();
    }
    *saw_finish |= chunk
        .inner
        .choices
        .iter()
        .any(|choice| choice.finish_reason.is_some());
    // Continuous-usage frames may arrive before generation finishes.
    if !*saw_finish {
        return;
    }
    let Some(time) = *first_content_time else {
        return;
    };
    // Native timing belongs to its existing metadata chunk; don't replace it
    // with a TTFC-only object on a later usage trailer during aggregation.
    let timing = if create_timing {
        chunk
            .nvext
            .get_or_insert_with(|| serde_json::json!({}))
            .as_object_mut()
            .map(|nvext| {
                nvext
                    .entry("timing")
                    .or_insert_with(|| serde_json::json!({}))
            })
    } else {
        chunk
            .nvext
            .as_mut()
            .and_then(|nvext| nvext.get_mut("timing"))
    };
    if let Some(timing) = timing.and_then(serde_json::Value::as_object_mut) {
        timing.insert("time_to_first_content_token_ms".into(), time.into());
    }
}

pub fn annotate_stream(
    stream: ManyOut<Annotated<NvCreateChatCompletionStreamResponse>>,
    tracker: RequestTracker,
) -> ManyOut<Annotated<NvCreateChatCompletionStreamResponse>> {
    let context = stream.context();
    let mut first_content_time = None;
    let mut saw_finish = false;
    ResponseStream::new(
        Box::pin(super::edit::edit_items(stream, move |response| {
            annotate(
                &tracker,
                &mut first_content_time,
                &mut saw_finish,
                true,
                response,
            );
        })),
        context,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::{StreamExt, stream};
    use serde_json::json;

    #[tokio::test]
    async fn parsed_python_stream_adds_content_timing_without_replacing_engine_data() {
        let chunk = |choices, usage, nvext| {
            Annotated::from_data(serde_json::from_value(json!({
                "id": "chat-1", "object": "chat.completion.chunk", "created": 0, "model": "test",
                "choices": choices, "usage": usage, "nvext": nvext,
            })).unwrap())
        };
        let usage = json!({"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5});
        let engine_data =
            json!({"engine_data": {"vllm": {"metrics": {"time_to_first_token_ms": 5.0}}}});
        let input = vec![
            chunk(
                json!([{"index": 0, "delta": {"reasoning_content": "thinking"}}]),
                json!(null),
                json!(null),
            ),
            chunk(
                json!([{"index": 0, "delta": {"content": "answer"}}]),
                json!(null),
                json!(null),
            ),
            chunk(json!([]), usage.clone(), json!(null)),
            chunk(
                json!([{"index": 0, "delta": {}, "finish_reason": "stop"}]),
                json!(null),
                json!(null),
            ),
            chunk(json!([]), usage, engine_data.clone()),
        ];
        let stream = ResponseStream::new(Box::pin(stream::iter(input)), Context::new(()).context());
        let chunks: Vec<_> = annotate_stream(stream, RequestTracker::new())
            .collect()
            .await;
        for chunk in &chunks[..3] {
            assert!(chunk.data.as_ref().unwrap().nvext.is_none());
        }
        let finish = chunks[3].data.as_ref().unwrap().nvext.as_ref().unwrap();
        let nvext = chunks[4].data.as_ref().unwrap().nvext.as_ref().unwrap();
        assert!(
            nvext["timing"]["time_to_first_content_token_ms"]
                .as_f64()
                .unwrap()
                >= 0.0
        );
        assert_eq!(finish["timing"], nvext["timing"]);
        assert_eq!(nvext["engine_data"], engine_data["engine_data"]);
        assert!(nvext["timing"].get("ttft_ms").is_none());
    }
}
