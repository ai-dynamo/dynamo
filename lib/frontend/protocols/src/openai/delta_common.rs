// SPDX-FileCopyrightText: Copyright (c) 2024-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use dynamo_protocols::types::{ChatCompletionStreamOptions, CompletionUsage};

use crate::{
    nvext::{NvExt, NvExtResponseFieldSelection},
    request_state::tracker::RequestTracker,
    worker::llm_backend::BackendOutput,
};

/// Configuration options for the [`DeltaGenerator`], controlling response behavior.
#[derive(Debug, Clone, Default)]
pub struct DeltaGeneratorOptions {
    /// Determines whether token usage statistics should be included in the response.
    pub enable_usage: bool,
    /// Determines whether continuous usage statistics should be included in the response.
    pub continuous_usage_stats: bool,
    /// Determines whether log probabilities should be included in the response.
    pub enable_logprobs: bool,
    /// When true, logprob token fields use "token_id:<id>" format instead of decoded text.
    pub return_tokens_as_token_ids: bool,
    /// Determines which nvext response fields may be emitted for this request.
    pub response_fields: NvExtResponseFieldSelection,
}

impl DeltaGeneratorOptions {
    pub fn new(
        stream_options: Option<&ChatCompletionStreamOptions>,
        return_tokens_as_token_ids: Option<bool>,
        enable_logprobs: bool,
        nvext: Option<&NvExt>,
    ) -> Self {
        let response_fields = NvExtResponseFieldSelection::from_nvext(nvext);
        DeltaGeneratorOptions {
            enable_usage: stream_options.is_some_and(|opts| opts.include_usage),
            continuous_usage_stats: stream_options.is_some_and(|opts| opts.continuous_usage_stats),
            enable_logprobs,
            response_fields,
            return_tokens_as_token_ids: return_tokens_as_token_ids.unwrap_or(false),
        }
    }
}

/// State and lifecycle behavior shared by the chat and text completion delta generators.
pub(crate) struct DeltaGeneratorState {
    id: String,
    object: String,
    created: u32,
    model: String,
    system_fingerprint: Option<String>,
    usage: CompletionUsage,
    options: DeltaGeneratorOptions,
    tracker: Arc<RequestTracker>,
}

impl DeltaGeneratorState {
    pub(crate) fn new(
        id: String,
        object: String,
        model: String,
        options: DeltaGeneratorOptions,
    ) -> Self {
        let now_time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap() // cannot fail because UNIX_EPOCH is in the past
            .as_secs();
        // Casting from `u64` to `u32` could lead to precision loss after `u32::MAX`,
        // but this will not be an issue until 2106.
        let created: u32 = now_time.try_into().expect("timestamp exceeds u32::MAX");

        let usage = CompletionUsage {
            completion_tokens: 0,
            prompt_tokens: 0,
            total_tokens: 0,
            completion_tokens_details: None,
            prompt_tokens_details: None,
        };

        // Always create request tracker for per-worker metrics (TTFT, ITL per worker_id).
        // `response_fields` only controls which nvext fields are returned to the client;
        // the tracker still records timing/ITL internally for metrics.
        let tracker = Arc::new(RequestTracker::new());

        Self {
            id,
            object,
            created,
            model,
            system_fingerprint: None,
            usage,
            options,
            tracker,
        }
    }

    pub(crate) fn id(&self) -> &str {
        &self.id
    }

    pub(crate) fn object(&self) -> &str {
        &self.object
    }

    pub(crate) fn created(&self) -> u32 {
        self.created
    }

    pub(crate) fn model(&self) -> &str {
        &self.model
    }

    pub(crate) fn system_fingerprint(&self) -> Option<&String> {
        self.system_fingerprint.as_ref()
    }

    pub(crate) fn options(&self) -> &DeltaGeneratorOptions {
        &self.options
    }

    pub(crate) fn tracker(&self) -> Arc<RequestTracker> {
        self.tracker.clone()
    }

    pub(crate) fn tracker_ref(&self) -> &Arc<RequestTracker> {
        &self.tracker
    }

    pub(crate) fn update_isl(&mut self, isl: u32) {
        self.usage.prompt_tokens = isl;
    }

    pub(crate) fn update_usage_from_backend_output(&mut self, output: &BackendOutput) {
        // Aggregate token usage even if usage tracking is disabled for metrics tracking.
        // SAFETY: Casting from `usize` to `u32` could lead to precision loss after `u32::MAX`,
        // but this will not be an issue until context lengths exceed 4_294_967_295.
        let token_length: u32 = output
            .token_ids
            .len()
            .try_into()
            .expect("token_ids length exceeds u32::MAX");

        self.usage.completion_tokens += token_length;

        // If the backend provides completion_usage, use it to update usage stats.
        // This is critical for prompt embeddings where prompt_tokens comes from
        // the embedding sequence length computed by the worker.
        if let Some(completion_usage) = output.completion_usage.as_ref() {
            self.usage.prompt_tokens = completion_usage.prompt_tokens;

            if let Some(prompt_details) = completion_usage.prompt_tokens_details.as_ref() {
                self.usage.prompt_tokens_details = Some(prompt_details.clone());
            }

            if let Some(completion_details) = completion_usage.completion_tokens_details.as_ref() {
                self.usage.completion_tokens_details = Some(completion_details.clone());
            }
        }
    }

    pub(crate) fn get_isl(&self) -> u32 {
        self.usage.prompt_tokens
    }

    pub(crate) fn get_usage(&self) -> CompletionUsage {
        let mut usage = self.usage.clone();
        // The client counts emitted IDs, including a matched hidden stop. A
        // worker may include an extra stop in its count without naming its ID.
        if let Some(details) = &mut usage.completion_tokens_details
            && let Some(tokens) = &mut details.reasoning_tokens
        {
            *tokens = (*tokens).min(usage.completion_tokens);
        }
        usage.total_tokens = usage.prompt_tokens.saturating_add(usage.completion_tokens);
        usage
    }

    pub(crate) fn is_usage_enabled(&self) -> bool {
        self.options.enable_usage
    }

    pub(crate) fn is_continuous_usage_enabled(&self) -> bool {
        self.options.continuous_usage_stats
    }
}

/// Enables usage tracking for non-streaming requests to comply with OpenAI API specification.
///
/// According to OpenAI API spec, non-streaming chat completion responses (stream=false)
/// must always include usage statistics. This method ensures `stream_options.include_usage`
/// is set to `true` for non-streaming requests.
pub(crate) fn enable_usage_for_nonstreaming(
    stream_options: &mut Option<ChatCompletionStreamOptions>,
    original_stream_flag: bool,
) {
    if original_stream_flag {
        return;
    }
    // For non-streaming requests (stream=false), enable usage
    stream_options
        .get_or_insert_with(|| ChatCompletionStreamOptions {
            include_usage: true,
            continuous_usage_stats: false,
        })
        .include_usage = true;
}

/// Enables usage statistics regardless of the request's `include_usage` value.
pub fn force_include_usage(stream_options: &mut Option<ChatCompletionStreamOptions>) {
    stream_options
        .get_or_insert_with(|| ChatCompletionStreamOptions {
            include_usage: true,
            continuous_usage_stats: false,
        })
        .include_usage = true;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_backend_usage_preserves_metadata_and_counts_interleaved_tokens() {
        let mut state = DeltaGeneratorState::new(
            "request".into(),
            "chat.completion.chunk".into(),
            "model".into(),
            DeltaGeneratorOptions {
                enable_usage: true,
                continuous_usage_stats: true,
                ..Default::default()
            },
        );
        let chunks = [
            serde_json::json!({
                "index": 0, "token_ids": [1], "tokens": ["a"],
                "completion_usage": {
                    "prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4,
                    "prompt_tokens_details": {"cached_tokens": 0}
                }
            }),
            serde_json::json!({"index": 1, "token_ids": [2, 3], "tokens": ["b", "c"]}),
            serde_json::json!({
                "index": 0, "token_ids": [4], "tokens": ["d"],
                "completion_usage": {
                    "prompt_tokens": 4, "completion_tokens": 4, "total_tokens": 8,
                    "prompt_tokens_details": {"cached_tokens": 2}
                }
            }),
            serde_json::json!({"index": 1, "token_ids": [5], "tokens": ["e"]}),
            serde_json::json!({
                "index": 0, "token_ids": [], "tokens": [], "finish_reason": "stop",
                "completion_usage": {
                    "prompt_tokens": 4, "completion_tokens": 5, "total_tokens": 9
                }
            }),
        ];
        for (chunk, (prompt_tokens, completion_tokens, cached_tokens)) in
            chunks
                .into_iter()
                .zip([(3, 1, 0), (3, 3, 0), (4, 4, 2), (4, 5, 2), (4, 5, 2)])
        {
            let output: BackendOutput = serde_json::from_value(chunk).unwrap();
            state.update_usage_from_backend_output(&output);
            let usage = state.get_usage();
            assert_eq!(usage.prompt_tokens, prompt_tokens);
            assert_eq!(usage.completion_tokens, completion_tokens);
            assert_eq!(usage.total_tokens, prompt_tokens + completion_tokens);
            assert_eq!(
                usage.prompt_tokens_details.unwrap().cached_tokens,
                Some(cached_tokens)
            );
        }
    }

    #[test]
    fn reasoning_count_cannot_exceed_observed_completion_ids() {
        for stop in [vec![], vec![3]] {
            let mut state = DeltaGeneratorState::new(
                "request".into(),
                "chat.completion.chunk".into(),
                "model".into(),
                Default::default(),
            );
            for chunk in [
                serde_json::json!({"token_ids":[1,2], "tokens":["a","b"]}),
                serde_json::json!({"token_ids":stop,"tokens":[],"finish_reason":"stop",
                    "completion_usage":{"prompt_tokens":1,"completion_tokens":3,"total_tokens":4,
                    "completion_tokens_details":{"reasoning_tokens":3}}}),
            ] {
                state.update_usage_from_backend_output(&serde_json::from_value(chunk).unwrap());
            }
            let usage = state.get_usage();
            let count = if stop.is_empty() { 2 } else { 3 };
            assert_eq!(usage.completion_tokens, count);
            assert_eq!(usage.total_tokens, count + 1);
            assert_eq!(
                usage.completion_tokens_details.unwrap().reasoning_tokens,
                Some(count)
            );
        }
    }

    #[test]
    fn force_include_usage_inserts_missing_options() {
        let mut options = None;

        force_include_usage(&mut options);

        let options = options.expect("stream options should be inserted");
        assert!(options.include_usage);
        assert!(!options.continuous_usage_stats);
    }

    #[test]
    fn force_include_usage_overrides_false_and_preserves_siblings() {
        let mut options = Some(ChatCompletionStreamOptions {
            include_usage: false,
            continuous_usage_stats: true,
        });

        force_include_usage(&mut options);

        let options = options.expect("stream options should remain present");
        assert!(options.include_usage);
        assert!(options.continuous_usage_stats);
    }
}
