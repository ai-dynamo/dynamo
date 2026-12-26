// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Annotation events the frontend's own stages exchange on the response stream. The
//! preprocessor emits them and the HTTP service reads them; they are not sent to a worker.

use std::time::Duration;

use dynamo_error::annotated::Annotated;

/// Omit count fields from the serialized annotation when zero.
fn is_zero(value: &usize) -> bool {
    *value == 0
}

pub const ANNOTATION_LLM_METRICS: &str = "llm_metrics";

/// Marks the payload-only usage chunk. It carries the same `LLMMetricAnnotation`
/// payload as `ANNOTATION_LLM_METRICS` but on a dedicated tag so the client-path
/// `EventConverter` can strip it entirely, including data. It exists solely to
/// carry `usage` to the payload `DeltaAggregator` and is never sent to the client.
pub const ANNOTATION_PAYLOAD_USAGE: &str = "payload_usage";

/// In-process delivery of reasoning buffered behind a native Kimi tool call.
#[derive(Debug, Clone, Default, PartialEq)]
pub enum ReasoningDelivery {
    #[default]
    Live,
    /// Count the source tokens now, even if the stream is canceled before replay.
    Deferred,
    /// A completed call immediately followed by buffered thoughts and,
    /// optionally, reasoning from the closing frame itself.
    ToolBeforeReasoning {
        following_thoughts: usize,
        mixed: bool,
        metered: bool,
    },
    /// Only this range of Chat scores belongs to the thought. Surrounding
    /// entries belong to tool fragments buffered before or after it.
    Replay {
        source_scores: std::ops::Range<usize>,
    },
}

impl LLMMetricAnnotation {
    pub fn replay_scores(&self) -> Option<std::ops::Range<usize>> {
        match &self.reasoning_delivery {
            ReasoningDelivery::Replay { source_scores } => Some(source_scores.clone()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct LLMMetricAnnotation {
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub chunk_tokens: usize,
    #[serde(skip)]
    pub reasoning_delivery: ReasoningDelivery,
    /// Text following a standalone opening token in a multi-token chunk. Used
    /// only in-process to match the reasoning parser's output back to its tokens.
    #[serde(skip)]
    pub text_after_think_opener: Option<Box<str>>,
    pub cached_tokens: Option<usize>,
    /// Number of `image_url` content parts in the request (0 for text-only).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub image_count: usize,
    /// Number of `video_url` content parts in the request (0 for text-only).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub video_count: usize,
    /// Number of `audio_url` content parts in the request (0 for text-only).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub audio_count: usize,
    /// Calculated image-placeholder token count summed across the request.
    /// `None` when the model is unsupported, media dimensions are incomplete,
    /// or request-level processor overrides make the static count unreliable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_tokens: Option<usize>,
    /// Prefill worker ID (for TTFT attribution in disaggregated mode)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_worker_id: Option<u64>,
    /// Prefill worker DP rank
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_dp_rank: Option<u32>,
    /// Prefill worker type ("prefill" or "decode") for Prometheus metric labeling.
    /// Stored at routing time to avoid expensive MDC lookup when updating TTFT metrics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_worker_type: Option<String>,
    /// Decode worker ID (for ITL attribution in disaggregated mode)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_worker_id: Option<u64>,
    /// Decode worker DP rank
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_dp_rank: Option<u32>,
    /// Decode worker type ("prefill" or "decode") for Prometheus metric labeling.
    /// Stored at routing time to avoid expensive MDC lookup when updating ITL metrics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_worker_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenize_latency: Option<Duration>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detokenize_total_latency: Option<Duration>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detokenize_count: Option<u64>,
}

impl LLMMetricAnnotation {
    /// Convert this metrics struct to an Annotated event.
    pub fn to_annotation<T>(&self) -> Result<Annotated<T>, serde_json::Error> {
        Annotated::from_annotation(ANNOTATION_LLM_METRICS, self)
    }

    /// Extract LLM metrics from an Annotated event, if present.
    pub fn from_annotation<T>(
        annotation: &Annotated<T>,
    ) -> Result<Option<LLMMetricAnnotation>, Box<dyn std::error::Error>> {
        // Metrics ride on an event-tagged annotation: `ANNOTATION_LLM_METRICS`
        // for per-chunk metrics (kept on the client stream as content, comment
        // stripped) and `ANNOTATION_PAYLOAD_USAGE` for the payload-only final usage
        // chunk. Both carry the serialized `LLMMetricAnnotation` as their comment.
        let Some(event) = annotation.event.as_deref() else {
            return Ok(None);
        };
        if event != ANNOTATION_LLM_METRICS && event != ANNOTATION_PAYLOAD_USAGE {
            return Ok(None);
        }
        let comments = annotation
            .comment
            .as_ref()
            .ok_or("missing comments block")?;
        if comments.len() != 1 {
            return Err("malformed comments block - expected exactly 1 comment".into());
        }
        let metrics: LLMMetricAnnotation = serde_json::from_str(&comments[0])?;
        Ok(Some(metrics))
    }
}
