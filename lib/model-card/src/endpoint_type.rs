// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde::{Deserialize, Serialize};
use strum::Display;

#[derive(Copy, Debug, Clone, Display, Serialize, Deserialize, Eq, PartialEq, Hash)]
pub enum EndpointType {
    // Chat Completions API
    Chat,
    /// Older completions API
    Completion,
    /// Embeddings API
    Embedding,
    /// Images API (Diffusion/DALL-E)
    Images,
    /// Audios API (speech/audio generation)
    Audios,
    /// Audio Transcriptions API (speech-to-text)
    Transcriptions,
    /// Videos API (video generation)
    Videos,
    /// Realtime API (bidirectional streaming over WebSocket)
    Realtime,
    /// Experimental: robot action policy sessions (bidirectional streaming)
    Actions,
    /// Classification API (sequence classification / cross-encoder pooling)
    Classify,
    /// Pooling API (raw pooler output: token embeddings, logits, rewards)
    Pooling,
    /// Cross-encoder reranking API
    Rerank,
    /// Responses API
    Responses,
    /// Anthropic Messages API
    AnthropicMessages,
    /// Generate API (token-in/token-out)
    Generate,
    /// System One typed-decisions API
    SystemOne,
    /// Batch API
    Batch,
}

impl EndpointType {
    pub fn as_str(&self) -> &str {
        match self {
            Self::Chat => "chat",
            Self::Completion => "completion",
            Self::Embedding => "embedding",
            Self::Images => "images",
            Self::Audios => "audios",
            Self::Transcriptions => "transcriptions",
            Self::Videos => "videos",
            Self::Realtime => "realtime",
            Self::Actions => "actions",
            Self::Classify => "classify",
            Self::Pooling => "pooling",
            Self::Rerank => "rerank",
            Self::Responses => "responses",
            Self::AnthropicMessages => "anthropic_messages",
            Self::Generate => "generate",
            Self::SystemOne => "systemone",
            Self::Batch => "batch",
        }
    }

    pub fn all() -> Vec<Self> {
        vec![
            Self::Chat,
            Self::Completion,
            Self::Embedding,
            Self::Images,
            Self::Audios,
            Self::Transcriptions,
            Self::Videos,
            Self::Realtime,
            Self::Actions,
            Self::Classify,
            Self::Pooling,
            Self::Rerank,
            Self::Responses,
            Self::AnthropicMessages,
            Self::Generate,
            Self::SystemOne,
            Self::Batch,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn realtime_as_str() {
        assert_eq!(EndpointType::Realtime.as_str(), "realtime");
    }

    #[test]
    fn realtime_in_all() {
        assert!(EndpointType::all().contains(&EndpointType::Realtime));
    }

    #[test]
    fn generate_as_str() {
        assert_eq!(EndpointType::Generate.as_str(), "generate");
    }

    #[test]
    fn generate_in_all() {
        assert!(EndpointType::all().contains(&EndpointType::Generate));
    }

    #[test]
    fn transcriptions_is_registered() {
        assert_eq!(EndpointType::Transcriptions.as_str(), "transcriptions");
        assert!(EndpointType::all().contains(&EndpointType::Transcriptions));
    }

    #[test]
    fn actions_is_registered() {
        assert_eq!(EndpointType::Actions.as_str(), "actions");
        assert!(EndpointType::all().contains(&EndpointType::Actions));
    }

    #[test]
    fn batch_as_str() {
        assert_eq!(EndpointType::Batch.as_str(), "batch");
    }

    #[test]
    fn batch_in_all() {
        assert!(EndpointType::all().contains(&EndpointType::Batch));
    }

    #[test]
    fn systemone_is_registered() {
        assert_eq!(EndpointType::SystemOne.as_str(), "systemone");
        assert!(EndpointType::all().contains(&EndpointType::SystemOne));
    }
}
