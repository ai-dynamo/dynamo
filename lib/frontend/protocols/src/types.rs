// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The request and response types of each API, grouped by API. The engine type of each
//! API joins these with the runtime's engine traits, so it lives in
//! `dynamo_discovery::types`, which re-exports this module's paths.

pub use crate::{Annotated, TokenIdType};

pub mod openai {
    pub mod completions {
        pub use crate::openai::completions::{
            NvCreateCompletionRequest, NvCreateCompletionResponse,
        };
    }

    pub mod chat_completions {
        pub use crate::openai::chat_completions::{
            NvCreateChatCompletionRequest, NvCreateChatCompletionResponse,
            NvCreateChatCompletionStreamResponse,
        };
    }

    pub mod embeddings {
        pub use crate::openai::embeddings::{NvCreateEmbeddingRequest, NvCreateEmbeddingResponse};
    }

    pub mod classify {
        pub use crate::openai::classify::{NvCreateClassifyRequest, NvCreateClassifyResponse};
    }

    pub mod pooling {
        pub use crate::openai::pooling::{NvCreatePoolingRequest, NvCreatePoolingResponse};
    }

    pub mod rerank {
        pub use crate::openai::rerank::{NvCreateRerankRequest, NvCreateRerankResponse};
    }

    pub mod images {
        pub use crate::openai::images::{NvCreateImageRequest, NvImagesResponse};
    }

    pub mod videos {
        pub use crate::openai::videos::{NvCreateVideoRequest, NvVideosResponse};
    }

    pub mod audios {
        pub use crate::openai::audios::{NvAudioSpeechResponse, NvCreateAudioSpeechRequest};
    }

    pub mod transcriptions {
        pub use crate::openai::transcriptions::{
            NvAudioTranscriptionResponse, NvCreateAudioTranscriptionRequest,
        };
    }
}

pub mod generic {
    pub mod tensor {
        pub use crate::tensor::{NvCreateTensorRequest, NvCreateTensorResponse};
    }

    pub mod realtime {
        pub use dynamo_protocols::types::realtime::{
            DynamoRealtimeClientEvent, RealtimeServerEvent,
        };
    }
}

/// Experimental API types, with no compatibility guarantee: see [`crate::experimental`].
pub mod experimental {
    pub mod frames {
        pub use crate::experimental::frames::{
            Frame, FrameKind, FrameResponse, RequestHead, RequestItem, ResponseHead, ResponseItem,
            StreamItem,
        };
    }
}
