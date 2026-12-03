// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub use crate::{Annotated, TokenIdType};

pub mod openai {
    use super::*;
    use dynamo_runtime::pipeline::{ServerStreamingEngine, UnaryEngine};

    pub mod completions {
        use super::*;

        pub use crate::openai::completions::{
            NvCreateCompletionRequest, NvCreateCompletionResponse,
        };

        /// A [`UnaryEngine`] implementation for the OpenAI Completions API
        pub type OpenAICompletionsUnaryEngine =
            UnaryEngine<NvCreateCompletionRequest, NvCreateCompletionResponse>;

        /// A [`ServerStreamingEngine`] implementation for the OpenAI Completions API
        pub type OpenAICompletionsStreamingEngine =
            ServerStreamingEngine<NvCreateCompletionRequest, Annotated<NvCreateCompletionResponse>>;
    }

    pub mod chat_completions {
        use super::*;

        pub use crate::openai::chat_completions::{
            NvCreateChatCompletionRequest, NvCreateChatCompletionResponse,
            NvCreateChatCompletionStreamResponse,
        };

        /// A [`UnaryEngine`] implementation for the OpenAI Chat Completions API
        pub type OpenAIChatCompletionsUnaryEngine =
            UnaryEngine<NvCreateChatCompletionRequest, NvCreateChatCompletionResponse>;

        /// A [`ServerStreamingEngine`] implementation for the OpenAI Chat Completions API
        pub type OpenAIChatCompletionsStreamingEngine = ServerStreamingEngine<
            NvCreateChatCompletionRequest,
            Annotated<NvCreateChatCompletionStreamResponse>,
        >;
    }

    pub mod generate {
        use super::*;
        use crate::worker::llm_backend::LLMEngineOutput;
        use crate::worker::preprocessor::PreprocessedRequest;

        /// A [`ServerStreamingEngine`] implementation for the token-in/token-out
        /// `Generate` API.
        ///
        /// The registered engine is **raw**: it consumes a preprocessed
        /// [`PreprocessedRequest`] and streams [`LLMEngineOutput`] directly, with
        /// no Backend/decoder in between. The handler is responsible for
        /// projecting engine output into the selected client format.
        pub type GenerateStreamingEngine =
            ServerStreamingEngine<PreprocessedRequest, Annotated<LLMEngineOutput>>;
    }

    pub mod embeddings {
        use super::*;

        pub use crate::openai::embeddings::{NvCreateEmbeddingRequest, NvCreateEmbeddingResponse};

        /// A [`UnaryEngine`] implementation for the OpenAI Embeddings API
        pub type OpenAIEmbeddingsUnaryEngine =
            UnaryEngine<NvCreateEmbeddingRequest, NvCreateEmbeddingResponse>;

        /// A [`ServerStreamingEngine`] implementation for the OpenAI Embeddings API
        pub type OpenAIEmbeddingsStreamingEngine =
            ServerStreamingEngine<NvCreateEmbeddingRequest, Annotated<NvCreateEmbeddingResponse>>;
    }

    pub mod classify {
        use super::*;

        pub use crate::openai::classify::{NvCreateClassifyRequest, NvCreateClassifyResponse};

        /// A [`UnaryEngine`] implementation for the `/classify` API
        pub type OpenAIClassifyUnaryEngine =
            UnaryEngine<NvCreateClassifyRequest, NvCreateClassifyResponse>;

        /// A [`ServerStreamingEngine`] implementation for the `/classify` API
        pub type OpenAIClassifyStreamingEngine =
            ServerStreamingEngine<NvCreateClassifyRequest, Annotated<NvCreateClassifyResponse>>;
    }

    pub mod pooling {
        use super::*;

        pub use crate::openai::pooling::{NvCreatePoolingRequest, NvCreatePoolingResponse};

        /// A [`UnaryEngine`] implementation for the `/pooling` API
        pub type OpenAIPoolingUnaryEngine =
            UnaryEngine<NvCreatePoolingRequest, NvCreatePoolingResponse>;

        /// A [`ServerStreamingEngine`] implementation for the `/pooling` API
        pub type OpenAIPoolingStreamingEngine =
            ServerStreamingEngine<NvCreatePoolingRequest, Annotated<NvCreatePoolingResponse>>;
    }

    pub mod rerank {
        use super::*;

        pub use crate::openai::rerank::{NvCreateRerankRequest, NvCreateRerankResponse};

        pub type OpenAIRerankUnaryEngine =
            UnaryEngine<NvCreateRerankRequest, NvCreateRerankResponse>;

        pub type OpenAIRerankStreamingEngine =
            ServerStreamingEngine<NvCreateRerankRequest, Annotated<NvCreateRerankResponse>>;
    }

    pub mod images {
        use super::*;

        pub use crate::openai::images::{NvCreateImageRequest, NvImagesResponse};

        /// A [`UnaryEngine`] implementation for the OpenAI Images API
        pub type OpenAIImagesUnaryEngine = UnaryEngine<NvCreateImageRequest, NvImagesResponse>;

        /// A [`ServerStreamingEngine`] implementation for the OpenAI Images API.
        ///
        /// **Note**: This "streaming" refers to the internal routing/distribution architecture,
        /// NOT client-facing Server-Sent Events (SSE) streaming. Image generation does not
        /// support progressive streaming to clients - images are generated completely and
        /// returned as finished artifacts (URLs or base64).
        ///
        /// The HTTP endpoint folds this stream into a single response before returning to clients,
        /// similar to how embeddings work. The streaming infrastructure is used for:
        /// - Consistent routing architecture across all model types
        /// - Request distribution via PushRouter
        /// - Worker fault detection and load balancing
        pub type OpenAIImagesStreamingEngine =
            ServerStreamingEngine<NvCreateImageRequest, Annotated<NvImagesResponse>>;
    }

    pub mod videos {
        use super::*;

        pub use crate::openai::videos::{NvCreateVideoRequest, NvVideosResponse};

        /// A [`UnaryEngine`] implementation for the OpenAI Videos API
        pub type OpenAIVideosUnaryEngine = UnaryEngine<NvCreateVideoRequest, NvVideosResponse>;

        /// A [`ServerStreamingEngine`] implementation for the OpenAI Videos API
        pub type OpenAIVideosStreamingEngine =
            ServerStreamingEngine<NvCreateVideoRequest, Annotated<NvVideosResponse>>;
    }

    pub mod audios {
        use super::*;

        pub use crate::openai::audios::{NvAudioSpeechResponse, NvCreateAudioSpeechRequest};

        /// A [`UnaryEngine`] implementation for the Audio Speech API
        pub type OpenAIAudiosUnaryEngine =
            UnaryEngine<NvCreateAudioSpeechRequest, NvAudioSpeechResponse>;

        /// A [`ServerStreamingEngine`] implementation for the Audio Speech API
        pub type OpenAIAudiosStreamingEngine =
            ServerStreamingEngine<NvCreateAudioSpeechRequest, Annotated<NvAudioSpeechResponse>>;
    }

    pub mod transcriptions {
        use super::*;

        pub use crate::openai::transcriptions::{
            NvAudioTranscriptionResponse, NvCreateAudioTranscriptionRequest,
        };

        pub type OpenAITranscriptionsUnaryEngine =
            UnaryEngine<NvCreateAudioTranscriptionRequest, NvAudioTranscriptionResponse>;

        pub type OpenAITranscriptionsStreamingEngine = ServerStreamingEngine<
            NvCreateAudioTranscriptionRequest,
            Annotated<NvAudioTranscriptionResponse>,
        >;
    }
}

pub mod generic {
    use super::*;
    use dynamo_runtime::pipeline::{
        BidirectionalStreamingEngine, ServerStreamingEngine, UnaryEngine,
    };

    pub mod tensor {
        use super::*;

        pub use crate::tensor::{NvCreateTensorRequest, NvCreateTensorResponse};

        /// A [`UnaryEngine`] implementation for the generic Tensor API
        pub type TensorUnaryEngine = UnaryEngine<NvCreateTensorRequest, NvCreateTensorResponse>;

        /// A [`ServerStreamingEngine`] implementation for the generic Tensor API
        pub type TensorStreamingEngine =
            ServerStreamingEngine<NvCreateTensorRequest, Annotated<NvCreateTensorResponse>>;
    }

    pub mod actions {
        use super::*;
        use bytes::Bytes;
        use dynamo_runtime::error::{DynamoError, ErrorType};
        use dynamo_runtime::protocols::maybe_error::MaybeError;
        use serde::{Deserialize, Serialize};

        /// What one [`ActionFrame`] carries.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(rename_all = "lowercase")]
        pub enum ActionFrameKind {
            /// A binary WebSocket message; `data` is its payload, opaque to
            /// the frontend (OpenPI: MessagePack with NumPy markers).
            Binary,
            /// A text WebSocket message; `data` is its UTF-8 payload.
            Text,
            /// Either peer closed the connection. The relay forwards the optional
            /// close code and reason to the other peer.
            Close,
        }

        /// One WebSocket message of a robot action-policy connection, relayed
        /// unchanged between the client and the worker that owns the
        /// connection's protocol state.
        #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
        pub struct ActionFrame {
            pub kind: ActionFrameKind,
            #[serde(default)]
            pub data: Bytes,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            pub code: Option<u16>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            pub reason: Option<String>,
        }

        impl ActionFrame {
            pub fn binary(data: impl Into<Bytes>) -> Self {
                Self {
                    kind: ActionFrameKind::Binary,
                    data: data.into(),
                    code: None,
                    reason: None,
                }
            }

            pub fn text(data: impl Into<Bytes>) -> Self {
                Self {
                    kind: ActionFrameKind::Text,
                    data: data.into(),
                    code: None,
                    reason: None,
                }
            }
        }

        /// Worker annotation whose ordinary WebSocket Close can also report a policy failure.
        #[derive(Clone, Debug, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct ActionResponse(pub Annotated<ActionFrame>);

        impl ActionResponse {
            pub fn from_data(frame: ActionFrame) -> Self {
                Self(Annotated::from_data(frame))
            }
        }

        impl MaybeError for ActionResponse {
            fn from_err(error: impl std::error::Error + 'static) -> Self {
                Self(Annotated::from_err(error))
            }

            fn err(&self) -> Option<DynamoError> {
                if self.0.error.is_some() || self.0.is_error() {
                    return self.0.error.clone().or_else(|| self.0.err());
                }
                let frame = self.0.data.as_ref()?;
                if frame.kind != ActionFrameKind::Close {
                    return None;
                }
                let kind = match frame.code? {
                    1002 | 1003 | 1007 | 1008 => ErrorType::InvalidRequest,
                    1009 => ErrorType::PayloadTooLarge,
                    1010 | 1014 => ErrorType::BackendProtocol,
                    1011 => ErrorType::Internal,
                    1012 => ErrorType::WorkerUnavailable,
                    1013 => ErrorType::WorkerOverloaded,
                    // Normal and application-defined codes carry no portable error semantics.
                    _ => return None,
                };
                Some(
                    DynamoError::builder()
                        .error_type(kind)
                        .message("OpenPI policy closed the session")
                        .build(),
                )
            }
        }

        /// A [`BidirectionalStreamingEngine`] for robot action policies served
        /// over the OpenPI WebSocket protocol (`/v1/realtime/robot/openpi`).
        ///
        /// One stream per WebSocket connection: the frontend forwards each
        /// client message as an [`ActionFrame`] and writes each frame the
        /// worker yields back to the socket. The worker owns the protocol
        /// (handshake, sessions, limits), so the frontend never decodes `data`.
        pub type ActionBidirectionalEngine =
            BidirectionalStreamingEngine<ActionFrame, ActionResponse>;

        #[cfg(test)]
        mod tests {
            use super::*;

            #[test]
            fn legacy_close_reports_policy_error_without_changing_worker_bytes() {
                for (code, expected) in [
                    (1000, None),
                    (1001, None),
                    (1008, Some(ErrorType::InvalidRequest)),
                    (1009, Some(ErrorType::PayloadTooLarge)),
                    (1010, Some(ErrorType::BackendProtocol)),
                    (1011, Some(ErrorType::Internal)),
                    (1012, Some(ErrorType::WorkerUnavailable)),
                    (1013, Some(ErrorType::WorkerOverloaded)),
                    (4001, None),
                ] {
                    let worker = Annotated::from_data(ActionFrame {
                        kind: ActionFrameKind::Close,
                        data: Bytes::new(),
                        code: Some(code),
                        reason: Some("policy response".to_string()),
                    });
                    assert!(worker.err().is_none());
                    let old_wire = rmp_serde::to_vec_named(&worker).unwrap();
                    let response: ActionResponse = rmp_serde::from_slice(&old_wire).unwrap();
                    assert_eq!(response.err().map(|error| error.error_type()), expected);
                    let new_wire = rmp_serde::to_vec_named(&response).unwrap();
                    assert_eq!(new_wire, old_wire);
                    let old_reader: Annotated<ActionFrame> =
                        rmp_serde::from_slice(&new_wire).unwrap();
                    assert_eq!(old_reader.data, worker.data);
                }
            }

            #[test]
            fn action_response_keeps_typed_errors_and_treats_binary_payloads_as_opaque() {
                let mut frame = ActionFrame::binary(Bytes::from_static(&[0xc1, 0xff]));
                frame.code = Some(1011);
                assert!(ActionResponse::from_data(frame.clone()).err().is_none());

                frame.kind = ActionFrameKind::Close;
                let original = DynamoError::builder()
                    .error_type(ErrorType::Disconnected)
                    .message("transport")
                    .build();
                let mut annotated = Annotated::from_err(original);
                annotated.data = Some(frame);
                assert_eq!(
                    ActionResponse(annotated).err().unwrap().error_type(),
                    ErrorType::Disconnected
                );
            }
        }
    }

    pub mod realtime {
        use super::*;

        pub use dynamo_protocols::types::realtime::{
            DynamoRealtimeClientEvent, RealtimeServerEvent,
        };

        /// A [`BidirectionalStreamingEngine`] implementation for the OpenAI
        /// Realtime API.
        ///
        /// Many-in / many-out: the client streams a sequence of [`DynamoRealtimeClientEvent`]
        /// frames over the lifetime of one session and receives a stream of
        /// [`RealtimeServerEvent`] frames back. Used by the experimental
        /// `/v1/realtime` WebSocket endpoint. The canonical concrete implementor of
        /// the input side is [`dynamo_runtime::pipeline::RequestStream`].
        pub type RealtimeBidirectionalEngine =
            BidirectionalStreamingEngine<DynamoRealtimeClientEvent, Annotated<RealtimeServerEvent>>;
    }
}

pub use generic::actions::{
    ActionBidirectionalEngine, ActionFrame, ActionFrameKind, ActionResponse,
};
pub use generic::realtime::RealtimeBidirectionalEngine;
