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

/// Experimental API types.
///
/// Items here have no compatibility guarantee: Dynamo can change or remove one in any release,
/// without a deprecation period, including the wire format between a frontend and a worker.
/// Each API has its own submodule and is imported by name, so that a dependence on it is
/// visible where it is used.
pub mod experimental {
    /// Robot action-policy sessions: one bidirectional stream per client connection, whose
    /// frames the frontend relays unchanged between the client and the engine serving it.
    pub mod actions {
        use bytes::Bytes;
        use dynamo_error::{Annotated, DynamoError, ErrorType, MaybeError};
        use serde::{Deserialize, Serialize};

        /// What one [`ActionFrame`] carries.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(rename_all = "lowercase")]
        pub enum ActionFrameKind {
            /// A binary message; `data` is its payload, opaque to the frontend.
            Binary,
            /// A text message; `data` is its UTF-8 payload.
            Text,
            /// Either peer closed the session. The relay forwards the optional close code
            /// and reason to the other peer.
            Close,
        }

        /// One message of an action-policy session, relayed unchanged between the client
        /// and the engine that owns the session's protocol state.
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

        /// A frame the engine sends back. Its close code can also report a policy failure,
        /// so telemetry and routing see the failure without the frontend decoding `data`.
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
                if let Some(error) = self.0.err() {
                    return Some(error);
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
                        .message("action policy closed the session")
                        .build(),
                )
            }
        }

        #[cfg(test)]
        mod tests {
            use super::*;

            #[test]
            fn close_code_reports_policy_error_without_changing_the_wire() {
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
                    let plain = rmp_serde::to_vec_named(&worker).unwrap();
                    let response: ActionResponse = rmp_serde::from_slice(&plain).unwrap();
                    assert_eq!(response.err().map(|error| error.error_type()), expected);
                    assert_eq!(rmp_serde::to_vec_named(&response).unwrap(), plain);
                }
            }

            #[test]
            fn typed_errors_win_and_binary_payloads_stay_opaque() {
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
}
