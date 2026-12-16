// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The payloads of a call. A payload sets what one item of a call is, and how much of it Dynamo
//! reads. It does not set how many items a stream has.
//!
//! Only the tokens payload is here. The frames payload and the JSON payload of the design join
//! [`EntryServing`](super::EntryServing) when a host serves them.

use std::sync::Arc;

use futures::StreamExt;

use super::serving::ItemStream;
use crate::engine::{LLMEngineOutput, MultimodalItemRef, PreprocessedRequest};
use crate::error::{DynamoError, invalid_argument};
use dynamo_frontend_protocols::worker::preprocessor::{MultimodalDataMap, MultimodalUuidMap};

/// What one item of a call is.
///
/// The four types of a payload are the head in, one item in, the head out and one item out.
/// Each stream can have one item or many: the payload does not set the shape.
pub trait Payload: Send + Sync + 'static {
    /// What goes in before the stream.
    type Head: Send + 'static;
    /// One item of the stream in.
    type In: Send + 'static;
    /// What comes out before the stream.
    type ReplyHead: Send + 'static;
    /// One item of the stream out.
    type Out: Send + 'static;
}

/// The tokens payload. Dynamo reads all of it: the router uses the token IDs of the first item
/// in, and the frontend migrates a call with one item in after the first chunk out.
///
/// - The head in has the values that are fixed for the call: the model, the sampling values,
///   the stop rules and the routing hints ([`TokenHead`]).
/// - One item in is a token input: the token IDs, with their media references ([`TokenInput`]).
/// - The head out is empty.
/// - One item out is a token chunk: the IDs, the finish reason and the usage
///   ([`LLMEngineOutput`]).
///
/// The stream out has the rules of an [`LLMEngine`](crate::engine::LLMEngine) stream:
///
/// - It ends with one terminal item: a chunk with a finish reason, or an `Err`. No item comes
///   after it.
/// - After a cancel, it ends with [`LLMEngineOutput::cancelled`].
/// - An entry with the encode role ends a call that succeeds with
///   [`LLMEngineOutput::encode_terminal`], which carries the handoff to the next role.
/// - In a debug build, the host checks the stream and panics when it breaks a rule.
pub struct Tokens;

impl Payload for Tokens {
    type Head = TokenHead;
    type In = TokenInput;
    type ReplyHead = ();
    type Out = LLMEngineOutput;
}

/// The head in of a token call: a [`PreprocessedRequest`] with no token IDs and no media.
///
/// The token IDs and the media references are in the items in. A plugin that serves one item
/// in joins the two with [`TokenHead::join`] or [`TokenHead::into_request`], so its conversion
/// code works on a whole [`PreprocessedRequest`] as before.
#[derive(Clone)]
pub struct TokenHead(PreprocessedRequest);

impl TokenHead {
    /// Split a whole request into the head and the one item in.
    pub fn split(mut request: PreprocessedRequest) -> (Self, TokenInput) {
        let input = TokenInput {
            token_ids: std::mem::take(&mut request.token_ids),
            prompt_embeds: request.prompt_embeds.take(),
            multi_modal_data: request.multi_modal_data.take(),
            multi_modal_uuids: request.multi_modal_uuids.take(),
            multi_modal_order: request.multi_modal_order.take(),
        };
        (Self(request), input)
    }

    /// The fixed values of the call. The token IDs and the media fields are empty here.
    pub fn request(&self) -> &PreprocessedRequest {
        &self.0
    }

    /// The whole request of a call with this one item in.
    pub fn join(mut self, input: TokenInput) -> PreprocessedRequest {
        self.0.token_ids = input.token_ids;
        self.0.prompt_embeds = input.prompt_embeds;
        self.0.multi_modal_data = input.multi_modal_data;
        self.0.multi_modal_uuids = input.multi_modal_uuids;
        self.0.multi_modal_order = input.multi_modal_order;
        self.0
    }

    /// The whole request of a call that has one item in: the first item of `input`.
    ///
    /// The hosts send a tokens call with one item in. It does not read past the first item. It
    /// fails with the class invalid argument when the stream in has no item.
    pub async fn into_request(
        self,
        mut input: ItemStream<TokenInput>,
    ) -> Result<PreprocessedRequest, DynamoError> {
        match input.next().await {
            Some(item) => Ok(self.join(item)),
            None => Err(invalid_argument("a token call needs one item in")),
        }
    }
}

/// One item in of a token call: the token IDs, with their media references.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
pub struct TokenInput {
    /// The token IDs of this item.
    pub token_ids: Arc<Vec<u32>>,
    /// Embeddings computed before the call, as a base64 PyTorch tensor. If set, the engine
    /// uses them in place of the token IDs.
    pub prompt_embeds: Option<String>,
    /// The media of this item, by modality.
    pub multi_modal_data: Option<MultimodalDataMap>,
    /// The cache identities of the media, in the order of `multi_modal_data`.
    pub multi_modal_uuids: Option<MultimodalUuidMap>,
    /// The media references, in the order in which the prompt has them.
    pub multi_modal_order: Option<Vec<MultimodalItemRef>>,
}

impl TokenInput {
    /// An item with token IDs and no media.
    pub fn tokens(token_ids: Vec<u32>) -> Self {
        Self {
            token_ids: Arc::new(token_ids),
            ..Self::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use futures::stream;

    use super::*;
    use crate::engine::{MultimodalData, SamplingOptions, StopConditions};

    fn request() -> PreprocessedRequest {
        let mut request = PreprocessedRequest::builder()
            .model("model".to_string())
            .token_ids(vec![1, 2, 3])
            .stop_conditions(StopConditions {
                max_tokens: Some(4),
                ..Default::default()
            })
            .sampling_options(SamplingOptions {
                temperature: Some(0.5),
                ..Default::default()
            })
            .output_options(Default::default())
            .eos_token_ids(vec![9])
            .build()
            .expect("a whole request");
        request.prompt_embeds = Some("embeds".to_string());
        request.multi_modal_data = Some(HashMap::from([(
            "image_url".to_string(),
            vec![MultimodalData::Url(
                url::Url::parse("http://example.com/a.png").unwrap(),
            )],
        )]));
        request.multi_modal_uuids = Some(HashMap::from([(
            "image_url".to_string(),
            vec![Some("a".to_string())],
        )]));
        request.multi_modal_order = Some(vec![MultimodalItemRef {
            modality: "image_url".to_string(),
            index: 0,
        }]);
        request
    }

    #[test]
    fn the_head_has_no_token_ids_and_no_media() {
        let (head, input) = TokenHead::split(request());
        let fixed = head.request();
        assert!(fixed.token_ids.is_empty());
        assert!(fixed.prompt_embeds.is_none());
        assert!(fixed.multi_modal_data.is_none());
        assert!(fixed.multi_modal_uuids.is_none());
        assert!(fixed.multi_modal_order.is_none());
        assert_eq!(fixed.model, "model");
        assert_eq!(fixed.stop_conditions.max_tokens, Some(4));
        assert_eq!(fixed.sampling_options.temperature, Some(0.5));
        assert_eq!(fixed.eos_token_ids, vec![9]);

        assert_eq!(*input.token_ids, vec![1, 2, 3]);
        assert_eq!(input.prompt_embeds.as_deref(), Some("embeds"));
        assert_eq!(input.multi_modal_data.as_ref().map(HashMap::len), Some(1));
        assert_eq!(input.multi_modal_uuids.as_ref().map(HashMap::len), Some(1));
        assert_eq!(input.multi_modal_order.as_ref().map(Vec::len), Some(1));
    }

    #[test]
    fn a_split_and_a_join_give_the_same_request() {
        let whole = request();
        let (head, input) = TokenHead::split(whole.clone());
        let joined = head.join(input);
        assert_eq!(
            serde_json::to_value(&joined).unwrap(),
            serde_json::to_value(&whole).unwrap()
        );
    }

    #[tokio::test]
    async fn a_call_with_one_item_in_reads_the_first_item() {
        let (head, input) = TokenHead::split(request());
        let second = TokenInput::tokens(vec![7]);
        let joined = head
            .into_request(stream::iter([input, second]).boxed())
            .await
            .unwrap();
        assert_eq!(*joined.token_ids, vec![1, 2, 3]);
    }

    #[tokio::test]
    async fn a_call_with_no_item_in_is_an_invalid_argument() {
        let (head, _) = TokenHead::split(request());
        let error = head
            .into_request(stream::empty().boxed())
            .await
            .expect_err("no item in");
        assert!(matches!(
            error.error_type(),
            crate::error::ErrorType::Backend(crate::error::BackendError::InvalidArgument)
        ));
    }
}
