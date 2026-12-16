// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! # Dynamo frontend protocols
//!
//! This crate contains the protocols, i.e. message formats, used to exchange requests and responses
//! both publicly via the HTTP API and internally between Dynamo components.
//!

use futures::{Stream, StreamExt};
use serde::{Deserialize, Serialize};

pub mod agents;
pub mod annotations;
pub mod anthropic;
pub mod codec;
pub mod experimental;
pub mod nvext;
pub mod openai;
pub mod parser_version;
pub mod request_state;
pub mod response_merge;
pub mod systemone;
pub mod tensor;
pub mod types;
pub mod unified;
pub mod worker;

#[cfg(test)]
#[path = "../../../transports/src/test_utils.rs"]
mod test_utils;

/// The token ID type
pub type TokenIdType = u32;
/// A boxed stream of `T`. It names the same type as `dynamo_runtime::engine::DataStream`,
/// so values pass between the two unchanged.
pub type DataStream<T> = std::pin::Pin<Box<dyn futures::Stream<Item = T> + Send>>;

/// The response envelope of every Dynamo stream. It lives in `dynamo-error`, so this
/// crate carries it without linking the runtime.
pub use dynamo_error::Annotated;

/// The LLM responses have multiple different fields and nests of objects to get to the actual
/// text completion returned. This trait can be applied to the `choice` level objects to extract
/// the completion text.
///
/// To avoid an optional, if no completion text is found, the [`ContentProvider::content`] should
/// return an empty string.
pub trait ContentProvider {
    fn content(&self) -> String;
}

/// Trait on request types that allows us to validate the data
pub trait ValidateRequest {
    fn validate(&self) -> Result<(), anyhow::Error>;
}

/// Converts of a stream of [codec::Message]s into a stream of [Annotated]s.
pub fn convert_sse_stream<R>(
    stream: impl Stream<Item = Result<codec::Message, codec::SseCodecError>>,
) -> impl Stream<Item = Annotated<R>>
where
    R: for<'de> Deserialize<'de> + Serialize,
{
    stream.map(|message| match message {
        Ok(message) => {
            let delta = Annotated::<R>::try_from(message);
            match delta {
                Ok(delta) => delta,
                Err(e) => Annotated::from_error(e.to_string()),
            }
        }
        Err(e) => Annotated::from_error(e.to_string()),
    })
}
