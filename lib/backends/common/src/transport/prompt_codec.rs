// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Compiled once per tonic version (see transport.rs): `tonic` and `prost` name that version's crates.

use std::marker::PhantomData;

use bytes::BufMut;
use prost::Message;
use tonic::codec::{Codec, DecodeBuf, Decoder, EncodeBuf, Encoder};
use tonic::codegen::http::uri::PathAndQuery;
use tonic::transport::Channel;
use tonic::{Request, Response, Status, Streaming};

use crate::transport::packed_ids::{PackedId, PackedIds};

/// Where an engine's generate request keeps the prompt's token ids.
///
/// Implemented on a marker type in the engine's crate, which may not own the request type.
pub trait PromptField: 'static {
    type Request: Message + Send + Sync + 'static;
    type Id: PackedId;

    /// Numbers of the fields that lead to the ids, outermost first; the last is the packed field
    /// itself.
    const PATH: &'static [u32];

    /// Take the ids out of `request`, when it carries the prompt in that field.
    fn take_ids(request: &mut Self::Request) -> Option<Vec<Self::Id>>;
}

/// Separate the packed prompt before sizing so prost never rescans the token vector.
struct PreparedRequest<F: PromptField> {
    request: F::Request,
    ids: Option<PackedIds<F::Id>>,
}

impl<F: PromptField> PreparedRequest<F> {
    fn new(mut request: F::Request) -> Self {
        let ids = F::take_ids(&mut request).map(PackedIds::new);
        Self { request, ids }
    }

    fn encoded_len(&self) -> usize {
        self.request.encoded_len() + self.ids.as_ref().map_or(0, |ids| ids.encoded_len(F::PATH))
    }

    fn write(self, dst: &mut impl BufMut) {
        self.request.encode_raw(dst);
        if let Some(ids) = self.ids {
            ids.write(F::PATH, dst);
        }
    }
}

/// The bytes the generate codec sends for `request`, for an engine crate's test of its
/// `PromptField`.
#[doc(hidden)]
pub fn encode_prompt_request<F: PromptField>(request: F::Request) -> Vec<u8> {
    let mut bytes = Vec::new();
    let request = PreparedRequest::<F>::new(request);
    let expected = request.encoded_len();
    request.write(&mut bytes);
    assert_eq!(expected, bytes.len());
    bytes
}

/// tonic codec for a generate call, and its own encoder and decoder: `PreparedRequest` out,
/// prost's decode in.
struct PromptCodec<F, Resp>(PhantomData<fn(F) -> Resp>);

impl<F, Resp> Codec for PromptCodec<F, Resp>
where
    F: PromptField,
    Resp: Message + Default + 'static,
{
    type Encode = PreparedRequest<F>;
    type Decode = Resp;
    type Encoder = Self;
    type Decoder = Self;

    fn encoder(&mut self) -> Self {
        Self(PhantomData)
    }

    fn decoder(&mut self) -> Self {
        Self(PhantomData)
    }
}

impl<F: PromptField, Resp> Encoder for PromptCodec<F, Resp> {
    type Item = PreparedRequest<F>;
    type Error = Status;

    fn encode(&mut self, item: Self::Item, dst: &mut EncodeBuf<'_>) -> Result<(), Status> {
        item.write(dst);
        Ok(())
    }
}

impl<F, Resp: Message + Default> Decoder for PromptCodec<F, Resp> {
    type Item = Resp;
    type Error = Status;

    fn decode(&mut self, src: &mut DecodeBuf<'_>) -> Result<Option<Resp>, Status> {
        Resp::decode(src)
            .map(Some)
            .map_err(|error| Status::internal(error.to_string()))
    }
}

/// Open a server-streaming generate call on gRPC `path` (`/<service>/<method>`) as tonic's
/// generated client method does, with `PromptCodec` in place of prost's codec. It does not set
/// the `GrpcMethod` request extension the generated method sets for interceptors.
pub async fn generate_stream<F, Resp>(
    channel: Channel,
    request: Request<F::Request>,
    path: &'static str,
    max_message_size: usize,
) -> Result<Response<Streaming<Resp>>, Status>
where
    F: PromptField,
    Resp: Message + Default + 'static,
{
    // A tonic encode failure resets the stream and looks like a disconnected
    // worker. Reject the request before opening the RPC so it is never retried.
    let request = request.map(PreparedRequest::<F>::new);
    let size = request.get_ref().encoded_len();
    if size > max_message_size {
        return Err(Status::invalid_argument(format!(
            "request of {size} bytes exceeds the {max_message_size}-byte limit"
        )));
    }
    let mut client = tonic::client::Grpc::new(channel)
        .max_decoding_message_size(max_message_size)
        .max_encoding_message_size(max_message_size);
    client
        .ready()
        .await
        .map_err(|error| Status::unknown(format!("Service was not ready: {error}")))?;
    client
        .server_streaming(
            request,
            PathAndQuery::from_static(path),
            PromptCodec::<F, Resp>(PhantomData),
        )
        .await
}
