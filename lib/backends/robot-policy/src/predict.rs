// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Send one unary Predict without copying camera bytes into tonic's encode buffer.

use std::pin::Pin;
use std::task::{Context, Poll};

use bytes::{BufMut, Bytes, BytesMut};
use http_body::{Body, Frame, SizeHint};
use prost::{Message, encoding};
use tonic::codegen::http;
use tonic::transport::Channel;
use tonic::{Request, Response, Status};
use tower::ServiceExt;

use super::MAX_RPC_BYTES;
use super::wire::{Observation, Prediction, policy_scheduler_client::PolicySchedulerClient};

// Below a default HTTP/2 data frame, let tonic coalesce everything in one write.
const SPLIT_AT: usize = 16 * 1024;

pub(super) async fn send(
    channel: Channel,
    mut request: Request<Observation>,
) -> Result<Response<Prediction>, Status> {
    let mut body = PredictBody::split(request.get_mut()).map_err(|len| {
        Status::out_of_range(format!(
            "encoded observation is {len} bytes, limit is {MAX_RPC_BYTES}"
        ))
    })?;
    // Tonic encodes lazily. Replace only this call's body before the channel
    // polls it, retaining the generated path, deadline, trailers and decoder.
    let service = channel.map_request(move |mut req: http::Request<tonic::body::Body>| {
        if let Some(body) = body.take() {
            *req.body_mut() = tonic::body::Body::new(body);
        }
        req
    });
    PolicySchedulerClient::new(service)
        .max_encoding_message_size(MAX_RPC_BYTES)
        .max_decoding_message_size(MAX_RPC_BYTES)
        .predict(request)
        .await
}

struct PredictBody(std::array::IntoIter<Bytes, 2>);

impl PredictBody {
    /// Returns the encoded length on overflow, before taking ownership of the payload.
    fn split(message: &mut Observation) -> Result<Option<Self>, usize> {
        if message.observation.len() < SPLIT_AT {
            return Ok(None);
        }
        let len = message.encoded_len();
        if len > MAX_RPC_BYTES {
            return Err(len);
        }
        let payload = std::mem::take(&mut message.observation);
        let mut prefix = BytesMut::with_capacity(5 + len - payload.len());
        prefix.put_u8(0); // gRPC uncompressed
        prefix.put_u32(len as u32);
        // Protobuf permits arbitrary field order. Let prost encode every field
        // except Observation.observation (bytes, tag 6), which goes last.
        message.encode_raw(&mut prefix);
        encoding::encode_key(6, encoding::WireType::LengthDelimited, &mut prefix);
        encoding::encode_varint(payload.len() as u64, &mut prefix);
        debug_assert_eq!(prefix.len() + payload.len(), 5 + len);
        Ok(Some(Self([prefix.freeze(), payload].into_iter())))
    }
}

impl Body for PredictBody {
    type Data = Bytes;
    type Error = std::convert::Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        Poll::Ready(self.0.next().map(|data| Ok(Frame::data(data))))
    }

    fn is_end_stream(&self) -> bool {
        self.0.len() == 0
    }

    fn size_hint(&self) -> SizeHint {
        SizeHint::with_exact(self.0.as_slice().iter().map(|b| b.len() as u64).sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Buf;

    #[test]
    fn split_keeps_the_camera_allocation_and_round_trips_every_field() {
        for len in [SPLIT_AT - 1, SPLIT_AT, 288_696, 4_610_105] {
            let original = Observation {
                request_id: "r".into(),
                robot: "arm".into(),
                episode: "ep".into(),
                tick: 1000,
                remaining_ms: Some(0),
                observation: vec![42; len].into(),
                client_rtt_ms: Some(7),
                replan_interval_ms: Some(250),
            };
            let mut message = original.clone();
            let body = PredictBody::split(&mut message).unwrap();
            if len < SPLIT_AT {
                assert!(body.is_none());
                assert_eq!(message, original);
                continue;
            }
            let mut body = body.unwrap();
            assert_eq!(
                body.size_hint().exact(),
                Some(original.encoded_len() as u64 + 5)
            );
            let mut prefix = body.0.next().unwrap();
            let payload = body.0.next().unwrap();
            assert!(body.is_end_stream());
            assert_eq!(payload.as_ptr(), original.observation.as_ptr());
            assert_eq!(prefix.get_u8(), 0);
            assert_eq!(prefix.get_u32() as usize, original.encoded_len());
            assert_eq!(
                Observation::decode(prefix.chain(payload)).unwrap(),
                original
            );
        }
    }

    #[test]
    fn split_checks_the_encoded_limit_including_ids() {
        let mut message = Observation {
            request_id: "r".into(),
            observation: vec![0; MAX_RPC_BYTES].into(),
            ..Default::default()
        };
        let len = message.encoded_len();
        assert_eq!(PredictBody::split(&mut message).err(), Some(len));
    }
}
