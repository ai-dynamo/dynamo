// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Opaque messages for a routed request or session.

use bytes::Bytes;
use dynamo_error::{
    Annotated, DynamoError, ErrorType, MaybeError, http::error_class_for_http_status,
};
use serde::{Deserialize, Serialize};

/// Metadata sent once, before the first body chunk or WebSocket message.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestHead {
    pub method: String,
    pub path: String,
    pub query: Option<String>,
    pub headers: Vec<(String, String)>,
    pub model: String,
    pub websocket: bool,
}

impl RequestHead {
    pub fn websocket(path: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            method: "GET".into(),
            path: path.into(),
            query: None,
            headers: Vec::new(),
            model: model.into(),
            websocket: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponseHead {
    pub status: u16,
    pub headers: Vec<(String, String)>,
}

impl ResponseHead {
    pub fn switching_protocols() -> Self {
        Self {
            status: 101,
            headers: Vec::new(),
        }
    }
}

/// Each direction of a routed call starts with one head. The plugin receives
/// that head separately, so a payload can never be mistaken for setup.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StreamItem<H> {
    Head(H),
    Frame(Frame),
}

pub type RequestItem = StreamItem<RequestHead>;

/// Keep the annotation outside the envelope, as on the Python request plane.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ResponseItem(pub Annotated<StreamItem<ResponseHead>>);

impl ResponseItem {
    pub fn head(head: ResponseHead) -> Self {
        Self(Annotated::from_data(StreamItem::Head(head)))
    }

    pub fn frame(frame: FrameResponse) -> Self {
        Self(frame.0.map_data(|frame| Ok(StreamItem::Frame(frame))))
    }

    pub fn into_frame(self) -> FrameResponse {
        FrameResponse(self.0.map_data(|item| match item {
            StreamItem::Frame(frame) => Ok(frame),
            StreamItem::Head(_) => Err("duplicate frame response head".into()),
        }))
    }
}

impl MaybeError for ResponseItem {
    fn from_err(error: impl std::error::Error + 'static) -> Self {
        Self(Annotated::from_err(error))
    }

    fn err(&self) -> Option<DynamoError> {
        if let Some(error) = &self.0.error {
            return Some(error.clone());
        }
        self.0.err().or_else(|| match self.0.data.as_ref()? {
            // Report the refusal to the router without consuming the upstream reply.
            StreamItem::Head(head) if (400..600).contains(&head.status) => Some(
                DynamoError::builder()
                    .class(error_class_for_http_status(head.status))
                    .message(format!("upstream returned HTTP {}", head.status))
                    .build(),
            ),
            StreamItem::Head(_) => None,
            StreamItem::Frame(frame) => frame.close_error(),
        })
    }
}

/// What one [`Frame`] carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FrameKind {
    /// A binary message; `data` is its payload, opaque to the frontend.
    Binary,
    /// A text message; `data` is its UTF-8 payload.
    Text,
    /// Either peer closed the session. The relay forwards the optional close code
    /// and reason to the other peer.
    Close,
}

/// One message or body chunk.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Frame {
    pub kind: FrameKind,
    /// The payload, for a text frame too. A worker reads and writes it as binary on the
    /// msgpack request-plane codec and as a base64 string on the JSON one; a plain string
    /// is rejected on msgpack, so that it cannot mean text on one codec and base64 on the
    /// other.
    #[serde(default, with = "payload")]
    pub data: Bytes,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl Frame {
    pub fn binary(data: impl Into<Bytes>) -> Self {
        Self {
            kind: FrameKind::Binary,
            data: data.into(),
            code: None,
            reason: None,
        }
    }

    /// `data` is taken as it is, so a relay hands over a WebSocket text payload without
    /// copying it. The peer that turns the frame back into a text message checks the UTF-8.
    pub fn text(data: impl Into<Bytes>) -> Self {
        Self {
            kind: FrameKind::Text,
            data: data.into(),
            code: None,
            reason: None,
        }
    }

    /// A close, with the close code and reason the peer gave, if any.
    pub fn close(code: Option<u16>, reason: Option<String>) -> Self {
        Self {
            kind: FrameKind::Close,
            data: Bytes::new(),
            code,
            reason,
        }
    }
}

/// How [`Frame::data`] crosses the request plane. Its msgpack codec has a binary
/// type, which carries the payload as it is. Its JSON codec has none: serde_json writes a
/// byte slice as an array of numbers, about 3.6 bytes per payload byte, and reads it back
/// element by element. There the payload is a base64 string instead. An array is still
/// read on either codec, for a peer that writes one: a Python worker that yields `bytes`
/// on the JSON codec does, and pays that cost.
///
/// A string is base64 and nothing else. The msgpack codec never writes one, and reading
/// one there as its UTF-8 bytes would make the same frame from a worker mean two things:
/// raw text on msgpack, base64 on JSON. So msgpack rejects it.
mod payload {
    use base64::Engine as _;
    use base64::display::Base64Display;
    use base64::engine::general_purpose::STANDARD;
    use bytes::Bytes;
    use serde::de::{Error, SeqAccess, Visitor};
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(data: &Bytes, serializer: S) -> Result<S::Ok, S::Error> {
        if serializer.is_human_readable() {
            // Encoded straight into the output, without a `String` of 4/3 the payload.
            serializer.collect_str(&Base64Display::new(data, &STANDARD))
        } else {
            serializer.serialize_bytes(data)
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Bytes, D::Error> {
        let base64 = deserializer.is_human_readable();
        if base64 {
            deserializer.deserialize_any(Payload { base64 })
        } else {
            deserializer.deserialize_byte_buf(Payload { base64 })
        }
    }

    struct Payload {
        /// Whether the codec writes a payload as a base64 string.
        base64: bool,
    }

    impl<'de> Visitor<'de> for Payload {
        type Value = Bytes;

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str(if self.base64 {
                "a base64 string or an array of bytes"
            } else {
                "bytes or an array of bytes"
            })
        }

        fn visit_str<E: Error>(self, text: &str) -> Result<Bytes, E> {
            if !self.base64 {
                // Without the string itself: it is a session's payload.
                return Err(E::custom(
                    "a frame's `data` must be bytes on this codec; a string is read, as \
                     base64, on the JSON codec only",
                ));
            }
            STANDARD.decode(text).map(Bytes::from).map_err(E::custom)
        }

        /// An explicit null is an empty payload, as a missing `data` is: a worker can
        /// write `None` for it, as it can for `code` and `reason`.
        fn visit_unit<E: Error>(self) -> Result<Bytes, E> {
            Ok(Bytes::new())
        }

        fn visit_bytes<E: Error>(self, bytes: &[u8]) -> Result<Bytes, E> {
            Ok(Bytes::copy_from_slice(bytes))
        }

        fn visit_byte_buf<E: Error>(self, bytes: Vec<u8>) -> Result<Bytes, E> {
            Ok(Bytes::from(bytes))
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut bytes: A) -> Result<Bytes, A::Error> {
            // The peer names the length; do not reserve whatever it claims.
            let mut data = Vec::with_capacity(bytes.size_hint().unwrap_or(0).min(4096));
            while let Some(byte) = bytes.next_element::<u8>()? {
                data.push(byte);
            }
            Ok(Bytes::from(data))
        }
    }
}

/// A frame the engine sends back. A close that carries a WebSocket error code also reports
/// a typed error, so telemetry sees a policy failure without the frontend decoding `data`.
///
/// One code changes routing as well. `1012` (service restart) says the policy server is
/// going away, not only this session: it maps to `WorkerUnavailable`, on which the router
/// stops sending new sessions to that engine for its inhibition period, as for any worker
/// it finds down. Every other code, `1013` (try again later) included, describes its own
/// session and leaves the engine routable.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(transparent)]
pub struct FrameResponse(pub Annotated<Frame>);

impl FrameResponse {
    pub fn from_data(frame: Frame) -> Self {
        Self(Annotated::from_data(frame))
    }
}

impl MaybeError for FrameResponse {
    fn from_err(error: impl std::error::Error + 'static) -> Self {
        Self(Annotated::from_err(error))
    }

    fn err(&self) -> Option<DynamoError> {
        self.0.err().or_else(|| self.0.data.as_ref()?.close_error())
    }
}

impl Frame {
    fn close_error(&self) -> Option<DynamoError> {
        if self.kind != FrameKind::Close {
            return None;
        }
        let kind = match self.code? {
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
                .message("engine closed the session")
                .build(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routed_heads_round_trip_and_close_errors_reach_the_router() {
        let head = RequestHead::websocket("/v1/realtime", "asr");
        let wire = rmp_serde::to_vec_named(&RequestItem::Head(head.clone())).unwrap();
        let RequestItem::Head(decoded) = rmp_serde::from_slice(&wire).unwrap() else {
            panic!("expected request head")
        };
        assert_eq!(decoded, head);
        let reply = ResponseItem::head(ResponseHead::switching_protocols());
        let worker =
            Annotated::from_data(serde_json::json!({"head": {"status": 101, "headers": []}}));
        assert_eq!(
            serde_json::to_value(reply).unwrap(),
            serde_json::to_value(worker).unwrap()
        );
        let close = ResponseItem::frame(FrameResponse::from_data(Frame::close(Some(1012), None)));
        let wire = rmp_serde::to_vec_named(&close).unwrap();
        let received: ResponseItem = rmp_serde::from_slice(&wire).unwrap();
        assert_eq!(
            received.err().unwrap().error_type(),
            ErrorType::WorkerUnavailable
        );
    }

    #[test]
    fn close_code_reports_policy_error_without_changing_the_wire() {
        for (code, expected) in [
            (1000, None),
            (1001, None),
            (1002, Some(ErrorType::InvalidRequest)),
            (1003, Some(ErrorType::InvalidRequest)),
            (1007, Some(ErrorType::InvalidRequest)),
            (1008, Some(ErrorType::InvalidRequest)),
            (1009, Some(ErrorType::PayloadTooLarge)),
            (1010, Some(ErrorType::BackendProtocol)),
            (1011, Some(ErrorType::Internal)),
            (1012, Some(ErrorType::WorkerUnavailable)),
            (1013, Some(ErrorType::WorkerOverloaded)),
            (1014, Some(ErrorType::BackendProtocol)),
            (4001, None),
        ] {
            let worker = Annotated::from_data(Frame::close(
                Some(code),
                Some("policy response".to_string()),
            ));
            assert!(worker.err().is_none());
            let plain = rmp_serde::to_vec_named(&worker).unwrap();
            let response: FrameResponse = rmp_serde::from_slice(&plain).unwrap();
            assert_eq!(response.err().map(|error| error.error_type()), expected);
            assert_eq!(rmp_serde::to_vec_named(&response).unwrap(), plain);
        }
    }

    #[test]
    fn json_carries_the_payload_as_base64_and_msgpack_as_binary() {
        use base64::Engine as _;
        use base64::engine::general_purpose::STANDARD;

        let payload: Vec<u8> = (0..=255).cycle().take(4096).collect();
        let frame = Frame::binary(payload.clone());

        let json = serde_json::to_value(&frame).unwrap();
        assert_eq!(json["data"], serde_json::json!(STANDARD.encode(&payload)));
        assert_eq!(serde_json::from_value::<Frame>(json).unwrap(), frame);
        let wire = serde_json::to_vec(&frame).unwrap();
        assert!(wire.len() < payload.len() * 3 / 2, "{} bytes", wire.len());
        assert_eq!(serde_json::from_slice::<Frame>(&wire).unwrap(), frame);

        let numbers = serde_json::json!({"kind": "binary", "data": payload});
        assert_eq!(serde_json::from_value::<Frame>(numbers).unwrap(), frame);

        let msgpack = rmp_serde::to_vec_named(&frame).unwrap();
        assert!(
            msgpack.len() < payload.len() + 64,
            "{} bytes",
            msgpack.len()
        );
        assert_eq!(rmp_serde::from_slice::<Frame>(&msgpack).unwrap(), frame);
    }

    #[test]
    fn a_string_payload_is_base64_on_json_and_rejected_on_msgpack() {
        let from_worker = serde_json::json!({"kind": "text", "data": "ping"});

        let json: Frame = serde_json::from_value(from_worker.clone()).unwrap();
        assert_eq!(json.data.as_ref(), [0xa6, 0x29, 0xe0]);

        let msgpack = rmp_serde::to_vec_named(&from_worker).unwrap();
        let rejected = rmp_serde::from_slice::<Frame>(&msgpack).unwrap_err();
        assert!(rejected.to_string().contains("must be bytes"), "{rejected}");
        assert!(!rejected.to_string().contains("ping"), "{rejected}");

        // Bytes, and an array of them, are the payload itself.
        let frame = Frame::text("ping");
        for wire in [
            rmp_serde::to_vec_named(&frame).unwrap(),
            rmp_serde::to_vec_named(&serde_json::json!({"kind": "text", "data": b"ping"})).unwrap(),
        ] {
            assert_eq!(rmp_serde::from_slice::<Frame>(&wire).unwrap(), frame);
        }
    }

    #[test]
    fn a_null_payload_is_empty_on_both_codecs() {
        let from_worker = serde_json::json!({"kind": "close", "data": null, "code": 1000});
        let frame = Frame::close(Some(1000), None);

        assert_eq!(
            serde_json::from_value::<Frame>(from_worker.clone()).unwrap(),
            frame
        );
        let msgpack = rmp_serde::to_vec_named(&from_worker).unwrap();
        assert_eq!(rmp_serde::from_slice::<Frame>(&msgpack).unwrap(), frame);
    }

    #[test]
    fn typed_errors_win_and_binary_payloads_stay_opaque() {
        // Only a close reports an error: the fields are public, so a data frame can
        // carry a code, and its payload stays opaque.
        let mut frame = Frame::binary(Bytes::from_static(&[0xc1, 0xff]));
        frame.code = Some(1011);
        assert!(FrameResponse::from_data(frame).err().is_none());

        let original = DynamoError::builder()
            .error_type(ErrorType::Disconnected)
            .message("transport")
            .build();
        let mut annotated = Annotated::from_err(original);
        annotated.data = Some(Frame::close(Some(1011), None));
        assert_eq!(
            FrameResponse(annotated).err().unwrap().error_type(),
            ErrorType::Disconnected
        );
    }
}
