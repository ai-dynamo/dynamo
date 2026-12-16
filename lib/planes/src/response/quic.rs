// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! QUIC response protocol, frame boundaries and error compatibility.

use crate::{ConnectionInfo, ResponseStreamPrologue, StreamPrologueError};
use anyhow::{Context as _, Result, bail};
use bytes::{BufMut, Bytes, BytesMut};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt};
use uuid::Uuid;

pub const TRANSPORT_NAME: &str = "quic-response";

pub const PROTOCOL_VERSION: u8 = 3;

pub const FRAME_HEADER_LEN: usize = 1 + 16 + 4;

pub const MAX_FRAME_PAYLOAD: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuicResponseConnectionInfo {
    pub version: u8,
    pub address: String,
    pub frontend_id: String,
    pub registration_id: Uuid,
    pub request_id: String,
    pub certificate_sha256: String,
}

impl From<QuicResponseConnectionInfo> for ConnectionInfo {
    fn from(value: QuicResponseConnectionInfo) -> Self {
        Self {
            transport: TRANSPORT_NAME.to_string(),
            info: serde_json::to_string(&value).expect("QUIC connection info must serialize"),
        }
    }
}

impl TryFrom<ConnectionInfo> for QuicResponseConnectionInfo {
    type Error = anyhow::Error;

    fn try_from(value: ConnectionInfo) -> Result<Self> {
        if value.transport != TRANSPORT_NAME {
            bail!(
                "expected {TRANSPORT_NAME} connection info, got {}",
                value.transport
            );
        }
        let info: Self = serde_json::from_str(&value.info)?;
        if info.version != PROTOCOL_VERSION {
            bail!(
                "unsupported QUIC response protocol version {} (expected {})",
                info.version,
                PROTOCOL_VERSION
            );
        }
        Ok(info)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FrameKind {
    Prologue = 1,
    Data = 2,
    /// Terminal pre-stream failure. Payload layout is [`QUIC_TYPED_ERROR_KIND`].
    Error = 3,
    End = 4,
    Stop = 5,
    Kill = 6,
    Reset = 7,
    FirstData = 8,
    PriorityEnd = 9,
    Bundle = 10,
    Register = 11,
    Registered = 12,
}

impl TryFrom<u8> for FrameKind {
    type Error = anyhow::Error;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            1 => Ok(Self::Prologue),
            2 => Ok(Self::Data),
            3 => Ok(Self::Error),
            4 => Ok(Self::End),
            5 => Ok(Self::Stop),
            6 => Ok(Self::Kill),
            7 => Ok(Self::Reset),
            8 => Ok(Self::FirstData),
            9 => Ok(Self::PriorityEnd),
            10 => Ok(Self::Bundle),
            11 => Ok(Self::Register),
            12 => Ok(Self::Registered),
            _ => bail!("unknown QUIC response frame kind {value}"),
        }
    }
}

#[derive(Debug)]
pub struct Frame {
    pub kind: FrameKind,
    pub registration_id: Uuid,
    pub payload: Bytes,
}

impl Frame {
    pub fn new(kind: FrameKind, registration_id: Uuid, payload: Bytes) -> Self {
        Self {
            kind,
            registration_id,
            payload,
        }
    }

    pub fn header(&self) -> Result<Bytes> {
        check_payload_len(self.payload.len())?;
        let mut header = BytesMut::with_capacity(FRAME_HEADER_LEN);
        header.put_u8(self.kind as u8);
        header.extend_from_slice(self.registration_id.as_bytes());
        header.put_u32(self.payload.len() as u32);
        Ok(header.freeze())
    }
}

/// Typed [`FrameKind::Error`] payloads are JSON tagged with this `kind`.
///
/// Untyped errors stay raw UTF-8 so a mixed-version frontend still sees the
/// worker's text. A current frontend accepts only this discriminant and
/// recovers [`ResponseStreamPrologue`]. An older frontend reads the payload as
/// UTF-8 and treats the object as the message. Untagged JSON, including a
/// decoy `{"error","code"}` object, stays that message. The protocol version
/// stays 3 because those bytes are already valid UTF-8 for an old decoder.
pub const QUIC_TYPED_ERROR_KIND: &str = "dynamo.quic.typed_error";

/// JSON object carrying [`QUIC_TYPED_ERROR_KIND`] and a [`ResponseStreamPrologue`].
#[derive(Serialize, Deserialize)]
struct QuicTypedErrorWire {
    kind: String,
    #[serde(flatten)]
    prologue: ResponseStreamPrologue,
}

/// Encode a pre-stream error for [`FrameKind::Error`].
pub fn encode_error_payload(error: StreamPrologueError) -> Bytes {
    let Some(typed_error) = error.typed_error else {
        return Bytes::from(error.message);
    };
    let wire = QuicTypedErrorWire {
        kind: QUIC_TYPED_ERROR_KIND.to_string(),
        prologue: ResponseStreamPrologue {
            error: Some(error.message),
            typed_error: Some(typed_error),
        },
    };
    match serde_json::to_vec(&wire) {
        Ok(bytes) => Bytes::from(bytes),
        Err(err) => {
            tracing::error!(target: "dynamo_runtime::pipeline::network::quic_response",
                error = %err,
                "QUIC error prologue did not serialize; sending untyped text"
            );
            Bytes::from(wire.prologue.error.unwrap_or_default())
        }
    }
}

/// Decode a [`FrameKind::Error`] payload.
pub fn decode_error_payload(payload: &[u8]) -> Result<StreamPrologueError> {
    if payload.first() == Some(&b'{')
        && let Ok(wire) = serde_json::from_slice::<QuicTypedErrorWire>(payload)
        && wire.kind == QUIC_TYPED_ERROR_KIND
        && let Some(message) = wire.prologue.error
    {
        return Ok(StreamPrologueError {
            message,
            typed_error: wire.prologue.typed_error,
        });
    }
    let message = String::from_utf8(payload.to_vec())
        .context("QUIC response terminal error was not UTF-8")?;
    Ok(StreamPrologueError::from_message(message))
}

pub async fn read_frame<R>(recv: &mut R) -> Result<Frame>
where
    R: AsyncRead + Unpin,
{
    let mut header = [0_u8; FRAME_HEADER_LEN];
    recv.read_exact(&mut header).await?;
    let kind = FrameKind::try_from(header[0])?;
    let registration_id = Uuid::from_slice(&header[1..17])?;
    let payload_len = u32::from_be_bytes(header[17..21].try_into().unwrap()) as usize;
    check_payload_len(payload_len)?;
    let mut payload = BytesMut::zeroed(payload_len);
    recv.read_exact(&mut payload).await?;
    Ok(Frame {
        kind,
        registration_id,
        payload: payload.freeze(),
    })
}

fn check_payload_len(payload_len: usize) -> Result<()> {
    if payload_len > MAX_FRAME_PAYLOAD {
        bail!("QUIC response frame payload {payload_len} exceeds {MAX_FRAME_PAYLOAD}");
    }
    Ok(())
}

#[test]
fn frame_header_enforces_receive_limit() {
    let data = Bytes::from(vec![0; MAX_FRAME_PAYLOAD + 1]);
    let mut frame = Frame::new(FrameKind::Data, Uuid::nil(), data);
    assert!(frame.header().is_err());
    frame.payload.truncate(MAX_FRAME_PAYLOAD);
    assert!(frame.header().is_ok());
}
