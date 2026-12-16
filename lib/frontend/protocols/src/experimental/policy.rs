// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenPI operations served by the direct gRPC policy scheduler.

use super::actions::{ActionFrame, ActionFrameKind};
use bytes::Bytes;
use rmp::Marker;
use serde::{Deserialize, Serialize};

/// One request to a policy scheduler. Metadata is cached by the direct adapter.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum PolicyOperation {
    Metadata,
    Predict(PolicyObservation),
}

/// Encode an OpenPI tagged result so the client can match an out-of-order reply.
pub fn tagged_policy_reply(id: &str, status: &str, data: &[u8]) -> ActionFrame {
    let mut bytes = Vec::with_capacity(data.len() + id.len() + status.len() + 32);
    let reply = ("result/1", id, status, serde_bytes::Bytes::new(data));
    match rmp_serde::encode::write(&mut bytes, &reply) {
        Ok(()) => ActionFrame::binary(bytes),
        Err(_) => close(1011, "could not encode scheduler response"),
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PolicyObservation {
    pub tagged: bool,
    pub request_id: String,
    pub robot: String,
    pub episode: String,
    pub tick: u64,
    pub remaining_ms: Option<u32>,
    pub observation: Bytes,
    pub client_rtt_ms: Option<u32>,
    pub replan_interval_ms: Option<u32>,
}

// MessagePack structs deserialize from arrays in declaration order. Borrow the image bytes
// from the WebSocket frame so decoding a tagged observation does not copy its cameras. The
// gRPC encode then copies an observation once, tagged or stock.
#[derive(Deserialize)]
struct Envelope<'a> {
    version: &'a str,
    request_id: &'a str,
    robot: &'a str,
    episode: &'a str,
    tick: u64,
    remaining_ms: Option<u32>,
    #[serde(borrow, with = "serde_bytes")]
    observation: &'a [u8],
    #[serde(default)]
    client_rtt_ms: Option<u32>,
    #[serde(default)]
    replan_interval_ms: Option<u32>,
}

const UNSUPPORTED_DATA: u16 = 1003;
const INVALID_PAYLOAD: u16 = 1007;

/// Leading optional metadata peeked from a top-level MessagePack map without scanning payload bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MapEnvelopeMeta {
    pub model: Option<String>,
    pub remaining_ms: Option<u32>,
    pub session_id: Option<String>,
}

/// Peek optional leading `"model"`, `"remaining_ms"`, and `"session_id"` keys from a top-level
/// MessagePack map. Stops as soon as a non-scalar payload field (such as `"data"`) is reached so
/// large image arrays are never scanned.
pub fn peek_map_meta(bytes: &[u8]) -> MapEnvelopeMeta {
    let mut out = MapEnvelopeMeta::default();
    let mut cur = bytes;
    let Ok(n) = rmp::decode::read_map_len(&mut cur) else {
        return out;
    };
    for _ in 0..n.min(12) {
        let Ok(klen) = rmp::decode::read_str_len(&mut cur) else {
            break;
        };
        let Some((key_bytes, rest)) = cur.split_at_checked(klen as usize) else {
            break;
        };
        cur = rest;
        let Ok(key) = std::str::from_utf8(key_bytes) else {
            break;
        };
        if key == "data" || key == "observation" {
            break;
        }
        let Some(&first) = cur.first() else { break };
        match Marker::from_u8(first) {
            Marker::FixStr(_) | Marker::Str8 | Marker::Str16 | Marker::Str32 => {
                let Ok(vlen) = rmp::decode::read_str_len(&mut cur) else {
                    break;
                };
                let Some((val_bytes, rest)) = cur.split_at_checked(vlen as usize) else {
                    break;
                };
                cur = rest;
                if let Ok(s) = std::str::from_utf8(val_bytes) {
                    if key == "model" && !s.is_empty() {
                        out.model = Some(s.to_owned());
                    } else if key == "session_id" && !s.is_empty() {
                        out.session_id = Some(s.to_owned());
                    }
                }
            }
            Marker::FixPos(_) | Marker::U8 | Marker::U16 | Marker::U32 | Marker::U64 => {
                let Ok(v) = rmp::decode::read_int::<u64, _>(&mut cur) else {
                    break;
                };
                if key == "remaining_ms" && v > 0 {
                    out.remaining_ms = u32::try_from(v).ok();
                }
            }
            Marker::FixNeg(_) | Marker::I8 | Marker::I16 | Marker::I32 | Marker::I64 => {
                if rmp::decode::read_int::<i64, _>(&mut cur).is_err() {
                    break;
                }
            }
            Marker::Null | Marker::True | Marker::False => {
                cur = &cur[1..];
            }
            _ => break,
        }
    }
    out
}

/// Convenience helper returning just the leading `"model"` string from a MessagePack map.
pub fn peek_map_model(bytes: &[u8]) -> Option<String> {
    peek_map_meta(bytes).model
}

impl PolicyObservation {
    pub fn decode(frame: ActionFrame, session: &str, tick: u64) -> Result<Self, ActionFrame> {
        match frame.kind {
            ActionFrameKind::Close => return Err(frame),
            ActionFrameKind::Text => return Err(close(UNSUPPORTED_DATA, "expected MessagePack")),
            ActionFrameKind::Binary => {}
        }
        let marker = frame.data.first().copied().map(Marker::from_u8);
        let tagged = match marker {
            Some(Marker::FixArray(_) | Marker::Array16 | Marker::Array32) => true,
            Some(Marker::FixMap(_) | Marker::Map16 | Marker::Map32) => false,
            _ => {
                return Err(close(
                    INVALID_PAYLOAD,
                    "expected an observation map or predict/1 array",
                ));
            }
        };
        if tagged {
            let envelope: Envelope = rmp_serde::from_slice(&frame.data)
                .map_err(|_| close(INVALID_PAYLOAD, "invalid predict/1 envelope"))?;
            if envelope.version != "predict/1" {
                return Err(close(INVALID_PAYLOAD, "unknown observation envelope"));
            }
            Ok(Self {
                tagged,
                request_id: envelope.request_id.into(),
                robot: envelope.robot.into(),
                episode: envelope.episode.into(),
                tick: envelope.tick,
                remaining_ms: envelope.remaining_ms,
                observation: frame.data.slice_ref(envelope.observation),
                client_rtt_ms: envelope.client_rtt_ms,
                replan_interval_ms: envelope.replan_interval_ms,
            })
        } else {
            let meta = peek_map_meta(&frame.data);
            let robot = meta.session_id.unwrap_or_else(|| session.to_owned());
            Ok(Self {
                tagged,
                request_id: tick.to_string(),
                robot,
                episode: session.into(),
                tick,
                remaining_ms: meta.remaining_ms,
                observation: frame.data,
                client_rtt_ms: None,
                replan_interval_ms: None,
            })
        }
    }
}

/// Stock observations and protocol errors take turns in arrival order. Tagged
/// requests can finish independently, so a newer tick can supersede an older one.
pub fn policy_replies<S, P, F>(
    input: S,
    session: String,
    predict: P,
) -> impl futures::Stream<Item = ActionFrame>
where
    S: futures::Stream<Item = ActionFrame>,
    P: Fn(PolicyObservation) -> F,
    F: Future<Output = ActionFrame>,
{
    use futures::StreamExt;
    use tokio::sync::oneshot;
    const MAX_PENDING_PER_SESSION: usize = 4;
    let mut last_turn = None;
    input
        .enumerate()
        .map(move |(tick, frame)| {
            let close = frame.kind == ActionFrameKind::Close;
            let request = PolicyObservation::decode(frame, &session, tick as u64);
            // Allocate the turn before buffering. Futures need not first be polled in arrival order.
            let turn = if close || request.as_ref().is_ok_and(|request| request.tagged) {
                None
            } else {
                let (done, next) = oneshot::channel::<()>();
                Some((last_turn.replace(next), done))
            };
            let reply = request.map(&predict);
            async move {
                let (before, _done) = turn.unzip();
                if let Some(before) = before.flatten() {
                    let _ = before.await;
                }
                match reply {
                    Ok(reply) => reply.await,
                    Err(frame) => frame,
                }
            }
        })
        .buffer_unordered(MAX_PENDING_PER_SESSION)
}

fn close(code: u16, reason: &str) -> ActionFrame {
    ActionFrame::close(Some(code), Some(reason.into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peek_map_meta_reads_leading_fields_and_stops_at_data() {
        let mut buf = Vec::new();
        rmp::encode::write_map_len(&mut buf, 5).unwrap();
        rmp::encode::write_str(&mut buf, "model").unwrap();
        rmp::encode::write_str(&mut buf, "policy-a").unwrap();
        rmp::encode::write_str(&mut buf, "remaining_ms").unwrap();
        rmp::encode::write_uint(&mut buf, 233).unwrap();
        rmp::encode::write_str(&mut buf, "session_id").unwrap();
        rmp::encode::write_str(&mut buf, "client-0").unwrap();
        rmp::encode::write_str(&mut buf, "data").unwrap();
        rmp::encode::write_bin(&mut buf, &[0u8; 64]).unwrap();
        rmp::encode::write_str(&mut buf, "ignored").unwrap();
        rmp::encode::write_str(&mut buf, "x").unwrap();

        let meta = peek_map_meta(&buf);
        assert_eq!(meta.model.as_deref(), Some("policy-a"));
        assert_eq!(meta.remaining_ms, Some(233));
        assert_eq!(meta.session_id.as_deref(), Some("client-0"));
    }
}
