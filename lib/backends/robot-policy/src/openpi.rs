// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Translate stock OpenPI maps and the optional predict/1 tuple at the WebSocket boundary.
use std::time::{Duration, Instant};

use bytes::Bytes;
use dynamo_backend_common::experimental::actions::{ActionFrame, ActionFrameKind};
use rmp::Marker;
use serde::Deserialize;

use crate::{Client, wire::Observation};

const UNSUPPORTED_DATA: u16 = 1003;
const INVALID_PAYLOAD: u16 = 1007;
const INTERNAL_ERROR: u16 = 1011;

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

pub(super) struct PolicyRequest {
    observation: Observation,
    pub tagged: bool,
}

impl PolicyRequest {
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
        let observation = if tagged {
            let envelope: Envelope = rmp_serde::from_slice(&frame.data)
                .map_err(|_| close(INVALID_PAYLOAD, "invalid predict/1 envelope"))?;
            if envelope.version != "predict/1" {
                return Err(close(INVALID_PAYLOAD, "unknown observation envelope"));
            }
            Observation {
                request_id: envelope.request_id.into(),
                robot: envelope.robot.into(),
                episode: envelope.episode.into(),
                tick: envelope.tick,
                remaining_ms: envelope.remaining_ms,
                observation: frame.data.slice_ref(envelope.observation),
                client_rtt_ms: envelope.client_rtt_ms,
                replan_interval_ms: envelope.replan_interval_ms,
            }
        } else {
            Observation {
                request_id: tick.to_string(),
                robot: session.into(),
                episode: session.into(),
                tick,
                remaining_ms: None,
                observation: frame.data,
                client_rtt_ms: None,
                replan_interval_ms: None,
            }
        };
        Ok(Self {
            observation,
            tagged,
        })
    }

    /// `unbudgeted` bounds a request that carries no `remaining_ms`, which includes every
    /// stock request. Without it, a scheduler that stops answering would hold the session,
    /// and every stock observation queued behind this one, for as long as it stays connected.
    pub async fn predict(self, mut client: Client, unbudgeted: Duration) -> ActionFrame {
        let id = self.observation.request_id.clone();
        let mut request = tonic::Request::new(self.observation);
        // A budget also travels as the gRPC deadline, for the scheduler; a request that
        // sent none gets no deadline there. The whole call is bounded here either way: tonic
        // starts its own timer only once the connection is ready and stops it at the response
        // headers, so it covers neither a replica that is being dialed again nor the body.
        let budget = match request.get_ref().remaining_ms {
            Some(ms) => {
                let budget = Duration::from_millis(ms.into());
                request.set_timeout(budget);
                budget
            }
            None => unbudgeted,
        };
        let deadline = Instant::now() + budget;
        let reply = match tokio::time::timeout(budget, client.predict(request)).await {
            Ok(reply) => reply,
            Err(_) => Err(tonic::Status::deadline_exceeded(
                "no reply within the budget",
            )),
        };
        let (status, data) = match reply {
            Ok(reply) => {
                let reply = reply.into_inner();
                if reply.request_id != id {
                    return close(INTERNAL_ERROR, "scheduler response ID mismatch");
                }
                if !self.tagged {
                    return ActionFrame::binary(reply.action);
                }
                ("ok", reply.action)
            }
            Err(error) => {
                let status = match error.code() {
                    tonic::Code::ResourceExhausted => "busy",
                    tonic::Code::DeadlineExceeded => "deadline_exceeded",
                    // Tonic's own timer can expire in the same tick as the one here, and
                    // tonic reports it, like a server that enforces the deadline, as Cancelled.
                    tonic::Code::Cancelled if Instant::now() >= deadline => "deadline_exceeded",
                    tonic::Code::Aborted => "superseded",
                    tonic::Code::InvalidArgument => "invalid_argument",
                    _ => "unavailable",
                };
                if !self.tagged {
                    // Stock OpenPI clients treat a text frame as a server error and decode
                    // every binary frame as an action.
                    return ActionFrame::text(format!("policy scheduler: {status}"));
                }
                (status, Bytes::new())
            }
        };
        // Room for the whole reply, so the action is copied once into a buffer that never
        // grows: the array, version, status and length headers take under 40 bytes.
        let mut bytes = Vec::with_capacity(data.len() + id.len() + 40);
        let reply = ("result/1", id, status, serde_bytes::Bytes::new(&data));
        match rmp_serde::encode::write(&mut bytes, &reply) {
            Ok(()) => ActionFrame::binary(bytes),
            Err(_) => close(INTERNAL_ERROR, "could not encode scheduler response"),
        }
    }
}

fn close(code: u16, reason: &str) -> ActionFrame {
    ActionFrame::close(Some(code), Some(reason.into()))
}
