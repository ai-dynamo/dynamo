// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Optional HTTP setup for in-process frame engines. Each call exchanges one
//! pair of heads. The router and the payload stream keep their original types.

pub use dynamo_model_card::local_model::runtime_config::HTTP_FRAME_CAPABILITY;
use dynamo_runtime::pipeline::{BidirectionalStreamingEngine, ManyIn, ManyOut};
use tokio::sync::oneshot;

use super::{Frame, FrameResponse};
use crate::error::{DynamoError, invalid_argument};

/// HTTP setup for one request or WebSocket upgrade. The head is local to the
/// direct host and never becomes a payload frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestHead {
    pub method: String,
    pub path: String,
    pub query: Option<String>,
    pub headers: Vec<(String, String)>,
    pub model: String,
    pub websocket: bool,
}

/// The status is available before streaming a body or accepting a WebSocket.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResponseHead {
    pub status: u16,
    pub headers: Vec<(String, String)>,
}

const SETUP: &str = "dynamo.frames.http.setup";

/// Route an HTTP exchange or WebSocket upgrade without waiting for a body frame.
/// Direct dispatch preserves the request context. Network transports do not.
pub async fn call(
    engine: &BidirectionalStreamingEngine<Frame, FrameResponse>,
    head: RequestHead,
    mut input: ManyIn<Frame>,
) -> anyhow::Result<(ResponseHead, ManyOut<FrameResponse>)> {
    let (reply, mut rx) = oneshot::channel();
    input.insert_unique(SETUP, Handshake { head, reply });
    let stream = engine.generate(input).await?;
    // The engine must finish setup before returning. Waiting here could
    // deadlock a server-first session if a plugin deferred setup to the stream.
    let response = rx
        .try_recv()
        .map_err(|_| anyhow::anyhow!("missing HTTP response head"))?;
    Ok((response, stream))
}

/// The selected plugin consumes this once before opening the upstream stream.
pub struct Handshake {
    pub head: RequestHead,
    reply: oneshot::Sender<ResponseHead>,
}

impl Handshake {
    pub fn take(input: &mut ManyIn<Frame>) -> Result<Self, DynamoError> {
        input
            .take_unique(SETUP)
            .map_err(|_| invalid_argument("missing HTTP request head"))
    }

    /// Return the response head before exposing any body or session frames.
    pub fn finish(
        self,
        head: ResponseHead,
        stream: ManyOut<FrameResponse>,
    ) -> ManyOut<FrameResponse> {
        // If the caller cancelled during setup the stream will also be dropped.
        let _ = self.reply.send(head);
        stream
    }
}
