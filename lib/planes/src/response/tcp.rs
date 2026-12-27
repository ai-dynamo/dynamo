// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! TCP callback addressing and handshake.

use crate::{
    ConnectionInfo, ControlMessage, ResponseStreamPrologue, StreamPrologueError, StreamType,
    codec::TwoPartMessage,
};
use anyhow::Result;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
const TCP_TRANSPORT: &str = "tcp_server";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TcpStreamConnectionInfo {
    pub address: String,
    pub subject: String,
    pub context: String,
    pub stream_type: StreamType,
}

impl From<TcpStreamConnectionInfo> for ConnectionInfo {
    fn from(info: TcpStreamConnectionInfo) -> Self {
        // Need to consider the below. If failure should be fatal, keep the below with .expect()
        // But if there is a default value, we can use:
        // unwrap_or_else(|e| {
        //     eprintln!("Failed to serialize TcpStreamConnectionInfo: {:?}", e);
        //     "{}".to_string() // Provide a fallback empty JSON string or default value
        ConnectionInfo {
            transport: TCP_TRANSPORT.to_string(),
            info: serde_json::to_string(&info)
                .expect("Failed to serialize TcpStreamConnectionInfo"),
        }
    }
}

impl TryFrom<ConnectionInfo> for TcpStreamConnectionInfo {
    type Error = anyhow::Error;

    fn try_from(info: ConnectionInfo) -> Result<Self, Self::Error> {
        if info.transport != TCP_TRANSPORT {
            return Err(anyhow::anyhow!(
                "Invalid transport; TcpClient requires the transport to be `tcp_server`; however {} was passed",
                info.transport
            ));
        }

        serde_json::from_str(&info.info)
            .map_err(|e| anyhow::anyhow!("Failed parse ConnectionInfo: {:?}", e))
    }
}

/// First message sent over a CallHome stream which will map the newly created socket to a specific
/// response data stream which was registered with the same subject.
///
/// This is a transport specific message as part of forming/completing a CallHome TcpStream.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CallHomeHandshake {
    pub subject: String,
    pub stream_type: StreamType,
}

/// A callback stream sends the response prologue at most once.
pub struct StreamSender {
    tx: tokio::sync::mpsc::Sender<TwoPartMessage>,
    needs_prologue: bool,
}

impl StreamSender {
    /// Request streams carry data without a response prologue.
    pub fn for_request(tx: tokio::sync::mpsc::Sender<TwoPartMessage>) -> Self {
        Self {
            tx,
            needs_prologue: false,
        }
    }

    /// Supply any initial error when calling [`Self::send_prologue_typed`].
    pub fn for_response(tx: tokio::sync::mpsc::Sender<TwoPartMessage>) -> Self {
        Self {
            tx,
            needs_prologue: true,
        }
    }

    pub async fn closed(&self) {
        self.tx.closed().await;
    }

    pub async fn send(&self, data: Bytes) -> Result<()> {
        Ok(self.tx.send(TwoPartMessage::from_data(data)).await?)
    }

    pub async fn send_control(&self, control: ControlMessage) -> Result<()> {
        let bytes = serde_json::to_vec(&control)?;
        Ok(self
            .tx
            .send(TwoPartMessage::from_header(bytes.into()))
            .await?)
    }

    /// Send the prologue, reporting an untyped failure.
    ///
    /// A caller holding the worker's typed error uses
    /// [`Self::send_prologue_typed`] instead, which keeps that type on the wire.
    pub async fn send_prologue(&mut self, error: Option<String>) -> Result<(), String> {
        self.send_prologue_typed(error.map(StreamPrologueError::from_message))
            .await
    }

    pub async fn send_prologue_typed(
        &mut self,
        error: Option<StreamPrologueError>,
    ) -> Result<(), String> {
        assert!(
            std::mem::take(&mut self.needs_prologue),
            "Prologue already sent; or not set; logic error"
        );
        let (error, typed_error) = match error {
            Some(StreamPrologueError {
                message,
                typed_error,
            }) => (Some(message), typed_error),
            None => (None, None),
        };
        let prologue = ResponseStreamPrologue { error, typed_error };
        let header_bytes: Bytes = match serde_json::to_vec(&prologue) {
            Ok(b) => b.into(),
            Err(err) => {
                tracing::error!(%err, "send_prologue: ResponseStreamPrologue did not serialize to a JSON array");
                return Err("Invalid prologue".to_string());
            }
        };
        self.tx
            .send(TwoPartMessage::from_header(header_bytes))
            .await
            .map_err(|e| e.to_string())?;
        Ok(())
    }
}
