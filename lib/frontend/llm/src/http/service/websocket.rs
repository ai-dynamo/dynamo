// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{sync::Arc, time::Duration};

use axum::{
    extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade, close_code},
    response::{IntoResponse, Response},
};
use futures::{
    SinkExt, StreamExt,
    future::BoxFuture,
    stream::{SplitSink, SplitStream},
};
use tracing::Instrument;

use super::{openai::ErrorMessage, service_v2::State};

pub(super) const SOCKET_WRITE_TIMEOUT: Duration = Duration::from_secs(5);
pub(super) const CLOSE_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

pub(super) type Writer = SplitSink<WebSocket, Message>;
pub(super) type Reader = SplitStream<WebSocket>;

/// A session returns its final Close frame, or `None` if the connection is already closing.
pub(super) fn upgrade(
    upgrade: WebSocketUpgrade,
    state: Arc<State>,
    session: impl for<'a> FnOnce(
        &'a mut Writer,
        &'a mut Reader,
        &'a State,
    ) -> BoxFuture<'a, Option<Message>>
    + Send
    + 'static,
) -> Response {
    // Count admission before checking readiness so shutdown waits for this socket.
    let permit = state.acquire_inflight();
    if !state.is_ready() {
        return ErrorMessage::_service_unavailable().into_response();
    }

    // The upgraded connection runs in a task of its own, which does not inherit this span.
    let span = tracing::Span::current();
    upgrade.on_upgrade(move |socket| {
        async move {
            let _permit = permit;
            let (mut writer, mut reader) = socket.split();
            let cancel = state.cancel_token();
            let close = tokio::select! {
                biased;
                _ = cancel.cancelled() => None,
                close = session(&mut writer, &mut reader, &state) => close,
            };
            tokio::select! {
                biased;
                _ = async {
                    let close = if cancel.is_cancelled() {
                        Some(close_message(close_code::RESTART, "service restarting"))
                    } else {
                        close
                    };
                    if let Some(close) = close {
                        let _ = writer.send(close).await;
                    }
                    // Flush the automatic reply even when the peer already sent Close.
                    let _ = writer.close().await;
                    // Read through the peer's Close. Dropping the socket with frames
                    // unread resets the connection, and the peer can lose our Close.
                    while let Some(Ok(_)) = reader.next().await {}
                } => {},
                _ = cancel.cancelled() => {},
                _ = tokio::time::sleep(CLOSE_DRAIN_TIMEOUT) => {},
            }
        }
        .instrument(span)
    })
}

pub(super) fn close_message(code: u16, reason: &str) -> Message {
    Message::Close(Some(CloseFrame {
        code,
        reason: reason.into(),
    }))
}

pub(super) struct StopGeneration(pub(super) dynamo_runtime::engine::Context);

impl Drop for StopGeneration {
    fn drop(&mut self) {
        self.0.stop_generating();
    }
}
