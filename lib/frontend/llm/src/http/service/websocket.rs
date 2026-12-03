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

use super::{openai::ErrorMessage, service_v2::State};

pub(super) const SOCKET_WRITE_TIMEOUT: Duration = Duration::from_secs(5);
pub(super) const CLOSE_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

pub(super) type Writer = SplitSink<WebSocket, Message>;
pub(super) type Reader = SplitStream<WebSocket>;

pub(super) fn upgrade(
    upgrade: WebSocketUpgrade,
    state: Arc<State>,
    normal_reason: &'static str,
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

    upgrade.on_upgrade(move |socket| async move {
        let _permit = permit;
        let (mut writer, mut reader) = socket.split();
        let cancel = state.cancel_token();
        let close = tokio::select! {
            biased;
            _ = cancel.cancelled() => None,
            close = session(&mut writer, &mut reader, &state) => close,
        };
        let message = if cancel.is_cancelled() {
            close_message(close_code::RESTART, "service restarting")
        } else {
            close.unwrap_or_else(|| close_message(close_code::NORMAL, normal_reason))
        };
        tokio::select! {
            biased;
            _ = async {
                let _ = writer.send(message).await;
                // Flush the automatic reply even when the peer already sent Close.
                let _ = writer.close().await;
            } => {},
            _ = cancel.cancelled() => {},
            _ = tokio::time::sleep(CLOSE_DRAIN_TIMEOUT) => {},
        }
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
