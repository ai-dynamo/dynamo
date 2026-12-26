// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{sync::Arc, time::Duration};

use axum::{
    extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade, close_code},
    response::{IntoResponse, Response},
};
use futures::{
    Sink, SinkExt, Stream, StreamExt,
    future::BoxFuture,
    stream::{SplitSink, SplitStream},
};
use tokio_util::sync::CancellationToken;
use tracing::Instrument;

pub(super) mod frames;
pub(super) mod native;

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
            finish(&mut writer, &mut reader, close, cancel).await;
        }
        .instrument(span)
    })
}

/// End a connection: send the session's Close, or a restart Close when the service is
/// shutting down, then read through the peer's Close.
///
/// Only `CLOSE_DRAIN_TIMEOUT` bounds the write. A shutdown that is already under way must
/// not cut it short: the restart Close would be lost whenever the socket is not writable at
/// once. A shutdown does end the read, so the service does not stay up for a peer's reply.
async fn finish<W, R, E>(
    writer: &mut W,
    reader: &mut R,
    close: Option<Message>,
    cancel: &CancellationToken,
) where
    W: Sink<Message> + Unpin,
    R: Stream<Item = Result<Message, E>> + Unpin,
{
    let close = if cancel.is_cancelled() {
        Some(close_message(close_code::RESTART, "service restarting"))
    } else {
        close
    };
    let _ = tokio::time::timeout(CLOSE_DRAIN_TIMEOUT, async {
        if let Some(close) = close {
            let _ = writer.send(close).await;
        }
        // Flush the automatic reply even when the peer already sent Close.
        let _ = writer.close().await;
        // Read through the peer's Close. Dropping the socket with frames unread resets the
        // connection, and the peer can lose our Close. A read error ends the stream, so
        // nothing is read after one: the 1009 for an oversized frame can still be lost.
        tokio::select! {
            biased;
            _ = cancel.cancelled() => {},
            _ = async { while let Some(Ok(_)) = reader.next().await {} } => {},
        }
    })
    .await;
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

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    #[tokio::test]
    async fn a_shutdown_under_way_still_flushes_the_restart_close() {
        let written = Arc::new(Mutex::new(Vec::new()));
        // Not ready the first time it is polled, as a socket whose send buffer is full.
        let mut writer = Box::pin(futures::sink::unfold(
            written.clone(),
            |written, message: Message| async move {
                tokio::task::yield_now().await;
                written.lock().unwrap().push(message);
                Ok::<_, axum::Error>(written)
            },
        ));
        // The peer never answers, and a shutdown does not wait for it.
        let mut reader = futures::stream::pending::<Result<Message, axum::Error>>();
        let cancel = CancellationToken::new();
        cancel.cancel();

        let finished = finish(&mut writer, &mut reader, None, &cancel);
        tokio::time::timeout(Duration::from_secs(1), finished)
            .await
            .expect("a shutdown must not wait for the peer's Close");
        let written = written.lock().unwrap();
        assert!(
            matches!(
                written.as_slice(),
                [Message::Close(Some(frame))] if frame.code == close_code::RESTART
            ),
            "{written:?}"
        );
    }
}
