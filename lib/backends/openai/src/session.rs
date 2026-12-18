// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A selected replica owns the WebSocket and its application protocol.

use std::{sync::Arc, time::Duration};

use dynamo_backend_common::{
    DynamoError,
    error::{cannot_connect, connection_timeout, invalid_argument, stream_incomplete},
    experimental::frames::{Frame, FrameKind, FrameResponse, ResponseHead},
};
use dynamo_runtime::{error::MaybeError, pipeline::DataStream};
use futures::{SinkExt, StreamExt};
use reqwest::Url;
use tokio::time::timeout;
use tokio_tungstenite::{
    Connector, connect_async_tls_with_config,
    tungstenite::{Error as WsError, Message, client::IntoClientRequest, protocol::CloseFrame},
};

pub(super) fn connector(base: &Url) -> Result<Connector, DynamoError> {
    if base.scheme() == "http" {
        return Ok(Connector::Plain);
    }
    // Both ring and aws-lc are linked. Select the provider locally.
    let tls = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .map_err(|_| cannot_connect("cannot configure WebSocket TLS"))?
    .with_root_certificates(rustls::RootCertStore::from_iter(
        webpki_roots::TLS_SERVER_ROOTS.iter().cloned(),
    ))
    .with_no_client_auth();
    Ok(Connector::Rustls(Arc::new(tls)))
}

pub(super) async fn connect(
    mut url: Url,
    connector: Connector,
    headers: &[(String, String)],
    input: DataStream<Frame>,
) -> Result<(ResponseHead, DataStream<FrameResponse>), DynamoError> {
    let scheme = if url.scheme() == "https" { "wss" } else { "ws" };
    url.set_scheme(scheme)
        .map_err(|_| invalid_argument("invalid WebSocket URL"))?;
    let mut request = url
        .as_str()
        .into_client_request()
        .map_err(|_| invalid_argument("invalid WebSocket request"))?;
    for (name, value) in headers {
        if name.eq_ignore_ascii_case("openai-beta") {
            request.headers_mut().insert(
                "openai-beta",
                value
                    .parse()
                    .map_err(|_| invalid_argument("invalid OpenAI-Beta header"))?,
            );
        }
    }

    let handshake = connect_async_tls_with_config(request, None, true, Some(connector));
    let socket = match timeout(Duration::from_secs(10), handshake).await {
        Ok(Ok((socket, _))) => socket,
        Ok(Err(WsError::Http(response))) => {
            // A rejected upgrade is an ordinary HTTP reply. The frontend is still
            // able to report its status to the client before switching protocols.
            let reply = ResponseHead {
                status: response.status().as_u16(),
                headers: Vec::new(),
            };
            return Ok((reply, futures::stream::empty().boxed()));
        }
        Ok(Err(_)) => return Err(cannot_connect("upstream WebSocket handshake failed")),
        Err(_) => return Err(connection_timeout("upstream WebSocket handshake timed out")),
    };

    let (mut writer, mut reader) = socket.split();
    let stream = async_stream::stream! {
        let mut upload = Box::pin(upload(&mut writer, input));
        loop {
            let message = tokio::select! {
                sent = &mut upload => {
                    if let Err(error) = sent {
                        yield FrameResponse::from_err(error);
                    }
                    break;
                }
                received = reader.next() => received,
            };
            let frame = match message {
                Some(Ok(Message::Text(data))) => Frame::text(data),
                Some(Ok(Message::Binary(data))) => Frame::binary(data),
                Some(Ok(Message::Close(frame))) => {
                    // Reading Close queues the protocol acknowledgement.
                    drop(upload);
                    let _ = timeout(Duration::from_secs(5), writer.flush()).await;
                    let (code, reason) = frame.map(|f| (f.code.into(), f.reason.to_string())).unzip();
                    yield FrameResponse::from_data(Frame::close(code, reason));
                    break;
                }
                Some(Ok(_)) => continue,
                _ => {
                    yield FrameResponse::from_err(stream_incomplete("upstream WebSocket disconnected"));
                    break;
                }
            };
            yield FrameResponse::from_data(frame);
        }
    };
    Ok((ResponseHead::switching_protocols(), stream.boxed()))
}

async fn upload(
    writer: &mut (impl futures::Sink<Message> + Unpin),
    mut input: DataStream<Frame>,
) -> Result<(), DynamoError> {
    while let Some(frame) = input.next().await {
        let message = match frame.kind {
            FrameKind::Text => Message::Text(
                frame
                    .data
                    .try_into()
                    .map_err(|_| invalid_argument("invalid UTF-8"))?,
            ),
            FrameKind::Binary => Message::Binary(frame.data),
            FrameKind::Close => Message::Close(frame.code.map(|code| CloseFrame {
                code: code.into(),
                reason: frame.reason.unwrap_or_default().into(),
            })),
        };
        let closing = message.is_close();
        timeout(Duration::from_secs(5), writer.send(message))
            .await
            .map_err(|_| stream_incomplete("WebSocket write timed out"))?
            .map_err(|_| stream_incomplete("WebSocket write failed"))?;
        if closing {
            break;
        }
    }
    Ok(())
}
