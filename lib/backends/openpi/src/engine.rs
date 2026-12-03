// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One upstream policy WebSocket per frontend action stream.

use std::sync::Arc;
use std::time::Duration;

use anyhow::Context as _;
use async_stream::stream;
use dynamo_frontend_protocols::types::{ActionFrame, ActionFrameKind};
use dynamo_runtime::engine::{
    AsyncEngine, AsyncEngineContextProvider, ResponseStream, async_trait,
};
use dynamo_runtime::pipeline::{ManyIn, ManyOut};
use dynamo_runtime::protocols::annotated::Annotated;
use futures::{SinkExt, StreamExt};
use tokio::time::timeout;
use tokio_rustls::rustls;
use tokio_tungstenite::{Connector, connect_async_tls_with_config, tungstenite::Message};
use url::Url;

const SOCKET_WRITE_TIMEOUT: Duration = Duration::from_secs(5);
const CLOSE_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

pub(crate) struct DirectOpenPiEngine {
    url: Url,
    connector: Connector,
}

impl DirectOpenPiEngine {
    pub(crate) fn new(url: &Url) -> anyhow::Result<Self> {
        let connector = match url.scheme() {
            "ws" => Connector::Plain,
            "wss" => {
                let roots = rustls::RootCertStore::from_iter(
                    webpki_roots::TLS_SERVER_ROOTS.iter().cloned(),
                );
                let config = rustls::ClientConfig::builder_with_provider(Arc::new(
                    rustls::crypto::ring::default_provider(),
                ))
                .with_safe_default_protocol_versions()?
                .with_root_certificates(roots)
                .with_no_client_auth();
                Connector::Rustls(Arc::new(config))
            }
            _ => anyhow::bail!("OpenPI engine requires a ws:// or wss:// URL"),
        };
        Ok(Self {
            url: url.clone(),
            connector,
        })
    }
}

#[async_trait]
impl AsyncEngine<ManyIn<ActionFrame>, ManyOut<Annotated<ActionFrame>>, anyhow::Error>
    for DirectOpenPiEngine
{
    async fn generate(
        &self,
        input: ManyIn<ActionFrame>,
    ) -> anyhow::Result<ManyOut<Annotated<ActionFrame>>> {
        let (requests, context) = input.into_parts();
        let mut requests = requests.take().context("missing OpenPI request stream")?;
        let (socket, _) = timeout(
            Duration::from_secs(5),
            connect_async_tls_with_config(
                self.url.as_str(),
                None,
                true,
                Some(self.connector.clone()),
            ),
        )
        .await
        .context("OpenPI engine handshake timed out")??;
        let (mut sink, mut source) = socket.split();
        let context = context.context();
        let writer_context = context.clone();

        // A backpressured write must not block server-first metadata or a peer close.
        let mut writer = tokio::spawn(async move {
            let forward = async {
                while let Some(frame) = requests.next().await {
                    let message = match frame.kind {
                        ActionFrameKind::Binary => Message::Binary(frame.data),
                        ActionFrameKind::Text => Message::Text(frame.data.try_into()?),
                        ActionFrameKind::Close => break,
                    };
                    timeout(SOCKET_WRITE_TIMEOUT, sink.send(message)).await??;
                }
                anyhow::Ok(())
            };
            let result = tokio::select! {
                biased;
                _ = writer_context.stopped() => Ok(()),
                result = forward => result,
            };
            let _ = timeout(CLOSE_DRAIN_TIMEOUT, sink.close()).await;
            result
        });

        let output = stream! {
            loop {
                let message = tokio::select! {
                    result = &mut writer => {
                        if let Err(error) = result.map_err(anyhow::Error::from).and_then(|r| r) {
                            tracing::debug!(%error, "OpenPI engine WebSocket write failed");
                            yield Annotated::from_error("OpenPI engine write failed");
                        }
                        break;
                    }
                    message = source.next() => message,
                };
                let frame = match message {
                    Some(Ok(Message::Binary(data))) => ActionFrame::binary(data),
                    Some(Ok(Message::Text(text))) => ActionFrame::text(text),
                    Some(Ok(Message::Close(close))) => {
                        let (code, reason) = close.map(|c| (c.code.into(), c.reason.to_string())).unzip();
                        yield Annotated::from_data(ActionFrame {
                            kind: ActionFrameKind::Close, data: Default::default(), code, reason,
                        });
                        break;
                    }
                    // Tungstenite handles ping/pong on this hop.
                    Some(Ok(_)) => continue,
                    Some(Err(error)) => {
                        tracing::debug!(%error, "OpenPI engine WebSocket read failed");
                        yield Annotated::from_error("OpenPI engine connection lost");
                        break;
                    }
                    None => break,
                };
                yield Annotated::from_data(frame);
            }
        };
        Ok(ResponseStream::new(Box::pin(output), context))
    }
}
