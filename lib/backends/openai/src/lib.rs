// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A direct-mode engine for one model served by an OpenAI-compatible server.

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use async_trait::async_trait;
use dynamo_backend_common::{
    BackendError, DynamoError, EngineConfig,
    error::{
        backend_error, cannot_connect, connection_timeout, engine_shutdown, invalid_argument,
        stream_incomplete,
    },
    experimental::frames::{
        Frame, FrameEngine, FrameKind, FrameResponse, ModelType, RequestHead, ResponseHead,
    },
};
use dynamo_runtime::{
    error::MaybeError,
    pipeline::{AsyncEngineContextProvider, DataStream, ManyIn, ManyOut, ResponseStream},
};
use futures::StreamExt;
use reqwest::{Client, Response, Url};
use serde::Deserialize;
use tokio_tungstenite::Connector;
use tokio_util::sync::CancellationToken;

pub mod plugin;
mod session;

const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const PROBE_INTERVAL: Duration = Duration::from_secs(10);
const LOST_AFTER_FAILED_PROBES: u32 = 3;

/// Canonical API root, including the trailing slash for relative URL joins.
pub fn normalize_url(url: &str) -> anyhow::Result<Url> {
    let mut base = Url::parse(url)?;
    anyhow::ensure!(
        matches!(base.scheme(), "http" | "https")
            && base.has_host()
            && base.username().is_empty()
            && base.password().is_none()
            && base.query().is_none()
            && base.fragment().is_none()
            && matches!(base.path(), "/" | "/v1" | "/v1/"),
        "expected an HTTP(S) server URL with an optional /v1 path and no credentials, query or fragment"
    );
    base.set_path("/v1/");
    Ok(base)
}

/// Each replica has its own model probe and session lifetime.
struct OpenAiEngine {
    base: Url,
    transport: Transport,
    closed: CancellationToken,
    model: OnceLock<String>,
}

#[derive(Deserialize)]
struct Models {
    data: Vec<Model>,
}

#[derive(Deserialize)]
struct Model {
    id: String,
}

impl Models {
    fn single_id(self, registered: Option<&str>) -> Result<String, DynamoError> {
        let [model]: [Model; 1] = self
            .data
            .try_into()
            .map_err(|_| invalid_argument("expected exactly one model from /v1/models"))?;
        if model.id.trim().is_empty() {
            return Err(invalid_argument("empty model ID from /v1/models"));
        }
        if registered.is_some_and(|id| id != model.id) {
            return Err(invalid_argument("registered model changed in /v1/models"));
        }
        Ok(model.id)
    }
}

/// Probes and WebSockets dial the same server directly and trust the same roots.
#[derive(Clone)]
struct Transport {
    client: Client,
    connector: Connector,
}

impl Transport {
    fn new() -> anyhow::Result<Self> {
        let mut roots =
            rustls::RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        roots.add_parsable_certificates(rustls_native_certs::load_native_certs().certs);
        // Both ring and aws-lc are linked. Select the provider locally.
        let tls = rustls::ClientConfig::builder_with_provider(Arc::new(
            rustls::crypto::ring::default_provider(),
        ))
        .with_safe_default_protocol_versions()?
        .with_root_certificates(roots)
        .with_no_client_auth();
        let client = Client::builder()
            .no_proxy()
            .use_preconfigured_tls(tls.clone())
            .connect_timeout(PROBE_TIMEOUT)
            .read_timeout(Duration::from_secs(300))
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .build()?;
        Ok(Self {
            client,
            connector: Connector::Rustls(Arc::new(tls)),
        })
    }
}

impl OpenAiEngine {
    fn new(url: &str, transport: Transport) -> anyhow::Result<Self> {
        Ok(Self {
            closed: CancellationToken::new(),
            base: normalize_url(url)?,
            transport,
            model: OnceLock::new(),
        })
    }

    async fn probe(&self) -> Result<Models, DynamoError> {
        let mut url = self.base.clone();
        url.set_path("/v1/models");
        let response = self
            .transport
            .client
            .get(url)
            .timeout(PROBE_TIMEOUT)
            .send()
            .await
            .map_err(transport_error)?;
        if !response.status().is_success() {
            return Err(cannot_connect(format!(
                "OpenAI /v1/models returned {}",
                response.status()
            )));
        }
        response.json::<Models>().await.map_err(transport_error)
    }

    async fn open(
        &self,
        head: &RequestHead,
        input: DataStream<Frame>,
    ) -> Result<(ResponseHead, DataStream<FrameResponse>), DynamoError> {
        let model = self
            .model
            .get()
            .ok_or_else(|| cannot_connect("OpenAI engine has not started"))?;
        if &head.model != model {
            return Err(invalid_argument(
                "request model does not match the OpenAI replica",
            ));
        }

        // Use the configured authority even if a caller supplies an absolute URL.
        let mut url = self.base.clone();
        url.set_path(&head.path);
        url.set_query(head.query.as_deref());
        if head.websocket {
            if head.method != "GET"
                || !matches!(
                    head.path.as_str(),
                    "/v1/realtime" | "/v1/audio/speech/stream"
                )
            {
                return Err(invalid_argument("unsupported OpenAI WebSocket endpoint"));
            }
            return session::connect(url, self.transport.connector.clone(), &head.headers, input)
                .await;
        }
        if head.method != "POST"
            || !matches!(
                head.path.as_str(),
                "/v1/chat/completions"
                    | "/v1/completions"
                    | "/v1/audio/speech"
                    | "/v1/audio/transcriptions"
            )
        {
            return Err(invalid_argument("unsupported OpenAI HTTP endpoint"));
        }
        let mut request = self.transport.client.post(url);
        for (name, value) in &head.headers {
            if ["content-type", "accept", "openai-beta", "x-request-id"]
                .iter()
                .any(|allowed| name.eq_ignore_ascii_case(allowed))
            {
                request = request.header(name.as_str(), value.as_str());
            }
        }
        let body = reqwest::Body::wrap_stream(input.map(|frame| match frame.kind {
            FrameKind::Binary | FrameKind::Text => Ok(frame.data),
            _ => Err(invalid_argument("unexpected control frame in HTTP body")),
        }));
        let response = request.body(body).send().await.map_err(transport_error)?;
        Ok(http_response(response))
    }
}

// Withdrawal ends every live session. Tolerate transient probe errors, but
// withdraw immediately if the server advertises a different model.
async fn wait_for_loss<F>(registered: Option<&str>, mut probe: impl FnMut() -> F) -> DynamoError
where
    F: Future<Output = Result<Models, DynamoError>>,
{
    let mut failures = 0;
    loop {
        tokio::time::sleep(PROBE_INTERVAL).await;
        match probe().await {
            Ok(models) => {
                if let Err(error) = models.single_id(registered) {
                    return error;
                }
                failures = 0;
            }
            Err(error) => {
                failures += 1;
                if failures == LOST_AFTER_FAILED_PROBES {
                    return error;
                }
            }
        }
    }
}

fn http_response(response: Response) -> (ResponseHead, DataStream<FrameResponse>) {
    // Preserve native error bodies as well as successful JSON, SSE, and binary audio.
    let headers = response
        .headers()
        .iter()
        .filter(|(name, _)| {
            matches!(
                name.as_str(),
                "content-type"
                    | "content-encoding"
                    | "cache-control"
                    | "retry-after"
                    | "x-request-id"
            )
        })
        .filter_map(|(name, value)| Some((name.to_string(), value.to_str().ok()?.to_owned())))
        .collect();
    let head = ResponseHead {
        status: response.status().as_u16(),
        headers,
    };
    let body = response.bytes_stream().map(|chunk| match chunk {
        Ok(bytes) => FrameResponse::from_data(Frame::binary(bytes)),
        Err(error) => FrameResponse::from_err(transport_error(error)),
    });
    (head, body.boxed())
}

fn transport_error(error: reqwest::Error) -> DynamoError {
    if error.is_timeout() {
        connection_timeout("OpenAI upstream timed out")
    } else if error.is_connect() {
        cannot_connect("could not connect to OpenAI upstream")
    } else {
        stream_incomplete("OpenAI transport failure")
    }
}

#[async_trait]
impl FrameEngine for OpenAiEngine {
    fn model_type(&self) -> ModelType {
        // /v1/models lists model IDs without specifying which endpoints each model supports.
        ModelType::Chat
            | ModelType::Completions
            | ModelType::Audios
            | ModelType::Transcriptions
            | ModelType::Realtime
    }

    async fn start(&self, _worker_id: u64) -> Result<EngineConfig, DynamoError> {
        let id = self
            .probe()
            .await?
            .single_id(self.model.get().map(String::as_str))?;
        let model = self.model.get_or_init(|| id).clone();
        Ok(EngineConfig {
            model,
            ..Default::default()
        })
    }

    async fn engine_lost(&self) -> DynamoError {
        wait_for_loss(self.model.get().map(String::as_str), || self.probe()).await
    }

    async fn cleanup(&self) -> Result<(), DynamoError> {
        self.closed.cancel();
        Ok(())
    }

    async fn generate(
        &self,
        head: RequestHead,
        frames: ManyIn<Frame>,
    ) -> Result<(ResponseHead, ManyOut<FrameResponse>), DynamoError> {
        let context = frames.context();
        let input = frames
            .into_parts()
            .0
            .take()
            .ok_or_else(|| invalid_argument("missing request stream"))?;
        let (reply, mut body) = tokio::select! {
            biased;
            _ = self.closed.cancelled() => return Err(engine_shutdown("OpenAI replica stopped")),
            _ = context.stopped() => return Err(backend_error(BackendError::Cancelled, "OpenAI request cancelled")),
            result = self.open(&head, input) => result?,
        };

        // The returned stream owns the connection. Dropping it cancels upstream I/O.
        let closed = self.closed.clone();
        let stop = context.clone();
        let websocket = reply.status == 101;
        let stream = async_stream::stream! {
            let withdrawn = closed.cancelled();
            let stopped = stop.stopped();
            tokio::pin!(withdrawn, stopped);
            loop {
                tokio::select! {
                    biased;
                    _ = &mut withdrawn => {
                        if websocket {
                            yield FrameResponse::from_data(Frame::close(Some(1012), Some("OpenAI replica stopped".into())));
                        } else {
                            yield FrameResponse::from_err(engine_shutdown("OpenAI replica stopped"));
                        }
                        break;
                    }
                    _ = &mut stopped => break,
                    chunk = body.next() => match chunk {
                        Some(frame) => yield frame,
                        None => break,
                    },
                }
            }
        };
        Ok((reply, ResponseStream::new(Box::pin(stream), context)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use futures::stream;

    #[test]
    fn canonical_api_root() {
        let root = normalize_url("https://HOST:443").unwrap();
        assert_eq!(root.as_str(), "https://host/v1/");
        assert_eq!(root, normalize_url("https://host/v1").unwrap());
        for url in [
            "unix:///tmp/test",
            "http://host/v1/models",
            "https://user:pass@host",
            "http://host?key=value",
            "http://host/v1/#fragment",
        ] {
            assert!(normalize_url(url).is_err());
        }
    }

    fn models(ids: &[&str]) -> Models {
        Models {
            data: ids.iter().map(|id| Model { id: (*id).into() }).collect(),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn recovery_resets_the_probe_failure_count() {
        let mut serving = [false, false, true].into_iter();
        let start = tokio::time::Instant::now();
        wait_for_loss(Some("speech"), || {
            std::future::ready(if serving.next() == Some(true) {
                Ok(models(&["speech"]))
            } else {
                Err(cannot_connect("unavailable"))
            })
        })
        .await;
        assert_eq!(
            start.elapsed(),
            PROBE_INTERVAL * (3 + LOST_AFTER_FAILED_PROBES)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_model_change_withdraws_the_replica_immediately() {
        let start = tokio::time::Instant::now();
        wait_for_loss(Some("speech"), || async { Ok(models(&["other"])) }).await;
        assert_eq!(start.elapsed(), PROBE_INTERVAL);
    }

    #[test]
    fn probes_require_one_stable_model_id() {
        assert_eq!(models(&["a"]).single_id(None).unwrap(), "a");
        assert_eq!(models(&["a"]).single_id(Some("a")).unwrap(), "a");
        assert!(models(&["b"]).single_id(Some("a")).is_err());
        for ids in [&[][..], &[" "], &["a", "b"]] {
            assert!(models(ids).single_id(None).is_err());
            assert!(models(ids).single_id(Some("a")).is_err());
        }
    }

    #[tokio::test]
    async fn preserves_upstream_status_and_bytes_without_relaying_cookies() {
        let body = reqwest::Body::wrap_stream(stream::iter([
            Ok::<_, std::io::Error>(vec![0, 255]),
            Ok(vec![42]),
        ]));
        let response = http::Response::builder()
            .status(429)
            .header("Retry-After", "3")
            .header("Set-Cookie", "session=secret")
            .body(body)
            .unwrap();
        let (reply, mut stream) = http_response(response.into());
        assert_eq!(reply.status, 429);
        assert_eq!(reply.headers, [("retry-after".to_owned(), "3".to_owned())]);
        let mut bytes = Vec::new();
        while let Some(frame) = stream.next().await {
            bytes.extend_from_slice(&frame.0.data.unwrap().data);
        }
        assert_eq!(bytes, [0, 255, 42]);
    }
}
