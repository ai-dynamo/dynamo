// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One rank's fault-tolerance API, behind [`EngineFt`] so the controller can
//! be tested without HTTP and hosted elsewhere. [`HttpEngine`] talks to a
//! vLLM front end: the Python front end of vLLM 0.34.0, or the Rust front
//! end (`VLLM_USE_RUST_FRONTEND=1`), which serves the same routes and bodies
//! only with vllm#69913 (not in any vLLM release yet). Nothing here depends
//! on where they differ: the Rust one marks an order `recovering` before it
//! answers 202 and the Python one after, so a round is judged from status
//! polls only; and their 400 bodies name the error differently, so any 4xx
//! is a refusal, whatever its body.

use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use async_trait::async_trait;
use reqwest::{Client, Url};
use tokio::sync::OnceCell;

use crate::protocol::{ApplyRequest, EngineReport, ModelList, StatusResponse, wake_request};

/// Why an order did not get a 2xx answer.
#[derive(Debug, thiserror::Error)]
pub enum ApplyError {
    /// The front end answered 4xx: it understood and declined the order.
    #[error("refused with HTTP {status}: {body}")]
    Refused { status: u16, body: String },
    /// No usable answer (transport error, timeout, redirect or 5xx). The
    /// order may or may not have arrived; it is never resent.
    #[error("no answer: {0}")]
    NoAnswer(String),
}

/// One rank's fault-tolerance API.
#[async_trait]
pub trait EngineFt: Send + Sync {
    /// One status poll, reduced to the front end's single engine.
    async fn status(&self) -> Result<EngineReport>;
    /// Sends one recovery order. Callers never call this twice for a round,
    /// and implementations must not retry it.
    async fn apply(&self, order: &ApplyRequest) -> Result<(), ApplyError>;
    /// Sends one tiny request so an idle engine runs a step and notices a dead
    /// peer. A timeout is expected; a 4xx or 5xx answer is an error.
    async fn wake(&self) -> Result<()>;
}

/// The HTTP client the controller uses: direct connections only. Proxy
/// settings in the environment (`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`)
/// are ignored, so a proxy meant for other traffic never sits between the
/// controller and the ranks. Redirects are not followed, so an order is
/// exactly one HTTP request to the rank's own URL; a 3xx answer counts as no
/// answer to an order and as an unreachable rank to a status poll. reqwest's
/// own retries are off for the same reason.
pub fn http_client() -> reqwest::Result<Client> {
    Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .build()
}

/// [`EngineFt`] over HTTP.
#[derive(Debug)]
pub struct HttpEngine {
    client: Client,
    status_url: Url,
    apply_url: Url,
    models_url: Url,
    completions_url: Url,
    call_timeout: Duration,
    wake_timeout: Duration,
    /// The served model, fetched on the first wake.
    model: OnceCell<String>,
}

/// Longest error body kept from a refused order.
const MAX_BODY: usize = 512;

impl HttpEngine {
    /// `base` is the front end's base URL, such as `http://10.0.0.5:8000`.
    pub fn new(
        client: Client,
        base: &Url,
        call_timeout: Duration,
        wake_timeout: Duration,
    ) -> Result<Self> {
        let mut base = base.clone();
        if !base.path().ends_with('/') {
            let path = format!("{}/", base.path());
            base.set_path(&path);
        }
        let join = |path: &str| {
            base.join(path)
                .with_context(|| format!("cannot join {path} to {base}"))
        };
        Ok(Self {
            status_url: join("v1/fault_tolerance/status")?,
            apply_url: join("v1/fault_tolerance/apply")?,
            models_url: join("v1/models")?,
            completions_url: join("v1/completions")?,
            client,
            call_timeout,
            wake_timeout,
            model: OnceCell::new(),
        })
    }

    async fn served_model(&self) -> Result<String> {
        let response = self
            .client
            .get(self.models_url.clone())
            .timeout(self.call_timeout)
            .send()
            .await
            .with_context(|| format!("GET {}", self.models_url))?;
        let code = response.status();
        if !code.is_success() {
            bail!("GET {}: HTTP {code}", self.models_url);
        }
        let models: ModelList = response
            .json()
            .await
            .with_context(|| format!("GET {}: bad body", self.models_url))?;
        models
            .data
            .into_iter()
            .next()
            .map(|model| model.id)
            .ok_or_else(|| anyhow!("{} lists no model", self.models_url))
    }
}

#[async_trait]
impl EngineFt for HttpEngine {
    async fn status(&self) -> Result<EngineReport> {
        let response = self
            .client
            .get(self.status_url.clone())
            .timeout(self.call_timeout)
            .send()
            .await?;
        let code = response.status();
        if !code.is_success() {
            bail!("HTTP {code}");
        }
        let body: StatusResponse = response.json().await.context("bad status body")?;
        body.into_report().map_err(|error| anyhow!(error))
    }

    async fn apply(&self, order: &ApplyRequest) -> Result<(), ApplyError> {
        let mut response = self
            .client
            .post(self.apply_url.clone())
            .timeout(self.call_timeout)
            .json(order)
            .send()
            .await
            .map_err(|error| ApplyError::NoAnswer(format!("{:#}", anyhow!(error))))?;
        let code = response.status();
        if code.is_success() {
            return Ok(());
        }
        let mut body = Vec::new();
        while body.len() < MAX_BODY {
            match response.chunk().await {
                Ok(Some(chunk)) => body.extend_from_slice(&chunk),
                Ok(None) => break,
                Err(error) => {
                    body = format!("<unreadable body: {error}>").into_bytes();
                    break;
                }
            }
        }
        body.truncate(MAX_BODY);
        let body = String::from_utf8_lossy(&body).into_owned();
        if code.is_client_error() {
            Err(ApplyError::Refused {
                status: code.as_u16(),
                body,
            })
        } else {
            Err(ApplyError::NoAnswer(format!("HTTP {code}: {body}")))
        }
    }

    async fn wake(&self) -> Result<()> {
        let model = self.model.get_or_try_init(|| self.served_model()).await?;
        let sent = self
            .client
            .post(self.completions_url.clone())
            .timeout(self.wake_timeout)
            .json(&wake_request(model))
            .send()
            .await;
        match sent {
            Ok(response) => {
                tracing::debug!(url = %self.completions_url, status = %response.status(), "wake answered");
                response
                    .error_for_status()
                    .with_context(|| format!("POST {}", self.completions_url))?;
                Ok(())
            }
            Err(error) if error.is_timeout() => {
                // Expected: an engine waiting on a dead peer does not answer.
                tracing::debug!(url = %self.completions_url, "wake timed out");
                Ok(())
            }
            Err(error) => Err(error).with_context(|| format!("POST {}", self.completions_url)),
        }
    }
}

#[cfg(test)]
mod tests {
    use axum::http::{StatusCode, header};
    use serde_json::{Value, json};

    use super::*;
    use crate::protocol::Instruction;

    /// vllm#69913 at fbaf15596d, `rust/src/server/src/routes/fault_tolerance.rs:129-135`;
    /// vLLM 0.34.0 answers the same.
    const ACCEPTED: &str = r#"{"message":"Request accepted; poll /v1/fault_tolerance/status for updates.","request_id":"accepted"}"#;
    /// vllm#69913 at fbaf15596d, `rust/src/server/src/error.rs:74-79,114-121`.
    const RUST_400: &str = r#"{"error":{"message":"Invalid instruction: 'pause'.","type":"BadRequestError","param":null,"code":400}}"#;
    /// vLLM 0.34.0, `vllm/entrypoints/serve/exception_handling/handlers/http.py:24-31`.
    const PYTHON_400: &str = r#"{"error":{"message":"Invalid instruction: 'pause'.","type":"Bad Request","param":null,"code":400}}"#;

    #[tokio::test]
    async fn maps_the_answers_of_both_front_ends() {
        // Canned answers, picked by request id. No status route: a rank
        // without --enable-fault-tolerance answers 404 there (both front ends).
        let apply = |axum::Json(order): axum::Json<Value>| async move {
            let (status, body) = match order["request_id"].as_str() {
                Some("rust") => (StatusCode::BAD_REQUEST, RUST_400),
                Some("python") => (StatusCode::BAD_REQUEST, PYTHON_400),
                _ => (StatusCode::ACCEPTED, ACCEPTED),
            };
            (status, [(header::CONTENT_TYPE, "application/json")], body)
        };
        let app =
            axum::Router::new().route("/v1/fault_tolerance/apply", axum::routing::post(apply));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base: Url = format!("http://{}", listener.local_addr().unwrap())
            .parse()
            .unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let engine = HttpEngine::new(
            http_client().unwrap(),
            &base,
            Duration::from_secs(5),
            Duration::from_secs(5),
        )
        .unwrap();
        let order = |request_id: &str| ApplyRequest {
            instruction: Instruction::Retry,
            params: json!({}),
            request_id: request_id.to_string(),
        };

        engine.apply(&order("accepted")).await.unwrap();
        for (request_id, expected) in [("rust", RUST_400), ("python", PYTHON_400)] {
            match engine.apply(&order(request_id)).await {
                Err(ApplyError::Refused { status: 400, body }) => assert_eq!(body, expected),
                other => panic!("{request_id}: {other:?}"),
            }
        }
        let error = engine.status().await.unwrap_err();
        assert!(error.to_string().contains("HTTP 404"), "{error:#}");
    }

    #[test]
    fn endpoints_keep_the_base_path() {
        let engine = HttpEngine::new(
            Client::new(),
            &"http://10.0.0.5:8000".parse().unwrap(),
            Duration::from_secs(1),
            Duration::from_secs(1),
        )
        .unwrap();
        assert_eq!(
            engine.status_url.as_str(),
            "http://10.0.0.5:8000/v1/fault_tolerance/status"
        );
        let prefixed = HttpEngine::new(
            Client::new(),
            &"http://gw.local/rank-1".parse().unwrap(),
            Duration::from_secs(1),
            Duration::from_secs(1),
        )
        .unwrap();
        assert_eq!(
            prefixed.apply_url.as_str(),
            "http://gw.local/rank-1/v1/fault_tolerance/apply"
        );
        assert_eq!(
            prefixed.completions_url.as_str(),
            "http://gw.local/rank-1/v1/completions"
        );
    }

    #[tokio::test]
    async fn redirects_are_not_followed() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::Router;
        use axum::http::{StatusCode, header};
        use axum::routing::{any, get, post};

        use crate::protocol::Instruction;

        let hits = Arc::new(AtomicUsize::new(0));
        let counter = hits.clone();
        let app = Router::new()
            .route(
                "/v1/fault_tolerance/apply",
                post(|| async {
                    (
                        StatusCode::TEMPORARY_REDIRECT,
                        [(header::LOCATION, "/elsewhere")],
                    )
                }),
            )
            .route(
                "/v1/fault_tolerance/status",
                get(|| async {
                    (
                        StatusCode::PERMANENT_REDIRECT,
                        [(header::LOCATION, "/elsewhere")],
                    )
                }),
            )
            .route(
                "/elsewhere",
                any(move || {
                    counter.fetch_add(1, Ordering::SeqCst);
                    async { StatusCode::OK }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base: Url = format!("http://{}", listener.local_addr().unwrap())
            .parse()
            .unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let engine = HttpEngine::new(
            http_client().unwrap(),
            &base,
            Duration::from_secs(2),
            Duration::from_secs(2),
        )
        .unwrap();

        // A 307 would resend the order and its body to the new location.
        let order = ApplyRequest {
            instruction: Instruction::Retry,
            params: serde_json::json!({}),
            request_id: "w-e1-r1-0000beef".to_string(),
        };
        match engine.apply(&order).await {
            Err(ApplyError::NoAnswer(why)) => assert!(why.contains("307"), "{why}"),
            other => panic!("expected no answer, got {other:?}"),
        }
        let error = engine.status().await.unwrap_err();
        assert!(format!("{error:#}").contains("HTTP 308"), "{error:#}");
        assert_eq!(hits.load(Ordering::SeqCst), 0, "a redirect was followed");
    }

    /// An [`HttpEngine`] with the controller's own client, on `app`.
    async fn engine_for(app: axum::Router) -> HttpEngine {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        engine_at(&base)
    }

    fn engine_at(base: &str) -> HttpEngine {
        let timeout = Duration::from_secs(5);
        HttpEngine::new(
            http_client().unwrap(),
            &base.parse().unwrap(),
            timeout,
            timeout,
        )
        .unwrap()
    }

    fn retry_order() -> ApplyRequest {
        ApplyRequest {
            instruction: Instruction::Retry,
            params: json!({}),
            request_id: "w-e1-r1-0000beef".to_string(),
        }
    }

    #[tokio::test]
    async fn a_failed_order_keeps_its_cause() {
        // Bound and dropped, so nothing listens on the port.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        match engine_at(&base).apply(&retry_order()).await {
            Err(ApplyError::NoAnswer(why)) => assert!(why.contains("refused"), "{why}"),
            other => panic!("expected no answer, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn an_apply_error_body_is_read_only_up_to_the_limit() {
        use axum::body::Body;
        use futures::{StreamExt, stream};

        // The body never ends, so reading all of it would time out.
        let refuse = || async {
            let start = stream::iter([Ok::<_, std::io::Error>("x".repeat(MAX_BODY + 100))]);
            (
                StatusCode::BAD_REQUEST,
                Body::from_stream(start.chain(stream::pending())),
            )
        };
        let app =
            axum::Router::new().route("/v1/fault_tolerance/apply", axum::routing::post(refuse));
        match engine_for(app).await.apply(&retry_order()).await {
            Err(ApplyError::Refused { status: 400, body }) => {
                assert_eq!(body, "x".repeat(MAX_BODY));
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn a_redirected_model_lookup_is_an_error() {
        let models = || async {
            (
                StatusCode::TEMPORARY_REDIRECT,
                axum::Json(json!({"data": [{"id": "wrong"}]})),
            )
        };
        let app = axum::Router::new()
            .route("/v1/models", axum::routing::get(models))
            .route(
                "/v1/completions",
                axum::routing::post(|| async { StatusCode::OK }),
            );
        let error = engine_for(app).await.wake().await.unwrap_err();
        assert!(error.to_string().contains("HTTP 307"), "{error:#}");
    }

    #[tokio::test]
    async fn a_rejected_wake_is_an_error() {
        for status in [StatusCode::NOT_FOUND, StatusCode::SERVICE_UNAVAILABLE] {
            let app = axum::Router::new()
                .route(
                    "/v1/models",
                    axum::routing::get(|| async { axum::Json(json!({"data": [{"id": "m"}]})) }),
                )
                .route(
                    "/v1/completions",
                    axum::routing::post(move || async move { status }),
                );
            let error = engine_for(app).await.wake().await.unwrap_err();
            assert!(format!("{error:#}").contains(status.as_str()), "{error:#}");
        }
    }
}
