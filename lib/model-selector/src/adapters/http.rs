// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! External HTTP/JSON webhook model selector.
//!
//! Calls any out-of-process model selector (written in Python, Go, Rust, etc.,
//! or an HTTP-fronted Switchyard service) over a simple unary JSON `POST`
//! contract.

use std::collections::BTreeMap;

use async_trait::async_trait;
use http::{HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use serde_json::value::RawValue;
use url::Url;

use crate::headers::HeaderFilter;
use crate::types::{
    ModelCandidate, ModelCatalogView, ModelSelectionDecision, ModelSelectionError,
    ModelSelectionOutcome, ModelSelectionRequest, ModelSelector, SelectorInputs, SessionInfo,
    VirtualModel,
};

/// Configuration for [`HttpModelSelector`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HttpSelectorConfig {
    /// Target selection endpoint URL (for example `http://selector:9000/v1/select`).
    pub url: Url,
    /// Optional outcome feedback endpoint URL for [`ModelSelector::on_outcome`].
    #[serde(default)]
    pub outcome_url: Option<Url>,
    /// Virtual model IDs handled by this selector (default `["auto"]`).
    #[serde(default = "default_virtual_models")]
    pub virtual_models: Vec<String>,
    /// When `true`, consult the selector for every requested model.
    #[serde(default)]
    pub handle_all: bool,
    /// Whether to embed the client's raw JSON request body in the webhook
    /// payload (default `true`).
    #[serde(default = "default_true")]
    pub include_body: bool,
    /// Whether to embed the frontend's current candidate catalog (default `true`).
    #[serde(default = "default_true")]
    pub include_catalog: bool,
    /// Additional incoming client header names to allowlist when calling the
    /// external selector. Credentials remain blocked unconditionally.
    #[serde(default)]
    pub forward_headers: Vec<String>,
    /// Static headers attached to every request to the external selector (for
    /// example an internal service token).
    #[serde(default)]
    pub static_headers: BTreeMap<String, String>,
}

fn default_virtual_models() -> Vec<String> {
    vec!["auto".to_owned()]
}

fn default_true() -> bool {
    true
}

#[derive(Serialize)]
struct HttpSelectRequest<'a> {
    requested_model: &'a str,
    endpoint: &'a str,
    path: &'a str,
    tenant: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    session: Option<SessionInfo<'a>>,
    headers: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    candidates: Option<Vec<ModelCandidate<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    body: Option<&'a RawValue>,
}

#[derive(Deserialize)]
struct HttpSelectResponse {
    model: String,
    #[serde(default)]
    response_headers: BTreeMap<String, String>,
    #[serde(default)]
    decision_id: Option<String>,
    #[serde(default)]
    metadata: Option<Value>,
}

#[derive(Serialize)]
struct HttpOutcomeRequest {
    requested_model: String,
    selected_model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    decision_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    status: Option<u16>,
    duration_ms: f64,
    cancelled: bool,
}

/// Calls an external HTTP/JSON model-selection service.
pub struct HttpModelSelector {
    client: reqwest::Client,
    url: Url,
    outcome_url: Option<Url>,
    virtual_models: Vec<VirtualModel>,
    handle_all: bool,
    include_body: bool,
    include_catalog: bool,
    header_filter: HeaderFilter,
    static_headers: Vec<(HeaderName, HeaderValue)>,
}

impl HttpModelSelector {
    pub fn new(config: HttpSelectorConfig) -> Result<Self, String> {
        let client = reqwest::Client::builder()
            .build()
            .map_err(|error| format!("build HTTP model selector client: {error}"))?;
        Self::with_client(config, client)
    }

    pub fn with_client(
        config: HttpSelectorConfig,
        client: reqwest::Client,
    ) -> Result<Self, String> {
        validate_http_url(&config.url, "url")?;
        if let Some(outcome_url) = &config.outcome_url {
            validate_http_url(outcome_url, "outcome_url")?;
        }
        let mut static_headers = Vec::with_capacity(config.static_headers.len());
        for (name, value) in config.static_headers {
            let header_name = HeaderName::from_bytes(name.as_bytes())
                .map_err(|error| format!("invalid static header name {name:?}: {error}"))?;
            let header_value = HeaderValue::from_str(&value)
                .map_err(|error| format!("invalid static header value for {name:?}: {error}"))?;
            static_headers.push((header_name, header_value));
        }
        let virtual_models = config
            .virtual_models
            .into_iter()
            .filter(|id| !id.trim().is_empty())
            .map(VirtualModel::new)
            .collect();
        Ok(Self {
            client,
            url: config.url,
            outcome_url: config.outcome_url,
            virtual_models,
            handle_all: config.handle_all,
            include_body: config.include_body,
            include_catalog: config.include_catalog,
            header_filter: HeaderFilter::new(config.forward_headers),
            static_headers,
        })
    }
}

fn validate_http_url(url: &Url, field: &str) -> Result<(), String> {
    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
        return Err(format!(
            "http model selector {field} must be an http(s) URL, got {url}"
        ));
    }
    Ok(())
}

#[async_trait]
impl ModelSelector for HttpModelSelector {
    fn name(&self) -> &str {
        "http"
    }

    fn virtual_models(&self) -> &[VirtualModel] {
        &self.virtual_models
    }

    fn handles_model(&self, requested_model: &str) -> bool {
        self.handle_all
            || self
                .virtual_models
                .iter()
                .any(|model| model.id == requested_model)
    }

    fn required_inputs(&self) -> SelectorInputs {
        let mut inputs = SelectorInputs::HEADERS;
        if self.include_body {
            inputs |= SelectorInputs::BODY;
        }
        if self.include_catalog {
            inputs |= SelectorInputs::CATALOG;
        }
        if self.outcome_url.is_some() {
            inputs |= SelectorInputs::OUTCOME;
        }
        inputs
    }

    async fn select(
        &self,
        request: &ModelSelectionRequest<'_>,
        catalog: &dyn ModelCatalogView,
    ) -> Result<ModelSelectionDecision, ModelSelectionError> {
        let raw_body = if self.include_body {
            request
                .raw_body
                .and_then(|bytes| std::str::from_utf8(bytes).ok())
                .and_then(|text| serde_json::from_str::<&RawValue>(text).ok())
        } else {
            None
        };
        let candidates = self.include_catalog.then(|| catalog.candidates());
        let payload = HttpSelectRequest {
            requested_model: request.requested_model,
            endpoint: request.endpoint.as_str(),
            path: request.path,
            tenant: request.tenant,
            session: request.session,
            headers: self.header_filter.extract(request.headers),
            candidates,
            body: raw_body,
        };

        let mut req = self.client.post(self.url.clone()).json(&payload);
        for (name, value) in &self.static_headers {
            req = req.header(name, value);
        }

        let response = req
            .send()
            .await
            .map_err(|error| ModelSelectionError::Unavailable(error.to_string()))?;
        let status = response.status();
        if status.is_client_error() {
            let message = response.text().await.unwrap_or_default();
            return Err(ModelSelectionError::Rejected {
                status: status.as_u16(),
                message,
            });
        }
        if !status.is_success() {
            let message = response.text().await.unwrap_or_default();
            return Err(ModelSelectionError::Unavailable(format!(
                "HTTP {}: {}",
                status.as_u16(),
                message
            )));
        }

        let parsed: HttpSelectResponse = response
            .json()
            .await
            .map_err(|error| ModelSelectionError::InvalidResponse(error.to_string()))?;
        let selected = parsed.model.trim();
        if selected.is_empty() {
            return Err(ModelSelectionError::InvalidResponse(
                "HTTP model selector returned an empty `model`".to_owned(),
            ));
        }

        let mut decision = ModelSelectionDecision::new(selected);
        if let Some(decision_id) = parsed.decision_id {
            decision = decision.with_decision_id(decision_id);
        }
        if let Some(metadata) = parsed.metadata {
            decision = decision.with_metadata(metadata);
        }
        for (name, value) in parsed.response_headers {
            if let (Ok(header_name), Ok(header_value)) = (
                HeaderName::from_bytes(name.as_bytes()),
                HeaderValue::from_str(&value),
            ) {
                decision = decision.with_response_header(header_name, header_value);
            }
        }
        Ok(decision)
    }

    async fn on_outcome(&self, outcome: ModelSelectionOutcome) {
        let Some(url) = &self.outcome_url else {
            return;
        };
        let payload = HttpOutcomeRequest {
            requested_model: outcome.requested_model,
            selected_model: outcome.selected_model,
            decision_id: outcome.decision_id,
            status: outcome.status,
            duration_ms: outcome.duration.as_secs_f64() * 1000.0,
            cancelled: outcome.cancelled,
        };
        let mut req = self.client.post(url.clone()).json(&payload);
        for (name, value) in &self.static_headers {
            req = req.header(name, value);
        }
        if let Err(error) = req.send().await {
            tracing::debug!(%error, "failed to report model selection outcome");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use axum::extract::State;
    use axum::http::StatusCode;
    use axum::routing::post;
    use axum::{Json, Router};
    use http::{HeaderMap, HeaderName, HeaderValue};
    use serde_json::json;
    use tokio::net::TcpListener;

    use super::*;
    use crate::types::StaticCatalogView;

    #[derive(Clone, Default)]
    struct TestWebhookState {
        captured: Arc<Mutex<Vec<Value>>>,
        outcomes: Arc<Mutex<Vec<Value>>>,
    }

    #[tokio::test]
    async fn sends_sanitized_payload_parses_decision_and_reports_outcome() {
        let state = TestWebhookState::default();
        let captured = state.captured.clone();
        let outcomes = state.outcomes.clone();

        let app = Router::new()
            .route(
                "/v1/select",
                post(
                    |State(state): State<TestWebhookState>, Json(body): Json<Value>| async move {
                        state.captured.lock().unwrap().push(body);
                        Json(json!({
                            "model": "Qwen/Qwen3.5-397B-A17B",
                            "decision_id": "dec-42",
                            "response_headers": {
                                "x-dynamo-selected-model": "Qwen/Qwen3.5-397B-A17B"
                            },
                            "metadata": {"policy": "efficient_first"}
                        }))
                    },
                ),
            )
            .route(
                "/v1/outcome",
                post(
                    |State(state): State<TestWebhookState>, Json(body): Json<Value>| async move {
                        state.outcomes.lock().unwrap().push(body);
                        StatusCode::NO_CONTENT
                    },
                ),
            )
            .with_state(state);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(listener, app).await });

        let selector = HttpModelSelector::new(HttpSelectorConfig {
            url: format!("http://{addr}/v1/select").parse().unwrap(),
            outcome_url: Some(format!("http://{addr}/v1/outcome").parse().unwrap()),
            virtual_models: vec!["auto".to_owned()],
            handle_all: false,
            include_body: true,
            include_catalog: true,
            forward_headers: vec![],
            static_headers: BTreeMap::new(),
        })
        .unwrap();

        let mut headers = HeaderMap::new();
        headers.insert(
            HeaderName::from_static("authorization"),
            HeaderValue::from_static("Bearer top-secret"),
        );
        headers.insert(
            HeaderName::from_static("x-dynamo-session-id"),
            HeaderValue::from_static("sess-99"),
        );
        let raw_body = br#"{"model":"auto","messages":[{"role":"user","content":"hello"}]}"#;
        let catalog = StaticCatalogView::new(["Qwen/Qwen3.5-27B", "Qwen/Qwen3.5-397B-A17B"]);
        let request = ModelSelectionRequest::new("auto", "/v1/chat/completions", &headers)
            .with_session(Some(SessionInfo::new("sess-99")))
            .with_raw_body(Some(raw_body));

        let decision = selector.select(&request, &catalog).await.unwrap();
        assert_eq!(decision.selected_model, "Qwen/Qwen3.5-397B-A17B");
        assert_eq!(decision.decision_id.as_deref(), Some("dec-42"));
        assert_eq!(decision.response_headers.len(), 1);

        let sent = captured.lock().unwrap().pop().unwrap();
        assert_eq!(sent["requested_model"], "auto");
        assert_eq!(sent["endpoint"], "chat_completions");
        assert_eq!(sent["session"]["session_id"], "sess-99");
        assert!(sent["headers"].get("authorization").is_none());
        assert_eq!(sent["headers"]["x-dynamo-session-id"], "sess-99");
        assert_eq!(sent["body"]["messages"][0]["content"], "hello");
        assert_eq!(sent["candidates"].as_array().unwrap().len(), 2);

        selector
            .on_outcome(
                ModelSelectionOutcome::new(
                    "auto",
                    "Qwen/Qwen3.5-397B-A17B",
                    std::time::Duration::from_millis(120),
                )
                .with_decision_id(decision.decision_id)
                .with_status(Some(200)),
            )
            .await;

        let reported = outcomes.lock().unwrap().pop().unwrap();
        assert_eq!(reported["selected_model"], "Qwen/Qwen3.5-397B-A17B");
        assert_eq!(reported["decision_id"], "dec-42");
        assert_eq!(reported["status"], 200);

        server.abort();
    }
}
