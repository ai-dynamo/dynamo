// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Core trait and data types for pluggable pre-routing model selection.

use std::ops::{BitOr, BitOrAssign};
use std::time::Duration;

use async_trait::async_trait;
use http::{HeaderMap, HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Bitflags declaring which inputs a [`ModelSelector`] reads, so frontends can
/// skip unnecessary work (such as body forwarding or catalog assembly) when a
/// selector does not need them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SelectorInputs(u8);

impl SelectorInputs {
    pub const NONE: Self = Self(0);
    pub const HEADERS: Self = Self(1 << 0);
    pub const BODY: Self = Self(1 << 1);
    pub const CATALOG: Self = Self(1 << 2);
    pub const OUTCOME: Self = Self(1 << 3);

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl BitOr for SelectorInputs {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for SelectorInputs {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// A virtual model ID advertised on `/v1/models` (for example `"auto"`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtualModel {
    pub id: String,
    #[serde(default = "default_owned_by")]
    pub owned_by: String,
}

fn default_owned_by() -> String {
    "nvidia".to_owned()
}

impl VirtualModel {
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            owned_by: default_owned_by(),
        }
    }

    pub fn with_owned_by(mut self, owned_by: impl Into<String>) -> Self {
        self.owned_by = owned_by.into();
        self
    }
}

/// The logical inference endpoint receiving the request.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelEndpoint {
    ChatCompletions,
    Responses,
    AnthropicMessages,
    Completions,
    Embeddings,
    Other(String),
}

impl ModelEndpoint {
    /// Classify an HTTP request path such as `/v1/chat/completions`.
    pub fn from_path(path: &str) -> Self {
        let trimmed = path.trim_end_matches('/');
        if trimmed.ends_with("/chat/completions") {
            Self::ChatCompletions
        } else if trimmed.ends_with("/responses") {
            Self::Responses
        } else if trimmed.ends_with("/messages") {
            Self::AnthropicMessages
        } else if trimmed.ends_with("/completions") {
            Self::Completions
        } else if trimmed.ends_with("/embeddings") {
            Self::Embeddings
        } else {
            Self::Other(path.to_owned())
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::ChatCompletions => "chat_completions",
            Self::Responses => "responses",
            Self::AnthropicMessages => "anthropic_messages",
            Self::Completions => "completions",
            Self::Embeddings => "embeddings",
            Self::Other(path) => path.as_str(),
        }
    }
}

/// Session identity extracted from request headers (for example
/// `x-dynamo-session-id` or coding-agent session headers).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct SessionInfo<'a> {
    pub session_id: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_session_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_final: Option<bool>,
}

impl<'a> SessionInfo<'a> {
    pub fn new(session_id: &'a str) -> Self {
        Self {
            session_id,
            parent_session_id: None,
            session_final: None,
        }
    }
}

/// Request facts presented to a [`ModelSelector`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ModelSelectionRequest<'a> {
    pub requested_model: &'a str,
    pub endpoint: ModelEndpoint,
    pub path: &'a str,
    pub headers: &'a HeaderMap,
    /// Opaque identifier for the caller's credential, never the raw credential.
    pub tenant: &'a str,
    pub session: Option<SessionInfo<'a>>,
    pub raw_body: Option<&'a [u8]>,
}

impl<'a> ModelSelectionRequest<'a> {
    pub fn new(requested_model: &'a str, path: &'a str, headers: &'a HeaderMap) -> Self {
        Self {
            requested_model,
            endpoint: ModelEndpoint::from_path(path),
            path,
            headers,
            tenant: "anonymous",
            session: None,
            raw_body: None,
        }
    }

    pub fn with_endpoint(mut self, endpoint: ModelEndpoint) -> Self {
        self.endpoint = endpoint;
        self
    }

    pub fn with_tenant(mut self, tenant: &'a str) -> Self {
        self.tenant = tenant;
        self
    }

    pub fn with_session(mut self, session: Option<SessionInfo<'a>>) -> Self {
        self.session = session;
        self
    }

    pub fn with_raw_body(mut self, raw_body: Option<&'a [u8]>) -> Self {
        self.raw_body = raw_body;
        self
    }
}

/// Summary of one concrete model currently known to the hosting frontend.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[non_exhaustive]
pub struct ModelCandidate<'a> {
    pub model: &'a str,
    pub available: bool,
    /// Aggregate occupancy in `[0.0, 1.0+]` when the host tracks load.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load: Option<f64>,
}

impl<'a> ModelCandidate<'a> {
    pub fn new(model: &'a str, available: bool) -> Self {
        Self {
            model,
            available,
            load: None,
        }
    }

    pub fn with_load(mut self, load: Option<f64>) -> Self {
        self.load = load;
        self
    }
}

/// Read-only view of the concrete models served by the hosting frontend.
///
/// Global Frontend implements this over `PoolSnapshot` (and optional
/// `PoolSignals`); Dynamo Frontend implements it over `ModelManager`.
pub trait ModelCatalogView: Send + Sync {
    fn candidates(&self) -> Vec<ModelCandidate<'_>>;

    fn has_model(&self, model: &str) -> bool {
        self.candidates()
            .iter()
            .any(|candidate| candidate.available && candidate.model == model)
    }
}

/// A simple catalog view backed by an in-memory list of model names, useful
/// for unit tests and static configurations.
#[derive(Clone, Debug, Default)]
pub struct StaticCatalogView {
    models: Vec<String>,
}

impl StaticCatalogView {
    pub fn new(models: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            models: models.into_iter().map(Into::into).collect(),
        }
    }
}

impl ModelCatalogView for StaticCatalogView {
    fn candidates(&self) -> Vec<ModelCandidate<'_>> {
        self.models
            .iter()
            .map(|model| ModelCandidate::new(model.as_str(), true))
            .collect()
    }

    fn has_model(&self, model: &str) -> bool {
        self.models.iter().any(|known| known == model)
    }
}

/// The model chosen for a request, along with optional response metadata.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ModelSelectionDecision {
    pub selected_model: String,
    pub response_headers: Vec<(HeaderName, HeaderValue)>,
    pub decision_id: Option<String>,
    pub metadata: Option<Value>,
}

impl ModelSelectionDecision {
    pub fn new(selected_model: impl Into<String>) -> Self {
        Self {
            selected_model: selected_model.into(),
            response_headers: Vec::new(),
            decision_id: None,
            metadata: None,
        }
    }

    pub fn with_response_header(mut self, name: HeaderName, value: HeaderValue) -> Self {
        self.response_headers.push((name, value));
        self
    }

    pub fn with_decision_id(mut self, decision_id: impl Into<String>) -> Self {
        self.decision_id = Some(decision_id.into());
        self
    }

    pub fn with_metadata(mut self, metadata: Value) -> Self {
        self.metadata = Some(metadata);
        self
    }
}

/// Post-response summary delivered to [`ModelSelector::on_outcome`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ModelSelectionOutcome {
    pub requested_model: String,
    pub selected_model: String,
    pub decision_id: Option<String>,
    pub status: Option<u16>,
    pub duration: Duration,
    pub cancelled: bool,
}

impl ModelSelectionOutcome {
    pub fn new(
        requested_model: impl Into<String>,
        selected_model: impl Into<String>,
        duration: Duration,
    ) -> Self {
        Self {
            requested_model: requested_model.into(),
            selected_model: selected_model.into(),
            decision_id: None,
            status: None,
            duration,
            cancelled: false,
        }
    }

    pub fn with_decision_id(mut self, decision_id: Option<String>) -> Self {
        self.decision_id = decision_id;
        self
    }

    pub fn with_status(mut self, status: Option<u16>) -> Self {
        self.status = status;
        self
    }

    pub fn with_cancelled(mut self, cancelled: bool) -> Self {
        self.cancelled = cancelled;
        self
    }
}

/// Errors returned by a [`ModelSelector`].
#[derive(Debug, thiserror::Error)]
pub enum ModelSelectionError {
    #[error("model selector unavailable: {0}")]
    Unavailable(String),
    #[error("model selector timed out after {0:?}")]
    Timeout(Duration),
    #[error("model selector circuit breaker is open")]
    CircuitOpen,
    #[error("request body size {size} bytes exceeds model selector limit of {limit} bytes")]
    BodyTooLarge { size: usize, limit: usize },
    #[error("missing required input for model selection: {0}")]
    MissingInput(String),
    #[error("invalid response from model selector: {0}")]
    InvalidResponse(String),
    #[error("model selector rejected request (status {status}): {message}")]
    Rejected { status: u16, message: String },
    #[error("model selector failed: {0}")]
    Internal(String),
}

impl ModelSelectionError {
    /// Coarse error label suitable for bounded Prometheus metrics.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Unavailable(_) => "unavailable",
            Self::Timeout(_) => "timeout",
            Self::CircuitOpen => "breaker_open",
            Self::BodyTooLarge { .. } => "body_too_large",
            Self::MissingInput(_) => "missing_input",
            Self::InvalidResponse(_) => "invalid_response",
            Self::Rejected { .. } => "rejected",
            Self::Internal(_) => "internal",
        }
    }

    /// Whether this error indicates backend/transport trouble that should trip
    /// a circuit breaker (as opposed to a client-driven rejection, missing
    /// request input, or oversize request).
    pub fn counts_toward_breaker(&self) -> bool {
        matches!(
            self,
            Self::Unavailable(_) | Self::Timeout(_) | Self::InvalidResponse(_) | Self::Internal(_)
        )
    }
}

/// Unified pre-routing model selection interface.
///
/// Implementations may run in-process (embedded policies or Switchyard), call
/// an external HTTP service, speak Envoy `ext_proc` gRPC (such as
/// `switchyard-preproc`), or read a trusted header stamped by an upstream
/// gateway. Frontends depend only on this trait.
#[async_trait]
pub trait ModelSelector: Send + Sync {
    /// Human-readable selector name for logs and diagnostics.
    fn name(&self) -> &str;

    /// Virtual model IDs (e.g. `"auto"`) to include in `/v1/models`.
    fn virtual_models(&self) -> &[VirtualModel] {
        &[]
    }

    /// Fast-path filter: return `false` to pass the request through without
    /// invoking [`Self::select`] or rewriting the request body.
    fn handles_model(&self, requested_model: &str) -> bool;

    /// Declare which inputs [`Self::select`] / [`Self::on_outcome`] consume.
    fn required_inputs(&self) -> SelectorInputs {
        SelectorInputs::HEADERS | SelectorInputs::BODY
    }

    /// Select the concrete target model for `request`.
    async fn select(
        &self,
        request: &ModelSelectionRequest<'_>,
        catalog: &dyn ModelCatalogView,
    ) -> Result<ModelSelectionDecision, ModelSelectionError>;

    /// Optional post-response feedback hook for adaptive or stateful selectors.
    async fn on_outcome(&self, _outcome: ModelSelectionOutcome) {}
}
