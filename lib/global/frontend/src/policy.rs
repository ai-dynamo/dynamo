// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live routing-policy management for a Global Frontend replica:
//! - Watches GDS `GET /routing-policy` via [`RoutingPolicyCache`] and loads
//!   the active policy on startup.
//! - Atomically swaps the active [`RoutingPolicyDocument`] via
//!   `tokio::sync::watch` so in-flight selections observe a consistent snapshot.
//! - Tracks per-replica [`ReplicaPolicyStatus`] for `GET /admin/policy-status`
//!   and `POST /admin/policy-refresh`, and updates the Prometheus
//!   `dynamo_global_frontend_policy_version` gauge.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::http::HeaderMap;
use dynamo_global_common::{
    ArrivalContext, ParamValue, PolicyVersion, ReplicaPolicyStatus, RouterReplicaId,
    RoutingPolicyDocument, RoutingPolicyResponse,
};
use dynamo_global_discovery_client::{GlobalDiscoveryClient, RoutingPolicyCache};
use dynamo_runtime::metrics::prometheus_names::clamp_u64_to_i64;
use parking_lot::RwLock;
use prometheus::IntGauge;
use serde::Deserialize;
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;
use tokio_util::task::AbortOnDropHandle;

/// Arrival-time fields opportunistically parsed from an incoming OpenAI JSON
/// request body. All fields are optional so non-standard or invalid values on
/// non-`model` fields never cause the Global Frontend to reject a request.
#[derive(Debug, Default, Deserialize)]
struct RequestArrivalHints {
    #[serde(default)]
    max_tokens: Option<serde_json::Value>,
    #[serde(default)]
    max_completion_tokens: Option<serde_json::Value>,
    #[serde(default)]
    stream: Option<serde_json::Value>,
    #[serde(default)]
    reasoning_effort: Option<serde_json::Value>,
    #[serde(default)]
    service_tier: Option<serde_json::Value>,
    #[serde(default)]
    temperature: Option<serde_json::Value>,
}

/// Builds an arrival-time-only [`ArrivalContext`] from the validated `model`,
/// request headers, and best-effort JSON body hints. Post-generation
/// attributes are never populated.
pub(crate) fn extract_arrival_context(
    model: &str,
    body: &[u8],
    headers: &HeaderMap,
    fallback_org: Option<&str>,
    has_session: bool,
) -> ArrivalContext {
    let hints: RequestArrivalHints = serde_json::from_slice(body).unwrap_or_default();
    let header_str = |name: &str| {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(ToOwned::to_owned)
    };

    let org_id = header_str("x-dynamo-org-id").or_else(|| fallback_org.map(ToOwned::to_owned));
    let app_id = header_str("x-dynamo-app-id");
    let region = header_str("x-dynamo-region");
    let sla_tier = header_str("x-dynamo-sla-tier");
    let input_tokens = header_str("x-dynamo-input-tokens").and_then(|s| s.parse::<u64>().ok());
    let prefix_reuse = header_str("x-dynamo-prefix-reuse")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && (0.0..=1.0).contains(v));

    let mut request_params = BTreeMap::new();
    if let Some(effort) = hints.reasoning_effort.as_ref().and_then(|v| v.as_str()) {
        request_params.insert(
            "reasoning_effort".to_owned(),
            ParamValue::String(effort.to_owned()),
        );
    }
    if let Some(tier) = hints.service_tier.as_ref().and_then(|v| v.as_str()) {
        request_params.insert(
            "service_tier".to_owned(),
            ParamValue::String(tier.to_owned()),
        );
    }
    if let Some(temp) = hints.temperature.as_ref().and_then(|v| v.as_f64())
        && temp.is_finite()
    {
        request_params.insert("temperature".to_owned(), ParamValue::Float(temp));
    }

    let max_tokens = hints
        .max_completion_tokens
        .as_ref()
        .and_then(|v| v.as_u64())
        .or_else(|| hints.max_tokens.as_ref().and_then(|v| v.as_u64()));
    let stream = hints.stream.as_ref().and_then(|v| v.as_bool());

    ArrivalContext {
        model: Some(model.to_owned()),
        org_id,
        app_id,
        region,
        sla_tier,
        input_tokens,
        max_tokens,
        stream,
        has_session,
        prefix_reuse,
        request_params,
    }
}

/// Manages the live routing policy for one Global Frontend replica.
pub struct PolicyController {
    cache: Option<Arc<RoutingPolicyCache>>,
    active_tx: Arc<watch::Sender<Option<Arc<RoutingPolicyDocument>>>>,
    active_rx: watch::Receiver<Option<Arc<RoutingPolicyDocument>>>,
    status: Arc<RwLock<ReplicaPolicyStatus>>,
    version_gauge: Option<IntGauge>,
    _watcher: Option<AbortOnDropHandle<()>>,
}

impl PolicyController {
    /// Creates a GDS-backed controller that polls `GET /routing-policy` every
    /// `interval` and applies updates atomically.
    ///
    /// Call [`PolicyController::load_initial`] during startup so newly started
    /// replicas load the current policy before taking traffic.
    pub fn from_gds(
        replica: RouterReplicaId,
        client: GlobalDiscoveryClient,
        interval: Duration,
        version_gauge: Option<IntGauge>,
        cancel: CancellationToken,
    ) -> Self {
        let cache = Arc::new(RoutingPolicyCache::spawn(client, interval, cancel.clone()));
        let (active_tx, active_rx) = watch::channel(None);
        let active_tx = Arc::new(active_tx);
        let status = Arc::new(RwLock::new(ReplicaPolicyStatus {
            replica,
            policy_version: Some(PolicyVersion::INITIAL),
            policy_digest: None,
            applied_at_ms: None,
            last_error: None,
        }));

        let watcher = {
            let mut rx = cache.subscribe();
            let active_tx = Arc::clone(&active_tx);
            let status = Arc::clone(&status);
            let gauge = version_gauge.clone();
            let task = tokio::spawn(async move {
                loop {
                    tokio::select! {
                        _ = cancel.cancelled() => break,
                        changed = rx.changed() => {
                            if changed.is_err() {
                                break;
                            }
                            let response = rx.borrow_and_update().clone();
                            apply_policy_response(&response, &active_tx, &status, gauge.as_ref());
                        }
                    }
                }
            });
            AbortOnDropHandle::new(task)
        };

        Self {
            cache: Some(cache),
            active_tx,
            active_rx,
            status,
            version_gauge,
            _watcher: Some(watcher),
        }
    }

    /// Creates a local controller without a GDS background watcher (for tests
    /// or static deployments).
    pub fn local(replica: RouterReplicaId, version_gauge: Option<IntGauge>) -> Self {
        let (active_tx, active_rx) = watch::channel(None);
        let status = Arc::new(RwLock::new(ReplicaPolicyStatus {
            replica,
            policy_version: Some(PolicyVersion::INITIAL),
            policy_digest: None,
            applied_at_ms: None,
            last_error: None,
        }));
        Self {
            cache: None,
            active_tx: Arc::new(active_tx),
            active_rx,
            status,
            version_gauge,
            _watcher: None,
        }
    }

    /// Whether this controller is wired to a live GDS `RoutingPolicyCache`.
    pub fn has_gds_source(&self) -> bool {
        self.cache.is_some()
    }

    /// Performs an initial synchronous fetch from GDS on replica startup.
    /// Logs a warning and keeps version `0` if GDS is temporarily unreachable.
    pub async fn load_initial(&self) -> ReplicaPolicyStatus {
        match self.refresh_now().await {
            Ok(status) => status,
            Err(status) => {
                tracing::warn!(
                    error = ?status.last_error,
                    "initial routing policy load from GDS failed; continuing with fallback"
                );
                status
            }
        }
    }

    /// Returns a `watch::Receiver` holding the atomically-swapped active
    /// [`RoutingPolicyDocument`].
    pub fn subscribe_document(&self) -> watch::Receiver<Option<Arc<RoutingPolicyDocument>>> {
        self.active_rx.clone()
    }

    /// Returns this replica's current [`ReplicaPolicyStatus`].
    pub fn status(&self) -> ReplicaPolicyStatus {
        self.status.read().clone()
    }

    /// Applies `response` atomically, validating its document before swapping.
    pub fn apply_response(&self, response: &RoutingPolicyResponse) -> ReplicaPolicyStatus {
        apply_policy_response(
            response,
            &self.active_tx,
            &self.status,
            self.version_gauge.as_ref(),
        )
    }

    /// Triggers an immediate reload from GDS `GET /routing-policy` and applies
    /// the returned policy atomically.
    pub async fn refresh_now(&self) -> Result<ReplicaPolicyStatus, ReplicaPolicyStatus> {
        let Some(cache) = &self.cache else {
            return Ok(self.status());
        };
        match cache.refresh_now().await {
            Ok(response) => {
                let status = apply_policy_response(
                    &response,
                    &self.active_tx,
                    &self.status,
                    self.version_gauge.as_ref(),
                );
                if status.last_error.is_some() {
                    Err(status)
                } else {
                    Ok(status)
                }
            }
            Err(error) => {
                let mut guard = self.status.write();
                guard.last_error = Some(error);
                Err(guard.clone())
            }
        }
    }
}

fn apply_policy_response(
    response: &RoutingPolicyResponse,
    active_tx: &watch::Sender<Option<Arc<RoutingPolicyDocument>>>,
    status: &RwLock<ReplicaPolicyStatus>,
    gauge: Option<&IntGauge>,
) -> ReplicaPolicyStatus {
    let now = now_ms();
    match &response.document {
        None => {
            let _ = active_tx.send(None);
            if let Some(g) = gauge {
                g.set(clamp_u64_to_i64(response.version.as_u64()));
            }
            let mut guard = status.write();
            guard.policy_version = Some(response.version);
            guard.policy_digest = response.digest.clone();
            guard.applied_at_ms = Some(now);
            guard.last_error = None;
            guard.clone()
        }
        Some(doc) => match doc.validate() {
            Ok(()) => {
                let digest = response.digest.clone().unwrap_or_else(|| doc.digest());
                let _ = active_tx.send(Some(Arc::new(doc.clone())));
                if let Some(g) = gauge {
                    g.set(clamp_u64_to_i64(response.version.as_u64()));
                }
                let mut guard = status.write();
                guard.policy_version = Some(response.version);
                guard.policy_digest = Some(digest);
                guard.applied_at_ms = Some(now);
                guard.last_error = None;
                guard.clone()
            }
            Err(err) => {
                // Keep the previously active valid document untouched on error.
                tracing::warn!(
                    version = response.version.as_u64(),
                    %err,
                    "ignoring invalid routing policy from GDS"
                );
                let mut guard = status.write();
                guard.last_error = Some(err.to_string());
                guard.clone()
            }
        },
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}
