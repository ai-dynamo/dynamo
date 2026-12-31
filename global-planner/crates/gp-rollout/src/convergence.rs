// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Multi-replica policy convergence verifier.
//!
//! Queries GDS `GET /routers` (strictly requiring `complete == true`),
//! optionally nudges each active Global Router replica via
//! `POST <replica.url>/admin/policy-refresh`, and polls
//! `GET <replica.url>/admin/policy-status` until 100% of active replicas have
//! applied the target [`PolicyVersion`] and matching digest.

use std::time::Duration;

use dynamo_global_common::{PolicyVersion, ReplicaPolicyStatus, RouterReplica, RouterReplicaId};
use dynamo_global_discovery_client::GlobalDiscoveryClient;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use tokio::task::JoinSet;
use tokio::time::Instant;
use url::Url;

use crate::error::RolloutError;

/// Configuration for [`ConvergenceVerifier`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ConvergenceConfig {
    /// Maximum wall-clock duration to wait for 100% replica convergence.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Interval between polling rounds across GDS and router replicas.
    #[serde(default = "default_poll_interval_ms")]
    pub poll_interval_ms: u64,
    /// Per-HTTP-request timeout for replica admin probes.
    #[serde(default = "default_request_timeout_ms")]
    pub request_timeout_ms: u64,
    /// Whether to POST `/admin/policy-refresh` to non-converged replicas to
    /// accelerate reload instead of waiting for background polling.
    #[serde(default = "default_true")]
    pub nudge_refresh: bool,
    /// Minimum number of active replicas required in GDS before declaring
    /// convergence (defaults to `1` to avoid false convergence on an empty
    /// cluster; set to `0` explicitly for GDS-only dry runs).
    #[serde(default = "default_min_replicas")]
    pub min_replicas: usize,
    /// Whether every replica's `policy_digest` must match the committed digest
    /// when `expected_digest` is provided.
    #[serde(default = "default_true")]
    pub require_digest_match: bool,
}

fn default_timeout_ms() -> u64 {
    30_000
}

fn default_poll_interval_ms() -> u64 {
    250
}

fn default_request_timeout_ms() -> u64 {
    5_000
}

fn default_min_replicas() -> usize {
    1
}

fn default_true() -> bool {
    true
}

impl Default for ConvergenceConfig {
    fn default() -> Self {
        Self {
            timeout_ms: default_timeout_ms(),
            poll_interval_ms: default_poll_interval_ms(),
            request_timeout_ms: default_request_timeout_ms(),
            nudge_refresh: true,
            min_replicas: default_min_replicas(),
            require_digest_match: true,
        }
    }
}

impl ConvergenceConfig {
    pub fn validate(&self) -> Result<(), RolloutError> {
        if self.timeout_ms == 0 {
            return Err(RolloutError::InvalidConfig {
                reason: "convergence.timeout_ms must be > 0".to_string(),
            });
        }
        if self.poll_interval_ms == 0 {
            return Err(RolloutError::InvalidConfig {
                reason: "convergence.poll_interval_ms must be > 0".to_string(),
            });
        }
        if self.request_timeout_ms == 0 {
            return Err(RolloutError::InvalidConfig {
                reason: "convergence.request_timeout_ms must be > 0".to_string(),
            });
        }
        Ok(())
    }
}

/// Convergence status of one Global Router replica observed during verification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ReplicaConvergenceEntry {
    pub replica: RouterReplicaId,
    pub url: String,
    pub converged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<ReplicaPolicyStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Structured convergence report across all active Global Router replicas.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ConvergenceReport {
    pub target_version: PolicyVersion,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_digest: Option<String>,
    /// Reflects `RoutersResponse::complete` from GDS `GET /routers`.
    pub gds_list_complete: bool,
    pub total_replicas: usize,
    pub converged_replicas: usize,
    pub converged: bool,
    pub attempts: u32,
    pub elapsed_ms: u64,
    pub replicas: Vec<ReplicaConvergenceEntry>,
}

/// Verifies that 100% of active Global Router replicas registered in GDS have
/// applied a target routing-policy version and digest.
#[derive(Clone, Debug)]
pub struct ConvergenceVerifier {
    gds: GlobalDiscoveryClient,
    http: reqwest::Client,
    config: ConvergenceConfig,
}

impl ConvergenceVerifier {
    /// Creates a new verifier using `gds` for replica discovery and an HTTP
    /// client configured with `config.request_timeout_ms`.
    pub fn new(
        gds: GlobalDiscoveryClient,
        config: ConvergenceConfig,
    ) -> Result<Self, RolloutError> {
        config.validate()?;
        let http = reqwest::Client::builder()
            .timeout(Duration::from_millis(config.request_timeout_ms))
            .build()?;
        Ok(Self { gds, http, config })
    }

    pub fn config(&self) -> &ConvergenceConfig {
        &self.config
    }

    /// Polls GDS `GET /routers` and every active replica's admin endpoints
    /// until 100% of active replicas satisfy `status.is_converged(target_version)`
    /// (and matching `expected_digest` when `require_digest_match` is enabled).
    ///
    /// Strictly refuses to declare convergence whenever GDS reports
    /// `RoutersResponse::complete == false`.
    pub async fn verify(
        &self,
        target_version: PolicyVersion,
        expected_digest: Option<&str>,
    ) -> Result<ConvergenceReport, RolloutError> {
        let start = Instant::now();
        let timeout = Duration::from_millis(self.config.timeout_ms);
        let poll_interval = Duration::from_millis(self.config.poll_interval_ms);
        let deadline = start + timeout;

        let mut attempts: u32 = 0;
        let mut last_incomplete;
        let mut last_replica_count: usize = 0;
        let mut last_report: Option<ConvergenceReport> = None;

        loop {
            attempts = attempts.saturating_add(1);
            let listing = self.gds.router_listing().await?;

            if !listing.complete {
                last_incomplete = true;
                tracing::warn!(
                    attempt = attempts,
                    target_version = %target_version,
                    replicas_seen = listing.routers.len(),
                    "GDS GET /routers returned complete=false; retrying before checking convergence"
                );
            } else {
                last_incomplete = false;
                last_replica_count = listing.routers.len();

                if listing.routers.len() < self.config.min_replicas {
                    tracing::debug!(
                        attempt = attempts,
                        found = listing.routers.len(),
                        required = self.config.min_replicas,
                        "waiting for minimum active router replicas to register in GDS"
                    );
                } else {
                    let entries = self
                        .probe_replicas(&listing.routers, target_version, expected_digest)
                        .await;
                    let total_replicas = entries.len();
                    let converged_replicas = entries.iter().filter(|e| e.converged).count();
                    let all_converged = converged_replicas == total_replicas;
                    let report = ConvergenceReport {
                        target_version,
                        expected_digest: expected_digest.map(ToOwned::to_owned),
                        gds_list_complete: true,
                        total_replicas,
                        converged_replicas,
                        converged: all_converged,
                        attempts,
                        elapsed_ms: start.elapsed().as_millis() as u64,
                        replicas: entries,
                    };

                    if all_converged {
                        tracing::info!(
                            target_version = %target_version,
                            replicas = total_replicas,
                            attempts,
                            elapsed_ms = report.elapsed_ms,
                            "100% of active router replicas converged"
                        );
                        return Ok(report);
                    }
                    last_report = Some(report);
                }
            }

            let now = Instant::now();
            if now >= deadline {
                let elapsed_ms = start.elapsed().as_millis() as u64;
                if last_incomplete {
                    return Err(RolloutError::IncompleteReplicaList {
                        attempts,
                        elapsed_ms,
                    });
                }
                if let Some(mut report) = last_report {
                    report.elapsed_ms = elapsed_ms;
                    return Err(RolloutError::ConvergenceTimeout {
                        target_version,
                        converged: report.converged_replicas,
                        total: report.total_replicas,
                        report: Box::new(report),
                    });
                }
                return Err(RolloutError::InsufficientReplicas {
                    found: last_replica_count,
                    required: self.config.min_replicas,
                    attempts,
                    elapsed_ms,
                });
            }

            let remaining = deadline.saturating_duration_since(now);
            tokio::time::sleep(poll_interval.min(remaining)).await;
        }
    }

    async fn probe_replicas(
        &self,
        replicas: &[RouterReplica],
        target_version: PolicyVersion,
        expected_digest: Option<&str>,
    ) -> Vec<ReplicaConvergenceEntry> {
        let mut set = JoinSet::new();
        for replica in replicas {
            let http = self.http.clone();
            let replica = replica.clone();
            let nudge = self.config.nudge_refresh;
            let require_digest = self.config.require_digest_match;
            let expected_digest = expected_digest.map(ToOwned::to_owned);
            set.spawn(async move {
                probe_one_replica(
                    &http,
                    &replica,
                    target_version,
                    expected_digest.as_deref(),
                    nudge,
                    require_digest,
                )
                .await
            });
        }

        let mut results = Vec::with_capacity(replicas.len());
        while let Some(joined) = set.join_next().await {
            if let Ok(entry) = joined {
                results.push(entry);
            }
        }
        results.sort_by(|a, b| a.replica.0.cmp(&b.replica.0));
        results
    }
}

async fn probe_one_replica(
    http: &reqwest::Client,
    replica: &RouterReplica,
    target_version: PolicyVersion,
    expected_digest: Option<&str>,
    nudge_refresh: bool,
    require_digest_match: bool,
) -> ReplicaConvergenceEntry {
    let base_url = replica.url.to_string();

    if nudge_refresh {
        match admin_endpoint(&replica.url, &["admin", "policy-refresh"]) {
            Ok(refresh_url) => {
                if let Err(err) = http.post(refresh_url).send().await {
                    tracing::debug!(
                        replica = %replica.replica.0,
                        error = %err,
                        "best-effort POST /admin/policy-refresh failed"
                    );
                }
            }
            Err(err) => {
                return ReplicaConvergenceEntry {
                    replica: replica.replica.clone(),
                    url: base_url,
                    converged: false,
                    status: None,
                    error: Some(err.to_string()),
                };
            }
        }
    }

    let status_url = match admin_endpoint(&replica.url, &["admin", "policy-status"]) {
        Ok(url) => url,
        Err(err) => {
            return ReplicaConvergenceEntry {
                replica: replica.replica.clone(),
                url: base_url,
                converged: false,
                status: None,
                error: Some(err.to_string()),
            };
        }
    };

    let response = match http.get(status_url).send().await {
        Ok(resp) => resp,
        Err(err) => {
            return ReplicaConvergenceEntry {
                replica: replica.replica.clone(),
                url: base_url,
                converged: false,
                status: None,
                error: Some(format!("GET /admin/policy-status failed: {err}")),
            };
        }
    };

    let http_status = response.status();
    if !http_status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return ReplicaConvergenceEntry {
            replica: replica.replica.clone(),
            url: base_url,
            converged: false,
            status: None,
            error: Some(format!(
                "GET /admin/policy-status returned HTTP {http_status}: {body}"
            )),
        };
    }

    let status: ReplicaPolicyStatus = match response.json().await {
        Ok(parsed) => parsed,
        Err(err) => {
            return ReplicaConvergenceEntry {
                replica: replica.replica.clone(),
                url: base_url,
                converged: false,
                status: None,
                error: Some(format!("invalid ReplicaPolicyStatus JSON: {err}")),
            };
        }
    };

    let version_ok = status.is_converged(target_version);
    let digest_ok = !require_digest_match
        || expected_digest.is_none()
        || status.policy_digest.as_deref() == expected_digest;
    let converged = version_ok && digest_ok;
    let error = if converged {
        None
    } else if let Some(last_err) = &status.last_error {
        Some(format!("replica reported policy error: {last_err}"))
    } else if !version_ok {
        Some(format!(
            "replica at version {:?}, waiting for {}",
            status.policy_version, target_version
        ))
    } else {
        Some(format!(
            "replica digest {:?} did not match expected {:?}",
            status.policy_digest, expected_digest
        ))
    };

    ReplicaConvergenceEntry {
        replica: replica.replica.clone(),
        url: base_url,
        converged,
        status: Some(status),
        error,
    }
}

/// Appends path segments cleanly onto a replica base URL without clobbering
/// any existing path prefix.
pub(crate) fn admin_endpoint(base: &Url, segments: &[&str]) -> Result<Url, RolloutError> {
    let mut url = base.clone();
    {
        let mut path_segments =
            url.path_segments_mut()
                .map_err(|()| RolloutError::InvalidReplicaUrl {
                    url: base.to_string(),
                    reason: "URL cannot be a base".to_string(),
                })?;
        path_segments.pop_if_empty();
        for segment in segments {
            path_segments.push(segment);
        }
    }
    url.set_query(None);
    url.set_fragment(None);
    Ok(url)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admin_endpoint_preserves_prefix_and_appends_segments() {
        let root = Url::parse("http://127.0.0.1:8080").unwrap();
        assert_eq!(
            admin_endpoint(&root, &["admin", "policy-status"])
                .unwrap()
                .as_str(),
            "http://127.0.0.1:8080/admin/policy-status"
        );

        let prefixed = Url::parse("https://router-a.example.com/v1/").unwrap();
        assert_eq!(
            admin_endpoint(&prefixed, &["admin", "policy-refresh"])
                .unwrap()
                .as_str(),
            "https://router-a.example.com/v1/admin/policy-refresh"
        );
    }
}
