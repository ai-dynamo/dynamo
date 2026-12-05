// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live GDS CAS routing-policy rollout and zero-disruption rolling DGD
//! replacement orchestrator.

use std::time::{Duration, Instant};

use dynamo_global_common::{
    PolicyVersion, PoolKey, PutRoutingPolicyRequest, RolloutId, RolloutPhase,
    RoutingPolicyDocument, RoutingPolicyResponse, VirtualPoolBinding, VirtualPoolId,
};
use dynamo_global_discovery_client::{DiscoveryClientError, GlobalDiscoveryClient};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::convergence::{ConvergenceConfig, ConvergenceReport, ConvergenceVerifier};
use crate::driver::{DeploymentDriver, DgdDeploymentSpec};
use crate::error::RolloutError;
use crate::health::{CanaryHealthDecision, CanaryHealthGate, CanaryStepContext};

/// Optimistic CAS retry policy when committing policy updates to GDS.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum CasRetryPolicy {
    /// Fail immediately with [`RolloutError::CasConflict`] on HTTP 409.
    FailFast,
    /// Re-read the latest policy from GDS, re-apply the mutation, and retry up
    /// to `max_retries` times.
    Retry {
        max_retries: u32,
        #[serde(default = "default_cas_backoff_ms")]
        backoff_ms: u64,
    },
}

fn default_cas_backoff_ms() -> u64 {
    100
}

impl Default for CasRetryPolicy {
    fn default() -> Self {
        Self::Retry {
            max_retries: 3,
            backoff_ms: default_cas_backoff_ms(),
        }
    }
}

/// Configuration for [`RolloutOrchestrator`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RolloutConfig {
    /// Ordered canary traffic weights (`0.0 < w < 1.0`, strictly increasing)
    /// stepped through prior to cutover.
    #[serde(default = "default_canary_weights")]
    pub canary_weights: Vec<f64>,
    /// Timeout waiting for a newly deployed replacement DGD to report ready.
    #[serde(default = "default_wait_ready_timeout_ms")]
    pub wait_ready_timeout_ms: u64,
    /// Timeout waiting for active sticky sessions to drain to `0`.
    #[serde(default = "default_drain_timeout_ms")]
    pub drain_timeout_ms: u64,
    /// Polling interval for `DeploymentDriver::active_session_count` during drain.
    #[serde(default = "default_drain_poll_interval_ms")]
    pub drain_poll_interval_ms: u64,
    /// Optional observation bake window after each canary step converges and
    /// before evaluating [`CanaryHealthGate`].
    #[serde(default)]
    pub canary_bake_ms: u64,
    /// Optimistic CAS conflict handling strategy for GDS `PUT /routing-policy`.
    #[serde(default)]
    pub cas_retry: CasRetryPolicy,
    /// Default audit actor recorded on GDS `PUT /routing-policy` commits.
    #[serde(
        default = "default_updated_by",
        skip_serializing_if = "Option::is_none"
    )]
    pub updated_by: Option<String>,
    /// Multi-replica convergence verifier configuration.
    #[serde(default)]
    pub convergence: ConvergenceConfig,
}

fn default_canary_weights() -> Vec<f64> {
    vec![0.1, 0.25, 0.5]
}

fn default_wait_ready_timeout_ms() -> u64 {
    300_000
}

fn default_drain_timeout_ms() -> u64 {
    300_000
}

fn default_drain_poll_interval_ms() -> u64 {
    500
}

fn default_updated_by() -> Option<String> {
    Some("gp-rollout".to_string())
}

impl Default for RolloutConfig {
    fn default() -> Self {
        Self {
            canary_weights: default_canary_weights(),
            wait_ready_timeout_ms: default_wait_ready_timeout_ms(),
            drain_timeout_ms: default_drain_timeout_ms(),
            drain_poll_interval_ms: default_drain_poll_interval_ms(),
            canary_bake_ms: 0,
            cas_retry: CasRetryPolicy::default(),
            updated_by: default_updated_by(),
            convergence: ConvergenceConfig::default(),
        }
    }
}

impl RolloutConfig {
    pub fn validate(&self) -> Result<(), RolloutError> {
        let mut prev = 0.0_f64;
        for &w in &self.canary_weights {
            if !w.is_finite() || w <= 0.0 || w >= 1.0 {
                return Err(RolloutError::InvalidConfig {
                    reason: format!("canary weight {w} must be finite and strictly within (0, 1)"),
                });
            }
            if w <= prev {
                return Err(RolloutError::InvalidConfig {
                    reason: format!(
                        "canary_weights must be strictly increasing (saw {w} after {prev})"
                    ),
                });
            }
            prev = w;
        }
        if self.wait_ready_timeout_ms == 0 {
            return Err(RolloutError::InvalidConfig {
                reason: "wait_ready_timeout_ms must be > 0".to_string(),
            });
        }
        if self.drain_timeout_ms == 0 {
            return Err(RolloutError::InvalidConfig {
                reason: "drain_timeout_ms must be > 0".to_string(),
            });
        }
        if self.drain_poll_interval_ms == 0 {
            return Err(RolloutError::InvalidConfig {
                reason: "drain_poll_interval_ms must be > 0".to_string(),
            });
        }
        self.convergence.validate()?;
        Ok(())
    }
}

/// Request to perform a zero-disruption rolling DGD replacement for one
/// logical [`VirtualPoolId`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ReplaceDgdRequest {
    pub rollout_id: RolloutId,
    pub virtual_pool_id: VirtualPoolId,
    pub outgoing_pool: PoolKey,
    pub replacement_spec: DgdDeploymentSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_by: Option<String>,
}

/// Report returned by [`RolloutOrchestrator::apply_policy`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PolicyApplyReport {
    pub previous_version: PolicyVersion,
    pub committed_version: PolicyVersion,
    pub digest: String,
    pub cas_attempts: u32,
    pub convergence: ConvergenceReport,
}

/// Individual phase executed during a rolling DGD replacement or rollback.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "step", rename_all = "snake_case")]
pub enum RolloutStepKind {
    DeployReplacement {
        pool: PoolKey,
    },
    WaitReplacementReady {
        pool: PoolKey,
    },
    CanaryWeightCommit {
        canary_pool: PoolKey,
        weight: f64,
    },
    CanaryHealthCheck {
        canary_pool: PoolKey,
        weight: f64,
        decision: CanaryHealthDecision,
    },
    InstantRollbackCommit {
        active_pool: PoolKey,
        canary_pool: PoolKey,
    },
    CutoverAndDrainCommit {
        new_active_pool: PoolKey,
        draining_pool: PoolKey,
    },
    DrainSessions {
        pool: PoolKey,
        polls: u32,
        final_active_sessions: u64,
    },
    RemoveBindingCommit {
        removed_pool: PoolKey,
        remaining_active_pool: PoolKey,
    },
    TeardownPool {
        pool: PoolKey,
    },
}

/// Timestamped step record emitted in [`RolloutReport`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RolloutStepRecord {
    pub step_index: usize,
    pub kind: RolloutStepKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_version: Option<PolicyVersion>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convergence: Option<ConvergenceReport>,
    pub elapsed_ms: u64,
}

/// Final terminal state of a rolling DGD replacement.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum RolloutOutcome {
    Completed {
        active_pool: PoolKey,
        decommissioned_pool: PoolKey,
    },
    RolledBack {
        active_pool: PoolKey,
        aborted_pool: PoolKey,
        reason: String,
    },
}

/// Structured audit report returned by [`RolloutOrchestrator::replace_dgd`]
/// and [`RolloutOrchestrator::rollback_dgd`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RolloutReport {
    pub rollout_id: RolloutId,
    pub virtual_pool_id: VirtualPoolId,
    pub initial_version: PolicyVersion,
    pub final_version: PolicyVersion,
    pub outcome: RolloutOutcome,
    pub steps: Vec<RolloutStepRecord>,
    pub elapsed_ms: u64,
}

/// Orchestrates live GDS CAS routing-policy commits, 100% Global Router
/// replica convergence verification, and zero-disruption rolling DGD
/// replacements (`virtual_pool_id` canary ramp -> cutover/drain -> teardown,
/// with automatic instant rollback on health gate failure).
pub struct RolloutOrchestrator<D, G> {
    gds: GlobalDiscoveryClient,
    verifier: ConvergenceVerifier,
    driver: D,
    health_gate: G,
    config: RolloutConfig,
}

impl<D: DeploymentDriver, G: CanaryHealthGate> RolloutOrchestrator<D, G> {
    pub fn new(
        gds: GlobalDiscoveryClient,
        driver: D,
        health_gate: G,
        config: RolloutConfig,
    ) -> Result<Self, RolloutError> {
        config.validate()?;
        let verifier = ConvergenceVerifier::new(gds.clone(), config.convergence.clone())?;
        Ok(Self {
            gds,
            verifier,
            driver,
            health_gate,
            config,
        })
    }

    pub fn gds(&self) -> &GlobalDiscoveryClient {
        &self.gds
    }

    pub fn convergence_verifier(&self) -> &ConvergenceVerifier {
        &self.verifier
    }

    pub fn driver(&self) -> &D {
        &self.driver
    }

    pub fn health_gate(&self) -> &G {
        &self.health_gate
    }

    pub fn config(&self) -> &RolloutConfig {
        &self.config
    }

    /// Atomically commits `document` to GDS via optimistic CAS and verifies
    /// 100% convergence across all active Global Router replicas.
    ///
    /// - When `expected_version` is `Some(v)`, performs a single CAS write
    ///   against `v` and returns [`RolloutError::CasConflict`] on HTTP 409.
    /// - When `expected_version` is `None`, reads the current version from GDS
    ///   and follows `config.cas_retry` on HTTP 409.
    pub async fn apply_policy(
        &self,
        document: RoutingPolicyDocument,
        expected_version: Option<PolicyVersion>,
        updated_by: Option<String>,
    ) -> Result<PolicyApplyReport, RolloutError> {
        document.validate()?;
        let actor = updated_by.or_else(|| self.config.updated_by.clone());

        if let Some(expected) = expected_version {
            let response = self.put_once(expected, document, actor).await?;
            let convergence = self
                .verifier
                .verify(response.version, response.digest.as_deref())
                .await?;
            return Ok(PolicyApplyReport {
                previous_version: expected,
                committed_version: response.version,
                digest: response.digest.unwrap_or_default(),
                cas_attempts: 1,
                convergence,
            });
        }

        let (previous_version, response, cas_attempts) = self
            .commit_with_retry(|_current| Ok(document.clone()), actor.as_deref(), true)
            .await?;
        let convergence = self
            .verifier
            .verify(response.version, response.digest.as_deref())
            .await?;
        Ok(PolicyApplyReport {
            previous_version,
            committed_version: response.version,
            digest: response.digest.unwrap_or_default(),
            cas_attempts,
            convergence,
        })
    }

    /// Executes a full zero-disruption rolling DGD replacement for one
    /// [`VirtualPoolId`]:
    ///
    /// 1. Deploy replacement `dgd-v2` and wait until ready.
    /// 2. Ramp canary weights (`dgd-v1` `Active` `1.0 - w`, `dgd-v2` `Canary`
    ///    `w`, `preserve_sticky_sessions = true`), verifying 100% replica
    ///    convergence and evaluating [`CanaryHealthGate`] at every step.
    /// 3. On any unhealthy gate decision, trigger instant rollback (`w = 0.0`
    ///    -> 100% convergence -> drain `dgd-v2` -> remove `dgd-v2` binding +
    ///    convergence -> teardown `dgd-v2`).
    /// 4. After all canary steps pass, cut over (`dgd-v1` `Draining` `0.0`
    ///    with `preserve_sticky_sessions = true`, `dgd-v2` `Active` `1.0`) ->
    ///    100% convergence -> poll `active_session_count(dgd-v1)` to `0` ->
    ///    remove `dgd-v1` binding + convergence -> teardown `dgd-v1`.
    pub async fn replace_dgd(
        &self,
        request: ReplaceDgdRequest,
    ) -> Result<RolloutReport, RolloutError> {
        let rollout_start = Instant::now();
        let replacement_pool = request.replacement_spec.pool_key()?;
        if replacement_pool == request.outgoing_pool {
            return Err(RolloutError::InvalidSpec {
                reason: format!(
                    "replacement pool `{replacement_pool}` must differ from outgoing pool"
                ),
            });
        }
        if request.replacement_spec.pool_spec.virtual_pool_id != request.virtual_pool_id {
            return Err(RolloutError::InvalidSpec {
                reason: format!(
                    "replacement_spec.pool_spec.virtual_pool_id `{}` does not match request virtual_pool_id `{}`",
                    request.replacement_spec.pool_spec.virtual_pool_id, request.virtual_pool_id
                ),
            });
        }

        let actor = request
            .updated_by
            .clone()
            .or_else(|| self.config.updated_by.clone());

        let initial = self.gds.routing_policy().await?;
        let initial_doc = initial.document.ok_or(RolloutError::NoCurrentPolicy)?;
        validate_initial_bindings(
            &initial_doc,
            &request.virtual_pool_id,
            &request.outgoing_pool,
            &replacement_pool,
        )?;
        let initial_version = initial.version;

        let mut steps = Vec::new();

        // Step 1: Deploy replacement DGD and wait for readiness.
        let step_start = Instant::now();
        let deployed_pool = self.driver.deploy_dgd(&request.replacement_spec).await?;
        if deployed_pool != replacement_pool {
            return Err(RolloutError::Deployment {
                pool: deployed_pool.to_string(),
                action: "deploy_dgd",
                reason: format!("driver returned `{deployed_pool}`, expected `{replacement_pool}`"),
            });
        }
        steps.push(RolloutStepRecord {
            step_index: steps.len(),
            kind: RolloutStepKind::DeployReplacement {
                pool: replacement_pool.clone(),
            },
            policy_version: None,
            convergence: None,
            elapsed_ms: step_start.elapsed().as_millis() as u64,
        });

        let step_start = Instant::now();
        self.driver
            .wait_ready(
                &replacement_pool,
                Duration::from_millis(self.config.wait_ready_timeout_ms),
            )
            .await?;
        steps.push(RolloutStepRecord {
            step_index: steps.len(),
            kind: RolloutStepKind::WaitReplacementReady {
                pool: replacement_pool.clone(),
            },
            policy_version: None,
            convergence: None,
            elapsed_ms: step_start.elapsed().as_millis() as u64,
        });

        // Step 2: Canary weight ramp with 100% convergence and health gate checks.
        for (canary_idx, &weight) in self.config.canary_weights.iter().enumerate() {
            let step_start = Instant::now();
            let vpid = request.virtual_pool_id.clone();
            let outgoing = request.outgoing_pool.clone();
            let canary = replacement_pool.clone();
            let rid = request.rollout_id.clone();

            let (_, committed, _) = self
                .commit_with_retry(
                    move |current| {
                        let mut doc = current.ok_or(RolloutError::NoCurrentPolicy)?;
                        set_virtual_pool_bindings(
                            &mut doc,
                            &vpid,
                            vec![
                                VirtualPoolBinding {
                                    virtual_pool_id: vpid.clone(),
                                    physical_pool: outgoing.clone(),
                                    rollout_id: Some(rid.clone()),
                                    phase: RolloutPhase::Active,
                                    weight: 1.0 - weight,
                                    preserve_sticky_sessions: true,
                                },
                                VirtualPoolBinding {
                                    virtual_pool_id: vpid.clone(),
                                    physical_pool: canary.clone(),
                                    rollout_id: Some(rid.clone()),
                                    phase: RolloutPhase::Canary,
                                    weight,
                                    preserve_sticky_sessions: true,
                                },
                            ],
                        );
                        Ok(doc)
                    },
                    actor.as_deref(),
                    false,
                )
                .await?;

            let convergence = self
                .verifier
                .verify(committed.version, committed.digest.as_deref())
                .await?;
            let step_version = committed.version;
            steps.push(RolloutStepRecord {
                step_index: steps.len(),
                kind: RolloutStepKind::CanaryWeightCommit {
                    canary_pool: replacement_pool.clone(),
                    weight,
                },
                policy_version: Some(step_version),
                convergence: Some(convergence),
                elapsed_ms: step_start.elapsed().as_millis() as u64,
            });

            if self.config.canary_bake_ms > 0 {
                tokio::time::sleep(Duration::from_millis(self.config.canary_bake_ms)).await;
            }

            let gate_start = Instant::now();
            let decision = self
                .health_gate
                .evaluate(&CanaryStepContext {
                    rollout_id: request.rollout_id.clone(),
                    virtual_pool_id: request.virtual_pool_id.clone(),
                    outgoing_pool: request.outgoing_pool.clone(),
                    canary_pool: replacement_pool.clone(),
                    canary_weight: weight,
                    step_index: canary_idx,
                    policy_version: step_version,
                })
                .await?;
            steps.push(RolloutStepRecord {
                step_index: steps.len(),
                kind: RolloutStepKind::CanaryHealthCheck {
                    canary_pool: replacement_pool.clone(),
                    weight,
                    decision: decision.clone(),
                },
                policy_version: Some(step_version),
                convergence: None,
                elapsed_ms: gate_start.elapsed().as_millis() as u64,
            });

            if let CanaryHealthDecision::Unhealthy { reason } = decision {
                tracing::warn!(
                    rollout_id = %request.rollout_id,
                    virtual_pool_id = %request.virtual_pool_id,
                    canary_weight = weight,
                    reason = %reason,
                    "canary health gate failed; triggering instant rollback"
                );
                let final_version = self
                    .execute_rollback_steps(
                        &request.virtual_pool_id,
                        &request.rollout_id,
                        &request.outgoing_pool,
                        &replacement_pool,
                        actor.as_deref(),
                        &mut steps,
                    )
                    .await?;
                return Ok(RolloutReport {
                    rollout_id: request.rollout_id,
                    virtual_pool_id: request.virtual_pool_id,
                    initial_version,
                    final_version,
                    outcome: RolloutOutcome::RolledBack {
                        active_pool: request.outgoing_pool,
                        aborted_pool: replacement_pool,
                        reason,
                    },
                    steps,
                    elapsed_ms: rollout_start.elapsed().as_millis() as u64,
                });
            }
        }

        // Step 3: Cutover & session-safe drain of outgoing DGD.
        let step_start = Instant::now();
        let vpid = request.virtual_pool_id.clone();
        let outgoing = request.outgoing_pool.clone();
        let replacement = replacement_pool.clone();
        let rid = request.rollout_id.clone();

        let (_, cutover, _) = self
            .commit_with_retry(
                move |current| {
                    let mut doc = current.ok_or(RolloutError::NoCurrentPolicy)?;
                    set_virtual_pool_bindings(
                        &mut doc,
                        &vpid,
                        vec![
                            VirtualPoolBinding {
                                virtual_pool_id: vpid.clone(),
                                physical_pool: outgoing.clone(),
                                rollout_id: Some(rid.clone()),
                                phase: RolloutPhase::Draining,
                                weight: 0.0,
                                preserve_sticky_sessions: true,
                            },
                            VirtualPoolBinding {
                                virtual_pool_id: vpid.clone(),
                                physical_pool: replacement.clone(),
                                rollout_id: Some(rid.clone()),
                                phase: RolloutPhase::Active,
                                weight: 1.0,
                                preserve_sticky_sessions: true,
                            },
                        ],
                    );
                    Ok(doc)
                },
                actor.as_deref(),
                false,
            )
            .await?;
        let convergence = self
            .verifier
            .verify(cutover.version, cutover.digest.as_deref())
            .await?;
        steps.push(RolloutStepRecord {
            step_index: steps.len(),
            kind: RolloutStepKind::CutoverAndDrainCommit {
                new_active_pool: replacement_pool.clone(),
                draining_pool: request.outgoing_pool.clone(),
            },
            policy_version: Some(cutover.version),
            convergence: Some(convergence),
            elapsed_ms: step_start.elapsed().as_millis() as u64,
        });

        // Poll active sticky sessions on outgoing_pool until 0 (zero-disruption drain).
        self.drain_pool_sessions(&request.outgoing_pool, &mut steps)
            .await?;

        // Remove outgoing_pool binding and verify 100% convergence before teardown.
        let step_start = Instant::now();
        let vpid = request.virtual_pool_id.clone();
        let replacement = replacement_pool.clone();
        let (_, cleaned, _) = self
            .commit_with_retry(
                move |current| {
                    let mut doc = current.ok_or(RolloutError::NoCurrentPolicy)?;
                    set_virtual_pool_bindings(
                        &mut doc,
                        &vpid,
                        vec![VirtualPoolBinding {
                            virtual_pool_id: vpid.clone(),
                            physical_pool: replacement.clone(),
                            rollout_id: None,
                            phase: RolloutPhase::Active,
                            weight: 1.0,
                            preserve_sticky_sessions: true,
                        }],
                    );
                    Ok(doc)
                },
                actor.as_deref(),
                false,
            )
            .await?;
        let convergence = self
            .verifier
            .verify(cleaned.version, cleaned.digest.as_deref())
            .await?;
        steps.push(RolloutStepRecord {
            step_index: steps.len(),
            kind: RolloutStepKind::RemoveBindingCommit {
                removed_pool: request.outgoing_pool.clone(),
                remaining_active_pool: replacement_pool.clone(),
            },
            policy_version: Some(cleaned.version),
            convergence: Some(convergence),
            elapsed_ms: step_start.elapsed().as_millis() as u64,
        });

        // Safe teardown of outgoing_pool once no router routes to it and sessions == 0.
        let step_start = Instant::now();
        self.driver.teardown_dgd(&request.outgoing_pool).await?;
        steps.push(RolloutStepRecord {
            step_index: steps.len(),
            kind: RolloutStepKind::TeardownPool {
                pool: request.outgoing_pool.clone(),
            },
            policy_version: None,
            convergence: None,
            elapsed_ms: step_start.elapsed().as_millis() as u64,
        });

        Ok(RolloutReport {
            rollout_id: request.rollout_id,
            virtual_pool_id: request.virtual_pool_id,
            initial_version,
            final_version: cleaned.version,
            outcome: RolloutOutcome::Completed {
                active_pool: replacement_pool,
                decommissioned_pool: request.outgoing_pool,
            },
            steps,
            elapsed_ms: rollout_start.elapsed().as_millis() as u64,
        })
    }

    /// Explicitly rolls back an in-progress canary rollout for `virtual_pool_id`
    /// by setting canary weight to `0.0`, verifying 100% convergence, draining
    /// any sticky sessions on `canary_pool`, removing the `canary_pool` binding
    /// + verifying convergence, and tearing down `canary_pool`.
    pub async fn rollback_dgd(
        &self,
        virtual_pool_id: VirtualPoolId,
        rollout_id: RolloutId,
        outgoing_pool: PoolKey,
        canary_pool: PoolKey,
        reason: impl Into<String>,
        updated_by: Option<String>,
    ) -> Result<RolloutReport, RolloutError> {
        let rollout_start = Instant::now();
        let reason = reason.into();
        let actor = updated_by.or_else(|| self.config.updated_by.clone());
        let initial = self.gds.routing_policy().await?;
        if initial.document.is_none() {
            return Err(RolloutError::NoCurrentPolicy);
        }
        let initial_version = initial.version;
        let mut steps = Vec::new();
        let final_version = self
            .execute_rollback_steps(
                &virtual_pool_id,
                &rollout_id,
                &outgoing_pool,
                &canary_pool,
                actor.as_deref(),
                &mut steps,
            )
            .await?;

        Ok(RolloutReport {
            rollout_id,
            virtual_pool_id,
            initial_version,
            final_version,
            outcome: RolloutOutcome::RolledBack {
                active_pool: outgoing_pool,
                aborted_pool: canary_pool,
                reason,
            },
            steps,
            elapsed_ms: rollout_start.elapsed().as_millis() as u64,
        })
    }

    async fn execute_rollback_steps(
        &self,
        virtual_pool_id: &VirtualPoolId,
        rollout_id: &RolloutId,
        outgoing_pool: &PoolKey,
        canary_pool: &PoolKey,
        actor: Option<&str>,
        steps: &mut Vec<RolloutStepRecord>,
    ) -> Result<PolicyVersion, RolloutError> {
        // 1. Instant rollback commit: outgoing=Active(1.0), canary=Canary(0.0).
        let step_start = Instant::now();
        let vpid = virtual_pool_id.clone();
        let outgoing = outgoing_pool.clone();
        let canary = canary_pool.clone();
        let rid = rollout_id.clone();

        let (_, rolled_back, _) = self
            .commit_with_retry(
                move |current| {
                    let mut doc = current.ok_or(RolloutError::NoCurrentPolicy)?;
                    set_virtual_pool_bindings(
                        &mut doc,
                        &vpid,
                        vec![
                            VirtualPoolBinding {
                                virtual_pool_id: vpid.clone(),
                                physical_pool: outgoing.clone(),
                                rollout_id: Some(rid.clone()),
                                phase: RolloutPhase::Active,
                                weight: 1.0,
                                preserve_sticky_sessions: true,
                            },
                            VirtualPoolBinding {
                                virtual_pool_id: vpid.clone(),
                                physical_pool: canary.clone(),
                                rollout_id: Some(rid.clone()),
                                phase: RolloutPhase::Canary,
                                weight: 0.0,
                                preserve_sticky_sessions: true,
                            },
                        ],
                    );
                    Ok(doc)
                },
                actor,
                false,
            )
            .await?;
        let convergence = self
            .verifier
            .verify(rolled_back.version, rolled_back.digest.as_deref())
            .await?;
        steps.push(RolloutStepRecord {
            step_index: steps.len(),
            kind: RolloutStepKind::InstantRollbackCommit {
                active_pool: outgoing_pool.clone(),
                canary_pool: canary_pool.clone(),
            },
            policy_version: Some(rolled_back.version),
            convergence: Some(convergence),
            elapsed_ms: step_start.elapsed().as_millis() as u64,
        });

        // 2. Drain any sticky sessions that landed on canary_pool.
        self.drain_pool_sessions(canary_pool, steps).await?;

        // 3. Remove canary_pool binding and verify 100% convergence.
        let step_start = Instant::now();
        let vpid = virtual_pool_id.clone();
        let outgoing = outgoing_pool.clone();
        let (_, cleaned, _) = self
            .commit_with_retry(
                move |current| {
                    let mut doc = current.ok_or(RolloutError::NoCurrentPolicy)?;
                    set_virtual_pool_bindings(
                        &mut doc,
                        &vpid,
                        vec![VirtualPoolBinding {
                            virtual_pool_id: vpid.clone(),
                            physical_pool: outgoing.clone(),
                            rollout_id: None,
                            phase: RolloutPhase::Active,
                            weight: 1.0,
                            preserve_sticky_sessions: true,
                        }],
                    );
                    Ok(doc)
                },
                actor,
                false,
            )
            .await?;
        let convergence = self
            .verifier
            .verify(cleaned.version, cleaned.digest.as_deref())
            .await?;
        steps.push(RolloutStepRecord {
            step_index: steps.len(),
            kind: RolloutStepKind::RemoveBindingCommit {
                removed_pool: canary_pool.clone(),
                remaining_active_pool: outgoing_pool.clone(),
            },
            policy_version: Some(cleaned.version),
            convergence: Some(convergence),
            elapsed_ms: step_start.elapsed().as_millis() as u64,
        });

        // 4. Safe teardown of aborted canary_pool.
        let step_start = Instant::now();
        self.driver.teardown_dgd(canary_pool).await?;
        steps.push(RolloutStepRecord {
            step_index: steps.len(),
            kind: RolloutStepKind::TeardownPool {
                pool: canary_pool.clone(),
            },
            policy_version: None,
            convergence: None,
            elapsed_ms: step_start.elapsed().as_millis() as u64,
        });

        Ok(cleaned.version)
    }

    async fn drain_pool_sessions(
        &self,
        pool: &PoolKey,
        steps: &mut Vec<RolloutStepRecord>,
    ) -> Result<(), RolloutError> {
        let start = Instant::now();
        let timeout = Duration::from_millis(self.config.drain_timeout_ms);
        let poll_interval = Duration::from_millis(self.config.drain_poll_interval_ms);
        let deadline = start + timeout;
        let mut polls: u32 = 0;

        loop {
            polls = polls.saturating_add(1);
            let remaining = self.driver.active_session_count(pool).await?;
            if remaining == 0 {
                steps.push(RolloutStepRecord {
                    step_index: steps.len(),
                    kind: RolloutStepKind::DrainSessions {
                        pool: pool.clone(),
                        polls,
                        final_active_sessions: 0,
                    },
                    policy_version: None,
                    convergence: None,
                    elapsed_ms: start.elapsed().as_millis() as u64,
                });
                return Ok(());
            }

            let now = Instant::now();
            if now >= deadline {
                return Err(RolloutError::DrainTimeout {
                    pool: pool.clone(),
                    remaining_sessions: remaining,
                    timeout_ms: self.config.drain_timeout_ms,
                });
            }
            let wait = deadline.saturating_duration_since(now).min(poll_interval);
            tokio::time::sleep(wait).await;
        }
    }

    async fn put_once(
        &self,
        expected_version: PolicyVersion,
        document: RoutingPolicyDocument,
        updated_by: Option<String>,
    ) -> Result<RoutingPolicyResponse, RolloutError> {
        let request = PutRoutingPolicyRequest {
            expected_version,
            document,
            updated_by,
        };
        request.validate()?;
        match self.gds.put_routing_policy(&request).await {
            Ok(resp) => Ok(resp),
            Err(DiscoveryClientError::PolicyConflict { conflict, .. }) => {
                Err(RolloutError::CasConflict(conflict))
            }
            Err(err) => Err(RolloutError::Gds(err)),
        }
    }

    async fn commit_with_retry<F>(
        &self,
        build_doc: F,
        updated_by: Option<&str>,
        allow_initial_empty: bool,
    ) -> Result<(PolicyVersion, RoutingPolicyResponse, u32), RolloutError>
    where
        F: Fn(Option<RoutingPolicyDocument>) -> Result<RoutingPolicyDocument, RolloutError>,
    {
        let (max_retries, backoff) = match self.config.cas_retry {
            CasRetryPolicy::FailFast => (0, Duration::ZERO),
            CasRetryPolicy::Retry {
                max_retries,
                backoff_ms,
            } => (max_retries, Duration::from_millis(backoff_ms)),
        };

        let mut attempts: u32 = 0;
        loop {
            attempts = attempts.saturating_add(1);
            let current = self.gds.routing_policy().await?;
            if !allow_initial_empty && current.document.is_none() {
                return Err(RolloutError::NoCurrentPolicy);
            }
            let expected_version = current.version;
            let next_doc = build_doc(current.document)?;
            next_doc.validate()?;

            match self
                .put_once(
                    expected_version,
                    next_doc,
                    updated_by.map(ToOwned::to_owned),
                )
                .await
            {
                Ok(resp) => return Ok((expected_version, resp, attempts)),
                Err(RolloutError::CasConflict(conflict)) => {
                    if max_retries == 0 {
                        return Err(RolloutError::CasConflict(conflict));
                    }
                    if attempts > max_retries {
                        return Err(RolloutError::CasRetriesExhausted {
                            attempts,
                            last_conflict: conflict,
                        });
                    }
                    tracing::warn!(
                        attempt = attempts,
                        expected = %conflict.expected_version,
                        current = %conflict.current_version,
                        "GDS routing-policy CAS conflict; retrying with fresh version"
                    );
                    if !backoff.is_zero() {
                        tokio::time::sleep(backoff).await;
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }
}

fn validate_initial_bindings(
    doc: &RoutingPolicyDocument,
    virtual_pool_id: &VirtualPoolId,
    outgoing_pool: &PoolKey,
    replacement_pool: &PoolKey,
) -> Result<(), RolloutError> {
    let mut found_outgoing = false;
    for binding in doc.bindings_for(virtual_pool_id) {
        if &binding.physical_pool == replacement_pool {
            return Err(RolloutError::ReplacementPoolAlreadyBound {
                virtual_pool_id: virtual_pool_id.clone(),
                replacement_pool: replacement_pool.clone(),
            });
        }
        if &binding.physical_pool == outgoing_pool && binding.phase == RolloutPhase::Active {
            found_outgoing = true;
        }
    }
    if !found_outgoing {
        return Err(RolloutError::OutgoingPoolNotBound {
            virtual_pool_id: virtual_pool_id.clone(),
            outgoing_pool: outgoing_pool.clone(),
        });
    }
    Ok(())
}

/// Replaces all bindings for `virtual_pool_id` while preserving bindings for
/// every other virtual pool in `doc` intact.
fn set_virtual_pool_bindings(
    doc: &mut RoutingPolicyDocument,
    virtual_pool_id: &VirtualPoolId,
    replacement_bindings: Vec<VirtualPoolBinding>,
) {
    doc.virtual_pool_bindings
        .retain(|b| &b.virtual_pool_id != virtual_pool_id);
    doc.virtual_pool_bindings.extend(replacement_bindings);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rollout_config_validate_enforces_strictly_increasing_canary_weights() {
        let valid = RolloutConfig::default();
        assert!(valid.validate().is_ok());

        let mut bad = RolloutConfig {
            canary_weights: vec![0.25, 0.25],
            ..RolloutConfig::default()
        };
        assert!(matches!(
            bad.validate(),
            Err(RolloutError::InvalidConfig { .. })
        ));

        bad.canary_weights = vec![0.0, 0.5];
        assert!(matches!(
            bad.validate(),
            Err(RolloutError::InvalidConfig { .. })
        ));

        bad.canary_weights = vec![0.5, 1.0];
        assert!(matches!(
            bad.validate(),
            Err(RolloutError::InvalidConfig { .. })
        ));

        bad.canary_weights = vec![0.2, 0.5];
        bad.drain_timeout_ms = 0;
        assert!(matches!(
            bad.validate(),
            Err(RolloutError::InvalidConfig { .. })
        ));
    }
}
