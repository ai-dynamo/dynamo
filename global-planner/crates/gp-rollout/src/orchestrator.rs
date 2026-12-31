// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live GDS CAS routing-policy rollout and zero-disruption rolling DGD
//! replacement orchestrator.

use std::time::Duration;

use dynamo_global_common::{
    PolicyVersion, PoolKey, PutRoutingPolicyRequest, RolloutId, RolloutPhase,
    RoutingPolicyDocument, RoutingPolicyResponse, VirtualPoolBinding, VirtualPoolId,
};
use dynamo_global_discovery_client::{DiscoveryClientError, GlobalDiscoveryClient};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use tokio::time::Instant;

use crate::capacity::{
    CapacityAction, CapacityStep, CapacityStepConfig, PoolCapacity, ReplicaBound,
    capacity_neutral_plan, ready_share,
};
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
    /// stepped through prior to cutover. Ignored with capacity-neutral steps
    /// ([`CapacityStepConfig::max_surge_replicas`]), whose weights are the
    /// replacement's replica shares.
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
    /// How long a step may be held (a [`CanaryHealthDecision::Hold`]) before
    /// `on_timeout` applies. Gates that never hold are unaffected.
    #[serde(default)]
    pub hold: HoldConfig,
    /// Secure each step's share of GPUs on the replacement pool before moving
    /// the same share of traffic (surge, then swap, else hold). Needs a
    /// driver that reports [`DeploymentDriver::pool_capacity`]. `None` keeps
    /// the default: deploy the replacement at full size and wait for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capacity: Option<CapacityStepConfig>,
}

/// What happens when a canary step is still held after `HoldConfig::timeout_ms`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HoldTimeoutAction {
    /// Stop with [`RolloutError::HoldTimeout`] and leave the committed weights
    /// in place for an operator: no session is moved back.
    #[default]
    Fail,
    /// Roll back to the outgoing pool.
    Rollback,
}

/// Bounds on holding a canary step instead of advancing or rolling back.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct HoldConfig {
    /// Longest a step may stay held.
    pub timeout_ms: u64,
    /// Wait between re-evaluations of a held step; each re-evaluation uses a
    /// fresh window of this length, except after a hold for too few requests.
    pub recheck_interval_ms: u64,
    /// After a hold for too few requests, the next window starts at the step
    /// start instead (the bake included), up to this length, so a low-rate
    /// canary accumulates requests instead of restarting its count.
    pub max_window_ms: u64,
    pub on_timeout: HoldTimeoutAction,
}

impl Default for HoldConfig {
    fn default() -> Self {
        Self {
            timeout_ms: 1_800_000,
            recheck_interval_ms: 60_000,
            max_window_ms: 600_000,
            on_timeout: HoldTimeoutAction::Fail,
        }
    }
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
            hold: HoldConfig::default(),
            capacity: None,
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
        if self.hold.recheck_interval_ms == 0 {
            return Err(RolloutError::InvalidConfig {
                reason: "hold.recheck_interval_ms must be > 0".to_string(),
            });
        }
        if let Some(capacity) = &self.capacity {
            capacity.validate()?;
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
    /// Capacity-aware steps placed or released (`None`) a replica bound.
    CapacityBound {
        pool: PoolKey,
        bound: Option<ReplicaBound>,
    },
    /// A step waits for capacity instead of swapping or rolling back.
    CapacityHold {
        canary_pool: PoolKey,
        weight: f64,
        reason: String,
    },
    /// The replacement has the step's replicas ready.
    CapacitySecured {
        canary_pool: PoolKey,
        weight: f64,
        canary_floor: u32,
        ready_replicas: u32,
        swapped: bool,
    },
    /// Capacity-neutral rollback: the outgoing pool reached `replicas` ready
    /// (or stopped short, with `ready_replicas`) before the rest of the
    /// traffic returned to it, or, after a fast return or a stalled reverse,
    /// after the replacement was torn down.
    OutgoingRestored {
        pool: PoolKey,
        replicas: u32,
        ready_replicas: u32,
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
    ///
    /// With capacity-neutral steps (`capacity.max_surge_replicas = k`) the
    /// outgoing pool's size `N` is read first. Each step floors the
    /// replacement at `k` more replicas (at most `N`), waits for them, commits
    /// the replacement's share of both pools' ready replicas and judges it,
    /// then caps the outgoing pool at `N - replicas` and, once it has shrunk,
    /// commits the replacement's new ready share. A replica of either version
    /// so always carries the same load (see [`capacity_neutral_plan`]). A
    /// rollback runs the steps in reverse; see [`Self::finish_rollback`].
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

        // Capacity-neutral steps are sized from the outgoing pool, read before
        // anything is deployed so a driver without capacity fails fast.
        let neutral_replicas = match self
            .config
            .capacity
            .as_ref()
            .and_then(|c| c.max_surge_replicas)
        {
            Some(_) => {
                let outgoing = self.pool_capacity(&request.outgoing_pool).await?;
                if outgoing.target_replicas == 0 {
                    return Err(RolloutError::InvalidSpec {
                        reason: format!(
                            "outgoing pool `{}` has no replicas to replace",
                            request.outgoing_pool
                        ),
                    });
                }
                Some(outgoing.target_replicas)
            }
            None => None,
        };
        let max_surge = self
            .config
            .capacity
            .as_ref()
            .and_then(|c| c.max_surge_replicas);
        let plan: Vec<(f64, Option<u32>)> = match (neutral_replicas, max_surge) {
            (Some(total), Some(surge)) => capacity_neutral_plan(total, surge)
                .into_iter()
                .filter(|step| step.replicas < total)
                .map(|step| (step.weight, Some(step.replicas)))
                .collect(),
            _ => self
                .config
                .canary_weights
                .iter()
                .map(|&w| (w, None))
                .collect(),
        };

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

        // With capacity-aware steps the replacement grows step by step instead.
        if self.config.capacity.is_none() {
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
        }
        let attempt = Attempt {
            request: &request,
            canary_pool: &replacement_pool,
            actor: actor.as_deref(),
            initial_version,
            started: rollout_start,
            neutral_replicas,
            max_surge,
        };
        // The outgoing pool never grows past its starting size during a
        // capacity-neutral rollout, so the model stays within N + surge.
        let mut bounds = AppliedBounds {
            outgoing_ceiling: neutral_replicas,
            ..AppliedBounds::default()
        };
        let mut committed_weight = 0.0_f64;

        // Step 2: Canary weight ramp with 100% convergence and health gate checks.
        for (canary_idx, &(step_weight, step_replicas)) in plan.iter().enumerate() {
            let mut weight = step_weight;
            let mut capacity_step = None;
            if let Some(capacity) = &self.config.capacity {
                let mut step = self
                    .enter_capacity_step(
                        &attempt,
                        step_weight,
                        step_replicas,
                        committed_weight,
                        bounds.outgoing_ceiling,
                    )
                    .await?;
                match self
                    .secure_capacity(
                        &attempt,
                        &mut step,
                        capacity,
                        &mut committed_weight,
                        &mut bounds,
                        &mut steps,
                    )
                    .await?
                {
                    Ok(canary) => {
                        weight = if attempt.neutral_replicas.is_some() {
                            // Traffic follows ready replicas, so a replica of
                            // either version carries the same load.
                            committed_weight
                                .max(self.neutral_share(&attempt, &step, &bounds).await?)
                        } else {
                            next_canary_weight(
                                committed_weight,
                                step_weight,
                                step.ready_fraction(&canary),
                            )
                        };
                    }
                    Err(reason) => {
                        return self
                            .finish_rollback(
                                &attempt,
                                reason.into(),
                                steps,
                                &mut bounds,
                                committed_weight,
                            )
                            .await;
                    }
                }
                capacity_step = Some(step);
            }
            let step_version = self
                .commit_canary_weight(&attempt, weight, &mut steps)
                .await?;
            committed_weight = weight;

            let verdict = self
                .judge_canary_step(
                    CanaryStepContext {
                        rollout_id: request.rollout_id.clone(),
                        virtual_pool_id: request.virtual_pool_id.clone(),
                        outgoing_pool: request.outgoing_pool.clone(),
                        canary_pool: replacement_pool.clone(),
                        canary_weight: weight,
                        step_index: canary_idx,
                        policy_version: step_version,
                        observation_window_ms: self.config.canary_bake_ms,
                        model_short: false,
                        step_age_ms: 0,
                    },
                    &attempt,
                    capacity_step.as_mut(),
                    &mut bounds,
                    &mut steps,
                )
                .await?;

            if let Some(cause) = verdict {
                return self
                    .finish_rollback(&attempt, cause, steps, &mut bounds, committed_weight)
                    .await;
            }

            // Only now, with the step's replicas ready, its traffic committed
            // and judged healthy, does the outgoing pool give up that share.
            // Once it has shrunk, the replacement takes the traffic the
            // removed replicas carried, at the same load per replica.
            if let (Some(total), Some(replicas), Some(step)) =
                (neutral_replicas, step_replicas, capacity_step.as_ref())
            {
                let ceiling = total - replicas;
                bounds.outgoing_ceiling = Some(ceiling);
                self.sync_bounds(&attempt, step, &mut bounds, &mut steps)
                    .await?;
                self.wait_outgoing_shrunk(&attempt, ceiling).await?;
                let share = self.neutral_share(&attempt, step, &bounds).await?;
                if share > committed_weight {
                    self.commit_canary_weight(&attempt, share, &mut steps)
                        .await?;
                    committed_weight = share;
                }
            }
        }

        if let Some(capacity) = &self.config.capacity {
            // The replacement takes all of the model's traffic at cutover.
            let mut step = self
                .enter_capacity_step(
                    &attempt,
                    1.0,
                    neutral_replicas,
                    committed_weight,
                    bounds.outgoing_ceiling,
                )
                .await?;
            if let Err(reason) = self
                .secure_capacity(
                    &attempt,
                    &mut step,
                    capacity,
                    &mut committed_weight,
                    &mut bounds,
                    &mut steps,
                )
                .await?
            {
                return self
                    .finish_rollback(
                        &attempt,
                        reason.into(),
                        steps,
                        &mut bounds,
                        committed_weight,
                    )
                    .await;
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
        if neutral_replicas.is_some() {
            // Keep the outgoing pool capped while it drains, so it cannot
            // regrow before teardown.
            self.apply_bound(&replacement_pool, None, &mut bounds.canary, &mut steps)
                .await?;
        } else {
            self.release_bounds(&attempt, &mut bounds, &mut steps)
                .await?;
        }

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

    /// Bakes the step, then evaluates the health gate until it passes or
    /// fails. A [`CanaryHealthDecision::Hold`] keeps the committed weight and
    /// re-evaluates after `hold.recheck_interval_ms` with a fresh window, until
    /// `hold.timeout_ms` has passed; holds inside the gate's cold-start grace
    /// do not count toward it. Returns the rollback reason on failure.
    ///
    /// With capacity-aware steps, a step whose replicas were taken away (for
    /// example reclaimed by a higher-priority pool) is not judged: it regrows,
    /// keeps its weight, and bakes again. `ctx.model_short` reports whether
    /// either pool is short of GPUs at each evaluation.
    async fn judge_canary_step(
        &self,
        mut ctx: CanaryStepContext,
        attempt: &Attempt<'_>,
        mut capacity: Option<&mut CapacityStep>,
        bounds: &mut AppliedBounds,
        steps: &mut Vec<RolloutStepRecord>,
    ) -> Result<Option<RollbackCause>, RolloutError> {
        let bake = Duration::from_millis(self.config.canary_bake_ms);
        let mut window_start = Instant::now();
        if !bake.is_zero() {
            tokio::time::sleep(bake).await;
        }
        let max_window = Duration::from_millis(self.config.hold.max_window_ms);
        let hold_timeout = Duration::from_millis(self.config.hold.timeout_ms);
        let recheck = Duration::from_millis(self.config.hold.recheck_interval_ms);
        let mut held_since: Option<Instant> = None;
        loop {
            if let (Some(step), Some(config)) =
                (capacity.as_deref_mut(), self.config.capacity.as_ref())
            {
                let (outgoing, canary) = self.capacities(attempt).await?;
                if canary.ready_replicas < step.canary_floor {
                    steps.push(RolloutStepRecord {
                        step_index: steps.len(),
                        kind: RolloutStepKind::CapacityHold {
                            canary_pool: ctx.canary_pool.clone(),
                            weight: ctx.canary_weight,
                            reason: "step capacity reclaimed; regrowing".to_string(),
                        },
                        policy_version: Some(ctx.policy_version),
                        convergence: None,
                        elapsed_ms: 0,
                    });
                    // The step's traffic is already committed, so regrowth
                    // starts from it.
                    step.committed_weight = ctx.canary_weight;
                    // Regrowth keeps the judged weight: no raise here.
                    let mut committed = ctx.canary_weight;
                    if let Err(reason) = self
                        .secure_capacity_with(
                            attempt,
                            step,
                            config,
                            &mut committed,
                            false,
                            bounds,
                            steps,
                        )
                        .await?
                    {
                        return Ok(Some(reason.into()));
                    }
                    window_start = Instant::now();
                    tokio::time::sleep(bake).await;
                    ctx.observation_window_ms = self.config.canary_bake_ms;
                    continue;
                }
                ctx.model_short = outgoing.short() || canary.short();
            }
            ctx.step_age_ms = window_start.elapsed().as_millis() as u64;
            let gate_start = Instant::now();
            let decision = self.health_gate.evaluate(&ctx).await?;
            steps.push(RolloutStepRecord {
                step_index: steps.len(),
                kind: RolloutStepKind::CanaryHealthCheck {
                    canary_pool: ctx.canary_pool.clone(),
                    weight: ctx.canary_weight,
                    decision: decision.clone(),
                },
                policy_version: Some(ctx.policy_version),
                convergence: None,
                elapsed_ms: gate_start.elapsed().as_millis() as u64,
            });
            let (reason, more_samples, cold_start) = match decision {
                CanaryHealthDecision::Healthy => return Ok(None),
                CanaryHealthDecision::Unhealthy { reason, errors } => {
                    return Ok(Some(RollbackCause { reason, errors }));
                }
                CanaryHealthDecision::Hold {
                    reason,
                    more_samples,
                    cold_start,
                } => (reason, more_samples, cold_start),
            };
            // A cold-start grace ends on its own; only later holds count.
            let held = if cold_start {
                held_since = None;
                Duration::ZERO
            } else {
                held_since.get_or_insert(gate_start).elapsed()
            };
            if !cold_start && held >= hold_timeout {
                let held_ms = held.as_millis() as u64;
                return match self.config.hold.on_timeout {
                    HoldTimeoutAction::Fail => Err(RolloutError::HoldTimeout {
                        canary_pool: ctx.canary_pool.clone(),
                        canary_weight: ctx.canary_weight,
                        held_ms,
                        reason,
                    }),
                    HoldTimeoutAction::Rollback => {
                        Ok(Some(format!("held for {held_ms}ms: {reason}").into()))
                    }
                };
            }
            tracing::info!(
                rollout_id = %ctx.rollout_id,
                canary_weight = ctx.canary_weight,
                held_ms = held.as_millis() as u64,
                reason = %reason,
                more_samples,
                "canary step held; re-evaluating after a fresh window"
            );
            let wait = if cold_start {
                recheck
            } else {
                recheck.min(hold_timeout - held)
            };
            tokio::time::sleep(wait).await;
            // Too few requests: widen the window from the step start rather
            // than restart the count with a window shorter than the bake.
            let window = if more_samples {
                window_start.elapsed().min(max_window).max(wait)
            } else {
                wait
            };
            ctx.observation_window_ms = window.as_millis() as u64;
        }
    }

    /// Rolls back to the outgoing pool and reports it.
    ///
    /// Without capacity-neutral steps, capacity bounds are released first so
    /// the outgoing pool can regrow at once, and all traffic returns to it.
    ///
    /// After capacity-neutral steps the rollout first runs in reverse until
    /// the outgoing pool has its `N` replicas ready (see
    /// [`Self::reverse_neutral`]); only the rest of the traffic then returns
    /// at once and the replacement is torn down. If the reverse stalls, or
    /// the replacement fails on errors and the outgoing pool can already
    /// carry all traffic, the traffic returns at once and the outgoing pool
    /// regrows to `N` into the GPUs the replacement's teardown frees.
    async fn finish_rollback(
        &self,
        attempt: &Attempt<'_>,
        cause: RollbackCause,
        mut steps: Vec<RolloutStepRecord>,
        bounds: &mut AppliedBounds,
        committed_weight: f64,
    ) -> Result<RolloutReport, RolloutError> {
        let request = attempt.request;
        tracing::warn!(
            rollout_id = %request.rollout_id,
            virtual_pool_id = %request.virtual_pool_id,
            reason = %cause.reason,
            errors = cause.errors,
            "rolling back canary"
        );
        let mut restored = true;
        if let Some(total) = attempt.neutral_replicas {
            restored = self
                .reverse_neutral(
                    attempt,
                    total,
                    cause.errors,
                    committed_weight,
                    bounds,
                    &mut steps,
                )
                .await?;
        } else {
            self.release_bounds(attempt, bounds, &mut steps).await?;
        }
        let final_version = self
            .execute_rollback_steps(
                &request.virtual_pool_id,
                &request.rollout_id,
                &request.outgoing_pool,
                attempt.canary_pool,
                attempt.actor,
                &mut steps,
            )
            .await?;
        if let Some(total) = attempt.neutral_replicas {
            if !restored {
                self.restore_outgoing(attempt, total, bounds, &mut steps)
                    .await?;
            }
            self.release_bounds(attempt, bounds, &mut steps).await?;
        }
        Ok(RolloutReport {
            rollout_id: request.rollout_id.clone(),
            virtual_pool_id: request.virtual_pool_id.clone(),
            initial_version: attempt.initial_version,
            final_version,
            outcome: RolloutOutcome::RolledBack {
                active_pool: request.outgoing_pool.clone(),
                aborted_pool: attempt.canary_pool.clone(),
                reason: cause.reason,
            },
            steps,
            elapsed_ms: attempt.started.elapsed().as_millis() as u64,
        })
    }

    /// Capacity-neutral rollback: the forward steps in reverse, `k` replicas
    /// at a time, so the model stays within `N + k` replicas on a cluster
    /// with no other spare GPUs. Each poll
    ///
    /// - (a) moves weight back to the outgoing pool in proportion to both
    ///   pools' ready replicas, so replicas that are not ready never get
    ///   traffic and a ready replica of either version carries the same load;
    /// - (b) once the outgoing pool has all the replicas `N + k` leaves it,
    ///   shrinks the replacement by up to `k`, moving that share of traffic
    ///   first, and never so far that ready replicas fall below their count
    ///   at the start of the rollback (or below `N`, if that is lower: on a
    ///   full cluster a replica must stop before its replacement can start);
    /// - (c) floors the outgoing pool at what the shrink frees, up to `N`,
    ///   and waits for those replicas to be ready.
    ///
    /// Returns `true` once the outgoing pool has `N` ready. Returns `false`
    /// when the reverse stalls (the outgoing pool's growth refused for
    /// `surge_timeout_ms`, or no progress for `wait_ready_timeout_ms`), or
    /// when `errors` is set and the outgoing pool's ready replicas can carry
    /// all traffic (see [`outgoing_need`]): a replacement that fails requests
    /// keeps no traffic longer than the outgoing pool's ready capacity
    /// requires. Either way the caller then returns all traffic at once.
    async fn reverse_neutral(
        &self,
        attempt: &Attempt<'_>,
        total: u32,
        errors: bool,
        mut committed: f64,
        bounds: &mut AppliedBounds,
        steps: &mut Vec<RolloutStepRecord>,
    ) -> Result<bool, RolloutError> {
        let started = Instant::now();
        let config = self.config.capacity.clone().unwrap_or_default();
        let surge = attempt.max_surge.unwrap_or(1).max(1);
        let poll = Duration::from_millis(config.poll_interval_ms);
        let surge_timeout = Duration::from_millis(config.surge_timeout_ms);
        let ready_timeout = Duration::from_millis(self.config.wait_ready_timeout_ms);
        let outgoing_pool = &attempt.request.outgoing_pool;
        bounds.outgoing_ceiling = None;

        let (outgoing, canary) = self.capacities(attempt).await?;
        let level = (outgoing.ready_replicas + canary.ready_replicas).min(total);
        let mut progress = (outgoing.ready_replicas, canary.target_replicas);
        let mut progressed_at = Instant::now();
        let mut blocked_for = Duration::ZERO;
        let mut last = progressed_at;
        loop {
            let (outgoing, canary) = self.capacities(attempt).await?;
            let now = Instant::now();
            if outgoing.ready_replicas >= total {
                push_outgoing_restored(steps, outgoing_pool, total, &outgoing, started);
                return Ok(true);
            }
            if errors && outgoing.ready_replicas >= outgoing_need(&outgoing, committed, total) {
                tracing::warn!(
                    outgoing_pool = %outgoing_pool,
                    ready = outgoing.ready_replicas,
                    "replacement fails requests and the outgoing pool can carry all \
                     traffic; returning it at once"
                );
                return Ok(false);
            }

            // (a) Traffic follows ready replicas back to the outgoing pool.
            let share = ready_share(canary.ready_replicas, outgoing.ready_replicas);
            if share < committed {
                self.commit_canary_weight(attempt, share, steps).await?;
                committed = share;
            }

            // (c) The outgoing pool may grow into what N + k leaves it.
            let want = total.min((total + surge).saturating_sub(canary.target_replicas));
            let floor = match bounds.outgoing {
                Some(ReplicaBound::Floor { replicas }) => replicas,
                _ => 0,
            };
            if want > floor {
                self.apply_bound(
                    outgoing_pool,
                    Some(ReplicaBound::Floor { replicas: want }),
                    &mut bounds.outgoing,
                    steps,
                )
                .await?;
            }

            // (b) With those replicas ready, shrink the replacement by up to
            // k, starting with replicas that are not ready, and moving the
            // traffic of ready ones first.
            let mut shrinking = matches!(
                bounds.canary,
                Some(ReplicaBound::Cap { replicas }) if canary.target_replicas > replicas
            );
            if outgoing.ready_replicas >= want && !shrinking {
                let ready = outgoing.ready_replicas + canary.ready_replicas;
                let spare = (canary.target_replicas
                    - canary.ready_replicas.min(canary.target_replicas))
                    + ready.saturating_sub(level);
                let target = canary.target_replicas.saturating_sub(surge.min(spare));
                if target < canary.target_replicas {
                    let share =
                        ready_share(canary.ready_replicas.min(target), outgoing.ready_replicas);
                    if share < committed {
                        self.commit_canary_weight(attempt, share, steps).await?;
                        committed = share;
                    }
                    self.apply_bound(
                        attempt.canary_pool,
                        Some(ReplicaBound::Cap { replicas: target }),
                        &mut bounds.canary,
                        steps,
                    )
                    .await?;
                    shrinking = true;
                }
            }

            let current = (outgoing.ready_replicas, canary.target_replicas);
            if current != progress {
                progress = current;
                progressed_at = now;
                blocked_for = Duration::ZERO;
            }
            // GPUs the replacement is still giving up do not count as refused.
            if outgoing.capacity_blocked && !shrinking {
                blocked_for += now.saturating_duration_since(last);
            }
            last = now;
            if blocked_for >= surge_timeout
                || now.saturating_duration_since(progressed_at) >= ready_timeout
            {
                tracing::warn!(
                    outgoing_pool = %outgoing_pool,
                    ready = outgoing.ready_replicas,
                    wanted = total,
                    "capacity-neutral rollback stalled; returning all traffic"
                );
                return Ok(false);
            }
            tokio::time::sleep(poll).await;
        }
    }

    /// After the replacement's teardown, floors the outgoing pool at `total`
    /// and waits until it has `total` replicas ready, at most until the
    /// allocator has refused the growth for `surge_timeout_ms` or for
    /// `wait_ready_timeout_ms`.
    async fn restore_outgoing(
        &self,
        attempt: &Attempt<'_>,
        total: u32,
        bounds: &mut AppliedBounds,
        steps: &mut Vec<RolloutStepRecord>,
    ) -> Result<(), RolloutError> {
        let started = Instant::now();
        let outgoing_pool = &attempt.request.outgoing_pool;
        bounds.outgoing_ceiling = None;
        self.apply_bound(
            outgoing_pool,
            Some(ReplicaBound::Floor { replicas: total }),
            &mut bounds.outgoing,
            steps,
        )
        .await?;
        let config = self.config.capacity.clone().unwrap_or_default();
        let poll = Duration::from_millis(config.poll_interval_ms);
        let surge_timeout = Duration::from_millis(config.surge_timeout_ms);
        let ready_timeout = Duration::from_millis(self.config.wait_ready_timeout_ms);
        let mut blocked_for = Duration::ZERO;
        let mut last = started;
        loop {
            let outgoing = self.pool_capacity(outgoing_pool).await?;
            let now = Instant::now();
            if outgoing.capacity_blocked {
                blocked_for += now.saturating_duration_since(last);
            }
            last = now;
            if outgoing.ready_replicas >= total {
                break;
            }
            if blocked_for >= surge_timeout
                || now.saturating_duration_since(started) >= ready_timeout
            {
                tracing::warn!(
                    outgoing_pool = %outgoing_pool,
                    ready = outgoing.ready_replicas,
                    wanted = total,
                    "outgoing pool not restored to its starting size"
                );
                push_outgoing_restored(steps, outgoing_pool, total, &outgoing, started);
                return Ok(());
            }
            tokio::time::sleep(poll).await;
        }
        let outgoing = self.pool_capacity(outgoing_pool).await?;
        push_outgoing_restored(steps, outgoing_pool, total, &outgoing, started);
        Ok(())
    }

    async fn pool_capacity(&self, pool: &PoolKey) -> Result<PoolCapacity, RolloutError> {
        self.driver
            .pool_capacity(pool)
            .await?
            .ok_or_else(|| RolloutError::InvalidConfig {
                reason: format!(
                    "capacity-aware steps need pool capacity from the deployment driver; \
                     none reported for `{pool}`"
                ),
            })
    }

    /// Current `(outgoing, canary)` capacity.
    async fn capacities(
        &self,
        attempt: &Attempt<'_>,
    ) -> Result<(PoolCapacity, PoolCapacity), RolloutError> {
        Ok((
            self.pool_capacity(&attempt.request.outgoing_pool).await?,
            self.pool_capacity(attempt.canary_pool).await?,
        ))
    }

    /// Starts a step; `replicas` sizes a capacity-neutral step, with the
    /// outgoing pool kept at `outgoing_ceiling`.
    async fn enter_capacity_step(
        &self,
        attempt: &Attempt<'_>,
        weight: f64,
        replicas: Option<u32>,
        committed_weight: f64,
        outgoing_ceiling: Option<u32>,
    ) -> Result<CapacityStep, RolloutError> {
        let (outgoing, canary) = self.capacities(attempt).await?;
        Ok(match (replicas, attempt.neutral_replicas) {
            (Some(replicas), Some(total)) => CapacityStep::enter_neutral(
                replicas,
                total,
                outgoing_ceiling.unwrap_or(total),
                committed_weight,
                &outgoing,
                &canary,
            ),
            _ => CapacityStep::enter(weight, committed_weight, &outgoing, &canary),
        })
    }

    /// Replacement's share of the ready replicas that serve during a
    /// capacity-neutral step: at most the step's floor on the replacement, at
    /// most the ceiling on the outgoing pool (it is shrinking to it).
    async fn neutral_share(
        &self,
        attempt: &Attempt<'_>,
        step: &CapacityStep,
        bounds: &AppliedBounds,
    ) -> Result<f64, RolloutError> {
        let (outgoing, canary) = self.capacities(attempt).await?;
        let outgoing_ready = bounds
            .outgoing_ceiling
            .map_or(outgoing.ready_replicas, |c| outgoing.ready_replicas.min(c));
        Ok(ready_share(
            canary.ready_replicas.min(step.canary_floor),
            outgoing_ready,
        ))
    }

    /// Waits until the outgoing pool has shrunk to `ceiling` ready replicas,
    /// for at most `wait_ready_timeout_ms`.
    async fn wait_outgoing_shrunk(
        &self,
        attempt: &Attempt<'_>,
        ceiling: u32,
    ) -> Result<(), RolloutError> {
        let poll = Duration::from_millis(
            self.config
                .capacity
                .as_ref()
                .map_or(5_000, |c| c.poll_interval_ms),
        );
        let deadline = Instant::now() + Duration::from_millis(self.config.wait_ready_timeout_ms);
        loop {
            let outgoing = self.pool_capacity(&attempt.request.outgoing_pool).await?;
            if outgoing.ready_replicas <= ceiling {
                return Ok(());
            }
            if Instant::now() >= deadline {
                tracing::warn!(
                    outgoing_pool = %attempt.request.outgoing_pool,
                    ready = outgoing.ready_replicas,
                    ceiling,
                    "outgoing pool did not shrink to its cap; moving traffic by the cap"
                );
                return Ok(());
            }
            tokio::time::sleep(poll).await;
        }
    }

    /// Sends the step's bounds to the driver where they changed.
    async fn sync_bounds(
        &self,
        attempt: &Attempt<'_>,
        step: &CapacityStep,
        bounds: &mut AppliedBounds,
        steps: &mut Vec<RolloutStepRecord>,
    ) -> Result<(), RolloutError> {
        let canary = Some(ReplicaBound::Floor {
            replicas: step.canary_floor,
        });
        let cap = match (step.outgoing_cap, bounds.outgoing_ceiling) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let outgoing = cap.map(|replicas| ReplicaBound::Cap { replicas });
        self.apply_bound(attempt.canary_pool, canary, &mut bounds.canary, steps)
            .await?;
        self.apply_bound(
            &attempt.request.outgoing_pool,
            outgoing,
            &mut bounds.outgoing,
            steps,
        )
        .await
    }

    async fn release_bounds(
        &self,
        attempt: &Attempt<'_>,
        bounds: &mut AppliedBounds,
        steps: &mut Vec<RolloutStepRecord>,
    ) -> Result<(), RolloutError> {
        self.apply_bound(
            &attempt.request.outgoing_pool,
            None,
            &mut bounds.outgoing,
            steps,
        )
        .await?;
        self.apply_bound(attempt.canary_pool, None, &mut bounds.canary, steps)
            .await
    }

    async fn apply_bound(
        &self,
        pool: &PoolKey,
        bound: Option<ReplicaBound>,
        applied: &mut Option<ReplicaBound>,
        steps: &mut Vec<RolloutStepRecord>,
    ) -> Result<(), RolloutError> {
        if *applied == bound {
            return Ok(());
        }
        let step_start = Instant::now();
        self.driver.set_replica_bound(pool, bound).await?;
        *applied = bound;
        steps.push(RolloutStepRecord {
            step_index: steps.len(),
            kind: RolloutStepKind::CapacityBound {
                pool: pool.clone(),
                bound,
            },
            policy_version: None,
            convergence: None,
            elapsed_ms: step_start.elapsed().as_millis() as u64,
        });
        Ok(())
    }

    /// Waits until the replacement has `step`'s replicas ready: surge first,
    /// then swap from the outgoing pool, else hold (bounded by `hold`).
    /// Returns the replacement's capacity, or the reason to roll back.
    async fn secure_capacity(
        &self,
        attempt: &Attempt<'_>,
        step: &mut CapacityStep,
        config: &CapacityStepConfig,
        committed_weight: &mut f64,
        bounds: &mut AppliedBounds,
        steps: &mut Vec<RolloutStepRecord>,
    ) -> Result<Result<PoolCapacity, String>, RolloutError> {
        let raise = config.raise_weight_while_held;
        self.secure_capacity_with(
            attempt,
            step,
            config,
            committed_weight,
            raise,
            bounds,
            steps,
        )
        .await
    }

    /// [`Self::secure_capacity`]; with `raise`, a held step raises the
    /// committed weight (see [`CapacityStepConfig::raise_weight_while_held`]).
    #[allow(clippy::too_many_arguments)]
    async fn secure_capacity_with(
        &self,
        attempt: &Attempt<'_>,
        step: &mut CapacityStep,
        config: &CapacityStepConfig,
        committed_weight: &mut f64,
        raise: bool,
        bounds: &mut AppliedBounds,
        steps: &mut Vec<RolloutStepRecord>,
    ) -> Result<Result<PoolCapacity, String>, RolloutError> {
        let surge_timeout = Duration::from_millis(config.surge_timeout_ms);
        let swap_settle = Duration::from_millis(config.swap_settle_ms);
        let poll = Duration::from_millis(config.poll_interval_ms);
        let ready_timeout = Duration::from_millis(self.config.wait_ready_timeout_ms);
        let hold_timeout = Duration::from_millis(self.config.hold.timeout_ms);
        let started = Instant::now();
        let mut last = started;
        let mut granted_since: Option<Instant> = None;
        let mut held_since: Option<Instant> = None;
        let mut hold_reported: Option<String> = None;
        self.sync_bounds(attempt, step, bounds, steps).await?;
        loop {
            let (outgoing, canary) = self.capacities(attempt).await?;
            let now = Instant::now();
            let action = step.observe(
                now.saturating_duration_since(last),
                &outgoing,
                &canary,
                surge_timeout,
                swap_settle,
            );
            last = now;
            self.sync_bounds(attempt, step, bounds, steps).await?;
            match action {
                CapacityAction::Ready => {
                    steps.push(RolloutStepRecord {
                        step_index: steps.len(),
                        kind: RolloutStepKind::CapacitySecured {
                            canary_pool: attempt.canary_pool.clone(),
                            weight: step.weight,
                            canary_floor: step.canary_floor,
                            ready_replicas: canary.ready_replicas,
                            swapped: step.outgoing_cap.is_some(),
                        },
                        policy_version: None,
                        convergence: None,
                        elapsed_ms: started.elapsed().as_millis() as u64,
                    });
                    return Ok(Ok(canary));
                }
                CapacityAction::Hold { reason } => {
                    granted_since = None;
                    if hold_reported.as_deref() != Some(reason.as_str()) {
                        tracing::info!(
                            canary_pool = %attempt.canary_pool,
                            weight = step.weight,
                            reason = %reason,
                            "canary step holding for capacity"
                        );
                        steps.push(RolloutStepRecord {
                            step_index: steps.len(),
                            kind: RolloutStepKind::CapacityHold {
                                canary_pool: attempt.canary_pool.clone(),
                                weight: step.weight,
                                reason: reason.clone(),
                            },
                            policy_version: None,
                            convergence: None,
                            elapsed_ms: started.elapsed().as_millis() as u64,
                        });
                        hold_reported = Some(reason.clone());
                    }
                    // Only a canary that already passed a judged step takes
                    // more traffic, and never beyond this step's weight.
                    if raise && *committed_weight > 0.0 {
                        let target = next_canary_weight(
                            *committed_weight,
                            step.weight,
                            step.ready_fraction(&canary),
                        );
                        if target > *committed_weight {
                            tracing::info!(
                                canary_pool = %attempt.canary_pool,
                                from = *committed_weight,
                                to = target,
                                "raising the canary weight to its ready share while held"
                            );
                            self.commit_canary_weight(attempt, target, steps).await?;
                            *committed_weight = target;
                            step.committed_weight = target;
                        }
                    }
                    let held = now.saturating_duration_since(*held_since.get_or_insert(now));
                    if held >= hold_timeout {
                        let held_ms = held.as_millis() as u64;
                        return match self.config.hold.on_timeout {
                            HoldTimeoutAction::Fail => Err(RolloutError::HoldTimeout {
                                canary_pool: attempt.canary_pool.clone(),
                                canary_weight: *committed_weight,
                                held_ms,
                                reason,
                            }),
                            HoldTimeoutAction::Rollback => {
                                Ok(Err(format!("held for {held_ms}ms: {reason}")))
                            }
                        };
                    }
                }
                CapacityAction::Wait | CapacityAction::Swap => {
                    held_since = None;
                    hold_reported = None;
                    if canary.target_replicas >= step.canary_floor {
                        let since = *granted_since.get_or_insert(now);
                        if now.saturating_duration_since(since) >= ready_timeout {
                            return Ok(Err(format!(
                                "replacement replicas granted but not ready within {}ms",
                                self.config.wait_ready_timeout_ms
                            )));
                        }
                    } else {
                        granted_since = None;
                    }
                }
            }
            tokio::time::sleep(poll).await;
        }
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

    /// Commits `weight` for the canary (the rest to the outgoing pool), waits
    /// for every router to apply it, and records the step.
    async fn commit_canary_weight(
        &self,
        attempt: &Attempt<'_>,
        weight: f64,
        steps: &mut Vec<RolloutStepRecord>,
    ) -> Result<PolicyVersion, RolloutError> {
        let step_start = Instant::now();
        let request = attempt.request;
        let vpid = request.virtual_pool_id.clone();
        let outgoing = request.outgoing_pool.clone();
        let canary = attempt.canary_pool.clone();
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
                attempt.actor,
                false,
            )
            .await?;
        let convergence = self
            .verifier
            .verify(committed.version, committed.digest.as_deref())
            .await?;
        steps.push(RolloutStepRecord {
            step_index: steps.len(),
            kind: RolloutStepKind::CanaryWeightCommit {
                canary_pool: attempt.canary_pool.clone(),
                weight,
            },
            policy_version: Some(committed.version),
            convergence: Some(convergence),
            elapsed_ms: step_start.elapsed().as_millis() as u64,
        });
        Ok(committed.version)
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

/// Weight to commit for a capacity-aware step. Traffic never outruns the
/// replacement's ready capacity, except that a weight already committed is
/// never lowered before a rollback: lowering it would send sessions that moved
/// to the replacement back to the outgoing version. This matters when the
/// outgoing pool grew for demand since the last step, so the replacement's
/// ready share of the model is now smaller than the weight it already serves.
fn next_canary_weight(committed: f64, step_weight: f64, ready_fraction: f64) -> f64 {
    committed.max(step_weight.min(ready_fraction))
}

/// Records how far the outgoing pool was restored.
fn push_outgoing_restored(
    steps: &mut Vec<RolloutStepRecord>,
    pool: &PoolKey,
    replicas: u32,
    outgoing: &PoolCapacity,
    started: Instant,
) {
    steps.push(RolloutStepRecord {
        step_index: steps.len(),
        kind: RolloutStepKind::OutgoingRestored {
            pool: pool.clone(),
            replicas,
            ready_replicas: outgoing.ready_replicas,
        },
        policy_version: None,
        convergence: None,
        elapsed_ms: started.elapsed().as_millis() as u64,
    });
}

/// Outgoing replicas needed to carry all of the model's traffic: the
/// outgoing pool's demand scaled up from the share `1 - committed` it serves
/// now, and never more than `n`, which carried all of it before the rollout.
/// `n` when the demand is unknown.
fn outgoing_need(outgoing: &PoolCapacity, committed: f64, n: u32) -> u32 {
    match outgoing.demand_replicas {
        Some(demand) if committed < 1.0 => {
            let need = f64::from(demand) / (1.0 - committed);
            ((need - 1e-9).ceil().max(1.0) as u32).min(n)
        }
        _ => n,
    }
}

/// Why a rollout rolls back.
struct RollbackCause {
    reason: String,
    /// The replacement fails requests (see [`CanaryHealthDecision::Unhealthy`]).
    errors: bool,
}

impl From<String> for RollbackCause {
    fn from(reason: String) -> Self {
        Self {
            reason,
            errors: false,
        }
    }
}

/// The rollout in progress, as needed to roll it back from any step.
struct Attempt<'a> {
    request: &'a ReplaceDgdRequest,
    canary_pool: &'a PoolKey,
    actor: Option<&'a str>,
    initial_version: PolicyVersion,
    started: Instant,
    /// Outgoing pool's starting size, for capacity-neutral steps.
    neutral_replicas: Option<u32>,
    /// `CapacityStepConfig::max_surge_replicas`.
    max_surge: Option<u32>,
}

/// Replica bounds currently placed through the driver.
#[derive(Default)]
struct AppliedBounds {
    canary: Option<ReplicaBound>,
    outgoing: Option<ReplicaBound>,
    /// Capacity-neutral cap on the outgoing pool, kept under any swap cap.
    outgoing_ceiling: Option<u32>,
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
    use crate::driver::MockDeploymentDriver;
    use crate::health::AlwaysHealthyGate;

    fn offline_orchestrator(
        driver: MockDeploymentDriver,
        config: RolloutConfig,
    ) -> RolloutOrchestrator<MockDeploymentDriver, AlwaysHealthyGate> {
        // The discovery client is never contacted by the paths tested here.
        let gds = GlobalDiscoveryClient::new(
            url::Url::parse("http://127.0.0.1:9").unwrap(),
            Duration::from_secs(1),
        )
        .unwrap();
        RolloutOrchestrator::new(gds, driver, AlwaysHealthyGate, config).unwrap()
    }

    /// Every wait in the orchestrator follows the Tokio clock, so a paused
    /// runtime (or a simulator driving virtual time) controls deadlines too.
    #[tokio::test(start_paused = true)]
    async fn drain_deadline_follows_the_tokio_clock() {
        let pool = PoolKey::new("cluster-1", "ns", "dgd-v1").unwrap();
        let driver = MockDeploymentDriver::new();
        driver.set_session_drain_sequence(pool.clone(), std::iter::repeat_n(5, 100_000));
        let orchestrator = offline_orchestrator(
            driver,
            RolloutConfig {
                drain_timeout_ms: 60_000,
                drain_poll_interval_ms: 1_000,
                ..RolloutConfig::default()
            },
        );
        let started = Instant::now();
        let mut steps = Vec::new();
        let result = tokio::time::timeout(
            Duration::from_secs(3_600),
            orchestrator.drain_pool_sessions(&pool, &mut steps),
        )
        .await
        .expect("drain deadline must expire on the paused clock");
        assert!(matches!(result, Err(RolloutError::DrainTimeout { .. })));
        assert_eq!(started.elapsed(), Duration::from_secs(60));
    }

    #[test]
    fn committed_canary_weight_never_goes_down() {
        // Ready capacity limits the rise into a step.
        assert_eq!(next_canary_weight(0.1, 0.5, 0.3), 0.3);
        assert_eq!(next_canary_weight(0.1, 0.5, 0.9), 0.5);
        // The outgoing pool grew for demand: the ready share fell below the
        // weight already committed, which is kept.
        assert_eq!(next_canary_weight(0.25, 0.5, 0.15), 0.25);
    }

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
