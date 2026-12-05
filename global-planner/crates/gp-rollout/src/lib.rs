// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live GDS CAS routing-policy rollout, 100% Global Router replica convergence
//! verification, and zero-disruption rolling DGD replacement orchestrator for
//! the Agentic Global Planner.
//!
//! Strictly open-source and engine-neutral: integrates directly with Dynamo
//! Global Discovery Service (`GET/PUT /routing-policy`, `GET /routers`) and
//! Global Frontend admin endpoints (`GET /admin/policy-status`,
//! `POST /admin/policy-refresh`).

pub mod convergence;
pub mod driver;
pub mod error;
pub mod health;
pub mod orchestrator;

pub use convergence::{
    ConvergenceConfig, ConvergenceReport, ConvergenceVerifier, ReplicaConvergenceEntry,
};
pub use driver::{
    DeploymentDriver, DgdDeploymentSpec, DryRunK8sDeploymentDriver, DynamoDgdManifestBuilder,
    MockDeploymentDriver, MockDriverAction,
};
pub use error::RolloutError;
pub use health::{
    AlwaysHealthyGate, CanaryHealthDecision, CanaryHealthGate, CanaryStepContext, CanaryTelemetry,
    CanaryTelemetrySource, SequenceTelemetrySource, ThresholdHealthGate, ThresholdHealthThresholds,
};
pub use orchestrator::{
    CasRetryPolicy, PolicyApplyReport, ReplaceDgdRequest, RolloutConfig, RolloutOrchestrator,
    RolloutOutcome, RolloutReport, RolloutStepKind, RolloutStepRecord,
};
