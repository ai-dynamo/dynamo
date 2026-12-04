// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use dynamo_runtime::pipeline::Error;
use dynamo_scheduler::host::{RoutingConstraints, SchedulingRequest};

use dynamo_frontend_protocols::worker::preprocessor::PreprocessedRequest;
use dynamo_model_card::local_model::runtime_config::ModelRuntimeConfig;
use dynamo_state_sync::runtime_configs::RuntimeConfigWatch;

/// A policy's hold on the worker it selected.
pub type AttemptLease = Box<dyn Send + Sync>;

/// The worker a hosted candidate policy selected.
pub struct CandidateSelection {
    pub(crate) worker: u64,
    pub(crate) fallback: HashSet<u64>,
    pub(crate) lease: Option<AttemptLease>,
}

impl CandidateSelection {
    /// A selection of `worker`, with the workers to fall back to and the
    /// policy's hold on the selected one.
    pub fn new(worker: u64, fallback: HashSet<u64>, lease: Option<AttemptLease>) -> Self {
        Self {
            worker,
            fallback,
            lease,
        }
    }
}

/// A policy that can choose a worker before dispatch on a hosted (non-KV) router.
pub trait HostedCandidatePolicy: Send + Sync {
    /// `Ok(None)` defers to normal selection; policy rejections return `Err`, never fallback.
    fn select(
        &self,
        request: &PreprocessedRequest,
        pin: Option<u64>,
        live: &dyn Fn() -> Vec<u64>,
        free: &dyn Fn() -> Vec<u64>,
    ) -> Result<Option<CandidateSelection>, Error>;

    /// Check a worker the caller selected itself, after `select` deferred.
    fn check_selected(
        &self,
        request: &PreprocessedRequest,
        worker: u64,
        pin: Option<u64>,
        live: &dyn Fn() -> Vec<u64>,
    ) -> Result<(), Error>;
}

/// A policy that can narrow the candidates of a KV router at admission.
pub trait KvAdmissionPolicy: Send + Sync {
    /// Narrow this request's candidate workers.
    fn restrict(
        &self,
        request: &PreprocessedRequest,
        workers: &HashMap<u64, ModelRuntimeConfig>,
        live: &HashSet<u64>,
        allowed: Option<HashSet<u64>>,
        constraints: &RoutingConstraints,
        pins: &[u64],
    ) -> Result<Option<HashSet<u64>>, Error>;

    /// Check a worker against the request's current admission state.
    fn check_current(
        &self,
        request: &PreprocessedRequest,
        worker: u64,
        workers: &HashMap<u64, ModelRuntimeConfig>,
        live: &HashSet<u64>,
        allowed: Option<HashSet<u64>>,
        constraints: &RoutingConstraints,
    ) -> Result<(), Error>;

    /// `None` leaves availability unrestricted; `Some(empty)` excludes every worker.
    fn refresh_admission(
        &self,
        request: &SchedulingRequest,
        available: Option<Arc<HashSet<u64>>>,
        workers: &RuntimeConfigWatch,
    ) -> Option<Arc<HashSet<u64>>>;
}

#[derive(Clone, Copy)]
pub(crate) enum ExecutionStage {
    Prefill,
    Encoder,
}

#[derive(Clone, Copy)]
pub(crate) struct ExecutionRequirements {
    pub(crate) allows_replay: bool,
    pub(crate) policy_required: bool,
    pub(crate) accounting_attribution: dynamo_scheduler::host::AccountingAttribution,
}

pub(crate) fn execution_requirements(request: &PreprocessedRequest) -> ExecutionRequirements {
    crate::lora_routing::execution_requirements(request)
}

pub(crate) fn check_candidate_policy(
    request: &PreprocessedRequest,
    installed: bool,
) -> Result<(), Error> {
    if execution_requirements(request).policy_required {
        crate::lora_routing::check_candidate_policy(request, installed)?;
    }
    Ok(())
}

pub(crate) fn check_stage(
    request: &PreprocessedRequest,
    stage: ExecutionStage,
) -> Result<(), Error> {
    crate::lora_routing::check_stage(request, stage)
}
