// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Duru request classifier and dispatch gate.
//!
//! Composes in-process `LiveU` fairness accounting with ThunderAgent's capacity/placement
//! ledger so Duru runs natively on Dynamo's Rust router plugin surface without external IPC.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use async_trait::async_trait;
use dynamo_kv_router::plugins::experimental::dispatch_gate::{
    DispatchDecision, DispatchGate, DispatchHead, DispatchRecheck,
};
use dynamo_kv_router::plugins::request_classifier::*;
use parking_lot::Mutex;
use thiserror::Error;
use tokio::time::Instant;

use crate::thunderagent::request_classifier::scheduler::{
    RequestRegistration, State as ThunderAgentState,
};
use crate::thunderagent::request_classifier::{
    WorkerCapacityProvider, WorkerCapacitySnapshot, capacity_provider,
};

use super::accounting::{DuruPolicy, LiveU};
use super::calibration::{CalibrationTables, CostModel};
use super::config::DuruConfig;
use super::history::SessionBlockHistory;

const CAPACITY_SNAPSHOT_TTL: Duration = Duration::from_millis(100);

#[derive(Debug, Error)]
enum DuruClassifierError {
    #[error("Duru session request is missing a request_id")]
    MissingRequestId,
}

#[derive(Debug)]
struct RequestMeta {
    root_id: String,
    session_id: String,
    prompt_tokens: usize,
    standalone_cached_tokens: usize,
    prompt_hashes: Vec<u64>,
    session_final: bool,
    progress: RequestProgress,
}

struct CachedCapacity {
    snapshot: Arc<WorkerCapacitySnapshot>,
    captured_at: Instant,
}

struct DuruInnerState {
    ta: ThunderAgentState,
    live_u: LiveU,
    history: SessionBlockHistory,
    requests: HashMap<String, RequestMeta>,
}

struct SharedState {
    config: DuruConfig,
    cost_model: CostModel,
    block_size: usize,
    state: Mutex<DuruInnerState>,
    capacity_provider: Arc<dyn WorkerCapacityProvider>,
    cached_capacity: Mutex<Option<CachedCapacity>>,
    recheck: OnceLock<DispatchRecheck>,
}

impl SharedState {
    fn new(
        config: DuruConfig,
        cost_model: CostModel,
        block_size: usize,
        capacity_provider: Arc<dyn WorkerCapacityProvider>,
    ) -> Self {
        let initial_capacity = config.capacity_override.unwrap_or(1.0);
        let ta = ThunderAgentState::new(config.thunderagent.clone());
        Self {
            config,
            cost_model,
            block_size,
            state: Mutex::new(DuruInnerState {
                ta,
                live_u: LiveU::new(initial_capacity),
                history: SessionBlockHistory::default(),
                requests: HashMap::new(),
            }),
            capacity_provider,
            cached_capacity: Mutex::new(None),
            recheck: OnceLock::new(),
        }
    }

    fn capacities(&self) -> Arc<WorkerCapacitySnapshot> {
        let now = Instant::now();
        let mut cache = self.cached_capacity.lock();
        if let Some(entry) = cache.as_ref()
            && now.saturating_duration_since(entry.captured_at) < CAPACITY_SNAPSHOT_TTL
        {
            return Arc::clone(&entry.snapshot);
        }
        let snapshot = self.capacity_provider.snapshot();
        *cache = Some(CachedCapacity {
            snapshot: Arc::clone(&snapshot),
            captured_at: now,
        });
        snapshot
    }

    fn notify_recheck(&self) {
        if let Some(recheck) = self.recheck.get() {
            recheck.notify();
        }
    }

    fn resolve_root_id(&self, session: &SessionContext) -> String {
        if let Some(values) = session.agent_headers().get(&self.config.root_header)
            && let Some(first) = values.iter().find(|value| !value.trim().is_empty())
        {
            return first.trim().to_owned();
        }
        if let Some(parent) = session.parent_session_id()
            && !parent.trim().is_empty()
        {
            return parent.trim().to_owned();
        }
        session.session_id().to_owned()
    }
}

pub struct DuruClassifier {
    inner: Arc<SharedState>,
}

impl DuruClassifier {
    pub fn with_capacity_provider(
        config: DuruConfig,
        cost_model: CostModel,
        block_size: usize,
        capacity_provider: Arc<dyn WorkerCapacityProvider>,
    ) -> Self {
        Self {
            inner: Arc::new(SharedState::new(
                config,
                cost_model,
                block_size,
                capacity_provider,
            )),
        }
    }
}

#[async_trait]
impl RequestClassifier for DuruClassifier {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::NONE
    }

    fn required_request_inputs(&self) -> RequestInputs {
        RequestInputs::OUTPUT_HASHES
    }

    fn classify(
        &mut self,
        mut request: ClassifyRequest,
        _workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        let info = request.info();
        let Some(session) = info.session_context() else {
            return Ok(request);
        };
        let Some(request_id) = info.request_id().map(str::to_owned) else {
            return Err(
                Box::new(DuruClassifierError::MissingRequestId) as Box<RequestClassifierError>
            );
        };
        let session_id = session.session_id().to_owned();
        let root_id = self.inner.resolve_root_id(session);
        let session_final = session.session_final() == Some(true);
        let prompt_tokens = info.isl_tokens();
        let prompt_hashes = request
            .sequence_hashes()
            .map(<[u64]>::to_vec)
            .unwrap_or_default();
        let progress = request.progress().clone();
        let registration = RequestRegistration::new(
            request_id.clone(),
            session_id.clone(),
            prompt_tokens,
            progress.clone(),
            session_final,
        )
        .with_pinned_worker(info.pinned_worker());

        let now = Instant::now();
        let ingress_score = {
            let mut inner = self.inner.state.lock();
            inner
                .ta
                .register(registration, now)
                .map_err(|error| Box::new(error) as Box<RequestClassifierError>)?;
            let standalone_cached_tokens = inner.history.begin_turn(
                &session_id,
                &prompt_hashes,
                prompt_tokens,
                self.inner.block_size,
                now,
            );
            inner.live_u.ensure_agent(&root_id, &session_id, now);
            let score = inner.live_u.effective_score(
                &root_id,
                prompt_tokens,
                standalone_cached_tokens,
                &self.inner.cost_model,
                self.inner.config.prefill_budget,
            );
            inner.requests.insert(
                request_id,
                RequestMeta {
                    root_id,
                    session_id: session_id.clone(),
                    prompt_tokens,
                    standalone_cached_tokens,
                    prompt_hashes,
                    session_final,
                    progress,
                },
            );
            score
        };

        if let Some(priority) = self.inner.config.quantize_priority(ingress_score) {
            request.set_backend_priority(priority);
        }

        request.set_lane_key(&session_id);
        Ok(request)
    }

    async fn on_event(&mut self, event: ClassifyEvent) {
        let now = Instant::now();
        let capacities = self.inner.capacities();
        let should_notify = {
            let mut inner = self.inner.state.lock();
            match &event {
                ClassifyEvent::Completed {
                    request_id,
                    context_tokens,
                    ..
                } => {
                    if let Some(meta) = inner.requests.remove(request_id) {
                        let observed = context_tokens
                            .unwrap_or_else(|| meta.progress.context_tokens())
                            .max(meta.prompt_tokens);
                        let estimated_secs = self.inner.cost_model.estimate_request_work_secs(
                            meta.prompt_tokens,
                            meta.standalone_cached_tokens,
                            observed,
                            self.inner.config.prefill_budget,
                        );
                        if estimated_secs > 0.0 {
                            inner.live_u.record_work(&meta.root_id, estimated_secs, now);
                        }
                        let output_hashes = meta.progress.output_sequence_hashes();
                        inner.history.finish_turn(
                            &meta.session_id,
                            &meta.prompt_hashes,
                            &output_hashes,
                            true,
                            meta.session_final,
                            now,
                        );
                        if meta.session_final {
                            inner.live_u.end_agent(&meta.session_id, now);
                        }
                    }
                }
                ClassifyEvent::Aborted { request_id, .. } => {
                    if let Some(meta) = inner.requests.remove(request_id) {
                        let observed = meta.progress.context_tokens();
                        let generated = observed > meta.prompt_tokens;
                        if generated {
                            let estimated_secs = self.inner.cost_model.estimate_request_work_secs(
                                meta.prompt_tokens,
                                meta.standalone_cached_tokens,
                                observed,
                                self.inner.config.prefill_budget,
                            );
                            if estimated_secs > 0.0 {
                                inner.live_u.record_work(&meta.root_id, estimated_secs, now);
                            }
                        }
                        let output_hashes = if generated {
                            meta.progress.output_sequence_hashes()
                        } else {
                            Vec::new()
                        };
                        inner.history.finish_turn(
                            &meta.session_id,
                            &meta.prompt_hashes,
                            &output_hashes,
                            generated,
                            meta.session_final,
                            now,
                        );
                        if meta.session_final {
                            inner.live_u.end_agent(&meta.session_id, now);
                        }
                    }
                }
                ClassifyEvent::Sent { .. } | ClassifyEvent::Responding { .. } | _ => {}
            }
            let freed = inner.ta.on_event(event, &capacities, now);
            freed || inner.ta.has_queued_requests()
        };
        if should_notify {
            self.inner.notify_recheck();
        }
    }

    fn dispatch_gate(&self) -> Option<Arc<dyn DispatchGate>> {
        Some(Arc::new(DuruGate {
            inner: Arc::clone(&self.inner),
        }))
    }
}

struct DuruGate {
    inner: Arc<SharedState>,
}

impl DispatchGate for DuruGate {
    fn attach(&self, recheck: DispatchRecheck) {
        let _ = self.inner.recheck.set(recheck);
    }

    fn check(&self, head: &DispatchHead<'_>) -> DispatchDecision {
        let info = head.info();
        let (Some(request_id), Some(_)) = (info.request_id(), info.session_context()) else {
            return DispatchDecision::go(None);
        };
        let capacities = self.inner.capacities();
        let now = Instant::now();
        let mut inner = self.inner.state.lock();

        if inner.ta.is_immediate_admission(request_id) {
            return inner.ta.check(request_id, &capacities, now);
        }

        let dynamic_capacity = self
            .inner
            .config
            .capacity_override
            .unwrap_or_else(|| capacities.live_worker_count().max(1) as f64);
        inner.live_u.set_capacity(dynamic_capacity, now);

        let heads = inner.ta.queued_admission_heads();
        if heads.is_empty() {
            return inner.ta.check(request_id, &capacities, now);
        }

        let has_established_waiters = heads.iter().any(|(_, _, _, first)| !*first);
        let new_program_ceiling = has_established_waiters.then(|| inner.ta.resume_ceiling());

        let mut ranked: Vec<(String, Instant, Option<f64>)> = heads
            .into_iter()
            .map(|(req_id, session_id, registered_at, _first)| {
                let (root_id, prompt_tokens, standalone_cached_tokens) = inner
                    .requests
                    .get(&req_id)
                    .map(|meta| {
                        (
                            meta.root_id.as_str(),
                            meta.prompt_tokens,
                            meta.standalone_cached_tokens,
                        )
                    })
                    .unwrap_or((session_id.as_str(), 1, 0));
                let score = inner.live_u.effective_score(
                    root_id,
                    prompt_tokens,
                    standalone_cached_tokens,
                    &self.inner.cost_model,
                    self.inner.config.prefill_budget,
                );
                (req_id, registered_at, score)
            })
            .collect();

        ranked.sort_by(|a, b| DuruPolicy::cmp_candidates(a.2, a.1, &a.0, b.2, b.1, &b.0));

        // Pick the highest-U candidate that can dispatch (normal fit or alpha exception).
        // Lower-U candidates that fit only win as backfill when higher-U candidates do not fit.
        for (candidate_id, _arrival, score) in ranked {
            let decision = inner.ta.check_with_policy(
                &candidate_id,
                &capacities,
                now,
                new_program_ceiling,
                false,
                false,
            );
            if let DispatchDecision::Go { target, .. } = decision {
                return if candidate_id == request_id {
                    DispatchDecision::Go {
                        target,
                        backend_priority: self.inner.config.quantize_priority(score),
                    }
                } else {
                    DispatchDecision::Hold {
                        until: inner.ta.next_retention_expiry(),
                    }
                };
            }
            if DuruPolicy::may_force_admit(self.inner.config.alpha, score) {
                let forced = inner.ta.check_with_policy(
                    &candidate_id,
                    &capacities,
                    now,
                    new_program_ceiling,
                    true,
                    false,
                );
                if let DispatchDecision::Go { target, .. } = forced {
                    return if candidate_id == request_id {
                        DispatchDecision::Go {
                            target,
                            backend_priority: self.inner.config.quantize_priority(score),
                        }
                    } else {
                        DispatchDecision::Hold {
                            until: inner.ta.next_retention_expiry(),
                        }
                    };
                }
            }
        }

        DispatchDecision::Hold {
            until: inner.ta.next_retention_expiry(),
        }
    }

    fn dispatched(&self, head: &DispatchHead<'_>, target: Option<WorkerWithDpRank>) {
        let Some(request_id) = head.info().request_id() else {
            return;
        };
        let capacities = self.inner.capacities();
        let has_remaining = {
            let mut inner = self.inner.state.lock();
            inner
                .ta
                .dispatched(request_id, target, &capacities, Instant::now());
            inner.ta.has_queued_requests()
        };
        if has_remaining {
            self.inner.notify_recheck();
        }
    }
}

pub(crate) fn request_classifier_provider(
    parameters: &RequestClassifierParameters,
) -> Result<RequestClassifierFactory, RequestClassifierProviderError> {
    let config: DuruConfig = parameters.deserialize()?;
    config
        .validate()
        .map_err(|error| RequestClassifierProviderError::new(error.to_string()))?;
    let cost_model = match &config.calibration_path {
        Some(path) => CostModel::Calibrated(
            CalibrationTables::from_file(path)
                .map_err(|error| RequestClassifierProviderError::new(error.to_string()))?,
        ),
        None => CostModel::LinearFallback {
            prefill_ms_per_token: config.fallback_prefill_ms_per_token,
            decode_ms_per_step: config.fallback_decode_ms_per_step,
        },
    };
    Ok(Arc::new(move |context| {
        Box::new(DuruClassifier::with_capacity_provider(
            config.clone(),
            cost_model.clone(),
            context.block_size() as usize,
            capacity_provider(context),
        ))
    }))
}

#[cfg(test)]
mod tests {
    use dynamo_kv_router::plugins::testing::{classify, classify_request, with_sequence_hashes};

    use super::*;

    fn test_classifier(config: DuruConfig) -> DuruClassifier {
        let workers = vec![WorkerWithDpRank::new(1, 0)];
        let snapshot = Arc::new(
            WorkerCapacitySnapshot::new([(WorkerWithDpRank::new(1, 0), 10_000)])
                .with_live_workers(workers),
        );
        let cost_model = CostModel::LinearFallback {
            prefill_ms_per_token: config.fallback_prefill_ms_per_token,
            decode_ms_per_step: config.fallback_decode_ms_per_step,
        };
        DuruClassifier::with_capacity_provider(
            config,
            cost_model,
            16,
            Arc::new(move || Arc::clone(&snapshot)),
        )
    }

    #[tokio::test]
    async fn standalone_block_history_credits_only_uncached_work() {
        let mut classifier = test_classifier(DuruConfig::default());
        assert_eq!(
            classifier.required_request_inputs(),
            RequestInputs::OUTPUT_HASHES
        );

        let worker = WorkerWithDpRank::new(1, 0);
        let session = SessionContext::new("s1".into(), None, None, None);

        // Turn 1: 32 prompt tokens (2 blocks) -> cold, 0 standalone cached.
        let req1 = with_sequence_hashes(
            classify_request(32, Some("r1"), Some(session.clone()), None),
            &[100, 200],
        );
        classify(&mut classifier, req1).unwrap();
        classifier
            .on_event(ClassifyEvent::Sent {
                request_id: "r1".into(),
                worker,
            })
            .await;
        classifier
            .on_event(ClassifyEvent::Completed {
                request_id: "r1".into(),
                worker,
                context_tokens: Some(48),
            })
            .await;

        // Turn 2: 48 prompt tokens reusing the first 2 blocks (32 tokens) -> only 16 uncached.
        let req2 = with_sequence_hashes(
            classify_request(48, Some("r2"), Some(session), None),
            &[100, 200, 300],
        );
        classify(&mut classifier, req2).unwrap();
        {
            let inner = classifier.inner.state.lock();
            assert_eq!(inner.requests["r2"].standalone_cached_tokens, 32);
        }
    }

    #[test]
    fn dispatch_time_priority_is_quantized_and_clamped() {
        let config = DuruConfig {
            backend_priority_scale: Some(100.0),
            backend_priority_min: 10,
            backend_priority_max: 500,
            ..DuruConfig::default()
        };
        assert_eq!(config.quantize_priority(Some(0.01)), Some(10));
        assert_eq!(config.quantize_priority(Some(2.5)), Some(250));
        assert_eq!(config.quantize_priority(Some(99.0)), Some(500));
        assert_eq!(config.quantize_priority(None), None);
    }
}
