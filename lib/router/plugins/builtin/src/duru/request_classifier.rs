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
    session_final: bool,
    progress: RequestProgress,
}

struct CachedCapacity {
    snapshot: Arc<WorkerCapacitySnapshot>,
    captured_at: Instant,
}

struct CachedGateDecision {
    epoch: u64,
    winner: Option<(String, Option<WorkerWithDpRank>, Option<i32>)>,
    hold_until: Option<Instant>,
    valid_until: Instant,
}

struct DuruInnerState {
    ta: ThunderAgentState,
    live_u: LiveU,
    history: SessionBlockHistory,
    requests: HashMap<String, RequestMeta>,
    epoch: u64,
    cached_gate: Option<CachedGateDecision>,
}

impl DuruInnerState {
    fn invalidate_gate_cache(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.cached_gate = None;
    }

    fn sync_expired_programs(&mut self, now: Instant) {
        if !self.ta.expire_retained_programs_list(now).is_empty() {
            self.invalidate_gate_cache();
        }
    }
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
                epoch: 0,
                cached_gate: None,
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

    fn explicit_root<'a>(&self, session: &'a SessionContext) -> Option<&'a str> {
        let header = self.config.root_header.as_deref()?;
        session
            .agent_headers()
            .get(header)?
            .iter()
            .map(|value| value.trim())
            .find(|value| !value.is_empty())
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
        let session_final = session.session_final() == Some(true);
        let prompt_tokens = info.isl_tokens();
        let progress = request.progress().clone();
        let prompt_hashes = progress.prompt_sequence_hashes().unwrap_or_default();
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
            inner.sync_expired_programs(now);
            inner
                .ta
                .register(registration, now)
                .map_err(|error| Box::new(error) as Box<RequestClassifierError>)?;
            let standalone_cached_tokens = inner.history.begin_turn(
                &session_id,
                prompt_hashes,
                prompt_tokens,
                self.inner.block_size,
                now,
            );
            let root_id = inner
                .history
                .resolve_root_id(session, self.inner.explicit_root(session));
            inner.live_u.start_request(&root_id, &session_id, now);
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
                    session_final,
                    progress,
                },
            );
            inner.invalidate_gate_cache();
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
            inner.sync_expired_programs(now);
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
                            meta.progress.prompt_sequence_hashes().unwrap_or_default(),
                            &output_hashes,
                            true,
                            meta.session_final,
                            now,
                        );
                        inner
                            .live_u
                            .finish_request(&meta.root_id, &meta.session_id, now);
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
                            meta.progress.prompt_sequence_hashes().unwrap_or_default(),
                            &output_hashes,
                            generated,
                            meta.session_final,
                            now,
                        );
                        inner
                            .live_u
                            .finish_request(&meta.root_id, &meta.session_id, now);
                    }
                }
                ClassifyEvent::Sent { .. } | ClassifyEvent::Responding { .. } | _ => {}
            }
            let freed = inner
                .ta
                .on_event_without_greedy_resume(event, &capacities, now);
            inner.sync_expired_programs(now);
            inner.invalidate_gate_cache();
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
        inner.sync_expired_programs(now);

        if inner.ta.is_immediate_admission(request_id) {
            return inner.ta.check(request_id, &capacities, now);
        }

        if let Some(cached) = inner.cached_gate.as_ref()
            && cached.epoch == inner.epoch
            && now < cached.valid_until
        {
            if let Some((winner_id, target, priority)) = &cached.winner
                && winner_id == request_id
            {
                return DispatchDecision::Go {
                    target: *target,
                    backend_priority: *priority,
                };
            }
            return DispatchDecision::Hold {
                until: cached.hold_until,
            };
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

        let mut next_alpha_wake: Option<Instant> = None;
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
                if let Some(alpha) = self.inner.config.alpha
                    && !DuruPolicy::may_force_admit(Some(alpha), score)
                {
                    let lookahead = self.inner.cost_model.next_five_secs(
                        prompt_tokens,
                        standalone_cached_tokens,
                        self.inner.config.prefill_budget,
                    );
                    if let Some(crossing) = inner
                        .live_u
                        .next_alpha_crossing(root_id, lookahead, alpha, now)
                    {
                        next_alpha_wake =
                            Some(next_alpha_wake.map_or(crossing, |cur| cur.min(crossing)));
                    }
                }
                (req_id, registered_at, score)
            })
            .collect();

        ranked.sort_by(|a, b| DuruPolicy::cmp_candidates(a.2, a.1, &a.0, b.2, b.1, &b.0));

        let mut hold_until = inner.ta.next_retention_expiry();
        if let Some(alpha_at) = next_alpha_wake {
            hold_until = Some(hold_until.map_or(alpha_at, |cur| cur.min(alpha_at)));
        }

        // Pick the highest-U candidate that can dispatch (normal fit, resume timeout, or alpha
        // exception). Lower-U candidates that fit only win as backfill when higher-U candidates
        // do not fit.
        let mut winner: Option<(String, Option<WorkerWithDpRank>, Option<i32>)> = None;
        for (candidate_id, _arrival, score) in ranked {
            let decision = inner.ta.check_with_policy(
                &candidate_id,
                &capacities,
                now,
                new_program_ceiling,
                false,
                true,
            );
            match decision {
                DispatchDecision::Go { target, .. } => {
                    winner = Some((
                        candidate_id,
                        target,
                        self.inner.config.quantize_priority(score),
                    ));
                    break;
                }
                DispatchDecision::Hold { until } => {
                    if let Some(until) = until {
                        hold_until = Some(hold_until.map_or(until, |cur| cur.min(until)));
                    }
                }
            }
            if DuruPolicy::may_force_admit(self.inner.config.alpha, score) {
                let forced = inner.ta.check_with_policy(
                    &candidate_id,
                    &capacities,
                    now,
                    new_program_ceiling,
                    true,
                    true,
                );
                if let DispatchDecision::Go { target, .. } = forced {
                    winner = Some((
                        candidate_id,
                        target,
                        self.inner.config.quantize_priority(score),
                    ));
                    break;
                }
            }
        }

        let valid_until = {
            let snapshot_until = now + CAPACITY_SNAPSHOT_TTL;
            hold_until.map_or(snapshot_until, |until| snapshot_until.min(until))
        };
        let decision = match &winner {
            Some((winner_id, target, priority)) if winner_id == request_id => {
                DispatchDecision::Go {
                    target: *target,
                    backend_priority: *priority,
                }
            }
            _ => DispatchDecision::Hold { until: hold_until },
        };
        let epoch = inner.epoch;
        inner.cached_gate = Some(CachedGateDecision {
            epoch,
            winner,
            hold_until,
            valid_until,
        });
        decision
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
            inner.invalidate_gate_cache();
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
    use dynamo_kv_router::plugins::testing::{classify, classify_request};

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
        use dynamo_kv_router::scheduling::config::RouterQueuePolicy;
        use dynamo_kv_router::scheduling::{PolicyProfile, ScheduleMode};
        use dynamo_kv_router::test_utils::{local_test_scheduler, test_schedule_request};
        use dynamo_scheduler::ScheduleRequest;
        use tokio_util::sync::CancellationToken;

        let classifier = test_classifier(DuruConfig::default());
        assert_eq!(
            classifier.required_request_inputs(),
            RequestInputs::OUTPUT_HASHES
        );
        let shared = Arc::clone(&classifier.inner);
        let cancel = CancellationToken::new();
        let (scheduler, _configs) = local_test_scheduler(
            HashMap::from([(1, Default::default())]),
            PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs),
            16,
            cancel.clone(),
        );
        assert!(scheduler.install_request_classifier(Box::new(classifier), cancel.clone()));
        let turn = |id: &str, tokens| ScheduleRequest {
            session_context: Some(SessionContext::new("s1".into(), None, None, None)),
            // The logical history is available even when load tracking supplies no hashes.
            token_seq: None,
            ..test_schedule_request(
                ScheduleMode::TrackedWithLifecycle {
                    request_id: id.into(),
                },
                tokens,
            )
        };

        // Turn 1: 32 prompt tokens (2 blocks) -> cold, 0 standalone cached.
        let mut first = scheduler.begin_request_lifecycle("r1").unwrap().unwrap();
        first.observe_prompt_sequence_hashes(vec![100, 200]);
        scheduler
            .schedule_request_admitted(turn("r1", 32))
            .await
            .unwrap();
        first.sent(WorkerWithDpRank::new(1, 0));
        first.observe_context_tokens(48);
        first.observe_output_sequence_hashes([300]);
        first.complete();
        tokio::time::timeout(Duration::from_secs(5), async {
            while shared.state.lock().requests.contains_key("r1") {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("classifier should process the first completion");

        // Turn 2: 64 prompt tokens reusing the first 3 blocks (48 tokens) -> only 16 uncached.
        let mut second = scheduler.begin_request_lifecycle("r2").unwrap().unwrap();
        second.observe_prompt_sequence_hashes(vec![100, 200, 300, 400]);
        scheduler
            .schedule_request_admitted(turn("r2", 64))
            .await
            .unwrap();
        assert_eq!(
            shared.state.lock().requests["r2"].standalone_cached_tokens,
            48
        );
        cancel.cancel();
    }

    #[tokio::test(start_paused = true)]
    async fn entitlement_counts_a_session_until_its_last_request_ends() {
        let mut classifier = test_classifier(DuruConfig {
            capacity_override: Some(4.0),
            ..DuruConfig::default()
        });
        let session = SessionContext::new("agent".into(), None, None, None);
        let request = |id| classify_request(32, Some(id), Some(session.clone()), None);
        classify(&mut classifier, request("first")).unwrap();
        classify(&mut classifier, request("queued")).unwrap();

        tokio::time::advance(Duration::from_secs(2)).await;
        classifier
            .on_event(ClassifyEvent::Completed {
                request_id: "first".into(),
                worker: WorkerWithDpRank::new(1, 0),
                context_tokens: Some(48),
            })
            .await;
        let after_first = classifier
            .inner
            .state
            .lock()
            .live_u
            .measured("agent")
            .unwrap();

        tokio::time::advance(Duration::from_secs(2)).await;
        classifier
            .on_event(ClassifyEvent::Aborted {
                request_id: "queued".into(),
                worker: None,
                error: None,
            })
            .await;
        // Both intervals count once, including the interval spent only in the queue.
        let after_abort = classifier
            .inner
            .state
            .lock()
            .live_u
            .measured("agent")
            .unwrap();
        assert_eq!(after_abort, 2.0 * after_first);

        // The non-final session makes a tool call before it needs the model again.
        tokio::time::advance(Duration::from_secs(10)).await;
        classify(&mut classifier, request("next")).unwrap();
        assert_eq!(
            classifier.inner.state.lock().live_u.measured("agent"),
            Some(after_abort)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn nested_sessions_inherit_the_stored_root_unless_an_explicit_root_is_supplied() {
        let mut classifier = test_classifier(DuruConfig {
            root_header: Some("x-root".into()),
            ..DuruConfig::default()
        });
        let submit = |classifier: &mut DuruClassifier,
                      id: &str,
                      agent: &str,
                      parent: Option<&str>,
                      root: Option<&str>| {
            let mut session =
                SessionContext::new(agent.into(), parent.map(str::to_owned), None, None);
            if let Some(root) = root {
                session = session.with_agent_headers(Arc::new(
                    [("x-root".to_owned(), vec![root.to_owned()])].into(),
                ));
            }
            classify(
                classifier,
                classify_request(32, Some(id), Some(session), None),
            )
            .unwrap();
            classifier.inner.state.lock().requests[id].root_id.clone()
        };
        assert_eq!(submit(&mut classifier, "a1", "A", None, None), "A");
        assert_eq!(submit(&mut classifier, "b1", "B", Some("A"), None), "A");
        classifier
            .on_event(ClassifyEvent::Completed {
                request_id: "b1".into(),
                worker: WorkerWithDpRank::new(1, 0),
                context_tokens: Some(48),
            })
            .await;
        tokio::time::advance(Duration::from_secs(60)).await;
        assert_eq!(submit(&mut classifier, "c1", "C", Some("B"), None), "A");
        assert_eq!(submit(&mut classifier, "c2", "C", None, None), "A");
        assert_eq!(
            submit(&mut classifier, "d1", "D", Some("C"), Some("other")),
            "other"
        );
        assert_eq!(submit(&mut classifier, "e1", "E", Some("D"), None), "other");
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
