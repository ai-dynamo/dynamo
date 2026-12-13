// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Duru admission inside Dynamo's Rust router, backed by ThunderAgent's reservation ledger.

use super::{
    DuruError,
    accounting::Snapshot,
    events::{EventData, monotonic_seconds},
    history::SessionHistory,
    runtime::{Config, Runtime},
};
use crate::thunderagent::{
    ThunderAgentConfig,
    request_classifier::{
        capacity::{WorkerCapacityProvider, WorkerCapacitySnapshot},
        capacity_provider,
        policy::{AdmissionDecisions, AdmissionPolicy},
        scheduler::{RequestRegistration, State},
    },
};
use async_trait::async_trait;
use dynamo_kv_router::plugins::experimental::dispatch_gate::{
    DispatchDecision, DispatchGate, DispatchHead, DispatchQueueSnapshot, DispatchRecheck,
};
use dynamo_kv_router::plugins::experimental::request_control::{
    RequestClassifierUnavailable, RequestControlHandle,
};
use dynamo_kv_router::plugins::request_classifier::*;
use parking_lot::Mutex;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};
use std::time::Duration;
use tokio::time::Instant;

static NEXT_ROOT: AtomicU64 = AtomicU64::new(1);
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    accounting: Config,
    #[serde(default = "default_alpha")]
    alpha: Option<f64>,
    #[serde(default)]
    thunderagent: ThunderAgentConfig,
}

fn default_alpha() -> Option<f64> {
    Some(1.0)
}

pub(crate) fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), RequestClassifierRegistryError> {
    registry.register_request_classifier(
        "duru",
        Arc::new(|parameters| {
            let config: Parameters = parameters.deserialize()?;
            config
                .thunderagent
                .validate()
                .map_err(|e| RequestClassifierProviderError::new(e.to_string()))?;
            let runtime = Runtime::start_with_alpha(config.accounting, config.alpha)
                .map_err(|e| RequestClassifierProviderError::new(e.to_string()))?;
            Ok(Arc::new(move |context| {
                Box::new(Classifier::new(
                    Arc::clone(&runtime),
                    config.thunderagent.clone(),
                    capacity_provider(context),
                ))
            }))
        }),
    )
}

impl DispatchQueueSnapshot for Snapshot {
    fn generation(&self) -> u64 {
        self.sequence
    }
    fn score(&self, head: &DispatchHead<'_>) -> Option<f64> {
        Some(
            head.info()
                .request_id()
                .and_then(|id| self.requests.get(id))
                .and_then(|r| r.score)
                .unwrap_or(-1.0),
        )
    }
}
impl AdmissionDecisions for Snapshot {
    fn allow_exception(&self, request: &str) -> bool {
        self.fresh(monotonic_seconds())
            && self.admission_alpha.is_some_and(|alpha| {
                self.requests
                    .get(request)
                    .and_then(|r| r.score)
                    .is_some_and(|score| score.is_finite() && score >= alpha)
            })
    }
    fn resume_priority(&self, session: &str) -> Option<(f64, f64)> {
        if !self.fresh(monotonic_seconds()) {
            return None;
        }
        self.program_priorities.get(session).copied()
    }
}
impl AdmissionPolicy for Runtime {
    fn snapshot(&self) -> Arc<dyn AdmissionDecisions> {
        Runtime::snapshot(self)
    }
}

struct Tracked {
    program: String,
    sent: bool,
    dispatched: bool,
    control: RequestControlHandle,
}
struct Session {
    root: String,
    agent: String,
    parent: Option<String>,
    closing: bool,
    ended: bool,
    // Keep the ID until its lifecycle callback, even if a follow-up already
    // collected the finished transcript from the host.
    requests: HashMap<String, Option<RequestProgress>>,
    history: SessionHistory,
}

impl Session {
    fn collect_finished(history: &mut SessionHistory, progress: &mut Option<RequestProgress>) {
        if let Some(request) = progress
            && let Some((end, output)) = request.finished_token_history()
        {
            history.finish_call(
                end,
                request
                    .token_prompt()
                    .map(|(domain, prompt)| (domain, prompt, output)),
            );
            *progress = None;
        }
    }

    fn cached(&mut self, domain: &TokenHistoryDomain, prompt: &[u32], arrival: Instant) -> usize {
        for progress in self.requests.values_mut() {
            Self::collect_finished(&mut self.history, progress);
        }
        self.history.cached(domain, prompt, arrival)
    }

    fn finish(&mut self, id: &str) {
        if let Some(mut progress) = self.requests.remove(id) {
            Self::collect_finished(&mut self.history, &mut progress);
            if progress.is_some() {
                // A host can abort classification before publishing a transcript.
                self.history.finish_call(Instant::now(), None);
            }
        }
    }
}

struct Inner {
    runtime: Arc<Runtime>,
    ledger: Mutex<State>,
    capacity: Arc<dyn WorkerCapacityProvider>,
    cache: Mutex<Option<(Instant, Arc<WorkerCapacitySnapshot>)>>,
    requests: Mutex<HashMap<String, Tracked>>,
}
impl Inner {
    fn capacities(&self) -> Arc<WorkerCapacitySnapshot> {
        let now = Instant::now();
        let mut cache = self.cache.lock();
        if let Some((at, value)) = &*cache
            && now.duration_since(*at) < Duration::from_millis(100)
        {
            return Arc::clone(value);
        }
        let value = self.capacity.snapshot();
        *cache = Some((now, Arc::clone(&value)));
        value
    }
    fn emit(&self, event: EventData) {
        if let Err(error) = self.runtime.emit(event) {
            self.runtime.shared.fail(error);
        }
    }
    fn notify(&self) {
        if let Some(wake) = self.runtime.shared.recheck.get() {
            wake.notify();
        }
    }
}
pub(crate) struct Classifier {
    inner: Arc<Inner>,
    sessions: HashMap<String, Session>,
    roots: HashMap<String, HashSet<String>>,
}
impl Classifier {
    pub(crate) fn new(
        runtime: Arc<Runtime>,
        config: ThunderAgentConfig,
        capacity: Arc<dyn WorkerCapacityProvider>,
    ) -> Self {
        let policy: Arc<dyn AdmissionPolicy> = runtime.clone();
        Self {
            inner: Arc::new(Inner {
                runtime,
                ledger: Mutex::new(State::with_policy(config, Some(policy))),
                capacity,
                cache: Mutex::new(None),
                requests: Mutex::new(HashMap::new()),
            }),
            sessions: HashMap::new(),
            roots: HashMap::new(),
        }
    }
    fn end_session(&mut self, program: &str) {
        let Some(session) = self.sessions.get_mut(program) else {
            return;
        };
        if !session.closing || !session.requests.is_empty() || session.ended {
            return;
        }
        session.ended = true;
        let root = session.root.clone();
        self.inner.ledger.lock().end_program(program);
        self.inner.emit(EventData::AgentEnd {
            program_id: program.into(),
        });
        if self.roots[&root].iter().all(|p| self.sessions[p].ended) {
            self.inner
                .emit(EventData::AgentGroupEnd { root: root.clone() });
            for member in self.roots.remove(&root).unwrap() {
                self.sessions.remove(&member);
            }
        }
    }
}
#[async_trait]
impl RequestClassifier for Classifier {
    fn tracks_token_history(&self) -> bool {
        true
    }
    fn supports_request_control(&self) -> bool {
        true
    }
    fn control_session(
        &mut self,
        session: &SessionContext,
    ) -> Result<Option<Vec<RequestControlHandle>>, Box<RequestClassifierError>> {
        if session.releases_idle_reservation() {
            let program = session.session_id();
            let Some(current) = self.sessions.get(program) else {
                return Ok(None);
            };
            if current.closing || !current.requests.is_empty() {
                return Ok(None);
            }
            self.inner.ledger.lock().end_program(program);
            self.inner.notify();
            return Ok(Some(Vec::new()));
        }
        if session.session_final() != Some(true) {
            return Ok(None);
        }
        let program = session.session_id();
        if program.is_empty() {
            return Err(Box::new(DuruError(
                "session-final requires a session ID".into(),
            )));
        }
        let Some(current) = self.sessions.get_mut(program) else {
            return Ok(Some(Vec::new()));
        };
        current.closing = true;
        let handles = {
            let requests = self.inner.requests.lock();
            current
                .requests
                .keys()
                .filter_map(|id| requests.get(id).map(|r| r.control.clone()))
                .collect()
        };
        self.end_session(program);
        self.inner.notify();
        Ok(Some(handles))
    }
    fn classify(
        &mut self,
        mut request: ClassifyRequest,
        _workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        self.inner
            .runtime
            .check()
            .map_err(|e| RequestClassifierUnavailable(e.to_string()))?;
        let control = request
            .control_handle()
            .ok_or_else(|| DuruError("host does not support request control".into()))?;
        let info = request.info();
        let id = info
            .request_id()
            .ok_or_else(|| DuruError("request ID required".into()))?
            .to_owned();
        let session = info.session_context();
        let program = session.map_or_else(|| id.clone(), |s| s.session_id().to_owned());
        let parent = session
            .and_then(|s| s.parent_session_id())
            .map(str::to_owned);
        if session.is_some_and(|s| s.session_final() == Some(true)) {
            return Err(Box::new(DuruError(
                "session-final must use the host control hook".into(),
            )));
        }
        let final_turn = session.is_none();
        if id.is_empty() || program.is_empty() || info.isl_tokens() == 0 {
            return Err(Box::new(DuruError(
                "nonempty request ID, session ID and token prompt required".into(),
            )));
        }
        if self.sessions.len() >= super::events::MAX_IDENTITIES
            && !self.sessions.contains_key(&program)
        {
            return Err(Box::new(DuruError("session limit exceeded".into())));
        }
        let root = if let Some(current) = self.sessions.get(&program) {
            if current.closing
                || parent
                    .as_ref()
                    .is_some_and(|p| Some(p) != current.parent.as_ref())
            {
                return Err(Box::new(DuruError(
                    "session ended or parent changed".into(),
                )));
            }
            current.root.clone()
        } else if let Some(parent) = &parent {
            let ancestor = self
                .sessions
                .get(parent)
                .filter(|s| !s.closing)
                .ok_or_else(|| DuruError("parent session must be registered and open".into()))?;
            ancestor.root.clone()
        } else {
            format!(
                "duru-{}-{}",
                std::process::id(),
                NEXT_ROOT.fetch_add(1, Ordering::Relaxed)
            )
        };
        let agent = self
            .sessions
            .get(&program)
            .map(|s| s.agent.clone())
            .unwrap_or_else(|| {
                format!(
                    "agent-{}-{}",
                    std::process::id(),
                    NEXT_ROOT.fetch_add(1, Ordering::Relaxed)
                )
            });
        let (domain, prompt) = request.progress().token_prompt().ok_or_else(|| {
            DuruError(
                "standalone accounting requires a single-choice token prompt from the host".into(),
            )
        })?;
        if prompt.len() != info.isl_tokens() {
            return Err(Box::new(DuruError(
                "standalone prompt length differs from ISL".into(),
            )));
        }
        let standalone_cached_tokens = self
            .sessions
            .get_mut(&program)
            .map_or(0, |s| s.cached(domain, prompt, request.ingress_at()));
        let registration = RequestRegistration::new(
            id.clone(),
            program.clone(),
            info.isl_tokens(),
            request.progress().clone(),
            false,
        )
        .with_pinned_worker(info.pinned_worker());
        self.inner
            .ledger
            .lock()
            .register(registration, Instant::now())?;
        if let Err(error) = self.inner.runtime.emit_with_outputs(
            EventData::RequestArrived {
                request_id: id.clone(),
                program_id: program.clone(),
                root: root.clone(),
                agent: agent.clone(),
                prompt_tokens: info.isl_tokens(),
                standalone_cached_tokens,
            },
            Some(request.progress()),
        ) {
            self.inner.ledger.lock().on_event(
                ClassifyEvent::Aborted {
                    request_id: id,
                    worker: None,
                    error: None,
                },
                &self.inner.capacities(),
                Instant::now(),
            );
            return Err(Box::new(RequestClassifierUnavailable(error.to_string())));
        }
        let current = self
            .sessions
            .entry(program.clone())
            .or_insert_with(|| Session {
                root: root.clone(),
                agent,
                parent,
                closing: false,
                ended: false,
                requests: HashMap::new(),
                history: SessionHistory::default(),
            });
        current.history.start_call();
        current
            .requests
            .insert(id.clone(), Some(request.progress().clone()));
        current.closing |= final_turn;
        self.roots
            .entry(root.clone())
            .or_default()
            .insert(program.clone());
        self.inner.requests.lock().insert(
            id,
            Tracked {
                program: program.clone(),
                sent: false,
                dispatched: false,
                control,
            },
        );
        request.set_lane_key(&program);
        Ok(request)
    }
    async fn on_event(&mut self, event: ClassifyEvent) {
        let confirmed_rejection = matches!(&event, ClassifyEvent::Aborted { error: Some(error), .. }
            if error.downcast_ref::<dynamo_error::DynamoError>()
                .is_some_and(|e| e.reason().as_str() == dynamo_error::ErrorReason::REJECTED_BEFORE_EXECUTION));
        let (id, terminal, aborted) = match &event {
            ClassifyEvent::Sent { request_id, .. } => {
                if let Some(r) = self.inner.requests.lock().get_mut(request_id) {
                    r.sent = true;
                }
                (request_id.clone(), false, false)
            }
            ClassifyEvent::Completed { request_id, .. } => (request_id.clone(), true, false),
            ClassifyEvent::Aborted { request_id, .. } => (request_id.clone(), true, true),
            _ => return,
        };
        let capacities = self.inner.capacities();
        self.inner
            .ledger
            .lock()
            .on_event(event, &capacities, Instant::now());
        if terminal {
            let tracked = self.inner.requests.lock().remove(&id);
            if let Some(tracked) = tracked {
                if tracked.dispatched
                    && (confirmed_rejection
                        || (!tracked.sent && !tracked.control.dispatch_started()))
                {
                    self.inner.emit(EventData::RequestDispatchRejected {
                        request_id: id.clone(),
                    });
                }
                if let Some(session) = self.sessions.get_mut(&tracked.program) {
                    session.finish(&id);
                }
                self.inner.emit(if aborted {
                    EventData::RequestFailed { request_id: id }
                } else {
                    EventData::RequestCompleted { request_id: id }
                });
                self.end_session(&tracked.program);
            }
        }
        self.inner.notify();
    }
    fn dispatch_gate(&self) -> Option<Arc<dyn DispatchGate>> {
        Some(Arc::new(Gate(Arc::clone(&self.inner))))
    }
}
struct Gate(Arc<Inner>);
impl DispatchGate for Gate {
    fn check(&self, head: &DispatchHead<'_>) -> DispatchDecision {
        let Some(id) = head.info().request_id() else {
            return DispatchDecision::Hold { until: None };
        };
        let snapshot = self.0.runtime.snapshot();
        if !snapshot.fresh(monotonic_seconds()) || self.0.runtime.check().is_err() {
            return DispatchDecision::Hold { until: None };
        }
        // Normal reservations do not need a request score. Requiring its arrival
        // in the snapshot stalls every new turn behind the slowest worker clock.
        // The ledger still requires a fresh, request-bound score for exceptions.
        let capacities = self.0.capacities();
        self.0.ledger.lock().check(id, &capacities, Instant::now())
    }
    fn dispatched(&self, head: &DispatchHead<'_>, target: Option<WorkerWithDpRank>) {
        let Some(id) = head.info().request_id() else {
            return;
        };
        if let Some(request) = self.0.requests.lock().get_mut(id) {
            if request.dispatched {
                return;
            }
            request.dispatched = true;
            self.0.emit(EventData::RequestDispatched {
                request_id: id.into(),
            });
        }
        let capacities = self.0.capacities();
        if self
            .0
            .ledger
            .lock()
            .dispatched(id, target, &capacities, Instant::now())
        {
            self.0.notify();
        }
    }
    fn queue_snapshot(&self) -> Option<Arc<dyn DispatchQueueSnapshot>> {
        Some(self.0.runtime.snapshot())
    }
    fn failure(&self) -> Option<Arc<RequestClassifierError>> {
        self.0.runtime.shared.failure.read().as_ref().map(|e| {
            Arc::new(RequestClassifierUnavailable(e.to_string())) as Arc<RequestClassifierError>
        })
    }
    fn attach(&self, recheck: DispatchRecheck) {
        if self.0.runtime.shared.recheck.set(recheck).is_err() {
            self.0.runtime.shared.fail(DuruError(
                "one Duru accounting runtime supports one router instance".into(),
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::duru::accounting::RequestScore;

    #[test]
    fn alpha_requires_fresh_request_bound_valid_score() {
        let mut snapshot = Snapshot {
            sequence: 1,
            observation_time: monotonic_seconds(),
            admission_alpha: Some(1.0),
            ..Default::default()
        };
        snapshot.requests.insert(
            "queued".into(),
            RequestScore {
                root: "root".into(),
                agent: "agent".into(),
                program_id: "session".into(),
                arrival: 0.0,
                measured: Some(0.5),
                score: Some(1.0),
            },
        );
        assert!(snapshot.allow_exception("queued"));
        assert!(!snapshot.allow_exception("unknown"));
        snapshot.requests.get_mut("queued").unwrap().score = Some(0.99);
        assert!(!snapshot.allow_exception("queued"));
        snapshot.requests.get_mut("queued").unwrap().score = Some(f64::INFINITY);
        assert!(!snapshot.allow_exception("queued"));
        snapshot.requests.get_mut("queued").unwrap().score = Some(2.0);
        snapshot.observation_time -= 3.0;
        assert!(!snapshot.allow_exception("queued"));
        snapshot.observation_time = monotonic_seconds();
        snapshot.admission_alpha = None;
        assert!(!snapshot.allow_exception("queued"));
    }
}
