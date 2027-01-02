// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! ThunderAgent on the router's dispatch gate.
//!
//! The classifier records each session request and returns at once; the gate decides, head by
//! head, whether a queued turn may go and where; lifecycle events settle the ledger. The router
//! queue keeps the waiting turns, in per-session lanes it keys by session id, so a held session blocks only itself.

mod capacity;
pub(crate) mod scheduler;

pub use capacity::{WorkerCapacityProvider, WorkerCapacitySnapshot};

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use tokio::time::Instant;

use async_trait::async_trait;
use dynamo_kv_router::plugins::experimental::dispatch_gate::{
    DispatchDecision, DispatchGate, DispatchHead, DispatchRecheck,
};
use dynamo_kv_router::plugins::request_classifier::*;
use parking_lot::Mutex;
use thiserror::Error;

use self::scheduler::{RequestRegistration, ResumePolicy, State};
use super::{ConfigError, ThunderAgentConfig};

/// How long one capacity snapshot serves gate checks before it is rebuilt from the host's
/// worker view. Checks run once per queue head per dispatch pass; rebuilding per check would
/// allocate per head.
const CAPACITY_SNAPSHOT_TTL: Duration = Duration::from_millis(100);

pub(crate) fn capacity_provider(
    context: RequestClassifierContext,
) -> Arc<dyn WorkerCapacityProvider> {
    struct ContextCapacityProvider(RequestClassifierContext);
    impl WorkerCapacityProvider for ContextCapacityProvider {
        fn snapshot(&self) -> Arc<WorkerCapacitySnapshot> {
            let context = &self.0;
            // The host changes the block size when it rebuilds the worker pool.
            let block_size = u64::from(context.block_size());
            let workers = context.workers();
            let live_workers = workers.iter().map(|worker| worker.worker());
            let capacities = workers.iter().filter_map(|worker| {
                let total_kv_blocks = worker.total_kv_blocks()?;
                let capacity = total_kv_blocks.saturating_mul(block_size);
                Some((
                    worker.worker(),
                    usize::try_from(capacity).unwrap_or(usize::MAX),
                ))
            });
            Arc::new(
                WorkerCapacitySnapshot::new(capacities)
                    .with_live_workers(live_workers)
                    .with_decode_pool(context.decode_pool()),
            )
        }
        fn on_change(&self, recheck: DispatchRecheck) {
            self.0.on_decode_pool_change(recheck);
        }
    }
    Arc::new(ContextCapacityProvider(context))
}

fn classifier_provider(
    parameters: &RequestClassifierParameters,
) -> Result<RequestClassifierFactory, RequestClassifierProviderError> {
    let config: ThunderAgentConfig = parameters.deserialize()?;
    config
        .validate()
        .map_err(|error| RequestClassifierProviderError::new(error.to_string()))?;

    Ok(Arc::new(move |context| {
        let capacity_provider = capacity_provider(context);
        Box::new(
            ThunderAgentClassifier::new(config.clone(), capacity_provider)
                .expect("ThunderAgent configuration was validated during catalog resolution"),
        )
    }))
}

pub(crate) fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), RequestClassifierRegistryError> {
    registry.register_request_classifier(
        super::THUNDERAGENT_CLASSIFIER_TYPE,
        Arc::new(classifier_provider),
    )
}

#[derive(Debug, Error)]
pub(crate) enum ThunderAgentError {
    #[error("session-aware classification requires a request ID")]
    MissingRequestId,

    #[error("request {0:?} is already active in the ThunderAgent classifier")]
    DuplicateRequestId(String),

    #[error("ThunderAgent is already tracking its configured limit of {limit} requests")]
    RequestLimitExceeded { limit: usize },
}

type CachedCapacitySnapshot = Option<(Instant, Arc<WorkerCapacitySnapshot>)>;

pub(crate) struct WorkerCapacityCache {
    provider: Arc<dyn WorkerCapacityProvider>,
    // The host keeps only a weak reference through its capacity-change callback.
    cached: Arc<Mutex<CachedCapacitySnapshot>>,
}

impl WorkerCapacityCache {
    pub(crate) fn new(provider: Arc<dyn WorkerCapacityProvider>) -> Self {
        Self {
            provider,
            cached: Arc::new(Mutex::new(None)),
        }
    }

    pub(crate) fn watch_changes(&self, recheck: DispatchRecheck) {
        let cached = Arc::downgrade(&self.cached);
        self.provider
            .on_change(DispatchRecheck::new(Arc::new(move || {
                if let Some(cached) = cached.upgrade() {
                    *cached.lock() = None;
                    recheck.notify();
                }
            })));
    }

    pub(crate) fn snapshot(&self) -> Arc<WorkerCapacitySnapshot> {
        let now = Instant::now();
        let mut cache = self.cached.lock();
        if let Some((taken_at, snapshot)) = cache.as_ref()
            && now.saturating_duration_since(*taken_at) < CAPACITY_SNAPSHOT_TTL
        {
            return Arc::clone(snapshot);
        }
        let snapshot = self.provider.snapshot();
        *cache = Some((now, Arc::clone(&snapshot)));
        snapshot
    }
}

struct Inner {
    state: Mutex<State>,
    capacity_cache: WorkerCapacityCache,
    recheck: OnceLock<DispatchRecheck>,
}

impl Inner {
    /// Wakes the router queue so held heads are asked again.
    fn notify(&self) {
        if let Some(recheck) = self.recheck.get() {
            recheck.notify();
        }
    }

    fn on_event(&self, event: ClassifyEvent) {
        let request_id = match &event {
            ClassifyEvent::Sent { request_id, .. }
            | ClassifyEvent::Completed { request_id, .. }
            | ClassifyEvent::Aborted { request_id, .. } => request_id,
            _ => return,
        };
        let debug_enabled = tracing::enabled!(target: "thunderagent", tracing::Level::DEBUG);
        // The snapshot is taken before the ledger lock, so a cache miss, O(workers), does
        // not hold up the actor's `check`.
        let capacities = self.capacity_cache.snapshot();
        let telemetry = {
            let mut state = self.state.lock();
            if !state.requests.contains_key(request_id) {
                return;
            }
            if !state.on_event(event, &capacities, Instant::now()) {
                return;
            }
            debug_enabled.then(|| state.telemetry())
        };
        self.notify();
        if let Some(telemetry) = telemetry {
            tracing::debug!(
                target: "thunderagent",
                programs = telemetry.programs,
                active_programs = telemetry.active_programs,
                paused_programs = telemetry.paused_programs,
                marked_for_pause = telemetry.marked_for_pause,
                in_flight = telemetry.in_flight,
                tracked_requests = telemetry.tracked_requests,
                "ThunderAgent ledger changed"
            );
        }
    }
}

/// Program-aware admission on Dynamo's request-classifier and dispatch-gate seams.
pub struct ThunderAgentClassifier {
    inner: Arc<Inner>,
}

impl ThunderAgentClassifier {
    pub fn new(
        config: ThunderAgentConfig,
        capacity_provider: Arc<dyn WorkerCapacityProvider>,
    ) -> Result<Self, ConfigError> {
        config.validate()?;
        tracing::info!(
            target: "thunderagent",
            resume_timeout_seconds = config.resume_timeout_seconds,
            max_tracked_requests = config.max_tracked_requests,
            "ThunderAgent admission enabled"
        );
        Ok(Self {
            inner: Arc::new(Inner {
                state: Mutex::new(State::new(config, ResumePolicy::Greedy)),
                capacity_cache: WorkerCapacityCache::new(capacity_provider),
                recheck: OnceLock::new(),
            }),
        })
    }
}

#[async_trait]
impl RequestClassifier for ThunderAgentClassifier {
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
                Box::new(ThunderAgentError::MissingRequestId) as Box<RequestClassifierError>
            );
        };
        let session_id = session.session_id().to_owned();
        let registration = RequestRegistration::new(
            request_id,
            session_id.clone(),
            info.isl_tokens(),
            request.progress().clone(),
            session.session_final() == Some(true),
        )
        .with_pinned_worker(info.pinned_worker());
        self.inner
            .state
            .lock()
            .register(registration, Instant::now())
            .map_err(|error| Box::new(error) as Box<RequestClassifierError>)?;
        // A session's turns wait in their own lane, so a turn the gate holds, or a session
        // bound to a full worker, blocks only that session.
        request.set_lane_key(&session_id);
        Ok(request)
    }

    async fn on_event(&mut self, event: ClassifyEvent) {
        self.inner.on_event(event);
    }

    fn dispatch_gate(&self) -> Option<Arc<dyn DispatchGate>> {
        Some(Arc::new(ThunderAgentGate {
            inner: Arc::clone(&self.inner),
        }))
    }
}

struct ThunderAgentGate {
    inner: Arc<Inner>,
}

impl DispatchGate for ThunderAgentGate {
    fn check(&self, head: &DispatchHead<'_>) -> DispatchDecision {
        // `classify` registers only requests with a session, so nothing here knows a
        // sessionless head: it goes without the snapshot or the ledger lock.
        let info = head.info();
        let (Some(request_id), Some(_)) = (info.request_id(), info.session_context()) else {
            return DispatchDecision::go(None);
        };
        let capacities = self.inner.capacity_cache.snapshot();
        self.inner
            .state
            .lock()
            .check(request_id, &capacities, Instant::now(), head)
    }

    fn dispatched(&self, head: &DispatchHead<'_>, target: Option<WorkerWithDpRank>) {
        let info = head.info();
        let (Some(request_id), Some(_)) = (info.request_id(), info.session_context()) else {
            return;
        };
        let capacities = self.inner.capacity_cache.snapshot();
        let changed =
            self.inner
                .state
                .lock()
                .dispatched(request_id, target, &capacities, Instant::now());
        if changed {
            self.inner.notify();
        }
    }

    fn attach(&self, recheck: DispatchRecheck) {
        if self.inner.recheck.set(recheck.clone()).is_ok() {
            self.inner.capacity_cache.watch_changes(recheck);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use dynamo_kv_router::plugins::experimental::dispatch_gate::{
        DispatchDecision, DispatchGate, DispatchHead, DispatchRecheck,
    };
    use dynamo_kv_router::plugins::request_classifier::*;
    use dynamo_kv_router::plugins::testing::{classify, classify_request};

    use super::*;

    fn config() -> ThunderAgentConfig {
        ThunderAgentConfig {
            buffer_per_program: 100,
            ..Default::default()
        }
    }

    fn capacities(values: &[(u64, usize)]) -> Arc<WorkerCapacitySnapshot> {
        let workers: Vec<_> = values
            .iter()
            .map(|&(id, _)| WorkerWithDpRank::new(id, 0))
            .collect();
        Arc::new(
            WorkerCapacitySnapshot::new(
                values
                    .iter()
                    .map(|&(id, capacity)| (WorkerWithDpRank::new(id, 0), capacity)),
            )
            .with_live_workers(workers),
        )
    }

    fn classifier(values: &[(u64, usize)]) -> ThunderAgentClassifier {
        let snapshot = capacities(values);
        ThunderAgentClassifier::new(config(), Arc::new(move || Arc::clone(&snapshot))).unwrap()
    }

    fn session_request(request_id: &str, session_id: &str, tokens: usize) -> ClassifyRequest {
        classify_request(
            tokens,
            Some(request_id),
            Some(SessionContext::new(session_id.into(), None, None, None)),
            None,
        )
    }

    fn head<'a>(
        request_id: &'a str,
        session: &'a SessionContext,
        tokens: usize,
    ) -> DispatchHead<'a> {
        DispatchHead::new(
            Some(request_id),
            Some(session),
            tokens,
            None,
            "default",
            Instant::now(),
        )
    }

    fn attach_counter(gate: &dyn DispatchGate) -> Arc<AtomicUsize> {
        let wakes = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&wakes);
        gate.attach(DispatchRecheck::new(Arc::new(move || {
            counter.fetch_add(1, Ordering::Relaxed);
        })));
        wakes
    }

    #[tokio::test(start_paused = true)]
    async fn capacity_snapshot_refreshes_at_100_ms() {
        let cache =
            WorkerCapacityCache::new(Arc::new(|| Arc::new(WorkerCapacitySnapshot::default())));
        let first = cache.snapshot();
        tokio::time::advance(Duration::from_millis(99)).await;
        assert!(Arc::ptr_eq(&first, &cache.snapshot()));
        tokio::time::advance(Duration::from_millis(1)).await;
        assert!(!Arc::ptr_eq(&first, &cache.snapshot()));
    }

    #[tokio::test(start_paused = true)]
    async fn decode_pool_growth_wakes_a_held_head_and_bypasses_the_snapshot_cache() {
        struct Provider {
            tokens: AtomicUsize,
            recheck: OnceLock<DispatchRecheck>,
        }
        impl WorkerCapacityProvider for Provider {
            fn snapshot(&self) -> Arc<WorkerCapacitySnapshot> {
                Arc::new(
                    WorkerCapacitySnapshot::new([(WorkerWithDpRank::new(1, 0), 1000)])
                        .with_decode_pool(Some(DecodePoolCapacity::new(
                            1,
                            self.tokens.load(Ordering::Relaxed) as u64,
                        ))),
                )
            }
            fn on_change(&self, recheck: DispatchRecheck) {
                self.recheck.set(recheck).unwrap();
            }
        }
        let provider = Arc::new(Provider {
            tokens: AtomicUsize::new(200),
            recheck: OnceLock::new(),
        });
        let mut classifier = ThunderAgentClassifier::new(config(), provider.clone()).unwrap();
        classify(&mut classifier, session_request("r", "s", 400)).unwrap();
        let gate = classifier.dispatch_gate().unwrap();
        let wakes = attach_counter(gate.as_ref());
        let session = SessionContext::new("s".into(), None, None, None);
        let head = head("r", &session, 400);
        assert!(matches!(gate.check(&head), DispatchDecision::Hold { .. }));
        provider.tokens.store(700, Ordering::Relaxed);
        provider.recheck.get().unwrap().notify();
        assert_eq!(wakes.load(Ordering::Relaxed), 1);
        assert_eq!(
            gate.check(&head),
            DispatchDecision::go(Some(WorkerWithDpRank::new(1, 0)))
        );
    }

    #[test]
    fn derives_capacity_and_liveness_from_the_host_context() {
        let context = RequestClassifierContext::new(16, move || {
            vec![
                WorkerInfo::new(
                    WorkerWithDpRank::new(1, 0),
                    WorkerCapacity::new(None, Some(10)),
                ),
                WorkerInfo::new(WorkerWithDpRank::new(2, 0), WorkerCapacity::default()),
            ]
        });
        let snapshot = capacity_provider(context).snapshot();
        assert_eq!(snapshot.capacity(WorkerWithDpRank::new(1, 0)), Some(160));
        assert!(snapshot.is_live(WorkerWithDpRank::new(2, 0)));
        assert!(!snapshot.is_live(WorkerWithDpRank::new(3, 0)));
        assert_eq!(snapshot.decode_pool(), None);

        // A prefill hop also reports the decode pool its requests go on to.
        let decode_pool = DecodePoolCapacity::new(3, 9_000);
        let context = dynamo_kv_router::plugins::testing::prefill_request_classifier_context(
            Arc::new(std::sync::atomic::AtomicU32::new(16)),
            Vec::new,
            move || Some(decode_pool),
        );
        let snapshot = capacity_provider(context).snapshot();
        assert_eq!(snapshot.decode_pool(), Some(decode_pool));
    }

    #[test]
    fn capacity_follows_the_hosts_block_size() {
        let block_size = Arc::new(std::sync::atomic::AtomicU32::new(64));
        let context = dynamo_kv_router::plugins::testing::request_classifier_context(
            Arc::clone(&block_size),
            || {
                vec![WorkerInfo::new(
                    WorkerWithDpRank::new(1, 0),
                    WorkerCapacity::new(None, Some(100)),
                )]
            },
        );
        let provider = capacity_provider(context);
        let worker = WorkerWithDpRank::new(1, 0);
        assert_eq!(provider.snapshot().capacity(worker), Some(6_400));

        // The host rebuilt the pool with a smaller block size.
        block_size.store(32, Ordering::Release);
        assert_eq!(provider.snapshot().capacity(worker), Some(3_200));
    }

    #[tokio::test]
    async fn classify_returns_at_once_and_the_gate_decides() {
        // Room for one 200-token turn plus its buffer, not two.
        let mut classifier = classifier(&[(1, 500)]);
        let gate = classifier
            .dispatch_gate()
            .expect("ThunderAgent exposes a gate");
        let wakes = attach_counter(gate.as_ref());

        // A request without a session passes through untouched.
        let plain = classify_request(10, Some("plain"), None, None);
        assert!(classify(&mut classifier, plain).is_ok());

        let session_a = SessionContext::new("a".into(), None, None, None);
        let session_b = SessionContext::new("b".into(), None, None, None);
        assert!(classify(&mut classifier, session_request("a1", "a", 200)).is_ok());
        assert!(classify(&mut classifier, session_request("b1", "b", 200)).is_ok());

        // a fits; b must wait for room, with a forced-dispatch time.
        assert_eq!(
            gate.check(&head("a1", &session_a, 200)),
            DispatchDecision::go(Some(WorkerWithDpRank::new(1, 0)))
        );
        gate.dispatched(
            &head("a1", &session_a, 200),
            Some(WorkerWithDpRank::new(1, 0)),
        );
        assert!(matches!(
            gate.check(&head("b1", &session_b, 200)),
            DispatchDecision::Hold { until: Some(_) }
        ));
        // Heads the ledger does not know go through.
        assert_eq!(
            gate.check(&DispatchHead::new(
                Some("unknown"),
                None,
                1,
                None,
                "default",
                Instant::now()
            )),
            DispatchDecision::go(None)
        );

        // a's turn ends at 50 context tokens: the ledger changes and the queue is woken for b.
        let before = wakes.load(Ordering::Relaxed);
        classifier
            .on_event(ClassifyEvent::Sent {
                request_id: "a1".into(),
                worker: WorkerWithDpRank::new(1, 0),
            })
            .await;
        classifier
            .on_event(ClassifyEvent::Completed {
                request_id: "a1".into(),
                worker: WorkerWithDpRank::new(1, 0),
                context_tokens: Some(50),
            })
            .await;
        assert!(wakes.load(Ordering::Relaxed) > before);
        assert_eq!(
            gate.check(&head("b1", &session_b, 200)),
            DispatchDecision::go(Some(WorkerWithDpRank::new(1, 0)))
        );
    }

    #[tokio::test]
    async fn classification_requires_a_request_id_for_session_traffic() {
        let mut classifier = classifier(&[(1, 400)]);
        let request = classify_request(
            10,
            None,
            Some(SessionContext::new("a".into(), None, None, None)),
            None,
        );
        let error = classify(&mut classifier, request).unwrap_err();
        assert!(error.to_string().contains("request ID"));
    }

    #[tokio::test]
    async fn a_pinned_request_is_admitted_onto_its_pin() {
        // Both ranks have room for the turn, so without a pin the gate sends it to rank 1.
        let mut classifier = classifier(&[(1, 500), (2, 500)]);
        let gate = classifier
            .dispatch_gate()
            .expect("ThunderAgent exposes a gate");
        let session = SessionContext::new("a".into(), None, None, None);
        let pin = WorkerWithDpRank::new(2, 0);

        let request = classify_request(200, Some("a1"), Some(session.clone()), Some(pin));
        assert!(classify(&mut classifier, request).is_ok());
        assert_eq!(
            gate.check(&head("a1", &session, 200)),
            DispatchDecision::go(Some(pin))
        );

        assert!(classify(&mut classifier, session_request("b1", "b", 200)).is_ok());
        let unpinned = SessionContext::new("b".into(), None, None, None);
        assert_eq!(
            gate.check(&head("b1", &unpinned, 200)),
            DispatchDecision::go(Some(WorkerWithDpRank::new(1, 0)))
        );
    }
}
