// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cold-prefix single-flight coalescing (`prefix_primer`).
//!
//! When an agentic swarm or parallel batch submits multiple requests that share a cold
//! prompt prefix (for example, sibling coding subagents initialized with the same system
//! prompt and repository context), dispatching every sibling before the first finishes
//! prefill forces redundant uncached prefill compute across workers.
//!
//! `prefix_primer` fingerprints each eligible request's leading [`SequenceHash`] blocks:
//! - The first request for a cold prefix dispatches immediately as the **primer**.
//! - Concurrent siblings sharing that prefix are queued in a prefix-keyed lane and held by
//!   the classifier's [`DispatchGate`] until the primer finishes prefill
//!   ([`ClassifyEvent::Responding`] or [`ClassifyEvent::Completed`]) or `max_hold_ms` elapses.
//! - If the primer aborts before completing prefill, the next waiting sibling is promoted
//!   immediately so the lane never stalls waiting for a timeout.
//! - Once primed, siblings wake immediately and (when `guide_to_primed_worker` is enabled)
//!   receive a soft worker selection hint pointing to the worker that warmed the prefix.

mod config;

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, OnceLock};

use async_trait::async_trait;
use dynamo_kv_router::plugins::experimental::dispatch_gate::{
    DispatchDecision, DispatchGate, DispatchHead, DispatchRecheck,
};
use dynamo_kv_router::plugins::request_classifier::*;
use parking_lot::Mutex;
use tokio::time::Instant;
use xxhash_rust::xxh3::Xxh3;

pub use config::PrefixPrimerConfig;

pub const PREFIX_PRIMER_CLASSIFIER_TYPE: &str = "prefix_primer";

fn classifier_provider(
    parameters: &RequestClassifierParameters,
) -> Result<RequestClassifierFactory, RequestClassifierProviderError> {
    let config: PrefixPrimerConfig = parameters.deserialize()?;
    config
        .validate()
        .map_err(|error| RequestClassifierProviderError::new(error.to_string()))?;

    Ok(Arc::new(move |context| {
        Box::new(PrefixPrimerClassifier::new(config.clone(), context))
    }))
}

/// Register the `"prefix_primer"` request classifier.
pub(super) fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), RequestClassifierRegistryError> {
    registry
        .register_request_classifier(PREFIX_PRIMER_CLASSIFIER_TYPE, Arc::new(classifier_provider))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PrefixKey(u64);

impl PrefixKey {
    fn from_hashes(hashes: &[SequenceHash]) -> Self {
        let mut hasher = Xxh3::new();
        for &hash in hashes {
            hasher.update(&hash.to_le_bytes());
        }
        Self(hasher.digest())
    }

    fn lane_name(self) -> String {
        format!("pp:{:016x}", self.0)
    }
}

#[derive(Debug)]
enum PrefixState {
    Priming {
        primer_request_id: String,
        hold_until: Instant,
        waiters: VecDeque<String>,
    },
    Warm {
        worker: WorkerWithDpRank,
        warmed_at: Instant,
    },
}

#[derive(Debug, Default)]
struct PrimerStats {
    primers_started: u64,
    siblings_held: u64,
    prefixes_warmed: u64,
    primers_aborted: u64,
    hold_timeouts: u64,
    warm_hits: u64,
}

struct State {
    prefixes: HashMap<PrefixKey, PrefixState>,
    request_to_prefix: HashMap<String, PrefixKey>,
    stats: PrimerStats,
}

impl State {
    fn new() -> Self {
        Self {
            prefixes: HashMap::new(),
            request_to_prefix: HashMap::new(),
            stats: PrimerStats::default(),
        }
    }

    fn evict_if_full(&mut self, max_tracked: usize, warm_ttl: std::time::Duration, now: Instant) {
        if self.prefixes.len() < max_tracked {
            return;
        }
        // First pass: drop expired warm entries and timed-out empty priming entries.
        self.prefixes.retain(|_, entry| match entry {
            PrefixState::Warm { warmed_at, .. } => {
                now.saturating_duration_since(*warmed_at) < warm_ttl
            }
            PrefixState::Priming {
                hold_until,
                waiters,
                ..
            } => *hold_until > now || !waiters.is_empty(),
        });
        if self.prefixes.len() < max_tracked {
            return;
        }
        // Second pass: evict the oldest warm entry to keep memory strictly bounded.
        let oldest_warm = self
            .prefixes
            .iter()
            .filter_map(|(&key, entry)| match entry {
                PrefixState::Warm { warmed_at, .. } => Some((key, *warmed_at)),
                PrefixState::Priming { .. } => None,
            })
            .min_by_key(|&(_, warmed_at)| warmed_at)
            .map(|(key, _)| key);
        if let Some(key) = oldest_warm {
            self.prefixes.remove(&key);
        }
    }
}

struct Shared {
    config: PrefixPrimerConfig,
    bypass_classes: HashSet<String>,
    context: RequestClassifierContext,
    state: Mutex<State>,
    recheck: OnceLock<DispatchRecheck>,
}

impl Shared {
    fn notify(&self) {
        if let Some(recheck) = self.recheck.get() {
            recheck.notify();
        }
    }

    fn classify_at(&self, mut request: ClassifyRequest, now: Instant) -> ClassifyRequest {
        if let Some(class) = request.policy_class()
            && self.bypass_classes.contains(class)
        {
            return request;
        }
        let Some(request_id) = request.info().request_id().map(str::to_owned) else {
            return request;
        };
        let Some(hashes) = request.sequence_hashes() else {
            return request;
        };
        if hashes.len() < self.config.prefix_blocks {
            return request;
        }

        let isl_tokens = request.info().isl_tokens();
        let uncached_tokens = request.scheduling_cost_tokens();
        let cached_tokens = isl_tokens.saturating_sub(uncached_tokens);
        let prefix_tokens = self
            .config
            .prefix_blocks
            .saturating_mul(self.context.block_size() as usize);

        // Skip short or already-cached prompts: if the radix tree already covers the prefix
        // window, there is no cold-prefix herd to coalesce.
        if uncached_tokens < self.config.min_uncached_tokens || cached_tokens >= prefix_tokens {
            return request;
        }

        let key = PrefixKey::from_hashes(&hashes[..self.config.prefix_blocks]);
        let warm_ttl = self.config.warm_ttl();
        let max_hold = self.config.max_hold();

        let mut state = self.state.lock();
        state.evict_if_full(self.config.max_tracked_prefixes, warm_ttl, now);

        match state.prefixes.get_mut(&key) {
            Some(PrefixState::Warm { worker, warmed_at })
                if now.saturating_duration_since(*warmed_at) < warm_ttl =>
            {
                let target = *worker;
                state.stats.warm_hits += 1;
                drop(state);
                if self.config.guide_to_primed_worker && request.info().pinned_worker().is_none() {
                    request.set_worker_selection_target(target);
                }
                return request;
            }
            Some(PrefixState::Priming {
                hold_until,
                waiters,
                ..
            }) if now < *hold_until => {
                if waiters.len() >= self.config.max_waiters_per_prefix {
                    return request;
                }
                waiters.push_back(request_id.clone());
                state.request_to_prefix.insert(request_id, key);
                state.stats.siblings_held += 1;
                drop(state);
                request.set_lane_key(&key.lane_name());
                return request;
            }
            _ => {}
        }

        // Cold prefix (or expired warm/timed-out priming state): elect this request as primer.
        if state.prefixes.len() >= self.config.max_tracked_prefixes
            && !state.prefixes.contains_key(&key)
        {
            return request;
        }
        state.prefixes.insert(
            key,
            PrefixState::Priming {
                primer_request_id: request_id.clone(),
                hold_until: now + max_hold,
                waiters: VecDeque::new(),
            },
        );
        state.request_to_prefix.insert(request_id, key);
        state.stats.primers_started += 1;
        drop(state);

        // Place the primer in the prefix's lane ahead of subsequent siblings so held siblings
        // wait behind it in one lane without blocking unrelated requests.
        request.set_lane_key(&key.lane_name());
        request
    }

    fn on_event_at(&self, event: ClassifyEvent, now: Instant) {
        let should_notify = match event {
            ClassifyEvent::Responding { request_id, worker }
            | ClassifyEvent::Completed {
                request_id, worker, ..
            } => self.mark_warm(&request_id, worker, now),
            ClassifyEvent::Aborted { request_id, .. } => self.handle_abort(&request_id, now),
            ClassifyEvent::Sent { .. } => false,
            _ => false,
        };
        if should_notify {
            self.notify();
        }
    }

    fn mark_warm(&self, request_id: &str, worker: WorkerWithDpRank, now: Instant) -> bool {
        let state = &mut *self.state.lock();
        let Some(key) = state.request_to_prefix.remove(request_id) else {
            return false;
        };
        let Some(entry) = state.prefixes.get_mut(&key) else {
            return false;
        };
        match entry {
            PrefixState::Priming {
                primer_request_id,
                waiters,
                ..
            } if primer_request_id == request_id => {
                let had_waiters = !waiters.is_empty();
                *entry = PrefixState::Warm {
                    worker,
                    warmed_at: now,
                };
                state.stats.prefixes_warmed += 1;
                tracing::debug!(
                    target: "prefix_primer",
                    primers_started = state.stats.primers_started,
                    siblings_held = state.stats.siblings_held,
                    prefixes_warmed = state.stats.prefixes_warmed,
                    primers_aborted = state.stats.primers_aborted,
                    hold_timeouts = state.stats.hold_timeouts,
                    warm_hits = state.stats.warm_hits,
                    "prefix primed"
                );
                had_waiters
            }
            PrefixState::Priming { waiters, .. } => {
                waiters.retain(|id| id != request_id);
                false
            }
            PrefixState::Warm { warmed_at, .. } => {
                *warmed_at = now;
                false
            }
        }
    }

    fn handle_abort(&self, request_id: &str, now: Instant) -> bool {
        let state = &mut *self.state.lock();
        let Some(key) = state.request_to_prefix.remove(request_id) else {
            return false;
        };
        let mut remove_entry = false;
        let mut wake = false;
        if let Some(entry) = state.prefixes.get_mut(&key) {
            match entry {
                PrefixState::Priming {
                    primer_request_id,
                    hold_until,
                    waiters,
                } if primer_request_id == request_id => {
                    state.stats.primers_aborted += 1;
                    if let Some(next_primer) = waiters.pop_front() {
                        *primer_request_id = next_primer;
                        *hold_until = now + self.config.max_hold();
                        wake = true;
                    } else {
                        remove_entry = true;
                    }
                }
                PrefixState::Priming { waiters, .. } => {
                    waiters.retain(|id| id != request_id);
                }
                PrefixState::Warm { .. } => {}
            }
        }
        if remove_entry {
            state.prefixes.remove(&key);
        }
        wake
    }

    fn check_at(&self, head: &DispatchHead<'_>, now: Instant) -> DispatchDecision {
        let Some(request_id) = head.info().request_id() else {
            return DispatchDecision::go(None);
        };
        let state = self.state.lock();
        let Some(&key) = state.request_to_prefix.get(request_id) else {
            return DispatchDecision::go(None);
        };
        match state.prefixes.get(&key) {
            Some(PrefixState::Priming {
                primer_request_id,
                hold_until,
                ..
            }) => {
                if primer_request_id == request_id {
                    return DispatchDecision::go(None);
                }
                if now < *hold_until {
                    return DispatchDecision::Hold {
                        until: Some(*hold_until),
                    };
                }
                // Hold deadline elapsed: allow the sibling to proceed rather than starving.
                DispatchDecision::go(None)
            }
            Some(PrefixState::Warm { worker, .. }) => {
                let target = if self.config.guide_to_primed_worker
                    && head.info().pinned_worker().is_none()
                {
                    Some(*worker)
                } else {
                    None
                };
                DispatchDecision::go(target)
            }
            None => DispatchDecision::go(None),
        }
    }

    fn dispatched_at(&self, head: &DispatchHead<'_>, now: Instant) {
        let Some(request_id) = head.info().request_id() else {
            return;
        };
        let state = &mut *self.state.lock();
        let Some(&key) = state.request_to_prefix.get(request_id) else {
            return;
        };
        let mut remove_request = false;
        let mut timed_out = false;
        if let Some(entry) = state.prefixes.get_mut(&key) {
            match entry {
                PrefixState::Priming {
                    primer_request_id,
                    hold_until,
                    waiters,
                } => {
                    if primer_request_id != request_id {
                        waiters.retain(|id| id != request_id);
                        remove_request = true;
                        if now >= *hold_until {
                            timed_out = true;
                        }
                    }
                }
                PrefixState::Warm { .. } => {
                    remove_request = true;
                }
            }
        }
        if timed_out {
            state.stats.hold_timeouts += 1;
        }
        if remove_request {
            state.request_to_prefix.remove(request_id);
        }
    }
}

struct PrefixPrimerGate {
    shared: Arc<Shared>,
}

impl DispatchGate for PrefixPrimerGate {
    fn check(&self, head: &DispatchHead<'_>) -> DispatchDecision {
        self.shared.check_at(head, Instant::now())
    }

    fn dispatched(&self, head: &DispatchHead<'_>, _target: Option<WorkerWithDpRank>) {
        self.shared.dispatched_at(head, Instant::now());
    }

    fn attach(&self, recheck: DispatchRecheck) {
        let _ = self.shared.recheck.set(recheck);
    }
}

/// Request classifier that coalesces concurrent cold-prefix bursts into a single primer turn.
pub struct PrefixPrimerClassifier {
    shared: Arc<Shared>,
}

impl PrefixPrimerClassifier {
    pub fn new(config: PrefixPrimerConfig, context: RequestClassifierContext) -> Self {
        let bypass_classes = config.bypass_class_set();
        Self {
            shared: Arc::new(Shared {
                config,
                bypass_classes,
                context,
                state: Mutex::new(State::new()),
                recheck: OnceLock::new(),
            }),
        }
    }
}

#[async_trait]
impl RequestClassifier for PrefixPrimerClassifier {
    fn classify(
        &mut self,
        request: ClassifyRequest,
        _workers: WorkerCandidates<'_>,
    ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
        Ok(self.shared.classify_at(request, Instant::now()))
    }

    async fn on_event(&mut self, event: ClassifyEvent) {
        self.shared.on_event_at(event, Instant::now());
    }

    fn dispatch_gate(&self) -> Option<Arc<dyn DispatchGate>> {
        Some(Arc::new(PrefixPrimerGate {
            shared: Arc::clone(&self.shared),
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use dynamo_kv_router::plugins::testing::{classify_request_with_hashes, registered_classifier};

    use super::*;

    const WORKER_A: WorkerWithDpRank = WorkerWithDpRank {
        worker_id: 1,
        dp_rank: 0,
    };

    fn hashes(seed: u64, len: usize) -> Vec<SequenceHash> {
        (0..len as u64).map(|i| seed * 1_000 + i).collect()
    }

    fn head<'a>(request_id: &'a str, isl: usize, now: Instant) -> DispatchHead<'a> {
        DispatchHead::new(Some(request_id), None, isl, None, "default", now)
    }

    #[test]
    fn primer_dispatches_siblings_hold_and_responding_wakes_with_worker_hint() {
        let now = Instant::now();
        let config = PrefixPrimerConfig {
            prefix_blocks: 4,
            min_uncached_tokens: 256,
            max_hold_ms: 2_000,
            guide_to_primed_worker: true,
            ..Default::default()
        };
        let classifier =
            PrefixPrimerClassifier::new(config, RequestClassifierContext::new(64, Vec::new));
        let gate = classifier.dispatch_gate().unwrap();
        let wakes = Arc::new(AtomicUsize::new(0));
        let wakes_clone = Arc::clone(&wakes);
        gate.attach(DispatchRecheck::new(Arc::new(move || {
            wakes_clone.fetch_add(1, Ordering::SeqCst);
        })));

        let shared_prefix = hashes(1, 10);
        let r1 =
            classify_request_with_hashes(1_024, 0, Some("r1"), None, None, Some(&shared_prefix));
        let r2 =
            classify_request_with_hashes(1_024, 0, Some("r2"), None, None, Some(&shared_prefix));

        let _r1 = classifier.shared.classify_at(r1, now);
        let _r2 = classifier.shared.classify_at(r2, now);

        // Primer r1 goes immediately; sibling r2 holds until max_hold.
        assert_eq!(
            classifier.shared.check_at(&head("r1", 1_024, now), now),
            DispatchDecision::go(None)
        );
        assert_eq!(
            classifier.shared.check_at(&head("r2", 1_024, now), now),
            DispatchDecision::Hold {
                until: Some(now + Duration::from_millis(2_000))
            }
        );

        // When r1 emits Responding, prefix becomes Warm and gate wakes waiters.
        classifier.shared.on_event_at(
            ClassifyEvent::Responding {
                request_id: "r1".to_owned(),
                worker: WORKER_A,
            },
            now + Duration::from_millis(50),
        );
        assert_eq!(wakes.load(Ordering::SeqCst), 1);
        assert_eq!(
            classifier
                .shared
                .check_at(&head("r2", 1_024, now), now + Duration::from_millis(50)),
            DispatchDecision::go(Some(WORKER_A))
        );
    }

    #[test]
    fn primer_abort_promotes_next_waiter_immediately() {
        let now = Instant::now();
        let config = PrefixPrimerConfig {
            prefix_blocks: 4,
            min_uncached_tokens: 256,
            max_hold_ms: 5_000,
            ..Default::default()
        };
        let classifier =
            PrefixPrimerClassifier::new(config, RequestClassifierContext::new(64, Vec::new));
        let gate = classifier.dispatch_gate().unwrap();
        let wakes = Arc::new(AtomicUsize::new(0));
        let wakes_clone = Arc::clone(&wakes);
        gate.attach(DispatchRecheck::new(Arc::new(move || {
            wakes_clone.fetch_add(1, Ordering::SeqCst);
        })));

        let h = hashes(7, 8);
        let _r1 = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("r1"), None, None, Some(&h)),
            now,
        );
        let _r2 = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("r2"), None, None, Some(&h)),
            now,
        );
        let _r3 = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("r3"), None, None, Some(&h)),
            now,
        );

        assert!(matches!(
            classifier.shared.check_at(&head("r2", 1_024, now), now),
            DispatchDecision::Hold { .. }
        ));

        // Abort primer r1 -> r2 promoted to primer immediately, r3 stays held behind r2.
        let t1 = now + Duration::from_millis(20);
        classifier.shared.on_event_at(
            ClassifyEvent::Aborted {
                request_id: "r1".to_owned(),
                worker: None,
                error: None,
            },
            t1,
        );
        assert_eq!(wakes.load(Ordering::SeqCst), 1);
        assert_eq!(
            classifier.shared.check_at(&head("r2", 1_024, now), t1),
            DispatchDecision::go(None)
        );
        assert!(matches!(
            classifier.shared.check_at(&head("r3", 1_024, now), t1),
            DispatchDecision::Hold { .. }
        ));
    }

    #[test]
    fn bypasses_already_cached_prompts_and_bypass_classes() {
        let now = Instant::now();
        let config = PrefixPrimerConfig {
            prefix_blocks: 4,
            min_uncached_tokens: 256,
            bypass_classes: vec!["interactive".to_owned()],
            ..Default::default()
        };
        let classifier =
            PrefixPrimerClassifier::new(config, RequestClassifierContext::new(64, Vec::new));

        let h = hashes(3, 8);
        // First request primes the cold prefix.
        let _r1 = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("r1"), None, None, Some(&h)),
            now,
        );

        // Request with interactive class bypasses holding.
        let mut inter =
            classify_request_with_hashes(1_024, 0, Some("r_inter"), None, None, Some(&h));
        inter.set_policy_class("interactive");
        let _inter = classifier.shared.classify_at(inter, now);
        assert_eq!(
            classifier
                .shared
                .check_at(&head("r_inter", 1_024, now), now),
            DispatchDecision::go(None)
        );

        // Request whose radix-tree initial_cached_tokens already covers prefix_blocks * block_size bypasses.
        let cached =
            classify_request_with_hashes(1_024, 512, Some("r_cached"), None, None, Some(&h));
        let _cached = classifier.shared.classify_at(cached, now);
        assert_eq!(
            classifier
                .shared
                .check_at(&head("r_cached", 1_024, now), now),
            DispatchDecision::go(None)
        );
    }

    #[test]
    fn enforces_max_waiters_and_evicts_expired_entries_at_capacity() {
        let now = Instant::now();
        let config = PrefixPrimerConfig {
            prefix_blocks: 4,
            min_uncached_tokens: 256,
            max_hold_ms: 2_000,
            warm_ttl_secs: 10.0,
            max_waiters_per_prefix: 1,
            max_tracked_prefixes: 2,
            ..Default::default()
        };
        let classifier =
            PrefixPrimerClassifier::new(config, RequestClassifierContext::new(64, Vec::new));

        let h1 = hashes(1, 8);
        let _p1 = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("p1"), None, None, Some(&h1)),
            now,
        );
        let _w1 = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("w1"), None, None, Some(&h1)),
            now,
        );
        // Second sibling exceeds max_waiters_per_prefix=1 -> passes through unheld.
        let _w2 = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("w2"), None, None, Some(&h1)),
            now,
        );
        assert!(matches!(
            classifier.shared.check_at(&head("w1", 1_024, now), now),
            DispatchDecision::Hold { .. }
        ));
        assert_eq!(
            classifier.shared.check_at(&head("w2", 1_024, now), now),
            DispatchDecision::go(None)
        );

        // Warm prefix 1 and fill prefix 2; after warm_ttl expires, prefix 3 evicts prefix 1.
        classifier.shared.on_event_at(
            ClassifyEvent::Responding {
                request_id: "p1".to_owned(),
                worker: WORKER_A,
            },
            now + Duration::from_secs(1),
        );
        let h2 = hashes(2, 8);
        let _p2 = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("p2"), None, None, Some(&h2)),
            now + Duration::from_secs(2),
        );
        let h3 = hashes(3, 8);
        let t_later = now + Duration::from_secs(20);
        let _p3 = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("p3"), None, None, Some(&h3)),
            t_later,
        );
        assert!(classifier.shared.state.lock().prefixes.len() <= 2);
    }

    #[test]
    fn crate_registers_prefix_primer_and_rejects_unknown_parameters() {
        let mut registry = crate::default_registry();
        crate::register(&mut registry).unwrap();
        let build = |parameters| {
            registered_classifier(
                &registry,
                PREFIX_PRIMER_CLASSIFIER_TYPE,
                parameters,
                RequestClassifierContext::new(64, Vec::new),
            )
        };
        assert!(build("").is_ok());
        assert!(
            build("prefix_blocks: 16\nmax_hold_ms: 1500\nbypass_classes: [interactive]").is_ok()
        );
        assert!(matches!(
            build("bogus_param: 42"),
            Err(RequestClassifierRegistryError::Provider { .. })
        ));
    }
}
