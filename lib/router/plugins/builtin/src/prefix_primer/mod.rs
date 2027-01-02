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
//! - The first request for a cold prefix dispatches immediately as the **primer** in its
//!   normal queue lane (unblocked by any held siblings).
//! - Concurrent siblings sharing that prefix are placed in their own keyed lanes and held by
//!   the classifier's [`DispatchGate`] until the primer finishes prefill
//!   ([`ClassifyEvent::Responding`] or [`ClassifyEvent::Completed`]) or `max_hold_ms` elapses.
//! - If the primer aborts before completing prefill, the gate wakes waiting siblings and
//!   promotes whichever waiter the queue's configured policy (FCFS, LCFS, WSPT, EDF, priority,
//!   or DRR) dispatches next, so the prefix never stalls waiting for a timeout.
//! - Once primed, siblings wake immediately and (when `guide_to_primed_worker` is enabled)
//!   receive a soft worker selection hint pointing to the worker that warmed the prefix.

mod config;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use async_trait::async_trait;
use dynamo_kv_router::plugins::experimental::dispatch_gate::{
    DispatchDecision, DispatchGate, DispatchHead, DispatchRecheck, LaneKey,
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

pub(super) fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), RequestClassifierRegistryError> {
    registry
        .register_request_classifier(PREFIX_PRIMER_CLASSIFIER_TYPE, Arc::new(classifier_provider))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct PrefixKey {
    scope: u64,
    hash: u64,
    /// Scope pinned requests to their own target worker so a primer pinned to worker A
    /// never holds unpinned requests or requests pinned to worker B.
    pinned_worker: Option<WorkerWithDpRank>,
}

impl PrefixKey {
    fn from_hashes(
        hashes: &[SequenceHash],
        pinned_worker: Option<WorkerWithDpRank>,
        scope: u64,
    ) -> Self {
        let mut hasher = Xxh3::new();
        for &hash in hashes {
            hasher.update(&hash.to_le_bytes());
        }
        Self {
            scope,
            hash: hasher.digest(),
            pinned_worker,
        }
    }
}

fn add_hold(now: Instant, max_hold: Duration) -> Instant {
    now.checked_add(max_hold).unwrap_or(now)
}

#[derive(Debug)]
enum PrefixState {
    Priming {
        generation: u64,
        /// `Some(id)` while a primer is running; `None` after the active primer aborts
        /// with waiters still queued, allowing the queue's highest-priority waiter to
        /// claim the primer slot on dispatch regardless of queue ordering (FCFS/LCFS/WSPT).
        primer_request_id: Option<String>,
        hold_until: Instant,
        waiters: HashSet<String>,
    },
    Warm {
        worker: WorkerWithDpRank,
        warmed_at: Instant,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RequestRole {
    WarmHit,
    Primer {
        generation: u64,
    },
    Waiter {
        generation: u64,
        hold_until: Instant,
    },
}

#[derive(Debug, Clone, Copy)]
struct TrackedRequest {
    key: PrefixKey,
    role: RequestRole,
}

#[derive(Debug, Default, Clone, Copy)]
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
    // Each prefix has exactly one index entry. Never scan the table under the gate lock.
    priming: BTreeSet<(Instant, PrefixKey)>,
    warm: BTreeSet<(Instant, PrefixKey)>,
    requests: HashMap<String, TrackedRequest>,
    next_generation: u64,
    stats: PrimerStats,
}

impl State {
    fn new() -> Self {
        Self {
            prefixes: HashMap::new(),
            priming: BTreeSet::new(),
            warm: BTreeSet::new(),
            requests: HashMap::new(),
            next_generation: 0,
            stats: PrimerStats::default(),
        }
    }

    fn alloc_generation(&mut self) -> u64 {
        self.next_generation = self.next_generation.wrapping_add(1);
        self.next_generation
    }

    fn remove(&mut self, key: PrefixKey) -> Option<PrefixState> {
        let entry = self.prefixes.remove(&key)?;
        match &entry {
            PrefixState::Priming { hold_until, .. } => self.priming.remove(&(*hold_until, key)),
            PrefixState::Warm { warmed_at, .. } => self.warm.remove(&(*warmed_at, key)),
        };
        Some(entry)
    }

    fn replace(&mut self, key: PrefixKey, entry: PrefixState) -> Option<PrefixState> {
        let old = self.remove(key);
        match &entry {
            PrefixState::Priming { hold_until, .. } => self.priming.insert((*hold_until, key)),
            PrefixState::Warm { warmed_at, .. } => self.warm.insert((*warmed_at, key)),
        };
        self.prefixes.insert(key, entry);
        old
    }

    fn make_room(&mut self, now: Instant, ttl: Duration) -> bool {
        let oldest = self.warm.first().copied();
        let expired = oldest
            .filter(|(at, _)| now.saturating_duration_since(*at) >= ttl)
            .or_else(|| {
                self.priming
                    .first()
                    .copied()
                    .filter(|(until, _)| *until <= now)
            });
        // Evict only one entry. Expired waiters have independent deadlines and generations.
        if let Some((_, key)) = expired.or(oldest) {
            self.remove(key);
            true
        } else {
            false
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
    fn is_bypassed_class(&self, class: &str) -> bool {
        !self.bypass_classes.is_empty() && self.bypass_classes.contains(class)
    }

    fn classify_at(&self, mut request: ClassifyRequest, now: Instant) -> ClassifyRequest {
        if let Some(class) = request.policy_class()
            && self.is_bypassed_class(class)
        {
            return request;
        }
        let Some(request_id) = request.info().request_id() else {
            return request;
        };
        let Some(hashes) = request.sequence_hashes() else {
            return request;
        };
        if hashes.len() < self.config.prefix_blocks {
            return request;
        }

        let isl_tokens = request.info().isl_tokens();
        if isl_tokens < self.config.min_uncached_tokens {
            return request;
        }
        let uncached_tokens = request.scheduling_cost_tokens();
        let cached_tokens = isl_tokens.saturating_sub(uncached_tokens);
        let prefix_tokens = self
            .config
            .prefix_blocks
            .saturating_mul(self.context.block_size() as usize);

        let pinned_worker = request.info().pinned_worker();
        let key = PrefixKey::from_hashes(
            &hashes[..self.config.prefix_blocks],
            pinned_worker,
            request.prefix_scope(),
        );
        let warm_ttl = self.config.warm_ttl();
        let max_hold = self.config.max_hold();

        let mut state = self.state.lock();

        // Predicted KV can include the active primer before it produces a token.
        // Only an in-flight primer can override the cached-prompt bypass.
        if let Some(PrefixState::Priming {
            generation,
            hold_until,
            waiters,
            ..
        }) = state.prefixes.get_mut(&key)
            && now < *hold_until
        {
            if waiters.len() >= self.config.max_waiters_per_prefix {
                return request;
            }
            let role = RequestRole::Waiter {
                generation: *generation,
                hold_until: (*hold_until).min(add_hold(now, max_hold)),
            };
            let id = request_id.to_owned();
            waiters.insert(id.clone());
            state
                .requests
                .insert(id.clone(), TrackedRequest { key, role });
            state.stats.siblings_held += 1;
            drop(state);
            request.set_lane_key(&id);
            return request;
        }

        // Skip already-cached prompts (or prompts with too few uncached tokens) when no
        // primer is currently in flight: if the radix tree already covers the prefix window,
        // there is no cold-prefix herd to coalesce. `QueueSnapshot` floors
        // `scheduling_cost_tokens` at 1 for fully cached prompts, so treat `uncached_tokens <= 1`
        // on a prefix-sized prompt as already cached even when `min_uncached_tokens == 0`.
        if uncached_tokens < self.config.min_uncached_tokens
            || cached_tokens >= prefix_tokens
            || (uncached_tokens <= 1 && isl_tokens >= prefix_tokens)
        {
            return request;
        }

        if let Some(PrefixState::Warm { warmed_at, .. }) = state.prefixes.get(&key)
            && now.saturating_duration_since(*warmed_at) < warm_ttl
        {
            state.stats.warm_hits += 1;
            if self.config.guide_to_primed_worker && pinned_worker.is_none() {
                // Choose the worker at dispatch so a queued request cannot keep an expired hint.
                let id = request_id.to_owned();
                state.requests.insert(
                    id.clone(),
                    TrackedRequest {
                        key,
                        role: RequestRole::WarmHit,
                    },
                );
                drop(state);
                request.set_lane_key(&id);
            }
            return request;
        }

        if state.prefixes.len() >= self.config.max_tracked_prefixes
            && !state.prefixes.contains_key(&key)
            && !state.make_room(now, warm_ttl)
        {
            return request;
        }

        // Cold prefix (or expired warm/timed-out priming state): elect this request as primer
        // in a fresh generation. Any still-running earlier primer keeps its `Primer` role so
        // its `Responding`/`Completed` can still warm the prefix, while earlier waiters keep
        // their old generation + deadline and are never re-held behind the new primer.
        let generation = state.alloc_generation();
        state.replace(
            key,
            PrefixState::Priming {
                generation,
                primer_request_id: Some(request_id.to_owned()),
                hold_until: add_hold(now, max_hold),
                waiters: HashSet::new(),
            },
        );
        state.requests.insert(
            request_id.to_owned(),
            TrackedRequest {
                key,
                role: RequestRole::Primer { generation },
            },
        );
        state.stats.primers_started += 1;
        drop(state);

        // Leave the primer in its normal queue lane (no keyed lane) so held siblings can
        // never sort ahead of an undispatched primer under LCFS, WSPT, or priority queues.
        request
    }

    fn on_event_at(&self, event: ClassifyEvent, now: Instant) {
        let lanes = match event {
            ClassifyEvent::Responding { request_id, worker }
            | ClassifyEvent::Completed {
                request_id, worker, ..
            } => self.mark_warm(&request_id, worker, now),
            ClassifyEvent::Aborted { request_id, .. } => self.handle_abort(&request_id),
            _ => return,
        };
        if let Some(recheck) = self.recheck.get() {
            recheck.notify_lanes(&lanes);
        }
    }

    fn mark_warm(&self, request_id: &str, worker: WorkerWithDpRank, now: Instant) -> Vec<LaneKey> {
        let mut state = self.state.lock();
        let Some(tracked) = state.requests.remove(request_id) else {
            return Vec::new();
        };
        if !matches!(tracked.role, RequestRole::Primer { .. })
            || !state.prefixes.contains_key(&tracked.key)
        {
            return Vec::new();
        }
        // Any generation can finish first. Renew the worker and timestamp together.
        let old = state.replace(
            tracked.key,
            PrefixState::Warm {
                worker,
                warmed_at: now,
            },
        );
        let Some(PrefixState::Priming { waiters, .. }) = old else {
            return Vec::new();
        };
        state.stats.prefixes_warmed += 1;
        let stats = state.stats;
        drop(state);
        tracing::debug!(target: "prefix_primer", ?stats, "prefix primed");
        waiters.iter().map(|id| LaneKey::new(id)).collect()
    }

    fn handle_abort(&self, request_id: &str) -> Vec<LaneKey> {
        let state = &mut *self.state.lock();
        let Some(tracked) = state.requests.remove(request_id) else {
            return Vec::new();
        };
        let mut remove_entry = false;
        let mut wake = Vec::new();
        if let Some(PrefixState::Priming {
            generation,
            primer_request_id,
            waiters,
            ..
        }) = state.prefixes.get_mut(&tracked.key)
        {
            match tracked.role {
                RequestRole::Primer {
                    generation: req_gen,
                } if *generation == req_gen && primer_request_id.as_deref() == Some(request_id) => {
                    state.stats.primers_aborted += 1;
                    if waiters.is_empty() {
                        remove_entry = true;
                    } else {
                        // Defer choosing the replacement primer to `dispatched_at` so the
                        // queue's own ordering (FCFS/LCFS/WSPT/EDF/priority/DRR) picks the
                        // next primer without head-of-line blocking.
                        *primer_request_id = None;
                        wake = waiters.iter().map(|id| LaneKey::new(id)).collect();
                    }
                }
                RequestRole::Waiter {
                    generation: req_gen,
                    ..
                } if *generation == req_gen => {
                    waiters.remove(request_id);
                    if primer_request_id.is_none() && waiters.is_empty() {
                        remove_entry = true;
                    }
                }
                _ => {}
            }
        }
        if remove_entry {
            state.remove(tracked.key);
        }
        wake
    }

    fn check_at(&self, head: &DispatchHead<'_>, now: Instant) -> DispatchDecision {
        if self.is_bypassed_class(head.policy_class()) {
            return DispatchDecision::go(None);
        }
        let Some(request_id) = head.info().request_id() else {
            return DispatchDecision::go(None);
        };
        let state = self.state.lock();
        let Some(&tracked) = state.requests.get(request_id) else {
            return DispatchDecision::go(None);
        };
        let entry = state.prefixes.get(&tracked.key);
        match (tracked.role, entry) {
            (
                RequestRole::Waiter {
                    generation,
                    hold_until,
                },
                Some(PrefixState::Priming {
                    generation: current,
                    primer_request_id: Some(_),
                    ..
                }),
            ) if *current == generation && now < hold_until => DispatchDecision::Hold {
                until: Some(hold_until),
            },
            (
                RequestRole::Waiter { .. } | RequestRole::WarmHit,
                Some(PrefixState::Warm { worker, warmed_at }),
            ) if self.config.guide_to_primed_worker
                && head.info().pinned_worker().is_none()
                && now.saturating_duration_since(*warmed_at) < self.config.warm_ttl() =>
            {
                DispatchDecision::go(Some(*worker))
            }
            _ => DispatchDecision::go(None),
        }
    }

    fn dispatched_at(&self, head: &DispatchHead<'_>, now: Instant) {
        let Some(request_id) = head.info().request_id() else {
            return;
        };
        let bypassed = self.is_bypassed_class(head.policy_class());
        let state = &mut *self.state.lock();
        let Some(&tracked) = state.requests.get(request_id) else {
            return;
        };
        if matches!(tracked.role, RequestRole::WarmHit) {
            state.requests.remove(request_id);
            return;
        }
        let RequestRole::Waiter {
            generation,
            hold_until: waiter_hold_until,
        } = tracked.role
        else {
            // Active primers remain tracked until Responding/Completed/Aborted.
            return;
        };

        let mut promoted = false;
        let mut timed_out = false;
        let mut remove_entry = false;

        if let Some(entry) = state.prefixes.get_mut(&tracked.key) {
            match entry {
                PrefixState::Priming {
                    generation: cur_gen,
                    primer_request_id,
                    hold_until,
                    waiters,
                } if *cur_gen == generation => {
                    waiters.remove(request_id);
                    if !bypassed && primer_request_id.is_none() && now < *hold_until {
                        *primer_request_id = Some(request_id.to_owned());
                        state.priming.remove(&(*hold_until, tracked.key));
                        *hold_until = add_hold(now, self.config.max_hold());
                        state.priming.insert((*hold_until, tracked.key));
                        promoted = true;
                    } else {
                        if !bypassed && now >= waiter_hold_until {
                            timed_out = true;
                        }
                        if primer_request_id.is_none() && waiters.is_empty() {
                            remove_entry = true;
                        }
                    }
                }
                PrefixState::Priming { .. } => {
                    if !bypassed && now >= waiter_hold_until {
                        timed_out = true;
                    }
                }
                PrefixState::Warm { .. } => {}
            }
        } else if !bypassed && now >= waiter_hold_until {
            timed_out = true;
        }

        if remove_entry {
            state.remove(tracked.key);
        }
        if timed_out {
            state.stats.hold_timeouts += 1;
        }
        if promoted {
            if let Some(record) = state.requests.get_mut(request_id) {
                record.role = RequestRole::Primer { generation };
            }
        } else {
            state.requests.remove(request_id);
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

    fn target_expires_at(
        &self,
        head: &DispatchHead<'_>,
        target: WorkerWithDpRank,
    ) -> Option<Instant> {
        let state = self.shared.state.lock();
        let entry = state
            .requests
            .get(head.info().request_id()?)
            .and_then(|tracked| state.prefixes.get(&tracked.key));
        match entry {
            Some(PrefixState::Warm { worker, warmed_at }) if *worker == target => {
                warmed_at.checked_add(self.shared.config.warm_ttl())
            }
            // The target changed between checking the gate and finding it busy.
            _ => Some(Instant::now()),
        }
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
    fn required_request_inputs(&self) -> RequestInputs {
        RequestInputs::REUSABLE_PREFIX
    }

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
    const WORKER_B: WorkerWithDpRank = WorkerWithDpRank {
        worker_id: 2,
        dp_rank: 0,
    };

    fn hashes(seed: u64, len: usize) -> Vec<SequenceHash> {
        (0..len as u64).map(|i| seed * 1_000 + i).collect()
    }

    fn head<'a>(request_id: &'a str, isl: usize, now: Instant) -> DispatchHead<'a> {
        DispatchHead::new(Some(request_id), None, isl, None, "default", now)
    }

    fn head_in_class<'a>(
        request_id: &'a str,
        class: &'a str,
        isl: usize,
        now: Instant,
    ) -> DispatchHead<'a> {
        DispatchHead::new(Some(request_id), None, isl, None, class, now)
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
    fn primer_abort_promotes_dispatched_waiter_and_keeps_remaining_waiters_held() {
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

        // Abort primer r1 -> gate wakes; whichever waiter the queue dispatches next (for
        // example r3 under LCFS) claims the primer slot in `dispatched_at`, and r2 stays held.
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
            classifier.shared.check_at(&head("r3", 1_024, now), t1),
            DispatchDecision::go(None)
        );
        classifier.shared.dispatched_at(&head("r3", 1_024, now), t1);
        assert!(matches!(
            classifier.shared.check_at(&head("r2", 1_024, now), t1),
            DispatchDecision::Hold { .. }
        ));
    }

    #[test]
    fn bypasses_already_cached_prompts_and_bypass_classes_including_default_class() {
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

        // Request with explicit interactive class bypasses in classify_at.
        let mut inter =
            classify_request_with_hashes(1_024, 0, Some("r_inter"), None, None, Some(&h));
        inter.set_policy_class("interactive");
        let _inter = classifier.shared.classify_at(inter, now);
        assert_eq!(
            classifier
                .shared
                .check_at(&head_in_class("r_inter", "interactive", 1_024, now), now),
            DispatchDecision::go(None)
        );

        // Request without a class header that lands in default_policy_class="interactive"
        // must still bypass holding in check_at and clean up in dispatched_at.
        let unheadered =
            classify_request_with_hashes(1_024, 0, Some("r_default_inter"), None, None, Some(&h));
        let _unheadered = classifier.shared.classify_at(unheadered, now);
        let default_head = head_in_class("r_default_inter", "interactive", 1_024, now);
        assert_eq!(
            classifier.shared.check_at(&default_head, now),
            DispatchDecision::go(None)
        );
        classifier.shared.dispatched_at(&default_head, now);
        {
            let state = classifier.shared.state.lock();
            assert!(!state.requests.contains_key("r_default_inter"));
            assert_eq!(state.stats.hold_timeouts, 0);
        }

        // Already-cached prefix (not currently priming) neither starts a primer nor holds
        // subsequent arrivals.
        let h_cached = hashes(4, 8);
        let _cached_first = classifier.shared.classify_at(
            classify_request_with_hashes(
                1_024,
                512,
                Some("r_cached_1"),
                None,
                None,
                Some(&h_cached),
            ),
            now,
        );
        let _cached_second = classifier.shared.classify_at(
            classify_request_with_hashes(
                1_024,
                512,
                Some("r_cached_2"),
                None,
                None,
                Some(&h_cached),
            ),
            now,
        );
        assert_eq!(
            classifier
                .shared
                .check_at(&head("r_cached_2", 1_024, now), now),
            DispatchDecision::go(None)
        );

        // Conversely, while a cold primer IS actively in flight, a sibling that reports
        // speculative/predicted cached tokens (e.g., approximate indexer or predicted TTL)
        // still coalesces behind the active primer until Responding.
        let _speculative_sib = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 1_024, Some("r_spec_sib"), None, None, Some(&h)),
            now,
        );
        assert!(matches!(
            classifier
                .shared
                .check_at(&head("r_spec_sib", 1_024, now), now),
            DispatchDecision::Hold { .. }
        ));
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

        // Warm prefix 1 and fill prefix 2; after warm_ttl expires and p2's hold elapses
        // with no waiters, prefix 3 must evict the expired entries and be tracked itself.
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
        let state = classifier.shared.state.lock();
        let k1 = PrefixKey::from_hashes(&h1[..4], None, 0);
        let k3 = PrefixKey::from_hashes(&h3[..4], None, 0);
        assert!(!state.prefixes.contains_key(&k1));
        assert!(state.prefixes.contains_key(&k3));
        assert_eq!(state.prefixes.len(), 2);
        assert_eq!(state.priming.len() + state.warm.len(), state.prefixes.len());
    }

    #[test]
    fn warm_hit_at_max_tracked_prefixes_one_does_not_self_evict() {
        let now = Instant::now();
        let config = PrefixPrimerConfig {
            prefix_blocks: 4,
            min_uncached_tokens: 256,
            warm_ttl_secs: 30.0,
            max_tracked_prefixes: 1,
            guide_to_primed_worker: true,
            ..Default::default()
        };
        let classifier =
            PrefixPrimerClassifier::new(config, RequestClassifierContext::new(64, Vec::new));

        let h1 = hashes(10, 8);
        let _p1 = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("p1"), None, None, Some(&h1)),
            now,
        );
        classifier.shared.on_event_at(
            ClassifyEvent::Responding {
                request_id: "p1".to_owned(),
                worker: WORKER_A,
            },
            now + Duration::from_millis(100),
        );

        let t2 = now + Duration::from_secs(1);
        let _r2 = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("r2"), None, None, Some(&h1)),
            t2,
        );
        let _r3 = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("r3"), None, None, Some(&h1)),
            t2,
        );
        // Both r2 and r3 hit the existing warm entry rather than evicting it and re-priming.
        assert_eq!(
            classifier.shared.check_at(&head("r2", 1_024, t2), t2),
            DispatchDecision::go(Some(WORKER_A))
        );
        assert_eq!(
            classifier
                .shared
                .check_at(&head("r3", 1_024, t2), t2 + Duration::from_secs(31)),
            DispatchDecision::go(None)
        );
        assert_eq!(classifier.shared.state.lock().stats.warm_hits, 2);
        assert_eq!(classifier.shared.state.lock().stats.primers_started, 1);
        let _cached = classifier.shared.classify_at(
            classify_request_with_hashes(16_384, 15_360, Some("cached"), None, None, Some(&h1)),
            t2,
        );
        assert!(
            !classifier
                .shared
                .state
                .lock()
                .requests
                .contains_key("cached")
        );
        assert_eq!(
            classifier.shared.check_at(&head("cached", 16_384, t2), t2),
            DispatchDecision::go(None)
        );
    }

    #[test]
    fn expired_primer_reelection_keeps_old_waiters_released_and_preserves_old_primer_warm_signal() {
        let now = Instant::now();
        let config = PrefixPrimerConfig {
            prefix_blocks: 4,
            min_uncached_tokens: 256,
            max_hold_ms: 2_500,
            warm_ttl_secs: 30.0,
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

        let h = hashes(55, 8);
        let _p1 = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("p1"), None, None, Some(&h)),
            now,
        );
        let _w1 = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("w1"), None, None, Some(&h)),
            now,
        );

        // After p1's hold_until elapses, s2 re-elects as generation-2 primer and s3 waits on s2.
        let t_reelect = now + Duration::from_secs(3);
        let _s2 = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("s2"), None, None, Some(&h)),
            t_reelect,
        );
        let _s3 = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("s3"), None, None, Some(&h)),
            t_reelect,
        );

        // Generation-1 waiter w1 must NOT be re-held behind generation-2 primer s2.
        assert_eq!(
            classifier
                .shared
                .check_at(&head("w1", 1_024, now), t_reelect),
            DispatchDecision::go(None)
        );
        classifier
            .shared
            .dispatched_at(&head("w1", 1_024, now), t_reelect);
        assert!(!classifier.shared.state.lock().requests.contains_key("w1"));

        // Generation-2 waiter s3 IS held behind s2.
        assert!(matches!(
            classifier
                .shared
                .check_at(&head("s3", 1_024, t_reelect), t_reelect),
            DispatchDecision::Hold { .. }
        ));

        // When original primer p1 finally responds, it still warms the prefix and wakes s3!
        let t_warm = now + Duration::from_secs(4);
        classifier.shared.on_event_at(
            ClassifyEvent::Responding {
                request_id: "p1".to_owned(),
                worker: WORKER_A,
            },
            t_warm,
        );
        assert_eq!(wakes.load(Ordering::SeqCst), 1);
        assert_eq!(
            classifier
                .shared
                .check_at(&head("s3", 1_024, t_reelect), t_warm),
            DispatchDecision::go(Some(WORKER_A))
        );

        // A late completion after A's TTL must renew B, never revive A's affinity.
        let later = t_warm + Duration::from_secs(31);
        classifier.shared.on_event_at(
            ClassifyEvent::Completed {
                request_id: "s2".to_owned(),
                worker: WORKER_B,
                context_tokens: None,
            },
            later,
        );
        let _next = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("next"), None, None, Some(&h)),
            later,
        );
        assert_eq!(
            classifier
                .shared
                .check_at(&head("next", 1_024, later), later),
            DispatchDecision::go(Some(WORKER_B))
        );
        let state = classifier.shared.state.lock();
        assert_eq!(state.warm.len(), 1);
        assert!(state.priming.is_empty());
    }

    #[test]
    fn expired_primer_abort_does_not_disturb_newer_generation_and_evicted_waiter_clears_on_dispatch()
     {
        let now = Instant::now();
        let config = PrefixPrimerConfig {
            prefix_blocks: 4,
            min_uncached_tokens: 256,
            max_hold_ms: 1_000,
            warm_ttl_secs: 5.0,
            max_tracked_prefixes: 1,
            ..Default::default()
        };
        let classifier =
            PrefixPrimerClassifier::new(config, RequestClassifierContext::new(64, Vec::new));

        let h1 = hashes(71, 8);
        let _p1 = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("p1"), None, None, Some(&h1)),
            now,
        );
        let t_reelect = now + Duration::from_secs(2);
        let _p2 = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("p2"), None, None, Some(&h1)),
            t_reelect,
        );
        let _w2 = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("w2"), None, None, Some(&h1)),
            t_reelect,
        );

        // Old primer p1 aborting must NOT cancel or promote inside p2's generation.
        classifier.shared.on_event_at(
            ClassifyEvent::Aborted {
                request_id: "p1".to_owned(),
                worker: None,
                error: None,
            },
            t_reelect,
        );
        assert!(matches!(
            classifier
                .shared
                .check_at(&head("w2", 1_024, t_reelect), t_reelect),
            DispatchDecision::Hold { .. }
        ));

        // Warm h1, then expire & evict h1 via h2 while w2 is still queued; dispatching w2
        // must remove its stale tracking record even though h1 is absent from `prefixes`.
        classifier.shared.on_event_at(
            ClassifyEvent::Responding {
                request_id: "p2".to_owned(),
                worker: WORKER_A,
            },
            t_reelect + Duration::from_millis(100),
        );
        let t_expired = t_reelect + Duration::from_secs(10);
        // Past warm_ttl, check_at must not hint the stale worker.
        assert_eq!(
            classifier
                .shared
                .check_at(&head("w2", 1_024, t_reelect), t_expired),
            DispatchDecision::go(None)
        );
        let h2 = hashes(72, 8);
        let _other = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("other"), None, None, Some(&h2)),
            t_expired,
        );
        classifier
            .shared
            .dispatched_at(&head("w2", 1_024, t_reelect), t_expired);
        assert!(!classifier.shared.state.lock().requests.contains_key("w2"));
    }

    #[test]
    fn pinned_workers_coalesce_separately_and_never_hold_other_workers() {
        let now = Instant::now();
        let config = PrefixPrimerConfig {
            prefix_blocks: 4,
            min_uncached_tokens: 256,
            max_hold_ms: 5_000,
            ..Default::default()
        };
        let classifier =
            PrefixPrimerClassifier::new(config, RequestClassifierContext::new(64, Vec::new));

        let h = hashes(88, 8);
        let _p_a = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("p_a"), None, Some(WORKER_A), Some(&h)),
            now,
        );
        // Different pinned worker and unpinned requests must NOT wait behind WORKER_A's primer.
        let _p_b = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("p_b"), None, Some(WORKER_B), Some(&h)),
            now,
        );
        let _p_unpinned = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("p_u"), None, None, Some(&h)),
            now,
        );
        // A second request pinned to WORKER_A DOES coalesce behind p_a.
        let _s_a = classifier.shared.classify_at(
            classify_request_with_hashes(1_024, 0, Some("s_a"), None, Some(WORKER_A), Some(&h)),
            now,
        );

        assert_eq!(
            classifier.shared.check_at(&head("p_b", 1_024, now), now),
            DispatchDecision::go(None)
        );
        assert_eq!(
            classifier.shared.check_at(&head("p_u", 1_024, now), now),
            DispatchDecision::go(None)
        );
        assert!(matches!(
            classifier.shared.check_at(&head("s_a", 1_024, now), now),
            DispatchDecision::Hold { .. }
        ));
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
