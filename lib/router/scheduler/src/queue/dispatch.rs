// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dispatching queued requests: which lane heads may go now, and the drain that admits them.

use std::cell::OnceCell;

use super::*;

/// Whether a head's eligible ranks are the class's: no pin, caller allow-list, or
/// required taint. Such heads share one room answer per class unless an exclusive selector
/// narrows them to an affinity target.
fn unconstrained(request: &SchedulingRequest) -> bool {
    request.pinned_worker.is_none()
        && request.allowed_worker_ids.is_none()
        && !request.routing_constraints.has_hard_constraints()
}

struct GateWorkerConfig {
    dp_start: u32,
    dp_size: u32,
    taints: HashSet<String>,
}

impl WorkerConfigLike for GateWorkerConfig {
    fn data_parallel_start_rank(&self) -> u32 {
        self.dp_start
    }
    fn data_parallel_size(&self) -> u32 {
        self.dp_size
    }
    fn max_num_batched_tokens(&self) -> Option<u64> {
        None
    }
    fn total_kv_blocks(&self) -> Option<u64> {
        None
    }
    fn taints(&self) -> &HashSet<String> {
        &self.taints
    }
}

/// The ranks a dispatch gate may name for one queued head. The available workers, after any
/// eligibility refresh, and the overloaded set are resolved at most once per gate question,
/// when the gate first asks about a rank, so its per-rank questions are set and allow-list
/// lookups.
struct HeadRanks<'q, C> {
    queued: &'q QueuedRequest,
    workers: &'q watch::Receiver<HashMap<WorkerId, C>>,
    eligibility: &'q QueueEligibility,
    configs: &'q OnceCell<HashMap<WorkerId, GateWorkerConfig>>,
    available: OnceCell<Option<Arc<WorkerIdSet>>>,
    overloaded: OnceCell<Option<Arc<HashSet<WorkerId>>>>,
}

impl<'q, C: WorkerConfigLike> HeadRanks<'q, C> {
    fn new(
        eligibility: &'q QueueEligibility,
        workers: &'q watch::Receiver<HashMap<WorkerId, C>>,
        queued: &'q QueuedRequest,
        configs: &'q OnceCell<HashMap<WorkerId, GateWorkerConfig>>,
    ) -> Self {
        Self {
            queued,
            workers,
            eligibility,
            configs,
            available: OnceCell::new(),
            overloaded: OnceCell::new(),
        }
    }

    fn configs(&self) -> &HashMap<WorkerId, GateWorkerConfig> {
        self.configs.get_or_init(|| {
            self.workers
                .borrow()
                .iter()
                .map(|(&id, config)| {
                    (
                        id,
                        GateWorkerConfig {
                            dp_start: config.data_parallel_start_rank(),
                            dp_size: config.data_parallel_size(),
                            taints: config.taints().clone(),
                        },
                    )
                })
                .collect()
        })
    }

    fn available(&self) -> Option<&WorkerIdSet> {
        self.available
            .get_or_init(|| {
                self.eligibility
                    .available_workers(self.queued.eligibility_refresh.as_ref())
            })
            .as_deref()
    }

    /// Whether the request limits its own ranks beyond the available workers every request
    /// shares.
    fn limits_its_ranks(&self) -> bool {
        let request = &self.queued.request;
        request.pinned_worker.is_some()
            || request.allowed_worker_ids.is_some()
            || request.routing_constraints.has_hard_constraints()
            || self.queued.eligibility_refresh.is_some()
    }

    /// Whether selection may place the head on `worker`, its load aside.
    fn is_eligible(&self, worker: WorkerWithDpRank) -> bool {
        let request = &self.queued.request;
        request.pinned_worker.is_none_or(|pinned| pinned == worker)
            && request
                .eligibility()
                .with_available_workers(self.available())
                .validate_worker_rank(self.configs(), worker)
                .is_ok()
    }

    /// Whether `host_capacity` would refuse `worker` as the head's gate target now: the rule
    /// `QueueEligibility::with_refresh` applies to an exclusive target.
    fn is_overloaded(&self, full_ranks: &FullRankCounts, worker: WorkerWithDpRank) -> bool {
        let overloaded = self
            .overloaded
            .get_or_init(|| self.eligibility.overloaded_workers());
        !self
            .queued
            .request
            .eligibility_with_overloaded(overloaded.as_deref())
            .with_available_workers(self.available())
            .with_full_worker_ranks(full_ranks)
            .affinity_target_is_eligible(self.configs(), worker.into())
    }
}

/// Asks the dispatch gate about one head inside a dispatch predicate: `false` holds the head
/// and records the earliest requested recheck still in the future; `true` stores the gate's
/// target on the head.
fn gate_allows(
    gate: &dyn DispatchGate,
    policy_class: &str,
    queued: &QueuedRequest,
    is_eligible: &dyn Fn(WorkerWithDpRank) -> bool,
    is_overloaded: &dyn Fn(WorkerWithDpRank) -> bool,
    restricted: bool,
    recheck_at: &Cell<Option<Instant>>,
) -> bool {
    let head =
        queued
            .dispatch_head(policy_class)
            .with_eligibility(is_eligible, is_overloaded, restricted);
    match gate.check(&head) {
        DispatchDecision::Go {
            target,
            backend_priority,
        } => {
            queued.gate_target.set(target);
            queued.gate_backend_priority.set(backend_priority);
            true
        }
        DispatchDecision::Hold { until } => {
            queued.gate_backend_priority.set(None);
            // A deadline that already passed arms nothing: re-arming it would wake the actor
            // again at once while the gate still holds.
            if let Some(until) = until.filter(|until| *until > Instant::now()) {
                recheck_at.set(Some(recheck_at.get().map_or(until, |at| at.min(until))));
            }
            false
        }
    }
}

/// One pass over the ready lane heads, asking whether each may dispatch now: the gate
/// first, then capacity for a class that queues on it, judged on the target the gate named
/// when it named one. Load is read per head, so a head sees the bookings made earlier in
/// the drain. The ranks past the host's reject thresholds are recorded at most once per
/// pass, for the first head with an exclusive affinity target, whichever lane it waits in.
struct DispatchPass<'a, P: SequencePublisher, C> {
    slots: &'a ActorSlots<P>,
    eligibility: &'a QueueEligibility,
    workers: &'a watch::Receiver<HashMap<WorkerId, C>>,
    gate: Option<&'a dyn DispatchGate>,
    /// The earliest recheck a held head asked for.
    gate_recheck_at: &'a Cell<Option<Instant>>,
    reject: Option<&'a RejectThresholdsProvider>,
    full_ranks: RefCell<&'a mut FullRankCounts>,
    /// Whether this pass has recorded `full_ranks` yet.
    full_ranks_fresh: Cell<bool>,
    /// Whether the available workers leave out a configured worker, read at most once per
    /// pass.
    available_narrowed: OnceCell<bool>,
    // Release the watch before a gate or its capacity provider can read it again.
    gate_workers: OnceCell<HashMap<WorkerId, GateWorkerConfig>>,
    /// Per class, the room answer its unconstrained heads share; all None as the pass starts.
    class_room: &'a [Cell<Option<bool>>],
    decay_now: Instant,
}

impl<'a, P: SequencePublisher + 'static, C: WorkerConfigLike> DispatchPass<'a, P, C> {
    /// The ranks past the host's reject thresholds, recorded at most once per pass, when a
    /// check first needs them.
    fn fresh_full_ranks(&self) -> std::cell::Ref<'_, &'a mut FullRankCounts> {
        if !self.full_ranks_fresh.replace(true) {
            let mut counts = self.full_ranks.borrow_mut();
            let rejecting = reset_full_ranks(&mut counts, reject_limits(self.reject));
            if let Some(full_ranks) = rejecting {
                self.slots
                    .record_full_worker_ranks_at(self.decay_now, full_ranks);
            }
        }
        self.full_ranks.borrow()
    }

    /// What `DispatchHead::is_restricted` reports: the head may use fewer ranks than the
    /// configured ones, because of its own limits or because the available workers leave
    /// out a configured worker. A gate's pool-wide answers count every configured worker.
    fn is_restricted(&self, head: &HeadRanks<'_, C>) -> bool {
        head.limits_its_ranks()
            || *self.available_narrowed.get_or_init(|| {
                self.eligibility
                    .available_workers(None)
                    .is_some_and(|available| {
                        self.workers
                            .borrow()
                            .keys()
                            .any(|worker| !available.contains(worker))
                    })
            })
    }

    fn is_overloaded(&self, head: &HeadRanks<'_, C>, worker: WorkerWithDpRank) -> bool {
        head.is_overloaded(&self.fresh_full_ranks(), worker)
    }

    /// Ask the gate which keyed lane may run. The drain alone wakes the chosen lane.
    fn prepare(&self, pending: &PolicyQueue<QueuedRequest>) -> Option<(usize, LaneKey)> {
        let gate = self.gate?;
        let mut winner = None;
        let lane_head = |key, request_id: &str| {
            (0..pending.class_count()).find_map(|index| {
                pending
                    .keyed_head(index, key)
                    .map(|(_, queued)| queued)
                    .filter(|queued| queued.request.mode.request_id() == Some(request_id))
            })
        };
        let is_lane_head = |key, request_id: &str| lane_head(key, request_id).is_some();
        // A gate asks about one head's ranks in a row, so the last head asked is kept
        // resolved rather than looked up and resolved again for every rank.
        let last_head = RefCell::new(None::<(LaneKey, String, Option<HeadRanks<'_, C>>)>);
        let ask_head = |key: LaneKey, request_id: &str, ask: &dyn Fn(&HeadRanks<'_, C>) -> bool| {
            let mut last = last_head.borrow_mut();
            if !matches!(&*last, Some((last_key, id, _)) if *last_key == key && id == request_id) {
                let head = lane_head(key, request_id).map(|queued| {
                    HeadRanks::new(self.eligibility, self.workers, queued, &self.gate_workers)
                });
                *last = Some((key, request_id.to_owned(), head));
            }
            last.as_ref()
                .and_then(|(_, _, head)| head.as_ref())
                .is_some_and(ask)
        };
        let is_eligible = |key, request_id: &str, worker| {
            ask_head(key, request_id, &|head| head.is_eligible(worker))
        };
        let is_overloaded = |key, request_id: &str, worker| {
            ask_head(key, request_id, &|head| self.is_overloaded(head, worker))
        };
        gate.prepare(
            &is_lane_head,
            &is_eligible,
            &is_overloaded,
            &mut |key, request_id, target| {
                for index in 0..pending.class_count() {
                    let Some((class, queued)) = pending.keyed_head(index, key) else {
                        continue;
                    };
                    if queued.request.mode.request_id() != Some(request_id) {
                        continue;
                    }
                    let previous = queued.gate_target.replace(target);
                    let fits = self.host_capacity(index, class, queued) == LaneCheck::Dispatch;
                    queued.gate_target.set(previous);
                    if fits {
                        winner = Some((index, key));
                    }
                    return fits;
                }
                false
            },
        );
        winner
    }

    fn check(
        &self,
        class_index: usize,
        class: &PolicyClassConfig,
        queued: &QueuedRequest,
    ) -> LaneCheck {
        if let Some(gate) = self.gate {
            let head = HeadRanks::new(self.eligibility, self.workers, queued, &self.gate_workers);
            if !gate_allows(
                gate,
                &class.name,
                queued,
                &|worker| head.is_eligible(worker),
                &|worker| self.is_overloaded(&head, worker),
                self.is_restricted(&head),
                self.gate_recheck_at,
            ) {
                return LaneCheck::Blocked(BlockReason::Gate);
            }
        }
        self.host_capacity(class_index, class, queued)
    }

    fn host_capacity(
        &self,
        class_index: usize,
        class: &PolicyClassConfig,
        queued: &QueuedRequest,
    ) -> LaneCheck {
        let request = &queued.request;
        // A gate's target is the rank whose room it checked, so it is judged alone, as an
        // exclusive selector's is, and the head never falls back to an unchecked rank.
        let gate_named = self.gate.is_some()
            && request.pinned_worker.is_none()
            && queued.gate_target.get().is_some();
        if !class.queueing_enabled() && !gate_named {
            return LaneCheck::Dispatch;
        }
        let target = queued.affinity_target();
        let exclusive = self.eligibility.exclusive || gate_named;
        let has_exclusive_target = exclusive && target.is_some();
        let shared_answer =
            !has_exclusive_target && queued.eligibility_refresh.is_none() && unconstrained(request);
        if shared_answer && let Some(room) = self.class_room[class_index].get() {
            return if room {
                LaneCheck::Dispatch
            } else {
                LaneCheck::Blocked(BlockReason::SharedCapacity)
            };
        }
        // Full ranks narrow only an exclusive target; otherwise the counts go unread.
        let full_ranks = if has_exclusive_target {
            self.fresh_full_ranks()
        } else {
            self.full_ranks.borrow()
        };
        let check = self.eligibility.with_refresh(
            request,
            target,
            exclusive,
            self.workers,
            &full_ranks,
            false,
            queued.eligibility_refresh.as_ref(),
            |configs, routing, _, _, _| {
                if gate_named && !routing.has_affinity_target() {
                    // The target is ineligible now, for load or availability. The head waits
                    // for it, or for the gate to name another, and is asked on every pass.
                    return LaneCheck::Blocked(BlockReason::Fallback);
                }
                if !class.queueing_enabled()
                    || !all_eligible_workers_full(
                        &self.slots.worker_load_reader(self.decay_now),
                        configs,
                        class.busy_thresholds,
                        routing,
                    )
                {
                    LaneCheck::Dispatch
                } else if has_exclusive_target
                    && request.pinned_worker.is_none()
                    && !routing.has_affinity_target()
                {
                    // `QueueEligibility::with_refresh` keeps an exclusive target only while it is
                    // eligible. It is gone: the head may go anywhere with room, so it
                    // competes on every pass.
                    LaneCheck::Blocked(BlockReason::Fallback)
                } else {
                    LaneCheck::Blocked(BlockReason::Capacity)
                }
            },
        );
        if shared_answer {
            self.class_room[class_index].set(Some(check == LaneCheck::Dispatch));
            if check == LaneCheck::Blocked(BlockReason::Capacity) {
                // Every unconstrained head of the class shares this refusal, so the queue
                // probes one of them on the next capacity change.
                return LaneCheck::Blocked(BlockReason::SharedCapacity);
            }
        }
        check
    }
}

impl<
    P: SequencePublisher + 'static,
    C: WorkerConfigLike + Send + Sync + 'static,
    Sel: WorkerSelector<C> + Send + 'static,
> SchedulerQueueActor<P, C, Sel>
{
    /// Whether the drain is waiting for an overlap refresh to end.
    fn refresh_is_running(&self) -> bool {
        self.head_refresher
            .as_ref()
            .is_some_and(HeadRefresher::is_running)
    }

    /// Whether a lane head can dispatch now. A hold this asks about still arms the gate's
    /// recheck, so a newly exposed root is woken at its own deadline. None can while a
    /// refresh runs, and the drain that follows the refresh asks the heads itself.
    pub(super) fn has_dispatchable_ready_head(&mut self) -> bool {
        if self.refresh_is_running() {
            return false;
        }
        let gate = self.dispatch_gate.get().cloned();
        self.with_dispatch_pass(gate.as_deref(), Instant::now(), |pending, pass, _| {
            let _ = pass.prepare(pending);
            pending
                .any_ready_head(|class_index, class, queued| pass.check(class_index, class, queued))
        })
    }

    /// Runs `ask` over the pending queue with a pass that starts here: no class has a room
    /// answer and the full ranks are not recorded yet. The earliest recheck the gate asked
    /// for during the pass is kept. `ask` also gets the queue's refresher, if it has one.
    fn with_dispatch_pass<R>(
        &mut self,
        gate: Option<&dyn DispatchGate>,
        decay_now: Instant,
        ask: impl FnOnce(
            &mut PolicyQueue<QueuedRequest>,
            &mut DispatchPass<'_, P, C>,
            Option<&HeadRefresher>,
        ) -> R,
    ) -> R {
        let gate_recheck_at = Cell::new(self.gate_recheck_at);
        self.class_room.clear();
        self.class_room.resize(self.pending.class_count(), None);
        let mut pass = DispatchPass {
            slots: &self.slots,
            eligibility: &self.eligibility,
            workers: &self.workers_with_configs,
            gate,
            gate_recheck_at: &gate_recheck_at,
            reject: self.reject_thresholds.as_ref(),
            full_ranks: RefCell::new(&mut self.gate_full_ranks),
            full_ranks_fresh: Cell::new(false),
            available_narrowed: OnceCell::new(),
            gate_workers: OnceCell::new(),
            class_room: Cell::from_mut(&mut self.class_room[..]).as_slice_of_cells(),
            decay_now,
        };
        let result = ask(&mut self.pending, &mut pass, self.head_refresher.as_ref());
        self.gate_recheck_at = gate_recheck_at.get();
        result
    }

    /// Consume recorded capacity changes before draining. A worker free re-asks the lanes
    /// waiting on that worker and every session lane blocked on capacity; a full recheck
    /// re-asks every capacity-blocked lane. Lanes the gate holds are re-asked only when the
    /// gate wakes the actor or its hold timer fires, since capacity alone cannot free them.
    /// `recheck` widens the scope for the caller's own reason. Returns whether an overlap
    /// refresh ended since the last call.
    pub(super) fn recheck_capacity_updates(&mut self, recheck: Option<RecheckScope>) -> bool {
        let drained = self.capacity_updates.drain_into(&mut self.capacity_workers);
        if drained.refresh_ended
            && let Some(refresher) = &self.head_refresher
        {
            refresher.settle();
        }
        let mut scope = recheck;
        if drained.gate_recheck {
            scope = Some(RecheckScope::All);
        }
        // Consume hints even when there is no pending work.
        if self.pending.pending_count() == 0 {
            return drained.refresh_ended;
        }
        let mut capacity_all = drained.full_recheck;
        if !capacity_all && scope.is_none() {
            // A changed worker without a config is gone: its lanes must look elsewhere.
            let configs = self.workers_with_configs.borrow();
            capacity_all = self
                .capacity_workers
                .iter()
                .any(|&worker| worker_config_for_rank(&configs, worker).is_err());
        }
        if capacity_all {
            scope = Some(scope.map_or(RecheckScope::Capacity, |scope| {
                scope.max(RecheckScope::Capacity)
            }));
        }
        match scope {
            Some(scope) => self.pending.recheck_blocked_lanes(scope),
            // Named workers freed: re-ask the lanes pinned or bound to them, and the session
            // lanes, which may run on any of them.
            None => {
                for &worker in &self.capacity_workers {
                    self.pending.recheck_worker(worker);
                }
            }
        }
        drained.refresh_ended
    }

    /// Drains after a change that may free blocked lanes: `recheck` names the lanes to ask
    /// again beyond what the recorded capacity changes call for.
    pub(super) fn handle_update(&mut self, recheck: Option<RecheckScope>) {
        self.expire_due_classes(Instant::now());
        let refresh_ended = self.recheck_capacity_updates(recheck);
        self.drain_ready(refresh_ended);
    }

    /// Admits ready work until no lane head can dispatch. It never awaits. The head DRR
    /// chose refreshes its overlap scores first if they are older than the threshold: it
    /// stays queued, and the drain ends here and waits until that refresh ends, when the
    /// pick is made again. `refresh_ended` is whether a refresh ended in this turn.
    fn drain_ready(&mut self, refresh_ended: bool) {
        // An empty queue returns before the gate is cloned: every completion wakes the actor.
        if self.pending.pending_count() == 0 || self.refresh_is_running() {
            return;
        }
        // The gate is installed once, before the actor starts.
        let gate = self.dispatch_gate.get().cloned();
        // Continuation draining stays actor-local; never self-send through the
        // bounded command channel while processing an update.
        while self.pending.pending_count() > 0 {
            let decay_now = Instant::now();
            // An expired head is rejected here rather than dispatched.
            self.expire_due_classes(decay_now);
            // Load is read after the previous admission booked, so this one sees that
            // reservation. Frees and peer bookings from other tasks can land between
            // two reads, as they can right after the gate.
            let extracted =
                self.with_dispatch_pass(gate.as_deref(), decay_now, |pending, pass, refresher| {
                    if let Some((index, key)) = pass.prepare(pending) {
                        pending.wake_keyed_head(index, key);
                    }
                    let check =
                        |class_index: usize, class: &PolicyClassConfig, queued: &QueuedRequest| {
                            pass.check(class_index, class, queued)
                        };
                    match refresher {
                        None => pending.extract_next(check),
                        Some(refresher) => pending.extract_next_if(check, |queued| {
                            !refresher.holds(queued, decay_now, refresh_ended)
                        }),
                    }
                });
            let Some((candidate, charge)) = extracted else {
                break;
            };
            let class_index = candidate.class_index();
            let mut queued = candidate.into_payload();
            // A refresh that ended while the request waited replaces its queued scores.
            let refreshed = queued.refresh.get_mut().take_scores();
            let was_refreshed = refreshed.is_some();
            if let Some(refreshed) = refreshed {
                tracing::debug!(
                    request_id = queued.request.mode.request_id().unwrap_or("unknown"),
                    wait_ms = queued.enqueue_at.elapsed().as_millis() as u64,
                    "refreshed overlap scores after long queue wait"
                );
                queued.request.overlap = refreshed.overlap;
                queued.request.kv_transfer_candidates = if queued.request.retain_kv_transfer_chain {
                    refreshed.kv_transfer_candidates
                } else {
                    None
                };
            }
            // The request selects under the target its dispatch check judged; the gate learns
            // the head left the queue once, here.
            let gate_backend_priority = if let Some(gate) = &gate {
                queued.request.affinity_target = queued.affinity_target();
                let target = queued.gate_target.take();
                let priority = queued.gate_backend_priority.take();
                let policy_class = &self.profile.class(class_index).name;
                gate.dispatched(
                    &queued.dispatch_head(policy_class),
                    queued.request.pinned_worker.or(target),
                );
                priority
            } else {
                None
            };
            let prepared = self
                .turn_prepared
                .take_for(queued.enqueue_turn, was_refreshed);
            tracing::trace!(
                policy_class = self.profile.class(class_index).name,
                "scheduling request from pending queue"
            );
            let context = AdmissionContext {
                class_index,
                due_at: queued.due_at,
                attempt_tx: queued.attempt_tx,
                lifecycle_transfer: queued.lifecycle_transfer,
                eligibility_refresh: queued.eligibility_refresh,
                backend_priority: gate_backend_priority.or(queued.ingress_priority),
            };
            // Admission checks the due time again before selection and before booking or
            // delivery.
            let admission = self.admit_one(context, queued.request, Instant::now(), prepared);
            self.pending.settle(charge, admission != Admission::Refused);
        }
    }
}
