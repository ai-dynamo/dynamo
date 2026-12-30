// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use tokio::sync::watch;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use super::overlap_refresh::{NoopOverlapScoresRefresh, OverlapScoresRefresh};
use super::prefill_load::PrefillLoadEstimator;
use super::queue::{
    BookingHandle, ClassQueueStats, SchedulerBookingCleanup, SchedulerBookingDescriptor,
    SchedulerQueue,
};
use super::selector::{WorkerSelector, log_selection};
use super::types::{
    AdmittedSchedulingResponse, AdvisorySchedulingResponse, AttemptId, KvSchedulerError,
    NonMaxOverlapSelectionObserver, OverloadedWorkerProvider, PotentialLoad, ScheduleRequest,
    SchedulingRequest, SchedulingResponse, WorkerAvailabilityProvider,
};
use crate::protocols::WorkerConfigLike;
use crate::selector::WorkerCapacityExt;
use crate::types::RejectThresholdsProvider;
use dynamo_admission::PolicyProfile;
#[cfg(test)]
use dynamo_admission::RouterQueuePolicy;
use dynamo_admission::host::ClassifyRequestHostExt;
use dynamo_admission::{ClassifyRequest, RequestClassifier, RequestInputs};
use dynamo_admission::{RequestClassifierRuntime, RequestLifecycle};
use dynamo_kv_hashing::LocalBlockHash;
use dynamo_kv_indexer::ResidentBlockCountsHandle;
use dynamo_router_protocol::worker::{WorkerId, WorkerWithDpRank};
use dynamo_slot_tracker::WorkerDpRange;
use dynamo_slot_tracker::{
    ActiveSequencesMultiWorker, LifecycleMutationOutcome, PrefillCompletion, PrefillTokenDeltas,
    SequenceError, SequencePublisher, SequenceRequest,
};
use dynamo_tokens::SequenceHash;
use dynamo_worker_selection::SelectionTraceSpec;
use dynamo_worker_selection::WorkerCapacity;
use dynamo_worker_selection::WorkerInputs;
use dynamo_worker_selection::host::CallerHints;

// Hash only stable caller restrictions. Transient load and availability should not
// split otherwise identical prefixes, and unconstrained requests need no allocation.
fn prefix_scope(request: &SchedulingRequest) -> u64 {
    use std::hash::{BuildHasher, RandomState};

    if request.allowed_worker_ids.is_none()
        && !request.routing_constraints.has_hard_constraints()
        && request.affinity_target.is_none()
    {
        return 0;
    }
    let allowed = request.allowed_worker_ids.as_ref().map(|ids| {
        let mut ids: Vec<_> = ids.iter().copied().collect();
        ids.sort_unstable();
        ids
    });
    let mut required: Vec<_> = request.routing_constraints.required_taints.iter().collect();
    required.sort_unstable();
    static KEYS: OnceLock<RandomState> = OnceLock::new();
    KEYS.get_or_init(RandomState::new)
        .hash_one((allowed, required, request.affinity_target))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WorkerConfigReconcileOutcome {
    Unchanged,
    Applied,
    Rejected,
}

pub struct LocalScheduler<
    P,
    C,
    Sel = super::selector::WorkerSelectionPolicy,
    RF = NoopOverlapScoresRefresh,
> where
    P: SequencePublisher,
    C: WorkerConfigLike,
    Sel: WorkerSelector<C>,
    RF: OverlapScoresRefresh,
{
    slots: Arc<ActiveSequencesMultiWorker<P>>,
    queue: Arc<SchedulerQueue<P, C, Sel, RF>>,
    queue_updates: watch::Sender<()>,
    request_classifier: OnceLock<Arc<RequestClassifierRuntime>>,
    worker_configs: watch::Receiver<HashMap<WorkerId, C>>,
    applied_worker_configs: Arc<Mutex<Option<HashMap<WorkerId, C>>>>,
    monitor_worker_configs: bool,
    track_prefill_tokens_default: bool,
    worker_type: &'static str,
}

impl<P, C, Sel, RF> LocalScheduler<P, C, Sel, RF>
where
    P: SequencePublisher + 'static,
    C: WorkerConfigLike + Clone + PartialEq + Send + Sync + 'static,
    Sel: WorkerSelector<C> + Send + 'static,
    RF: OverlapScoresRefresh + 'static,
{
    fn make_scheduling_request(
        &self,
        request: ScheduleRequest,
        resp_tx: Option<
            tokio::sync::oneshot::Sender<Result<AdmittedSchedulingResponse, KvSchedulerError>>,
        >,
    ) -> (SchedulingRequest, Option<Vec<LocalBlockHash>>) {
        let track_prefill_tokens = request
            .router_config_override
            .as_ref()
            .and_then(|cfg| cfg.track_prefill_tokens)
            .unwrap_or(self.track_prefill_tokens_default);
        let ScheduleRequest {
            mode,
            token_seq,
            block_hashes,
            isl_tokens,
            expected_output_tokens,
            affinity_target,
            pinned_worker,
            allowed_worker_ids,
            routing_constraints,
            router_config_override,
            priority_jump,
            strict_priority,
            policy_class,
            session_context,
            overlap,
            kv_transfer_candidates,
            retain_kv_transfer_chain,
            shared_cache_hits,
        } = request;
        let request = SchedulingRequest {
            mode,
            token_seq,
            isl_tokens,
            // Every hint is named, so one added to `CallerHints` fails to compile here until
            // the request supplies it.
            caller_hints: CallerHints {
                expected_output_tokens,
                priority_jump,
                strict_priority,
            },
            affinity_target,
            pinned_worker,
            allowed_worker_ids,
            routing_constraints,
            router_config_override,
            track_prefill_tokens,
            policy_class,
            session_context,
            overlap,
            kv_transfer_candidates,
            retain_kv_transfer_chain,
            shared_cache_hits,
            worker_loads: FxHashMap::default(),
            resp_tx,
        };

        (request, block_hashes)
    }

    fn worker_dp_ranges(workers: &HashMap<WorkerId, C>) -> Vec<WorkerDpRange> {
        workers
            .iter()
            .map(|(&id, cfg)| {
                WorkerDpRange::new(id, cfg.data_parallel_start_rank(), cfg.data_parallel_size())
            })
            .collect()
    }

    fn reconcile_worker_configs(
        slots: &ActiveSequencesMultiWorker<P>,
        current_workers: HashMap<WorkerId, C>,
        last_workers: &mut Option<HashMap<WorkerId, C>>,
    ) -> WorkerConfigReconcileOutcome {
        if last_workers.as_ref() == Some(&current_workers) {
            return WorkerConfigReconcileOutcome::Unchanged;
        }

        let dp_ranges = Self::worker_dp_ranges(&current_workers);
        if let Err(error) = slots.reconcile_workers(dp_ranges) {
            tracing::error!(%error, "Invalid worker topology update");
            return WorkerConfigReconcileOutcome::Rejected;
        }
        // The reject check judges each rank's projected load against the capacity it
        // reports, so the registry learns capacities together with the topology.
        slots.set_worker_capacities(current_workers.iter().map(|(&id, cfg)| {
            (
                WorkerDpRange::new(id, cfg.data_parallel_start_rank(), cfg.data_parallel_size()),
                WorkerCapacity::of(cfg),
            )
        }));
        *last_workers = Some(current_workers);
        WorkerConfigReconcileOutcome::Applied
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        slots: Arc<ActiveSequencesMultiWorker<P>>,
        workers_with_configs: watch::Receiver<HashMap<WorkerId, C>>,
        profile: PolicyProfile,
        block_size: u32,
        selector: Sel,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        overlap_scores_refresh: Option<Arc<RF>>,
        overloaded_worker_provider: Option<OverloadedWorkerProvider>,
        available_worker_provider: Option<WorkerAvailabilityProvider>,
        reject_thresholds: Option<RejectThresholdsProvider>,
        recheck_interval: Duration,
        track_prefill_tokens_default: bool,
        cancellation_token: CancellationToken,
        worker_type: &'static str,
        monitor_worker_configs: bool,
    ) -> Self {
        let queue = Arc::new(SchedulerQueue::new(
            Arc::clone(&slots),
            workers_with_configs.clone(),
            profile,
            block_size,
            selector,
            prefill_load_estimator,
            overlap_scores_refresh,
            overloaded_worker_provider,
            available_worker_provider,
            reject_thresholds,
        ));

        let (queue_updates, _) = watch::channel(());
        let applied_worker_configs = Arc::new(Mutex::new(None));

        if monitor_worker_configs {
            let slots_monitor = Arc::clone(&slots);
            let applied_configs_monitor = Arc::clone(&applied_worker_configs);
            let queue_config_updates = Arc::clone(&queue);
            let queue_updates_config = queue_updates.clone();
            let mut monitor_rx = workers_with_configs.clone();
            let monitor_cancel_token = cancellation_token.clone();
            tokio::spawn(async move {
                tracing::trace!("LocalScheduler workers monitoring task started");
                {
                    let mut applied = applied_configs_monitor.lock();
                    let current_workers = monitor_rx.borrow_and_update().clone();
                    Self::reconcile_worker_configs(&slots_monitor, current_workers, &mut applied);
                }

                loop {
                    tokio::select! {
                        _ = monitor_cancel_token.cancelled() => {
                            tracing::trace!("LocalScheduler workers monitoring task shutting down");
                            break;
                        }
                        result = monitor_rx.changed() => {
                            if result.is_err() {
                                tracing::warn!("LocalScheduler worker config watch dropped, shutting down");
                                break;
                            }
                        }
                    }

                    {
                        // Read the watch while holding the same lock as synchronous publishers.
                        let mut applied = applied_configs_monitor.lock();
                        let current_workers = monitor_rx.borrow_and_update().clone();
                        Self::reconcile_worker_configs(
                            &slots_monitor,
                            current_workers,
                            &mut applied,
                        );
                    }
                    // A publisher may already have applied this topology. The queue still
                    // needs every observed config update to recheck pending requests.
                    queue_config_updates.update().await;
                    let _ = queue_updates_config.send(());
                }
            });
        }

        let queue_remote_updates = Arc::clone(&queue);
        let queue_periodic_updates = Arc::clone(&queue);
        let mut remote_state_updates = slots.subscribe_remote_state_changes();
        let remote_update_cancel_token = cancellation_token.clone();
        let queue_updates_remote = queue_updates.clone();

        tokio::spawn(async move {
            tracing::trace!("LocalScheduler remote state listener started");

            loop {
                tokio::select! {
                    _ = remote_update_cancel_token.cancelled() => {
                        tracing::trace!("LocalScheduler remote state listener shutting down");
                        break;
                    }
                    result = remote_state_updates.changed() => {
                        if result.is_err() {
                            tracing::trace!("LocalScheduler remote state listener shutting down");
                            break;
                        }
                        queue_remote_updates.update().await;
                        let _ = queue_updates_remote.send(());
                    }
                }
            }
        });

        tokio::spawn(async move {
            let mut recheck_interval = tokio::time::interval(recheck_interval);
            tracing::trace!("LocalScheduler periodic queue update task started");

            loop {
                tokio::select! {
                    _ = cancellation_token.cancelled() => {
                        tracing::trace!("LocalScheduler periodic queue update task shutting down");
                        break;
                    }
                    _ = recheck_interval.tick() => {
                        queue_periodic_updates.update().await;
                    }
                }
            }
        });

        let scheduler = Self {
            slots,
            queue,
            queue_updates,
            request_classifier: OnceLock::new(),
            worker_configs: workers_with_configs,
            applied_worker_configs,
            monitor_worker_configs,
            track_prefill_tokens_default,
            worker_type,
        };
        if monitor_worker_configs {
            scheduler.apply_published_worker_configs();
        }
        scheduler
    }

    /// Apply published topology before a subsequent catalog mutation can replace it.
    pub fn apply_published_worker_configs(&self) {
        if !self.monitor_worker_configs {
            return;
        }
        let mut applied = self.applied_worker_configs.lock();
        let current_workers = self.worker_configs.borrow().clone();
        Self::reconcile_worker_configs(&self.slots, current_workers, &mut applied);
    }

    pub async fn schedule_request(
        &self,
        request: ScheduleRequest,
    ) -> Result<SchedulingResponse, KvSchedulerError> {
        self.schedule_request_admitted(request)
            .await
            .map(AdmittedSchedulingResponse::into_response)
    }

    pub fn policy_control(&self) -> &Arc<super::queue::RuntimePolicyControl> {
        self.queue.policy_control()
    }

    /// Schedule a request and return the router-internal admitted-attempt identity.
    pub async fn schedule_request_admitted(
        &self,
        request: ScheduleRequest,
    ) -> Result<AdmittedSchedulingResponse, KvSchedulerError> {
        self.schedule_request_admitted_with_context(request, Instant::now())
            .await
    }

    /// Schedule with the router's original ingress timing.
    pub async fn schedule_request_admitted_with_context(
        &self,
        request: ScheduleRequest,
        ingress_at: Instant,
    ) -> Result<AdmittedSchedulingResponse, KvSchedulerError> {
        let (admitted, booking) = self
            .schedule_request_with_booking_and_context(request, ingress_at)
            .await?;
        if let Some(booking) = booking {
            let _ = booking.commit();
        }
        Ok(admitted)
    }

    /// Schedule a request and return an armed handle for its booking: dropping
    /// the handle frees the booking, `commit` hands it to a longer-lived owner.
    /// The handle is `None` unless the mode is `TrackedWithLifecycle`.
    pub async fn schedule_request_with_booking(
        &self,
        request: ScheduleRequest,
    ) -> Result<(AdmittedSchedulingResponse, Option<BookingHandle>), KvSchedulerError> {
        self.schedule_request_with_booking_and_context(request, Instant::now())
            .await
    }

    /// Classify before acquiring a booking lease, preserving the caller's
    /// ingress timestamp across the classifier's await and returning the
    /// booking armed for its host.
    pub(crate) async fn schedule_request_with_booking_and_context(
        &self,
        request: ScheduleRequest,
        ingress_at: Instant,
    ) -> Result<(AdmittedSchedulingResponse, Option<BookingHandle>), KvSchedulerError> {
        let allow_reuse = request
            .router_config_override
            .as_ref()
            .and_then(|cfg| cfg.assume_kv_reuse)
            .unwrap_or(true);
        self.schedule_request_with_booking_and_refresh(request, ingress_at, None, None, allow_reuse)
            .await
    }

    pub(crate) fn requires_prefix_hashes(&self) -> bool {
        self.request_classifier.get().is_some_and(|classifier| {
            classifier
                .request_inputs()
                .contains(RequestInputs::REUSABLE_PREFIX)
        })
    }

    /// Schedule with a host-owned eligibility refresh, without extending request DTOs.
    pub(crate) async fn schedule_request_with_booking_and_refresh(
        &self,
        request: ScheduleRequest,
        ingress_at: Instant,
        eligibility_refresh: Option<crate::types::RequestEligibilityRefresh>,
        classifier_sequence_hashes: Option<&[SequenceHash]>,
        allow_prefix_reuse: bool,
    ) -> Result<(AdmittedSchedulingResponse, Option<BookingHandle>), KvSchedulerError> {
        let (resp_tx, resp_rx) = tokio::sync::oneshot::channel();
        let (mut request, block_hashes) = self.make_scheduling_request(request, Some(resp_tx));
        let request_id = request.mode.request_id().map(str::to_owned);
        let classified_request = self
            .classify_request(
                &mut request,
                ingress_at,
                eligibility_refresh.as_ref(),
                classifier_sequence_hashes,
                allow_prefix_reuse,
            )
            .await?;
        let policy_class = classified_request
            .as_ref()
            .and_then(ClassifyRequestHostExt::policy_class_override)
            .map(str::to_owned);
        let lifecycle_lease = self
            .queue
            .new_request_lifecycle_lease(request.mode.lifecycle_request_id());

        let lifecycle_lease = self
            .queue
            .enqueue_with_refresh(
                request,
                block_hashes,
                lifecycle_lease,
                None,
                classified_request,
                ingress_at,
                eligibility_refresh,
            )
            .await;

        let mut admitted = resp_rx
            .await
            .map_err(|_| KvSchedulerError::SubscriberShutdown)??;
        admitted.policy_class = policy_class;
        log_selection(request_id.as_deref(), &admitted.response);
        // No await between `commit()` and the handle build: the booking is
        // always guarded by exactly one of the lease and the handle.
        let booking = lifecycle_lease
            .and_then(|lease| lease.commit())
            .map(|booking| self.queue.booking_handle(booking));
        Ok((admitted, booking))
    }

    async fn classify_request(
        &self,
        request: &mut SchedulingRequest,
        ingress_at: Instant,
        eligibility_refresh: Option<&crate::types::RequestEligibilityRefresh>,
        classifier_sequence_hashes: Option<&[SequenceHash]>,
        allow_prefix_reuse: bool,
    ) -> Result<Option<ClassifyRequest>, KvSchedulerError> {
        let Some(classifier) = self.request_classifier.get() else {
            return Ok(None);
        };
        let Some(request_id) = request.mode.tracked_request_id() else {
            return Ok(None);
        };
        // A tracked admission with no registered lifecycle (Python bindings
        // `best_worker`) never emits lifecycle events, so
        // classifying it would corrupt plugin bookkeeping. It uses the default
        // queue inputs, exactly as if no classifier were installed.
        let Some(overrides_cached) = classifier.cached_overrides(request_id) else {
            return Ok(None);
        };
        // A retry whose lifecycle already carries overrides returns from `classify_with`
        // before the plugin runs, so it gets no load projection and no rows.
        let worker_inputs = if overrides_cached {
            WorkerInputs::NONE
        } else {
            classifier.worker_inputs()
        };
        if worker_inputs.contains(WorkerInputs::LOAD) {
            self.slots.project_worker_loads_into(
                request.token_seq.as_deref(),
                Instant::now(),
                &mut request.worker_loads,
                None,
            );
        }
        let (mut classification, workers) = self.queue.build_classify_request_with_refresh(
            request,
            ingress_at,
            worker_inputs,
            eligibility_refresh,
        );
        if !overrides_cached
            && classifier
                .request_inputs()
                .contains(RequestInputs::REUSABLE_PREFIX)
        {
            let profile = self.queue.profile();
            let class =
                profile.class(profile.resolve_class_index(request.policy_class.as_deref())?);
            if request.policy_class.is_none() {
                // Initial metadata only: do not create a class override on retries.
                classification = classification.with_initial_policy_class(&class.name);
            }
            if !allow_prefix_reuse || class.never_queues() {
                classification = classification.with_sequence_hashes(None);
            } else {
                if let Some(hashes) = classifier_sequence_hashes {
                    classification = classification.with_sequence_hashes(Some(hashes));
                }
                classification = classification.with_prefix_scope(prefix_scope(request));
            }
        }
        // The rows own their copy. Free the projection so a queued request does not retain
        // one entry per worker; the actor projects load again before selection.
        request.worker_loads = FxHashMap::default();
        classifier
            .classify_with(classification, &workers)
            .await
            .map(Some)
            .map_err(KvSchedulerError::from)
    }

    /// Install the request classifier plugin. Must be called from within a
    /// Tokio runtime: it spawns the classifier's event-delivery task.
    ///
    /// Returns `false` when a classifier is already installed.
    pub fn install_request_classifier(
        &self,
        classifier: Box<dyn RequestClassifier>,
        shutdown: CancellationToken,
    ) -> bool {
        // Building a runtime attaches the classifier's dispatch gate and spawns its delivery
        // task, so refuse a second classifier before building one.
        if self.request_classifier.get().is_some() {
            return false;
        }
        self.install_request_classifier_runtime(RequestClassifierRuntime::new(classifier, shutdown))
    }

    /// As [`Self::install_request_classifier`], with a runtime the caller built. One runtime
    /// may be installed on several schedulers, as the prefill router does across rebuilds; its
    /// dispatch gate then wakes the queue of each.
    pub fn install_request_classifier_runtime(
        &self,
        runtime: Arc<RequestClassifierRuntime>,
    ) -> bool {
        let installed = self.request_classifier.set(Arc::clone(&runtime)).is_ok();
        if installed
            && let Some(gate) = runtime.dispatch_gate()
            && let Some(recheck) = self.queue.install_dispatch_gate(gate)
        {
            runtime.wake_queue_on_gate_recheck(recheck);
        }
        installed
    }

    /// The installed classifier runtime, for a host's tests.
    #[cfg(any(test, feature = "testing"))]
    pub fn request_classifier_runtime(&self) -> Option<Arc<RequestClassifierRuntime>> {
        self.request_classifier.get().cloned()
    }

    /// Start the installed classifier's lifecycle for `request_id`; `None` when no
    /// classifier is installed.
    pub fn begin_request_lifecycle(
        &self,
        request_id: &str,
    ) -> Result<Option<RequestLifecycle>, KvSchedulerError> {
        self.request_classifier
            .get()
            .map(|classifier| {
                classifier
                    .begin_request(request_id)
                    .map_err(KvSchedulerError::from)
            })
            .transpose()
    }

    /// Select a worker from current scheduler state without queue admission or booking.
    pub async fn select_without_admission(
        &self,
        request: ScheduleRequest,
    ) -> Result<AdvisorySchedulingResponse, KvSchedulerError> {
        self.select_without_admission_with_refresh(request, None)
            .await
    }

    /// Probe current host eligibility without booking or queueing.
    pub(crate) async fn select_without_admission_with_refresh(
        &self,
        request: ScheduleRequest,
        eligibility_refresh: Option<crate::types::RequestEligibilityRefresh>,
    ) -> Result<AdvisorySchedulingResponse, KvSchedulerError> {
        let (request, _block_hashes) = self.make_scheduling_request(request, None);
        let request_id = request.mode.request_id().map(str::to_owned);
        let advisory = self
            .queue
            .select_without_admission_with_refresh(request, eligibility_refresh)
            .await?;
        log_selection(request_id.as_deref(), &advisory.response);
        Ok(advisory)
    }

    /// Install the observer for admitted selections that sacrifice KV overlap.
    ///
    /// Returns `false` when an observer is already installed.
    pub fn set_non_max_overlap_selection_observer(
        &self,
        observer: NonMaxOverlapSelectionObserver,
    ) -> bool {
        self.queue.set_non_max_overlap_selection_observer(observer)
    }

    /// Install per-candidate cost capture for admitted selections.
    ///
    /// Returns `false` when a spec is already installed.
    pub fn set_selection_trace(&self, spec: SelectionTraceSpec) -> bool {
        self.queue.set_selection_trace(spec)
    }

    /// Lend the partition's live resident block counts to every selection, for a policy that
    /// declared [`WorkerInputs::RESIDENT_BLOCKS`].
    ///
    /// Returns `false` when counts are already installed.
    pub fn set_resident_block_counts(&self, counts: ResidentBlockCountsHandle) -> bool {
        self.queue.set_resident_block_counts(counts)
    }

    pub async fn add_request(&self, req: SequenceRequest) -> Result<(), SequenceError> {
        self.slots.add_request(req, Instant::now())
    }

    /// Book a request and return the router-internal attempt identity.
    pub async fn add_request_admitted(
        &self,
        req: SequenceRequest,
    ) -> Result<AttemptId, SequenceError> {
        self.slots.add_request_admitted(req, Instant::now())
    }

    /// Book a request only when its worker is already registered, so a request
    /// racing worker removal cannot lazily recreate the removed worker/rank.
    /// The returned handle guards the booking: dropping it frees the booking,
    /// `commit` hands it over.
    pub fn add_request_if_registered_guarded(
        &self,
        req: SequenceRequest,
    ) -> Result<BookingHandle, SequenceError> {
        let request_id = req.request_id.clone();
        let worker = req.worker;
        let attempt_id = self
            .slots
            .add_request_if_registered_admitted(req, Instant::now())?;
        Ok(self.queue.booking_handle(SchedulerBookingDescriptor {
            request_id,
            worker,
            attempt_id,
        }))
    }

    /// Apply completion and notify pending admission before returning.
    pub async fn mark_prefill_completed(&self, request_id: &str) -> Result<(), SequenceError> {
        let request_id = request_id.to_string();
        let worker = self.slots.request_worker(&request_id);
        let outcome = self
            .slots
            .mark_prefill_completed(&request_id, Instant::now())?;
        if worker.is_none() && !outcome.is_applied() {
            return Err(SequenceError::RequestNotFound { request_id });
        }
        self.slots.publish_prefill_completed(&request_id);
        if outcome.is_applied() {
            self.queue.capacity_changed(worker);
        }
        Ok(())
    }

    /// Release state and notify pending admission before returning.
    pub async fn free(&self, request_id: &str) -> Result<(), SequenceError> {
        let request_id = request_id.to_string();
        let worker = self.slots.request_worker(&request_id);
        let outcome = self.slots.free(&request_id, Instant::now())?;
        if worker.is_none() && !outcome.is_applied() {
            return Err(SequenceError::RequestNotFound { request_id });
        }
        if outcome.is_applied() {
            self.queue.capacity_changed(worker);
        }
        Ok(())
    }

    /// Release a booking only if it still belongs to `worker`.
    ///
    /// An ownership mismatch is a harmless no-op, which makes this safe for
    /// delayed cleanup that captured the worker when it acquired the booking.
    pub async fn free_if_worker(
        &self,
        request_id: &str,
        worker: WorkerWithDpRank,
    ) -> Result<(), SequenceError> {
        let request_id = request_id.to_string();
        let outcome = self
            .slots
            .free_if_worker(&request_id, worker, Instant::now())?;
        if outcome.is_applied() {
            self.queue.capacity_changed(Some(worker));
        }
        Ok(())
    }

    /// Whether `request_id` currently holds a booking on any worker.
    pub fn has_request(&self, request_id: &str) -> bool {
        self.slots.request_worker(request_id).is_some()
    }

    /// Whether `booking` still describes a live booking in the slot tracker.
    pub fn has_booking(&self, booking: &SchedulerBookingDescriptor) -> bool {
        self.slots.has_booking(booking)
    }

    /// Release a booking only if `booking` still describes it; `NoChange` when
    /// the id was freed or rebooked since the descriptor was taken.
    pub async fn free_if_booking(
        &self,
        booking: &SchedulerBookingDescriptor,
    ) -> Result<LifecycleMutationOutcome, SequenceError> {
        self.free_if_booking_with_cleanup(booking, || {}).await
    }

    /// Complete owner cleanup after a successful release (including a stale
    /// booking's `NoChange`), then notify pending admission before returning.
    pub async fn free_if_booking_with_cleanup(
        &self,
        booking: &SchedulerBookingDescriptor,
        cleanup: impl FnOnce(),
    ) -> Result<LifecycleMutationOutcome, SequenceError> {
        let outcome = self.slots.free_if_booking(
            &booking.request_id,
            booking.worker,
            booking.attempt_id,
            Instant::now(),
        )?;
        cleanup();
        if outcome.is_applied() {
            self.queue.capacity_changed(Some(booking.worker));
        }
        Ok(outcome)
    }

    /// The booking release a host hands to its request lease, so a dropped lease frees
    /// its booking.
    pub fn booking_cleanup(&self) -> SchedulerBookingCleanup {
        self.queue.booking_cleanup()
    }

    /// `NoChange` when the booking no longer matches or its prefill was
    /// already marked complete. `Applied` confirms the state mutation, the
    /// ordered completion event, and a capacity notification when prompt load
    /// was released; it does not confirm completion of pending admission.
    pub async fn mark_prefill_completed_if_booking(
        &self,
        booking: &SchedulerBookingDescriptor,
    ) -> Result<LifecycleMutationOutcome, KvSchedulerError> {
        self.queue.ensure_running()?;
        let completion = self
            .slots
            .mark_prefill_completed_if_booking(
                &booking.request_id,
                booking.worker,
                booking.attempt_id,
                Instant::now(),
            )
            .map_err(|error| KvSchedulerError::BookingFailed(error.to_string()))?;
        Ok(match completion {
            PrefillCompletion::Unchanged => LifecycleMutationOutcome::NoChange,
            PrefillCompletion::PhaseChanged => LifecycleMutationOutcome::Applied,
            PrefillCompletion::LoadReleased => {
                self.queue.capacity_changed(Some(booking.worker));
                LifecycleMutationOutcome::Applied
            }
        })
    }

    /// Republish the ordered prefill-completion event while `booking` is live.
    pub fn publish_prefill_completed_if_booking(
        &self,
        booking: &SchedulerBookingDescriptor,
    ) -> bool {
        self.slots.publish_prefill_completed_if_booking(booking)
    }

    /// A sender that re-publishes the prefill-completion event for a booking this
    /// router made and that is past prefill, so peer routers keep their copy of it
    /// alive. It does nothing for any other booking.
    pub fn prefill_keepalive(
        &self,
    ) -> impl Fn(&SchedulerBookingDescriptor) + Send + Sync + 'static {
        let slots = Arc::clone(&self.slots);
        move |booking| slots.publish_prefill_keepalive_if_booking(booking)
    }

    /// Wait for an admission recheck when a class queues on capacity or a dispatch gate is
    /// installed, and the actor is running. This does not wait for blocked requests to finish
    /// or for the queue to empty. Otherwise return immediately without an admission barrier.
    pub async fn update_queue(&self) {
        self.queue.update().await;
    }

    /// Process submitted admissions and ready work, including when queueing is
    /// disabled. Capacity-blocked requests remain pending. Scheduling futures
    /// must be polled to submit their commands before awaiting this barrier.
    pub async fn admission_barrier(&self) -> Result<(), KvSchedulerError> {
        self.queue.admission_barrier().await
    }

    pub fn pending_count(&self) -> usize {
        self.queue.pending_count()
    }

    pub fn pending_isl_tokens(&self) -> usize {
        self.queue.pending_isl_tokens()
    }

    pub fn class_queue_stats(&self, class_index: usize) -> Option<ClassQueueStats> {
        self.queue.class_queue_stats(class_index)
    }

    pub fn worker_type(&self) -> &'static str {
        self.worker_type
    }

    pub fn subscribe_queue_updates(&self) -> watch::Receiver<()> {
        self.queue_updates.subscribe()
    }

    pub fn add_output_block(
        &self,
        request_id: &str,
        decay_fraction: Option<f64>,
    ) -> Result<(), SequenceError> {
        self.slots
            .add_output_block(&request_id.to_string(), decay_fraction)
    }

    /// Apply output updates directly without checking queue shutdown.
    ///
    /// Zero counts and stale or missing bookings return `NoChange`. A zero count
    /// does not mutate state or emit load observations.
    pub fn add_output_blocks_if_booking_sync(
        &self,
        booking: &SchedulerBookingDescriptor,
        num_blocks: usize,
        decay_fraction: Option<f64>,
    ) -> Result<LifecycleMutationOutcome, SequenceError> {
        self.slots.add_output_blocks_if_booking(
            &booking.request_id,
            booking.worker,
            booking.attempt_id,
            num_blocks,
            decay_fraction,
        )
    }

    /// Apply block and progress updates for a current booking without waiting for admission.
    /// Progress-only updates leave output blocks and published load unchanged.
    pub async fn update_output_if_booking(
        &self,
        booking: &SchedulerBookingDescriptor,
        num_blocks: usize,
        decay_fraction: Option<f64>,
        progress: Option<dynamo_slot_tracker::host::DecodeProgressUpdate>,
    ) -> Result<(), KvSchedulerError> {
        self.queue.ensure_running()?;
        self.slots
            .update_output_if_booking(
                &booking.request_id,
                booking.worker,
                booking.attempt_id,
                num_blocks,
                decay_fraction,
                progress,
            )
            .map(|_| ())
            .map_err(|error| KvSchedulerError::BookingFailed(error.to_string()))
    }

    pub fn get_potential_loads(
        &self,
        token_seq: Option<Vec<SequenceHash>>,
        isl_tokens: usize,
        effective_cached_tokens: FxHashMap<WorkerWithDpRank, usize>,
        track_prefill_tokens: bool,
    ) -> Vec<PotentialLoad> {
        let decay_now = Instant::now();
        let prefill_token_deltas = if track_prefill_tokens {
            let by_worker = effective_cached_tokens
                .iter()
                .map(|(worker, cached_tokens)| {
                    let delta =
                        super::prefill_load::effective_prefill_tokens(isl_tokens, *cached_tokens);
                    (*worker, delta)
                })
                .collect();
            PrefillTokenDeltas::new(isl_tokens, by_worker)
        } else {
            PrefillTokenDeltas::none()
        };
        let (decode_blocks, prefill_tokens, active_requests) =
            self.slots.potential_blocks_and_tokens_at::<true>(
                token_seq.as_deref(),
                &prefill_token_deltas,
                decay_now,
            );
        let active_requests = active_requests.expect("active request projection should be present");

        let mut loads = Vec::with_capacity(decode_blocks.len());
        for (worker, potential_decode_blocks) in decode_blocks {
            loads.push(PotentialLoad {
                worker_id: worker.worker_id,
                dp_rank: worker.dp_rank,
                potential_prefill_tokens: prefill_tokens
                    .get(&worker)
                    .copied()
                    .unwrap_or(isl_tokens),
                potential_decode_blocks,
                active_requests: active_requests.get(&worker).copied().unwrap_or(0),
            });
        }

        loads
    }

    /// Age of the oldest request still counted on `worker`, if it has one. Scans that
    /// worker's active requests, so it is for inspection, not the selection path.
    pub fn oldest_request_age(&self, worker: WorkerWithDpRank, now: Instant) -> Option<Duration> {
        self.slots.oldest_request_age(worker, now)
    }

    /// Requests the absolute-age expiry guard has removed since this scheduler started.
    /// Lease expiry is not counted.
    pub fn expired_requests(&self) -> u64 {
        self.slots.expired_requests()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use tokio::sync::{mpsc, watch};

    use super::*;
    use crate::PrefillLoadEstimator;
    use crate::overlap::OverlapSignals;
    use crate::selector::DefaultWorkerSelector;
    use crate::test_utils::{NoopSequencePublisher, SimpleWorkerConfig, local_test_scheduler_with};
    use crate::types::{AdmissionAttempt, ScheduleMode, TierOverlapBlocks};
    use dynamo_admission::{
        DispatchDecision, DispatchGate, DispatchHead, DispatchRecheck, RequestClassifierError,
    };
    use dynamo_slot_tracker::BusyThresholds;
    use dynamo_slot_tracker::SequenceSubscriber;
    use dynamo_slot_tracker::host::ActiveSequenceEventOrigin;
    use dynamo_slot_tracker::host::BusyThresholdsHostExt;
    use dynamo_slot_tracker::{ActiveSequenceEvent, ActiveSequenceEventData};
    use dynamo_worker_selection::WorkerCandidates;

    struct TestSequenceSubscriber {
        rx: mpsc::UnboundedReceiver<ActiveSequenceEvent>,
    }

    impl SequenceSubscriber for TestSequenceSubscriber {
        async fn next_event(&mut self) -> Option<anyhow::Result<ActiveSequenceEvent>> {
            self.rx.recv().await.map(Ok)
        }
    }

    struct FixedPrefillLoadEstimator {
        duration: Duration,
    }

    fn poll_once<F: std::future::Future>(future: F) -> std::task::Poll<F::Output> {
        std::pin::pin!(future).poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
    }

    #[tokio::test]
    async fn lifecycle_updates_do_not_wait_for_the_actor_in_either_queueing_mode() {
        let worker = WorkerWithDpRank::new(0, 0);
        for threshold in [None, Some(0.5)] {
            let (scheduler, slots, _configs, cancellation) = make_scheduler(
                HashMap::from([(0, SimpleWorkerConfig::default())]),
                threshold,
                false,
                None,
            );
            let booking = scheduler
                .add_request_if_registered_guarded(SequenceRequest {
                    request_id: "output".into(),
                    token_sequence: None,
                    track_prefill_tokens: true,
                    expected_output_tokens: None,
                    prefill_load_hint: Some(dynamo_slot_tracker::PrefillLoadHint {
                        initial_effective_prefill_tokens: 64,
                        expected_prefill_duration: None,
                    }),
                    worker,
                })
                .unwrap()
                .commit();
            let before = slots.active_blocks()[&worker];
            // A single poll on this current-thread runtime cannot run the actor.
            assert!(matches!(
                poll_once(scheduler.update_output_if_booking(&booking, 3, None, None)),
                std::task::Poll::Ready(Ok(()))
            ));
            assert_eq!(slots.active_blocks()[&worker], before + 3);
            assert!(matches!(
                poll_once(scheduler.mark_prefill_completed_if_booking(&booking)),
                std::task::Poll::Ready(Ok(LifecycleMutationOutcome::Applied))
            ));
            assert_eq!(slots.active_tokens(Instant::now())[&worker], 0);
            assert!(matches!(
                poll_once(scheduler.mark_prefill_completed_if_booking(&booking)),
                std::task::Poll::Ready(Ok(LifecycleMutationOutcome::NoChange))
            ));
            assert!(matches!(
                poll_once(scheduler.free_if_booking(&booking)),
                std::task::Poll::Ready(Ok(LifecycleMutationOutcome::Applied))
            ));
            assert!(matches!(
                poll_once(scheduler.update_output_if_booking(&booking, 3, None, None)),
                std::task::Poll::Ready(Ok(()))
            ));
            slots.assert_completely_drained(Instant::now());
            if threshold.is_some() {
                assert!(poll_once(scheduler.update_queue()).is_pending());
                scheduler.update_queue().await;
            } else {
                assert!(poll_once(scheduler.update_queue()).is_ready());
            }
            cancellation.cancel();
        }
    }

    #[tokio::test]
    async fn phase_only_booking_completion_reports_applied_once() {
        let worker = WorkerWithDpRank::new(0, 0);
        let (scheduler, _slots, _configs, cancellation) = make_scheduler(
            HashMap::from([(0, SimpleWorkerConfig::default())]),
            None,
            false,
            None,
        );
        let booking = scheduler
            .add_request_if_registered_guarded(SequenceRequest {
                request_id: "cached".into(),
                token_sequence: None,
                track_prefill_tokens: false,
                expected_output_tokens: None,
                prefill_load_hint: None,
                worker,
            })
            .unwrap()
            .commit();

        // `Applied` tells the reservation path that the completion event is already
        // published, so it does not republish it as a fallback.
        assert_eq!(
            scheduler
                .mark_prefill_completed_if_booking(&booking)
                .await
                .unwrap(),
            LifecycleMutationOutcome::Applied
        );
        assert_eq!(
            scheduler
                .mark_prefill_completed_if_booking(&booking)
                .await
                .unwrap(),
            LifecycleMutationOutcome::NoChange
        );
        cancellation.cancel();
    }

    impl PrefillLoadEstimator for FixedPrefillLoadEstimator {
        fn predict_prefill_duration(
            &self,
            _batch_size: usize,
            _effective_isl: usize,
            _prefix: usize,
        ) -> anyhow::Result<Duration> {
            Ok(self.duration)
        }
    }

    #[allow(clippy::type_complexity)]
    fn make_scheduler(
        workers: HashMap<WorkerId, SimpleWorkerConfig>,
        threshold_frac: Option<f64>,
        monitor_worker_configs: bool,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
    ) -> (
        Arc<LocalScheduler<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>>,
        Arc<ActiveSequencesMultiWorker<NoopSequencePublisher>>,
        watch::Sender<HashMap<WorkerId, SimpleWorkerConfig>>,
        CancellationToken,
    ) {
        make_scheduler_with_replica_sync(
            workers,
            threshold_frac,
            monitor_worker_configs,
            prefill_load_estimator,
            false,
        )
    }

    #[allow(clippy::type_complexity)]
    fn make_scheduler_with_replica_sync(
        workers: HashMap<WorkerId, SimpleWorkerConfig>,
        threshold_frac: Option<f64>,
        monitor_worker_configs: bool,
        prefill_load_estimator: Option<Arc<dyn PrefillLoadEstimator>>,
        replica_sync: bool,
    ) -> (
        Arc<LocalScheduler<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>>,
        Arc<ActiveSequencesMultiWorker<NoopSequencePublisher>>,
        watch::Sender<HashMap<WorkerId, SimpleWorkerConfig>>,
        CancellationToken,
    ) {
        let cancel_token = CancellationToken::new();
        let (scheduler, slots, cfg_tx) = local_test_scheduler_with(
            workers,
            PolicyProfile::synthetic(threshold_frac, RouterQueuePolicy::Fcfs),
            64,
            cancel_token.clone(),
            replica_sync,
            prefill_load_estimator,
            monitor_worker_configs,
        );
        (scheduler, slots, cfg_tx, cancel_token)
    }

    fn start_replica_sync(
        slots: &Arc<ActiveSequencesMultiWorker<NoopSequencePublisher>>,
        cancel_token: &CancellationToken,
    ) -> mpsc::UnboundedSender<ActiveSequenceEvent> {
        let (tx, rx) = mpsc::unbounded_channel();
        slots.start_replica_sync(TestSequenceSubscriber { rx }, cancel_token.clone());
        tx
    }

    async fn wait_for_pending_count(
        scheduler: &Arc<
            LocalScheduler<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>,
        >,
        expected: usize,
    ) {
        tokio::time::timeout(Duration::from_millis(250), async {
            loop {
                if scheduler.pending_count() == expected {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
    }

    fn request(mode: ScheduleMode) -> ScheduleRequest {
        ScheduleRequest {
            token_seq: Some(vec![1, 2, 3, 4]),
            ..crate::test_utils::test_schedule_request(mode, 64)
        }
    }

    fn tracked(request_id: &str) -> ScheduleRequest {
        request(ScheduleMode::Tracked {
            request_id: request_id.to_string(),
        })
    }

    #[tokio::test(start_paused = true)]
    async fn admission_barrier_processes_submitted_requests_in_both_queueing_modes() {
        let now = Instant::now();
        for threshold in [None, Some(0.5)] {
            let (scheduler, slots, _configs, cancellation) = make_scheduler(
                HashMap::from([(0, SimpleWorkerConfig::default())]),
                threshold,
                false,
                None,
            );
            let mut admission = Box::pin(scheduler.schedule_request_admitted(request(
                ScheduleMode::TrackedWithLifecycle {
                    request_id: "admitted".into(),
                },
            )));
            assert!(poll_once(admission.as_mut()).is_pending());
            if threshold.is_none() {
                // Keep the existing no-queue update fast path: it does not
                // drive the actor or finish the submitted admission.
                assert!(poll_once(scheduler.update_queue()).is_ready());
                assert!(poll_once(admission.as_mut()).is_pending());
            }
            scheduler.admission_barrier().await.unwrap();
            let std::task::Poll::Ready(Ok(admitted)) = poll_once(admission.as_mut()) else {
                panic!("barrier did not process a runnable admission");
            };
            assert_eq!(admitted.response.best_worker, WorkerWithDpRank::new(0, 0));
            assert!(matches!(admitted.attempt, AdmissionAttempt::Tracked(_)));
            assert!(scheduler.has_request("admitted"));
            scheduler.free("admitted").await.unwrap();
            scheduler.admission_barrier().await.unwrap();
            slots.assert_completely_drained(Instant::now());
            assert_eq!(Instant::now(), now);
            cancellation.cancel();
        }
    }

    #[tokio::test(start_paused = true)]
    async fn admission_barrier_handles_blocked_admission_cancellation_and_capacity() {
        let now = Instant::now();
        let (scheduler, slots, _configs, cancellation) = make_scheduler(
            HashMap::from([(
                0,
                SimpleWorkerConfig {
                    max_num_batched_tokens: Some(64),
                    ..Default::default()
                },
            )]),
            Some(0.5),
            false,
            None,
        );
        scheduler
            .schedule_request_admitted(request(ScheduleMode::TrackedWithLifecycle {
                request_id: "active".into(),
            }))
            .await
            .unwrap();
        let mut blocked = Box::pin(scheduler.schedule_request_admitted(request(
            ScheduleMode::TrackedWithLifecycle {
                request_id: "cancelled".into(),
            },
        )));
        assert!(poll_once(blocked.as_mut()).is_pending());
        scheduler.admission_barrier().await.unwrap();
        assert!(poll_once(blocked.as_mut()).is_pending());
        assert_eq!(scheduler.pending_count(), 1);
        drop(blocked);
        scheduler.admission_barrier().await.unwrap();
        assert_eq!(scheduler.pending_count(), 0);
        assert!(scheduler.has_request("active"));
        assert!(!scheduler.has_request("cancelled"));

        let mut next = Box::pin(scheduler.schedule_request_admitted(request(
            ScheduleMode::TrackedWithLifecycle {
                request_id: "next".into(),
            },
        )));
        assert!(poll_once(next.as_mut()).is_pending());
        scheduler.admission_barrier().await.unwrap();
        assert!(poll_once(next.as_mut()).is_pending());
        scheduler.mark_prefill_completed("active").await.unwrap();
        scheduler.admission_barrier().await.unwrap();
        assert!(matches!(
            poll_once(next.as_mut()),
            std::task::Poll::Ready(Ok(_))
        ));
        assert_eq!(scheduler.pending_count(), 0);
        scheduler.free("active").await.unwrap();
        scheduler.free("next").await.unwrap();
        scheduler.admission_barrier().await.unwrap();
        slots.assert_completely_drained(Instant::now());
        assert_eq!(Instant::now(), now);
        cancellation.cancel();
    }

    #[tokio::test]
    async fn query_only_without_id_never_books_state() {
        let workers = HashMap::from([(0, SimpleWorkerConfig::default())]);
        let (scheduler, _slots, _cfg_tx, cancel_token) = make_scheduler(workers, None, true, None);

        let admitted = scheduler
            .schedule_request_admitted(request(ScheduleMode::QueryOnly { request_id: None }))
            .await
            .unwrap();
        assert_eq!(admitted.attempt, AdmissionAttempt::Untracked);

        let loads = scheduler.get_potential_loads(None, 0, Default::default(), false);
        assert_eq!(loads[0].active_requests, 0);
        cancel_token.cancel();
    }

    /// A gate that holds the sessions in `held` and prefers `target` for everything it lets go.
    struct TestGate {
        held: parking_lot::Mutex<std::collections::HashSet<String>>,
        hold_until: parking_lot::Mutex<Option<Instant>>,
        /// Keep holding with `hold_until` after it passes, as a gate that names a stale
        /// deadline would.
        hold_past_until: std::sync::atomic::AtomicBool,
        checks: AtomicUsize,
        target: Option<WorkerWithDpRank>,
        dispatched: parking_lot::Mutex<Vec<(String, Option<WorkerWithDpRank>)>>,
        recheck: std::sync::OnceLock<DispatchRecheck>,
    }

    impl TestGate {
        fn holding(sessions: &[&str], target: Option<WorkerWithDpRank>) -> Arc<Self> {
            Arc::new(Self {
                held: parking_lot::Mutex::new(sessions.iter().map(|s| (*s).to_owned()).collect()),
                hold_until: parking_lot::Mutex::new(None),
                hold_past_until: std::sync::atomic::AtomicBool::new(false),
                checks: AtomicUsize::new(0),
                target,
                dispatched: parking_lot::Mutex::new(Vec::new()),
                recheck: std::sync::OnceLock::new(),
            })
        }

        fn dispatched_ids(&self) -> Vec<String> {
            self.dispatched
                .lock()
                .iter()
                .map(|(id, _)| id.clone())
                .collect()
        }
    }

    impl DispatchGate for TestGate {
        fn check(&self, head: &DispatchHead<'_>) -> DispatchDecision {
            self.checks.fetch_add(1, Ordering::Relaxed);
            let held = head
                .info()
                .session_context()
                .is_some_and(|session| self.held.lock().contains(session.session_id()));
            if held {
                let until = *self.hold_until.lock();
                if self.hold_past_until.load(Ordering::Relaxed)
                    || until.is_none_or(|until| Instant::now() < until)
                {
                    return DispatchDecision::Hold { until };
                }
            }
            DispatchDecision::go(self.target)
        }

        fn dispatched(&self, head: &DispatchHead<'_>, target: Option<WorkerWithDpRank>) {
            self.dispatched.lock().push((
                head.info().request_id().unwrap_or_default().to_owned(),
                target,
            ));
        }

        fn attach(&self, recheck: DispatchRecheck) {
            assert!(self.recheck.set(recheck).is_ok(), "attached once");
        }
    }

    /// Keys each request's lane by its session id, as ThunderAgent does.
    fn key_by_session(mut request: ClassifyRequest) -> ClassifyRequest {
        if let Some(session) = request
            .info()
            .session_context()
            .map(|s| s.session_id().to_owned())
        {
            request.set_lane_key(&session);
        }
        request
    }

    /// A classifier that only keys lanes by session, for lane tests without a gate.
    struct SessionLaneClassifier;

    impl RequestClassifier for SessionLaneClassifier {
        fn classify(
            &mut self,
            request: ClassifyRequest,
            _workers: WorkerCandidates<'_>,
        ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
            Ok(key_by_session(request))
        }
    }

    struct GateClassifier(Arc<TestGate>);

    impl RequestClassifier for GateClassifier {
        fn classify(
            &mut self,
            request: ClassifyRequest,
            _workers: WorkerCandidates<'_>,
        ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
            Ok(key_by_session(request))
        }

        fn dispatch_gate(&self) -> Option<Arc<dyn DispatchGate>> {
            Some(Arc::clone(&self.0) as Arc<dyn DispatchGate>)
        }
    }

    fn session_request(request_id: &str, session_id: &str) -> ScheduleRequest {
        let mut request = request(ScheduleMode::TrackedWithLifecycle {
            request_id: request_id.into(),
        });
        request.session_context = Some(dynamo_router_protocol::session::SessionContext::new(
            session_id.into(),
            None,
            None,
            None,
        ));
        request
    }

    fn gated_scheduler(
        gate: &Arc<TestGate>,
    ) -> (
        Arc<LocalScheduler<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>>,
        CancellationToken,
    ) {
        gated_scheduler_with_threshold(gate, Some(0.5))
    }

    /// As [`gated_scheduler`]; `None` leaves every class without busy thresholds, so only the
    /// gate holds heads.
    fn gated_scheduler_with_threshold(
        gate: &Arc<TestGate>,
        threshold_frac: Option<f64>,
    ) -> (
        Arc<LocalScheduler<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>>,
        CancellationToken,
    ) {
        let roomy = SimpleWorkerConfig {
            max_num_batched_tokens: Some(10_000),
            ..Default::default()
        };
        let (scheduler, _slots, _configs, cancel) = make_scheduler(
            HashMap::from([(0, roomy.clone()), (1, roomy)]),
            threshold_frac,
            false,
            None,
        );
        assert!(scheduler.install_request_classifier(
            Box::new(GateClassifier(Arc::clone(gate))),
            cancel.clone(),
        ));
        assert!(
            gate.recheck.get().is_some(),
            "install hands the gate its recheck handle"
        );
        (scheduler, cancel)
    }

    type Admission = std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<AdmittedSchedulingResponse, KvSchedulerError>>>,
    >;

    /// Submits a request and lets the actor process it; returns the still-pending future.
    async fn submit(
        scheduler: &Arc<
            LocalScheduler<NoopSequencePublisher, SimpleWorkerConfig, DefaultWorkerSelector>,
        >,
        request: ScheduleRequest,
    ) -> Admission {
        // A request with a lifecycle is classified, so the installed classifier keys its
        // lane; the lifecycle lives as long as the admission and ends when it resolves.
        let lifecycle = match &request.mode {
            ScheduleMode::TrackedWithLifecycle { request_id } => scheduler
                .begin_request_lifecycle(request_id)
                .expect("lifecycle begins"),
            _ => None,
        };
        let owned = Arc::clone(scheduler);
        let mut admission: Admission = Box::pin(async move {
            let _lifecycle = lifecycle;
            owned.schedule_request_admitted(request).await
        });
        assert!(poll_once(admission.as_mut()).is_pending());
        scheduler.admission_barrier().await.unwrap();
        admission
    }

    fn admitted_worker(admission: &mut Admission) -> Option<WorkerWithDpRank> {
        match poll_once(admission.as_mut()) {
            std::task::Poll::Ready(Ok(admitted)) => Some(admitted.response.best_worker),
            std::task::Poll::Ready(Err(error)) => panic!("admission failed: {error}"),
            std::task::Poll::Pending => None,
        }
    }

    #[tokio::test(start_paused = true)]
    async fn dispatch_gate_holds_one_session_lane_and_releases_on_notify() {
        let target = WorkerWithDpRank::new(1, 0);
        let gate = TestGate::holding(&["a"], Some(target));
        let (scheduler, cancel) = gated_scheduler(&gate);

        // Session a's turns are held. They arrived first, yet session b dispatches: a held head
        // blocks only its session's lane. The gate's target becomes the soft affinity target.
        let mut a1 = submit(&scheduler, session_request("a1", "a")).await;
        let mut a2 = submit(&scheduler, session_request("a2", "a")).await;
        let mut b1 = submit(&scheduler, session_request("b1", "b")).await;
        assert_eq!(admitted_worker(&mut b1), Some(target));
        assert_eq!(admitted_worker(&mut a1), None);
        assert_eq!(admitted_worker(&mut a2), None);
        assert_eq!(scheduler.pending_count(), 2);
        assert_eq!(gate.dispatched_ids(), ["b1"]);

        // Nothing changes without a recheck.
        scheduler.admission_barrier().await.unwrap();
        assert_eq!(admitted_worker(&mut a1), None);

        // The gate releases the session and wakes the queue: both held turns go, in order.
        gate.held.lock().clear();
        gate.recheck.get().unwrap().notify();
        scheduler.admission_barrier().await.unwrap();
        assert_eq!(admitted_worker(&mut a1), Some(target));
        assert_eq!(admitted_worker(&mut a2), Some(target));
        assert_eq!(scheduler.pending_count(), 0);
        assert_eq!(gate.dispatched_ids(), ["b1", "a1", "a2"]);
        assert!(
            gate.dispatched
                .lock()
                .iter()
                .all(|(_, target_seen)| *target_seen == Some(target))
        );
        cancel.cancel();
    }

    #[tokio::test(start_paused = true)]
    async fn dispatch_gate_hold_until_wakes_the_queue_without_a_notify() {
        let gate = TestGate::holding(&["a"], None);
        let until = Instant::now() + Duration::from_secs(5);
        *gate.hold_until.lock() = Some(until);
        let (scheduler, cancel) = gated_scheduler(&gate);

        let mut a1 = submit(&scheduler, session_request("a1", "a")).await;
        assert_eq!(admitted_worker(&mut a1), None);

        // The actor armed a timer for the hold. Once it fires, the actor rechecks on its own:
        // no barrier, no notify, only yields so the actor task can run.
        tokio::time::advance(Duration::from_secs(5)).await;
        let mut admitted = None;
        for _ in 0..64 {
            tokio::task::yield_now().await;
            admitted = admitted_worker(&mut a1);
            if admitted.is_some() {
                break;
            }
        }
        assert!(admitted.is_some(), "the hold timer must wake the queue");
        assert_eq!(gate.dispatched_ids(), ["a1"]);
        cancel.cancel();
    }

    #[tokio::test(start_paused = true)]
    async fn capacity_change_leaves_a_gate_held_head_to_the_gate_without_busy_thresholds() {
        let gate = TestGate::holding(&["a"], None);
        let (scheduler, cancel) = gated_scheduler_with_threshold(&gate, None);

        let mut b1 = submit(&scheduler, session_request("b1", "b")).await;
        assert!(admitted_worker(&mut b1).is_some());
        let mut a1 = submit(&scheduler, session_request("a1", "a")).await;
        assert_eq!(admitted_worker(&mut a1), None);
        let asked = gate.checks.load(Ordering::SeqCst);

        // The gate would now let a go, but nothing has asked it: no notify, no timer. Only
        // yields, so the actor runs without a barrier's full recheck.
        gate.held.lock().clear();
        for _ in 0..64 {
            tokio::task::yield_now().await;
        }
        assert_eq!(admitted_worker(&mut a1), None);

        // b1 frees its worker. A capacity change cannot release a head the gate holds, so the
        // gate is not asked again and a stays queued.
        scheduler.free("b1").await.unwrap();
        for _ in 0..64 {
            tokio::task::yield_now().await;
        }
        assert_eq!(admitted_worker(&mut a1), None);
        assert_eq!(gate.checks.load(Ordering::SeqCst), asked);

        // The gate's own wake is what re-asks its held lanes.
        gate.recheck.get().expect("gate attached").notify();
        let mut admitted = None;
        for _ in 0..64 {
            tokio::task::yield_now().await;
            admitted = admitted_worker(&mut a1);
            if admitted.is_some() {
                break;
            }
        }
        assert!(
            admitted.is_some(),
            "the gate's notify must recheck held lanes"
        );
        cancel.cancel();
    }

    #[tokio::test(start_paused = true)]
    async fn second_classifier_is_refused_before_its_gate_is_attached() {
        // Both classifiers return the same gate, and `TestGate` accepts one handle only.
        let gate = TestGate::holding(&[], None);
        let (scheduler, _slots, _configs, cancel) =
            make_scheduler(HashMap::new(), None, false, None);
        assert!(scheduler.install_request_classifier(
            Box::new(GateClassifier(Arc::clone(&gate))),
            cancel.clone(),
        ));
        assert!(!scheduler.install_request_classifier(
            Box::new(GateClassifier(Arc::clone(&gate))),
            cancel.clone(),
        ));
        cancel.cancel();
    }

    #[tokio::test(start_paused = true)]
    async fn shared_classifier_runtime_wakes_every_queue_it_is_installed_on() {
        // One runtime outlives a router rebuild: the retired scheduler still holds a turn when
        // the rebuilt one installs the same runtime. `TestGate` accepts one handle only.
        let gate = TestGate::holding(&["a"], None);
        let roomy = SimpleWorkerConfig {
            max_num_batched_tokens: Some(10_000),
            ..Default::default()
        };
        let workers = HashMap::from([(0, roomy)]);
        let (retired, _retired_slots, _retired_configs, cancel) =
            make_scheduler(workers.clone(), None, false, None);
        let (rebuilt, _rebuilt_slots, _rebuilt_configs, rebuilt_cancel) =
            make_scheduler(workers, None, false, None);
        let runtime = RequestClassifierRuntime::new(
            Box::new(GateClassifier(Arc::clone(&gate))),
            cancel.clone(),
        );
        assert!(retired.install_request_classifier_runtime(Arc::clone(&runtime)));
        assert!(rebuilt.install_request_classifier_runtime(runtime));

        let mut held_retired = submit(&retired, session_request("retired", "a")).await;
        let mut held_rebuilt = submit(&rebuilt, session_request("rebuilt", "a")).await;
        assert_eq!(admitted_worker(&mut held_retired), None);
        assert_eq!(admitted_worker(&mut held_rebuilt), None);

        // The gate's one notify releases both turns: no barrier, only yields so the actors run.
        gate.held.lock().clear();
        gate.recheck.get().expect("gate attached").notify();
        for _ in 0..64 {
            tokio::task::yield_now().await;
        }
        assert!(
            admitted_worker(&mut held_rebuilt).is_some(),
            "the notify must reach the queue that installed the runtime last"
        );
        assert!(
            admitted_worker(&mut held_retired).is_some(),
            "the notify must still reach the queue that installed the runtime first"
        );

        // A scheduler that is gone is skipped.
        drop(held_retired);
        drop(retired);
        gate.recheck.get().unwrap().notify();
        cancel.cancel();
        rebuilt_cancel.cancel();
    }

    #[tokio::test(start_paused = true)]
    async fn queue_update_rechecks_a_gate_without_busy_thresholds() {
        let gate = TestGate::holding(&["a"], None);
        let (scheduler, cancel) = gated_scheduler_with_threshold(&gate, None);

        let mut a1 = submit(&scheduler, session_request("a1", "a")).await;
        assert_eq!(admitted_worker(&mut a1), None);

        // The gate would now let a go. The periodic and worker-config updates still recheck
        // held heads when no class queues on capacity.
        gate.held.lock().clear();
        scheduler.update_queue().await;
        assert!(admitted_worker(&mut a1).is_some());
        cancel.cancel();
    }

    #[tokio::test(start_paused = true)]
    async fn dispatch_gate_hold_until_in_the_past_arms_no_timer() {
        let gate = TestGate::holding(&["a"], None);
        *gate.hold_until.lock() = Some(Instant::now());
        gate.hold_past_until.store(true, Ordering::Relaxed);
        let (scheduler, cancel) = gated_scheduler(&gate);

        let mut a1 = submit(&scheduler, session_request("a1", "a")).await;
        assert_eq!(admitted_worker(&mut a1), None);

        // A re-armed past deadline would wake the actor at once, ask the gate again, and loop.
        let checks = gate.checks.load(Ordering::Relaxed);
        for _ in 0..64 {
            tokio::task::yield_now().await;
        }
        tokio::time::advance(Duration::from_secs(5)).await;
        for _ in 0..64 {
            tokio::task::yield_now().await;
        }
        assert_eq!(gate.checks.load(Ordering::Relaxed), checks);
        assert_eq!(admitted_worker(&mut a1), None);
        cancel.cancel();
    }

    #[tokio::test(start_paused = true)]
    async fn dispatch_gate_target_does_not_override_a_hard_pin() {
        let pin = WorkerWithDpRank::new(0, 0);
        let gate = TestGate::holding(&[], Some(WorkerWithDpRank::new(1, 0)));
        let (scheduler, cancel) = gated_scheduler(&gate);

        let mut pinned = session_request("p1", "p");
        pinned.pinned_worker = Some(pin);
        let mut p1 = submit(&scheduler, pinned).await;
        assert_eq!(admitted_worker(&mut p1), Some(pin));
        assert_eq!(*gate.dispatched.lock(), [("p1".to_owned(), Some(pin))]);
        cancel.cancel();
    }

    #[tokio::test]
    async fn dispatch_gate_backend_priority_override_and_fallback() {
        #[derive(Clone, Copy)]
        struct PriorityGate(DispatchDecision);

        impl DispatchGate for PriorityGate {
            fn check(&self, _head: &DispatchHead<'_>) -> DispatchDecision {
                self.0
            }
        }

        impl RequestClassifier for PriorityGate {
            fn classify(
                &mut self,
                mut request: ClassifyRequest,
                _workers: WorkerCandidates<'_>,
            ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
                request.set_backend_priority(5);
                Ok(request)
            }

            fn dispatch_gate(&self) -> Option<Arc<dyn DispatchGate>> {
                Some(Arc::new(*self))
            }
        }

        for (decision, expected) in [
            (
                DispatchDecision::Go {
                    target: None,
                    backend_priority: Some(42),
                },
                42,
            ),
            (DispatchDecision::go(None), 5),
        ] {
            let workers = HashMap::from([(0, SimpleWorkerConfig::default())]);
            let (scheduler, _slots, _cfg_tx, cancel) = make_scheduler(workers, None, true, None);
            assert!(
                scheduler
                    .install_request_classifier(Box::new(PriorityGate(decision)), cancel.clone())
            );

            let req = session_request("prio-1", "s1");
            let _lifecycle = scheduler.begin_request_lifecycle("prio-1");
            let admitted = scheduler.schedule_request_admitted(req).await.unwrap();
            assert_eq!(admitted.backend_priority, Some(expected));
            cancel.cancel();
        }
    }

    struct CountingClassifier {
        calls: Arc<AtomicUsize>,
    }

    impl RequestClassifier for CountingClassifier {
        fn classify(
            &mut self,
            request: ClassifyRequest,
            workers: WorkerCandidates<'_>,
        ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            assert!(workers.is_empty());
            Ok(request)
        }
    }

    /// A tracked admission with no registered lifecycle takes the default
    /// path without reaching the plugin; only `begin_request_lifecycle` opts
    /// a request into classification. The runtime itself rejects ids it does
    /// not know, so this bypass lives here in the scheduler.
    #[tokio::test]
    async fn tracked_request_without_lifecycle_bypasses_the_classifier() {
        let workers = HashMap::from([(0, SimpleWorkerConfig::default())]);
        let (scheduler, _slots, _cfg_tx, cancel_token) = make_scheduler(workers, None, true, None);
        let calls = Arc::new(AtomicUsize::new(0));
        assert!(scheduler.install_request_classifier(
            Box::new(CountingClassifier {
                calls: Arc::clone(&calls),
            }),
            cancel_token.clone(),
        ));

        scheduler
            .schedule_request(request(ScheduleMode::Tracked {
                request_id: "unregistered".to_string(),
            }))
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        let _lifecycle = scheduler
            .begin_request_lifecycle("registered")
            .unwrap()
            .unwrap();
        scheduler
            .schedule_request(request(ScheduleMode::TrackedWithLifecycle {
                request_id: "registered".to_string(),
            }))
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        cancel_token.cancel();
    }

    #[tokio::test]
    async fn prefix_hashes_respect_cache_credit_without_changing_tracking() {
        struct Probe;
        impl RequestClassifier for Probe {
            fn required_request_inputs(&self) -> RequestInputs {
                RequestInputs::REUSABLE_PREFIX
            }

            fn classify(
                &mut self,
                req: ClassifyRequest,
                _: WorkerCandidates<'_>,
            ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
                if req.info().request_id() == Some("uncached") {
                    assert_eq!(req.sequence_hashes(), None);
                } else {
                    assert_eq!(req.sequence_hashes(), Some([17_u64].as_slice()));
                }
                assert!(req.policy_class().is_some());
                Ok(req)
            }
        }
        let (scheduler, _slots, _cfg, cancel) = make_scheduler(
            HashMap::from([(0, SimpleWorkerConfig::default())]),
            None,
            false,
            None,
        );
        assert!(scheduler.install_request_classifier(Box::new(Probe), cancel.clone()));
        for (id, reuse) in [("uncached", false), ("normal", true)] {
            let _lc = scheduler.begin_request_lifecycle(id).unwrap().unwrap();
            let mut req = session_request(id, "s");
            req.token_seq = Some(vec![17]);
            let (admitted, _booking) = scheduler
                .schedule_request_with_booking_and_refresh(req, Instant::now(), None, None, reuse)
                .await
                .unwrap();
            assert!(
                admitted.policy_class.is_none(),
                "inheriting a default is not an override"
            );
        }
        cancel.cancel();
    }

    #[tokio::test]
    async fn booking_admission_classifies_and_releases_on_drop() {
        let workers = HashMap::from([(0, SimpleWorkerConfig::default())]);
        let (scheduler, _slots, _cfg_tx, cancel_token) = make_scheduler(workers, None, true, None);
        let calls = Arc::new(AtomicUsize::new(0));
        assert!(scheduler.install_request_classifier(
            Box::new(CountingClassifier {
                calls: Arc::clone(&calls),
            }),
            cancel_token.clone(),
        ));
        let _lifecycle = scheduler
            .begin_request_lifecycle("booked")
            .unwrap()
            .unwrap();

        let (_, booking) = scheduler
            .schedule_request_with_booking(request(ScheduleMode::TrackedWithLifecycle {
                request_id: "booked".to_string(),
            }))
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(
            scheduler.get_potential_loads(None, 0, FxHashMap::default(), false)[0].active_requests,
            1
        );
        drop(booking.expect("admission must return an armed booking"));
        tokio::time::timeout(Duration::from_secs(1), async {
            while scheduler.get_potential_loads(None, 0, FxHashMap::default(), false)[0]
                .active_requests
                != 0
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("dropping the booking must release the attempt");
        cancel_token.cancel();
    }

    #[tokio::test(start_paused = true)]
    async fn booking_admission_applies_classifier_deadline_from_original_ingress() {
        struct DeadlineClassifier(Instant);
        impl RequestClassifier for DeadlineClassifier {
            fn classify(
                &mut self,
                mut request: ClassifyRequest,
                _workers: WorkerCandidates<'_>,
            ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
                assert_eq!(request.ingress_at(), self.0);
                request.set_due_at(self.0 + Duration::from_secs(1));
                Ok(request)
            }
        }

        let workers = HashMap::from([(0, SimpleWorkerConfig::default())]);
        let (scheduler, _slots, _cfg_tx, cancel_token) = make_scheduler(workers, None, true, None);
        let ingress_at = Instant::now();
        assert!(scheduler.install_request_classifier(
            Box::new(DeadlineClassifier(ingress_at)),
            cancel_token.clone(),
        ));
        let _lifecycle = scheduler
            .begin_request_lifecycle("expired")
            .unwrap()
            .unwrap();
        tokio::time::advance(Duration::from_secs(2)).await;

        let result = scheduler
            .schedule_request_with_booking_and_context(
                request(ScheduleMode::TrackedWithLifecycle {
                    request_id: "expired".to_string(),
                }),
                ingress_at,
            )
            .await;
        assert!(matches!(result, Err(KvSchedulerError::DeadlineExceeded)));
        assert_eq!(
            scheduler.get_potential_loads(None, 0, FxHashMap::default(), false)[0].active_requests,
            0
        );
        cancel_token.cancel();
    }

    #[tokio::test]
    async fn classifier_reads_declared_worker_inputs() {
        type Row = (WorkerWithDpRank, f64, bool, usize, bool);
        struct InputsClassifier(Arc<parking_lot::Mutex<Option<Vec<Row>>>>);
        impl RequestClassifier for InputsClassifier {
            fn required_worker_inputs(&self) -> WorkerInputs {
                WorkerInputs::CACHE | WorkerInputs::LOAD
            }

            fn classify(
                &mut self,
                request: ClassifyRequest,
                workers: WorkerCandidates<'_>,
            ) -> Result<ClassifyRequest, Box<RequestClassifierError>> {
                // The queue's capacity check, run on the classifier's own rows.
                let thresholds =
                    BusyThresholds::default().with_prefill_busy_threshold_frac(Some(0.5));
                *self.0.lock() = Some(
                    workers
                        .iter()
                        .map(|worker| {
                            let info = worker.info();
                            let load = worker.load().expect("LOAD was declared");
                            (
                                info.worker(),
                                worker
                                    .cache()
                                    .expect("CACHE was declared")
                                    .device_overlap_blocks(),
                                load.is_available(),
                                load.active_requests(),
                                thresholds.has_room(load, info.capacity()),
                            )
                        })
                        .collect(),
                );
                Ok(request)
            }
        }

        let cached = WorkerWithDpRank::new(0, 0);
        let busy = WorkerWithDpRank::new(1, 0);
        let worker_config = SimpleWorkerConfig {
            max_num_batched_tokens: Some(100),
            ..Default::default()
        };
        let workers = HashMap::from([(0, worker_config.clone()), (1, worker_config)]);
        let (scheduler, _slots, _cfg_tx, cancel_token) = make_scheduler(workers, None, true, None);
        let rows = Arc::new(parking_lot::Mutex::new(None));
        assert!(scheduler.install_request_classifier(
            Box::new(InputsClassifier(Arc::clone(&rows))),
            cancel_token.clone(),
        ));
        let _busy = scheduler
            .add_request_if_registered_guarded(SequenceRequest {
                request_id: "busy".into(),
                token_sequence: None,
                track_prefill_tokens: true,
                expected_output_tokens: None,
                prefill_load_hint: Some(dynamo_slot_tracker::PrefillLoadHint {
                    initial_effective_prefill_tokens: 64,
                    expected_prefill_duration: None,
                }),
                worker: busy,
            })
            .unwrap();
        let _lifecycle = scheduler
            .begin_request_lifecycle("classified")
            .unwrap()
            .unwrap();
        let mut classified = request(ScheduleMode::TrackedWithLifecycle {
            request_id: "classified".to_string(),
        });
        classified
            .overlap
            .tier_overlap_blocks
            .device
            .insert(cached, 2);

        scheduler
            .schedule_request_with_booking(classified)
            .await
            .unwrap();

        let mut rows = rows
            .lock()
            .take()
            .expect("declared inputs must reach the classifier");
        rows.sort_by_key(|row| row.0);
        assert_eq!(
            rows,
            vec![(cached, 2.0, true, 0, true), (busy, 0.0, true, 1, false)]
        );
        cancel_token.cancel();
    }

    #[tokio::test]
    async fn test_schedule_override_can_disable_prefill_tracking() {
        let mut workers = HashMap::new();
        workers.insert(
            0,
            SimpleWorkerConfig {
                max_num_batched_tokens: Some(64),
                ..Default::default()
            },
        );
        let (scheduler, slots, _cfg_tx, cancel_token) = make_scheduler(workers, None, true, None);

        scheduler
            .schedule_request(ScheduleRequest {
                router_config_override: Some(crate::config::RouterConfigOverride {
                    track_prefill_tokens: Some(false),
                    ..Default::default()
                }),
                ..tracked("req-1")
            })
            .await
            .unwrap();

        assert_eq!(
            slots
                .active_tokens(Instant::now())
                .get(&WorkerWithDpRank::new(0, 0))
                .copied(),
            Some(0)
        );

        cancel_token.cancel();
    }

    #[tokio::test]
    async fn test_schedule_uses_weighted_cached_tokens_for_active_tracking() {
        let mut workers = HashMap::new();
        workers.insert(
            0,
            SimpleWorkerConfig {
                max_num_batched_tokens: Some(64),
                // vLLM's unreported placeholder; the log line reports it as is.
                total_kv_blocks: Some(0),
                ..Default::default()
            },
        );
        let (scheduler, slots, _cfg_tx, cancel_token) = make_scheduler(workers, None, true, None);
        let worker = WorkerWithDpRank::new(0, 0);

        let response = scheduler
            .schedule_request(ScheduleRequest {
                overlap: OverlapSignals {
                    tier_overlap_blocks: TierOverlapBlocks {
                        host_pinned: FxHashMap::from_iter([(worker, 2)]),
                        disk: FxHashMap::from_iter([(worker, 1)]),
                        ..Default::default()
                    },
                    effective_overlap_blocks: FxHashMap::from_iter([(worker, 0.75)]),
                    effective_cached_tokens: FxHashMap::from_iter([(worker, 48)]),
                },
                ..tracked("req-1")
            })
            .await
            .unwrap();

        assert_eq!(response.best_worker, worker);
        assert_eq!(response.cached_tokens, 48);
        assert_eq!(response.effective_overlap_blocks, 0.75);
        // The routing task logs the selection from these after the scheduler replies.
        let log_fields = response
            .log_fields
            .expect("builtin selection carries log fields");
        assert_eq!(log_fields.worker_type, "test");
        assert!(!log_fields.pinned);
        // Host and disk credit (0.75 * 2 + 0.25 * 1 blocks) covers the one-block prompt,
        // so the selected worker's cost is its four decode blocks.
        assert_eq!(log_fields.logit, 4.0);
        // The selected rank's own tier counts, not the cumulative tier snapshot.
        assert_eq!(
            (log_fields.host_pinned_blocks, log_fields.disk_blocks),
            (2, 1)
        );
        assert_eq!(log_fields.total_kv_blocks, Some(0));
        assert_eq!(
            slots.active_tokens(Instant::now()).get(&worker).copied(),
            Some(16),
            "weighted cached tokens should reduce tracked prefill load",
        );

        cancel_token.cancel();
    }

    #[tokio::test]
    async fn test_mark_prefill_completed_drains_pending_queue() {
        let mut workers = HashMap::new();
        workers.insert(
            0,
            SimpleWorkerConfig {
                max_num_batched_tokens: Some(64),
                ..Default::default()
            },
        );
        let (scheduler, _slots, _cfg_tx, cancel_token) =
            make_scheduler(workers, Some(0.5), true, None);

        scheduler.schedule_request(tracked("req-1")).await.unwrap();

        let queued = {
            let scheduler = Arc::clone(&scheduler);
            tokio::spawn(async move {
                scheduler
                    .schedule_request(ScheduleRequest {
                        token_seq: Some(vec![5, 6, 7, 8]),
                        ..tracked("req-2")
                    })
                    .await
            })
        };

        wait_for_pending_count(&scheduler, 1).await;

        scheduler.mark_prefill_completed("req-1").await.unwrap();
        queued.await.unwrap().unwrap();
        assert_eq!(scheduler.pending_count(), 0);

        cancel_token.cancel();
    }

    #[tokio::test]
    async fn test_remote_mark_prefill_completed_drains_pending_queue() {
        let mut workers = HashMap::new();
        workers.insert(
            0,
            SimpleWorkerConfig {
                max_num_batched_tokens: Some(64),
                ..Default::default()
            },
        );
        let (scheduler, slots, _cfg_tx, cancel_token) =
            make_scheduler_with_replica_sync(workers, Some(0.5), true, None, true);
        let event_tx = start_replica_sync(&slots, &cancel_token);

        scheduler.schedule_request(tracked("req-1")).await.unwrap();

        let queued = {
            let scheduler = Arc::clone(&scheduler);
            tokio::spawn(async move {
                scheduler
                    .schedule_request(ScheduleRequest {
                        token_seq: Some(vec![5, 6, 7, 8]),
                        ..tracked("req-2")
                    })
                    .await
            })
        };

        wait_for_pending_count(&scheduler, 1).await;

        // The worker's mark: a peer router's mark applies only to that router's mirror.
        event_tx
            .send(ActiveSequenceEvent {
                request_id: "req-1".to_string(),
                worker: WorkerWithDpRank::new(0, 0),
                data: ActiveSequenceEventData::MarkPrefillCompleted,
                router_id: 1,
                origin: ActiveSequenceEventOrigin::Worker,
            })
            .unwrap();

        tokio::time::timeout(Duration::from_millis(250), async {
            queued.await.unwrap().unwrap();
        })
        .await
        .unwrap();
        assert_eq!(scheduler.pending_count(), 0);

        cancel_token.cancel();
    }

    #[tokio::test]
    async fn test_remote_queue_update_notification_fires_after_drain() {
        let mut workers = HashMap::new();
        workers.insert(
            0,
            SimpleWorkerConfig {
                max_num_batched_tokens: Some(64),
                ..Default::default()
            },
        );
        let (scheduler, slots, _cfg_tx, cancel_token) =
            make_scheduler_with_replica_sync(workers, Some(0.5), true, None, true);
        let event_tx = start_replica_sync(&slots, &cancel_token);
        let mut queue_updates = scheduler.subscribe_queue_updates();

        scheduler.schedule_request(tracked("req-1")).await.unwrap();

        let queued = {
            let scheduler = Arc::clone(&scheduler);
            tokio::spawn(async move {
                scheduler
                    .schedule_request(ScheduleRequest {
                        token_seq: Some(vec![5, 6, 7, 8]),
                        ..tracked("req-2")
                    })
                    .await
            })
        };

        wait_for_pending_count(&scheduler, 1).await;

        event_tx
            .send(ActiveSequenceEvent {
                request_id: "req-1".to_string(),
                worker: WorkerWithDpRank::new(0, 0),
                data: ActiveSequenceEventData::Free,
                router_id: 1,
                origin: Default::default(),
            })
            .unwrap();

        tokio::time::timeout(Duration::from_millis(250), queue_updates.changed())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(scheduler.pending_count(), 0);
        queued.await.unwrap().unwrap();

        cancel_token.cancel();
    }

    #[tokio::test]
    async fn test_remote_free_drains_pending_queue() {
        let mut workers = HashMap::new();
        workers.insert(
            0,
            SimpleWorkerConfig {
                max_num_batched_tokens: Some(64),
                ..Default::default()
            },
        );
        let (scheduler, slots, _cfg_tx, cancel_token) =
            make_scheduler_with_replica_sync(workers, Some(0.5), true, None, true);
        let event_tx = start_replica_sync(&slots, &cancel_token);

        scheduler.schedule_request(tracked("req-1")).await.unwrap();

        let queued = {
            let scheduler = Arc::clone(&scheduler);
            tokio::spawn(async move {
                scheduler
                    .schedule_request(ScheduleRequest {
                        token_seq: Some(vec![5, 6, 7, 8]),
                        ..tracked("req-2")
                    })
                    .await
            })
        };

        wait_for_pending_count(&scheduler, 1).await;

        event_tx
            .send(ActiveSequenceEvent {
                request_id: "req-1".to_string(),
                worker: WorkerWithDpRank::new(0, 0),
                data: ActiveSequenceEventData::Free,
                router_id: 1,
                origin: Default::default(),
            })
            .unwrap();

        tokio::time::timeout(Duration::from_millis(250), async {
            queued.await.unwrap().unwrap();
        })
        .await
        .unwrap();
        assert_eq!(scheduler.pending_count(), 0);

        cancel_token.cancel();
    }

    #[tokio::test]
    async fn test_free_updates_active_state() {
        let mut workers = HashMap::new();
        workers.insert(
            0,
            SimpleWorkerConfig {
                max_num_batched_tokens: Some(64),
                ..Default::default()
            },
        );
        let (scheduler, _slots, _cfg_tx, cancel_token) = make_scheduler(workers, None, true, None);

        scheduler.schedule_request(tracked("req-1")).await.unwrap();
        assert!(scheduler.has_request("req-1"));

        scheduler.free("req-1").await.unwrap();
        assert!(!scheduler.has_request("req-1"));

        cancel_token.cancel();
    }

    #[tokio::test(start_paused = true)]
    async fn test_get_potential_loads_uses_decayed_prefill_tokens() {
        let mut workers = HashMap::new();
        workers.insert(
            0,
            SimpleWorkerConfig {
                max_num_batched_tokens: Some(256),
                ..Default::default()
            },
        );
        let estimator: Arc<dyn PrefillLoadEstimator> = Arc::new(FixedPrefillLoadEstimator {
            duration: Duration::from_secs(10),
        });
        let (scheduler, _slots, _cfg_tx, cancel_token) =
            make_scheduler(workers, None, true, Some(estimator));

        scheduler
            .schedule_request(ScheduleRequest {
                isl_tokens: 100,
                ..tracked("req-1")
            })
            .await
            .unwrap();

        tokio::time::advance(Duration::from_secs(6)).await;

        let loads = scheduler.get_potential_loads(None, 0, Default::default(), true);
        assert_eq!(loads.len(), 1);
        assert_eq!(loads[0].potential_prefill_tokens, 40);

        cancel_token.cancel();
    }

    #[tokio::test]
    async fn test_worker_watch_updates_slot_ranges() {
        let mut workers = HashMap::new();
        workers.insert(0, SimpleWorkerConfig::default());
        let (scheduler, _slots, cfg_tx, cancel_token) = make_scheduler(workers, None, true, None);

        assert_eq!(
            scheduler
                .get_potential_loads(None, 64, Default::default(), true,)
                .len(),
            1
        );

        let mut updated_workers = HashMap::new();
        updated_workers.insert(
            0,
            SimpleWorkerConfig {
                data_parallel_size: 2,
                ..Default::default()
            },
        );
        updated_workers.insert(1, SimpleWorkerConfig::default());
        cfg_tx.send(updated_workers).unwrap();

        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if scheduler
                    .get_potential_loads(None, 64, Default::default(), true)
                    .len()
                    == 3
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();

        cancel_token.cancel();
    }

    #[tokio::test]
    async fn test_worker_watch_reconciles_current_snapshot_on_start() {
        let mut initial_workers = HashMap::new();
        initial_workers.insert(0, SimpleWorkerConfig::default());
        let dp_range = initial_workers
            .iter()
            .map(|(&id, cfg)| (id, (cfg.data_parallel_start_rank, cfg.data_parallel_size)))
            .collect();
        let slots = Arc::new(ActiveSequencesMultiWorker::new(
            NoopSequencePublisher,
            64,
            dp_range,
            false,
            0,
            "test",
        ));
        let (cfg_tx, cfg_rx) = watch::channel(initial_workers);

        let mut updated_workers = HashMap::new();
        updated_workers.insert(0, SimpleWorkerConfig::default());
        updated_workers.insert(1, SimpleWorkerConfig::default());
        cfg_tx.send(updated_workers).unwrap();

        let cancel_token = CancellationToken::new();
        let scheduler = LocalScheduler::new(
            Arc::clone(&slots),
            cfg_rx,
            PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs),
            64,
            DefaultWorkerSelector::new(None, "test"),
            None,
            None::<Arc<NoopOverlapScoresRefresh>>,
            None,
            None,
            None,
            Duration::from_secs(60),
            true,
            cancel_token.clone(),
            "test",
            true,
        );

        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if scheduler
                    .get_potential_loads(None, 64, Default::default(), true)
                    .iter()
                    .any(|load| load.worker_id == 1)
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();

        cancel_token.cancel();
    }

    #[tokio::test]
    async fn test_worker_watch_reconciles_empty_snapshot_on_start() {
        let mut initial_workers = HashMap::new();
        initial_workers.insert(0, SimpleWorkerConfig::default());
        let dp_range = initial_workers
            .iter()
            .map(|(&id, cfg)| (id, (cfg.data_parallel_start_rank, cfg.data_parallel_size)))
            .collect();
        let slots = Arc::new(ActiveSequencesMultiWorker::new(
            NoopSequencePublisher,
            64,
            dp_range,
            false,
            0,
            "test",
        ));
        let (cfg_tx, cfg_rx) = watch::channel(initial_workers);
        cfg_tx.send(HashMap::new()).unwrap();

        let cancel_token = CancellationToken::new();
        let scheduler = LocalScheduler::new(
            Arc::clone(&slots),
            cfg_rx,
            PolicyProfile::synthetic(None, RouterQueuePolicy::Fcfs),
            64,
            DefaultWorkerSelector::new(None, "test"),
            None,
            None::<Arc<NoopOverlapScoresRefresh>>,
            None,
            None,
            None,
            Duration::from_secs(60),
            true,
            cancel_token.clone(),
            "test",
            true,
        );

        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if scheduler
                    .get_potential_loads(None, 64, Default::default(), true)
                    .is_empty()
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();

        cancel_token.cancel();
    }

    #[tokio::test]
    async fn test_worker_watch_disabled_freezes_slot_ranges() {
        let mut workers = HashMap::new();
        workers.insert(0, SimpleWorkerConfig::default());
        let (scheduler, _slots, cfg_tx, cancel_token) = make_scheduler(workers, None, false, None);

        assert_eq!(
            scheduler
                .get_potential_loads(None, 64, Default::default(), true)
                .len(),
            1
        );

        let mut updated_workers = HashMap::new();
        updated_workers.insert(0, SimpleWorkerConfig::default());
        updated_workers.insert(1, SimpleWorkerConfig::default());
        cfg_tx.send(updated_workers).unwrap();
        scheduler.apply_published_worker_configs();

        tokio::time::sleep(Duration::from_millis(100)).await;

        let loads = scheduler.get_potential_loads(None, 64, Default::default(), true);
        assert_eq!(loads.len(), 1);
        assert_eq!(loads[0].worker_id, 0);

        cancel_token.cancel();
    }

    #[tokio::test]
    async fn test_get_potential_loads_can_ignore_prefill_tokens() {
        let mut workers = HashMap::new();
        workers.insert(
            0,
            SimpleWorkerConfig {
                max_num_batched_tokens: Some(256),
                ..Default::default()
            },
        );
        let (scheduler, _slots, _cfg_tx, cancel_token) = make_scheduler(workers, None, true, None);

        scheduler
            .schedule_request(ScheduleRequest {
                token_seq: Some(vec![11, 22]),
                ..tracked("req-1")
            })
            .await
            .unwrap();

        let loads = scheduler.get_potential_loads(None, 64, Default::default(), false);
        assert_eq!(loads.len(), 1);
        assert_eq!(loads[0].potential_prefill_tokens, 64);

        cancel_token.cancel();
    }

    #[tokio::test]
    async fn required_taints_keep_their_own_room_answer() {
        // Worker 0 carries zone-a and worker 1 nothing; both start full. Session a requires
        // zone-a, session b requires nothing. When worker 1 frees, b must go: a's refusal is its
        // own, not the class's shared answer, so a at the front of the queue cannot stand for b.
        let zone_a = HashSet::from(["zone-a".to_string()]);
        let workers = HashMap::from([
            (
                0,
                SimpleWorkerConfig {
                    max_num_batched_tokens: Some(64),
                    taints: zone_a.clone(),
                    ..Default::default()
                },
            ),
            (
                1,
                SimpleWorkerConfig {
                    max_num_batched_tokens: Some(64),
                    ..Default::default()
                },
            ),
        ]);
        let (scheduler, _slots, _cfg_tx, cancel_token) =
            make_scheduler(workers, Some(0.5), true, None);
        assert!(
            scheduler
                .install_request_classifier(Box::new(SessionLaneClassifier), cancel_token.clone())
        );

        let mut fill_a = request(ScheduleMode::Tracked {
            request_id: "fill-a".to_string(),
        });
        fill_a.routing_constraints.required_taints = zone_a.clone();
        assert_eq!(
            scheduler
                .schedule_request(fill_a)
                .await
                .unwrap()
                .best_worker
                .worker_id,
            0
        );
        let mut fill_b = request(ScheduleMode::Tracked {
            request_id: "fill-b".to_string(),
        });
        fill_b.allowed_worker_ids = Some(HashSet::from([1]));
        assert_eq!(
            scheduler
                .schedule_request(fill_b)
                .await
                .unwrap()
                .best_worker
                .worker_id,
            1
        );

        let tainted = {
            let scheduler = Arc::clone(&scheduler);
            tokio::spawn(async move {
                let _lifecycle = scheduler.begin_request_lifecycle("a1").unwrap();
                let mut request = session_request("a1", "a");
                request.routing_constraints.required_taints = zone_a;
                scheduler.schedule_request(request).await
            })
        };
        wait_for_pending_count(&scheduler, 1).await;
        let plain = {
            let scheduler = Arc::clone(&scheduler);
            tokio::spawn(async move {
                let _lifecycle = scheduler.begin_request_lifecycle("b1").unwrap();
                scheduler.schedule_request(session_request("b1", "b")).await
            })
        };
        wait_for_pending_count(&scheduler, 2).await;

        scheduler.free("fill-b").await.unwrap();
        let response = tokio::time::timeout(Duration::from_millis(250), plain)
            .await
            .expect("the untainted session must dispatch when worker 1 frees")
            .unwrap()
            .unwrap();
        assert_eq!(response.best_worker.worker_id, 1);
        assert_eq!(scheduler.pending_count(), 1);
        assert!(!tainted.is_finished());

        tainted.abort();
        cancel_token.cancel();
    }

    #[tokio::test]
    async fn worker_taint_update_wakes_constrained_pending_request() {
        let fast = HashSet::from(["capacity/fast".to_string()]);
        let workers = HashMap::from([
            (
                0,
                SimpleWorkerConfig {
                    max_num_batched_tokens: Some(64),
                    taints: fast.clone(),
                    ..Default::default()
                },
            ),
            (
                1,
                SimpleWorkerConfig {
                    max_num_batched_tokens: Some(64),
                    taints: HashSet::from(["capacity/slow".to_string()]),
                    ..Default::default()
                },
            ),
        ]);
        let (scheduler, _slots, cfg_tx, cancel_token) =
            make_scheduler(workers.clone(), Some(0.5), true, None);

        let mut first = request(ScheduleMode::Tracked {
            request_id: "req-1".to_string(),
        });
        first.routing_constraints.required_taints = fast.clone();
        let first_response = scheduler.schedule_request(first).await.unwrap();
        assert_eq!(first_response.best_worker.worker_id, 0);

        let queued = {
            let scheduler = Arc::clone(&scheduler);
            let fast = fast.clone();
            tokio::spawn(async move {
                let mut request = request(ScheduleMode::Tracked {
                    request_id: "req-2".to_string(),
                });
                request.routing_constraints.required_taints = fast;
                scheduler.schedule_request(request).await
            })
        };
        wait_for_pending_count(&scheduler, 1).await;

        let mut updated_workers = workers;
        updated_workers.get_mut(&1).unwrap().taints = fast;
        cfg_tx.send(updated_workers).unwrap();

        let response = tokio::time::timeout(Duration::from_millis(250), queued)
            .await
            .expect("taint update should wake the pending request")
            .unwrap()
            .unwrap();
        assert_eq!(response.best_worker.worker_id, 1);
        assert_eq!(scheduler.pending_count(), 0);

        cancel_token.cancel();
    }
}
