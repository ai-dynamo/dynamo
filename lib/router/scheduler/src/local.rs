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
use dynamo_admission::{ClassifyRequest, RequestClassifier};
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
        self.schedule_request_with_booking_and_refresh(request, ingress_at, None)
            .await
    }

    /// Schedule with a host-owned eligibility refresh, without extending request DTOs.
    pub(crate) async fn schedule_request_with_booking_and_refresh(
        &self,
        request: ScheduleRequest,
        ingress_at: Instant,
        eligibility_refresh: Option<crate::types::RequestEligibilityRefresh>,
    ) -> Result<(AdmittedSchedulingResponse, Option<BookingHandle>), KvSchedulerError> {
        let (resp_tx, resp_rx) = tokio::sync::oneshot::channel();
        let (mut request, block_hashes) = self.make_scheduling_request(request, Some(resp_tx));
        let request_id = request.mode.request_id().map(str::to_owned);
        let classified_request = self
            .classify_request(&mut request, ingress_at, eligibility_refresh.as_ref())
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
        let (classification, workers) = self.queue.build_classify_request_with_refresh(
            request,
            ingress_at,
            worker_inputs,
            eligibility_refresh,
        );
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
mod tests;
