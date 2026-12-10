// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::HashMap,
    sync::{
        Arc, OnceLock, Weak,
        atomic::{AtomicU8, Ordering},
    },
    time::Duration,
};

use dynamo_kv_indexer::host::ApproximateRequestLease;
use dynamo_router_protocol::attempt::AttemptId;
use dynamo_scheduler::host::SchedulerBookingCleanup;
use dynamo_slot_tracker::host::{
    ReplicaRequestLeaseObserver, SchedulerBookingDescriptor, active_request_expiry_duration,
};
use parking_lot::Mutex;
use tokio_util::sync::CancellationToken;

use crate::lora_demand::LoraDemandLease;
use dynamo_frontend_protocols::request_state::migration::PrefillBookingRelease;

const LEASE_QUIET: u8 = 0;
const LEASE_TOUCHED: u8 = 1;
const LEASE_CLAIMED: u8 = 2;

struct LeaseClock(AtomicU8);

impl LeaseClock {
    fn new() -> Self {
        Self(AtomicU8::new(LEASE_TOUCHED))
    }

    fn touch(&self) {
        let _ = self.0.compare_exchange(
            LEASE_QUIET,
            LEASE_TOUCHED,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    fn is_active(&self) -> bool {
        self.0.load(Ordering::Acquire) != LEASE_CLAIMED
    }

    fn claim_now(&self) -> bool {
        self.0.swap(LEASE_CLAIMED, Ordering::AcqRel) != LEASE_CLAIMED
    }

    fn reap(&self) -> bool {
        match self.0.load(Ordering::Acquire) {
            LEASE_TOUCHED => {
                let _ = self.0.compare_exchange(
                    LEASE_TOUCHED,
                    LEASE_QUIET,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                false
            }
            LEASE_QUIET => self
                .0
                .compare_exchange(
                    LEASE_QUIET,
                    LEASE_CLAIMED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok(),
            LEASE_CLAIMED => false,
            state => unreachable!("invalid request lease CLOCK state {state}"),
        }
    }
}

struct RequestLeaseRecord {
    clock: LeaseClock,
    booking: SchedulerBookingDescriptor,
    approximate_lru: Option<ApproximateRequestLease>,
    demand: Mutex<Option<LoraDemandLease>>,
}

impl RequestLeaseRecord {
    fn new(
        booking: SchedulerBookingDescriptor,
        approximate_lru: Option<ApproximateRequestLease>,
        demand: Option<LoraDemandLease>,
    ) -> Self {
        Self {
            clock: LeaseClock::new(),
            booking,
            approximate_lru,
            demand: Mutex::new(demand),
        }
    }
}

struct RequestLeaseManagerInner {
    active: Mutex<ActiveRequestLeases>,
    /// Set once the scheduler exists (`set_scheduler`); the manager is built
    /// first because the scheduler takes it as its lease observer.
    scheduler: OnceLock<SchedulerBookingCleanup>,
}

#[derive(Default)]
struct ActiveRequestLeases {
    by_attempt: HashMap<AttemptId, Arc<RequestLeaseRecord>>,
    current_by_request: HashMap<String, AttemptId>,
}

impl RequestLeaseManagerInner {
    fn insert(&self, record: Arc<RequestLeaseRecord>, track_request_id: bool) {
        let attempt_id = record.booking.attempt_id;
        let mut active = self.active.lock();
        if let Some(existing) = active.by_attempt.get(&attempt_id) {
            if existing.booking == record.booking {
                existing.clock.touch();
                return;
            }
            tracing::error!(
                attempt_id = %attempt_id,
                existing_request_id = %existing.booking.request_id,
                replacement_request_id = %record.booking.request_id,
                "Duplicate request lease attempt ID; preserving the existing lease"
            );
            return;
        }
        if track_request_id {
            active
                .current_by_request
                .insert(record.booking.request_id.clone(), attempt_id);
        }
        active.by_attempt.insert(attempt_id, record);
    }

    fn matching_record(
        &self,
        booking: &SchedulerBookingDescriptor,
    ) -> Option<Arc<RequestLeaseRecord>> {
        self.active
            .lock()
            .by_attempt
            .get(&booking.attempt_id)
            .filter(|record| record.booking == *booking)
            .cloned()
    }

    /// Make an already-registered record reachable by its request id.
    fn track_request_id(&self, record: &Arc<RequestLeaseRecord>) {
        let attempt_id = record.booking.attempt_id;
        let mut active = self.active.lock();
        if active
            .by_attempt
            .get(&attempt_id)
            .is_some_and(|current| Arc::ptr_eq(current, record))
        {
            active
                .current_by_request
                .insert(record.booking.request_id.clone(), attempt_id);
        }
    }

    fn current_record(&self, request_id: &str) -> Option<Arc<RequestLeaseRecord>> {
        let active = self.active.lock();
        let attempt_id = active.current_by_request.get(request_id)?;
        active.by_attempt.get(attempt_id).cloned()
    }

    fn remove(&self, record: &Arc<RequestLeaseRecord>) {
        let attempt_id = record.booking.attempt_id;
        let mut active = self.active.lock();
        if active
            .by_attempt
            .get(&attempt_id)
            .is_some_and(|current| Arc::ptr_eq(current, record))
        {
            active.by_attempt.remove(&attempt_id);
            if active
                .current_by_request
                .get(&record.booking.request_id)
                .is_some_and(|current| *current == attempt_id)
            {
                active.current_by_request.remove(&record.booking.request_id);
            }
        }
        drop(active);
        // Release before any awaited scheduler cleanup, even while the owner still lives.
        drop(record.demand.lock().take());
    }

    /// The scheduler cleanup, or `None` (logged) for an event that arrives
    /// before `set_scheduler`; that is a wiring bug and the booking is not
    /// released here.
    fn scheduler(
        &self,
        event: &str,
        booking: &SchedulerBookingDescriptor,
    ) -> Option<&SchedulerBookingCleanup> {
        let scheduler = self.scheduler.get();
        if scheduler.is_none() {
            tracing::error!(
                request_id = %booking.request_id,
                event,
                "request lifecycle event before the lease manager's scheduler was set; the booking will not be released"
            );
        }
        scheduler
    }

    fn enqueue_completion(&self, record: &RequestLeaseRecord) {
        if let Some(scheduler) = self.scheduler("completed", &record.booking) {
            scheduler.enqueue(record.booking.clone());
        }
        if let Some(approximate_lru) = &record.approximate_lru {
            approximate_lru.release_now();
        }
    }

    fn enqueue_expiry(&self, record: &RequestLeaseRecord) {
        // NOTE: Request-liveness expiry is deliberately isolated to this router.
        // Local and mirrored scheduler copies expire independently, and only an
        // explicit lifecycle completion publishes `Free` to peer routers.
        if let Some(scheduler) = self.scheduler("expired", &record.booking) {
            scheduler.enqueue_expired(record.booking.clone());
        }
        if let Some(approximate_lru) = &record.approximate_lru {
            approximate_lru.release_now();
        }
    }

    fn reap(&self) {
        let records = self
            .active
            .lock()
            .by_attempt
            .values()
            .cloned()
            .collect::<Vec<_>>();
        for record in records {
            if !record.clock.reap() {
                continue;
            }
            self.remove(&record);
            self.enqueue_expiry(&record);
        }
    }
}

/// One request-liveness coordinator and periodic reaper per `KvRouter`.
#[derive(Clone)]
pub(crate) struct RequestLeaseManager {
    inner: Arc<RequestLeaseManagerInner>,
}

impl RequestLeaseManager {
    pub(crate) fn new(cancellation: CancellationToken) -> Self {
        let inner = Arc::new(RequestLeaseManagerInner {
            active: Mutex::new(ActiveRequestLeases::default()),
            scheduler: OnceLock::new(),
        });
        start_reaper(
            Arc::downgrade(&inner),
            active_request_expiry_duration(),
            cancellation,
        );
        Self { inner }
    }

    /// Install the scheduler cleanup. Must run before any lifecycle event can
    /// reach this manager (the replica ingress starts after it).
    pub(crate) fn set_scheduler(&self, scheduler: SchedulerBookingCleanup) {
        let installed = self.inner.scheduler.set(scheduler).is_ok();
        debug_assert!(installed, "request lease manager scheduler set twice");
    }

    /// Offer every lease to `keepalive` twice per scan interval until `cancellation`.
    pub(crate) fn start_keepalives(
        &self,
        keepalive: impl Fn(&SchedulerBookingDescriptor) + Send + 'static,
        cancellation: CancellationToken,
    ) {
        let manager = Arc::downgrade(&self.inner);
        tokio::spawn(async move {
            // Half the scan interval, so a peer's mirrored lease is touched inside each
            // of its own scan windows whatever the phase between the two routers' timers.
            let mut interval = tokio::time::interval(active_request_expiry_duration() / 2);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    _ = cancellation.cancelled() => break,
                    _ = interval.tick() => {
                        let Some(manager) = manager.upgrade() else {
                            break;
                        };
                        let records = manager
                            .active
                            .lock()
                            .by_attempt
                            .values()
                            .cloned()
                            .collect::<Vec<_>>();
                        for record in records {
                            keepalive(&record.booking);
                        }
                    }
                }
            }
        });
    }

    pub(crate) fn replica_observer(&self) -> Arc<dyn ReplicaRequestLeaseObserver> {
        // The slot tracker owns its observer, and the manager's booking cleanup holds the
        // tracker. A strong manager reference here would close that cycle.
        Arc::new(WeakRequestLeaseObserver {
            manager: Arc::downgrade(&self.inner),
        })
    }

    #[cfg(test)]
    pub(crate) fn register_local(
        &self,
        booking: SchedulerBookingDescriptor,
        approximate_lru: Option<ApproximateRequestLease>,
    ) -> RequestAttemptLease {
        self.register_local_with_demand(booking, approximate_lru, None)
    }

    pub(crate) fn register_local_with_demand(
        &self,
        booking: SchedulerBookingDescriptor,
        approximate_lru: Option<ApproximateRequestLease>,
        demand: Option<LoraDemandLease>,
    ) -> RequestAttemptLease {
        let record = Arc::new(RequestLeaseRecord::new(booking, approximate_lru, demand));
        self.inner.insert(Arc::clone(&record), false);
        RequestAttemptLease {
            manager: self.clone(),
            record,
            armed: true,
        }
    }

    pub(crate) fn register_detached_with_demand(
        &self,
        booking: SchedulerBookingDescriptor,
        approximate_lru: Option<ApproximateRequestLease>,
        demand: Option<LoraDemandLease>,
    ) -> DetachedRequestLeaseEnrollment {
        let record = Arc::new(RequestLeaseRecord::new(booking, approximate_lru, demand));
        self.inner.insert(Arc::clone(&record), true);
        DetachedRequestLeaseEnrollment {
            manager: self.clone(),
            record,
            armed: true,
        }
    }

    pub(crate) fn touch_request(&self, request_id: &str) {
        if let Some(record) = self.inner.current_record(request_id) {
            record.clock.touch();
        }
    }

    pub(crate) async fn finish_request(&self, request_id: &str) -> bool {
        let Some(record) = self.inner.current_record(request_id) else {
            return false;
        };
        self.finish(&record).await;
        true
    }

    fn register_remote(&self, booking: SchedulerBookingDescriptor) {
        self.inner.insert(
            Arc::new(RequestLeaseRecord::new(booking, None, None)),
            false,
        );
    }

    fn touch_booking(&self, booking: &SchedulerBookingDescriptor) {
        if let Some(record) = self.inner.matching_record(booking) {
            record.clock.touch();
        }
    }

    fn complete_remote(&self, booking: &SchedulerBookingDescriptor) {
        let Some(record) = self.inner.matching_record(booking) else {
            return;
        };
        if record.clock.claim_now() {
            self.inner.remove(&record);
        }
    }

    fn enqueue_completion(&self, record: &Arc<RequestLeaseRecord>) {
        if !record.clock.claim_now() {
            return;
        }
        self.inner.remove(record);
        self.inner.enqueue_completion(record);
    }

    /// Returns `false` when another lifecycle path already claimed the record.
    async fn finish(&self, record: &Arc<RequestLeaseRecord>) -> bool {
        if !record.clock.claim_now() {
            return false;
        }
        self.inner.remove(record);

        // Release the scheduler booking and start LRU cleanup before the first
        // await. Cancellation of this future cannot strand either cleanup.
        let scheduler_ack = self
            .inner
            .scheduler("finished", &record.booking)
            .map(|scheduler| scheduler.enqueue_acknowledged(record.booking.clone()));
        let lru_ack = record
            .approximate_lru
            .as_ref()
            .map(ApproximateRequestLease::begin_finish)
            .transpose();

        if let Some(scheduler_ack) = scheduler_ack
            && let Err(error) = scheduler_ack.wait().await
        {
            tracing::warn!(
                request_id = %record.booking.request_id,
                worker = ?record.booking.worker,
                attempt_id = %record.booking.attempt_id,
                %error,
                "Failed to release scheduler booking"
            );
        }
        match lru_ack {
            Ok(Some(Some(ack))) => {
                if let Err(error) = ack.wait().await {
                    tracing::warn!(
                        request_id = %record.booking.request_id,
                        worker = ?record.booking.worker,
                        attempt_id = %record.booking.attempt_id,
                        %error,
                        "Failed to release approximate LRU request lease"
                    );
                }
            }
            Ok(Some(None)) | Ok(None) => {}
            Err(error) => tracing::warn!(
                request_id = %record.booking.request_id,
                worker = ?record.booking.worker,
                attempt_id = %record.booking.attempt_id,
                %error,
                "Failed to enqueue approximate LRU request release"
            ),
        }
        true
    }

    /// Release the scheduler booking now, even if another path owns the
    /// record's cleanup and has not applied it yet. Attempt-scoped, so it is a
    /// no-op once that cleanup lands and cannot free a later attempt.
    async fn release_booking(&self, booking: &SchedulerBookingDescriptor) {
        let Some(scheduler) = self.inner.scheduler("released", booking) else {
            return;
        };
        if let Err(error) = scheduler.enqueue_and_wait(booking.clone()).await {
            tracing::warn!(
                request_id = %booking.request_id,
                worker = ?booking.worker,
                attempt_id = %booking.attempt_id,
                %error,
                "Failed to release scheduler booking"
            );
        }
    }
}

struct WeakRequestLeaseObserver {
    manager: Weak<RequestLeaseManagerInner>,
}

impl ReplicaRequestLeaseObserver for WeakRequestLeaseObserver {
    fn admitted(&self, booking: SchedulerBookingDescriptor) {
        if let Some(inner) = self.manager.upgrade() {
            RequestLeaseManager { inner }.register_remote(booking);
        }
    }

    fn progressed(&self, booking: &SchedulerBookingDescriptor) {
        if let Some(inner) = self.manager.upgrade() {
            RequestLeaseManager { inner }.touch_booking(booking);
        }
    }

    fn completed(&self, booking: &SchedulerBookingDescriptor) {
        if let Some(inner) = self.manager.upgrade() {
            RequestLeaseManager { inner }.complete_remote(booking);
        }
    }
}

pub(crate) struct RequestAttemptLease {
    manager: RequestLeaseManager,
    record: Arc<RequestLeaseRecord>,
    /// Cleared by `detach`, after which dropping the handle releases nothing.
    armed: bool,
}

impl RequestAttemptLease {
    pub(crate) fn booking(&self) -> &SchedulerBookingDescriptor {
        &self.record.booking
    }

    pub(crate) fn touch(&self) {
        self.record.clock.touch();
    }

    pub(crate) fn is_active(&self) -> bool {
        self.record.clock.is_active()
    }

    pub(crate) async fn finish(&self) {
        self.manager.finish(&self.record).await;
    }

    pub(crate) fn release_handle(&self) -> RequestAttemptRelease {
        RequestAttemptRelease {
            manager: self.manager.clone(),
            record: Arc::clone(&self.record),
        }
    }

    /// Hand the booking to its request id, for a host that releases it by id
    /// (`KvRouter::free`) instead of through this handle. The manager keeps
    /// it until then or until the lease expires.
    pub(crate) fn detach(mut self) {
        self.manager.inner.track_request_id(&self.record);
        self.armed = false;
    }
}

/// Releases one attempt's booking before the lease that owns it completes.
/// Release is idempotent and scoped to this attempt, so the owner's eventual
/// completion is a no-op and cannot free a later attempt of the same request.
/// The booking is gone when `release` returns, so a migration retry can
/// re-book the same request ID.
pub(crate) struct RequestAttemptRelease {
    manager: RequestLeaseManager,
    record: Arc<RequestLeaseRecord>,
}

impl PrefillBookingRelease for RequestAttemptRelease {
    fn release(&self) -> futures::future::BoxFuture<'_, ()> {
        Box::pin(async move {
            if !self.manager.finish(&self.record).await {
                self.manager.release_booking(&self.record.booking).await;
            }
        })
    }
}

impl std::fmt::Debug for RequestAttemptRelease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestAttemptRelease")
            .field("booking", &self.record.booking)
            .finish()
    }
}

impl Drop for RequestAttemptLease {
    fn drop(&mut self) {
        if self.armed {
            self.manager.enqueue_completion(&self.record);
        }
    }
}

/// Cancellation owner while a public admission installs its detached lifecycle.
/// Once committed, the manager retains the record until explicit completion or expiry.
#[must_use = "detached request enrollment must be committed or cleaned up"]
pub(crate) struct DetachedRequestLeaseEnrollment {
    manager: RequestLeaseManager,
    record: Arc<RequestLeaseRecord>,
    armed: bool,
}

impl DetachedRequestLeaseEnrollment {
    pub(crate) fn commit(mut self) {
        self.armed = false;
    }

    pub(crate) async fn finish(mut self) {
        self.manager.finish(&self.record).await;
        self.armed = false;
    }
}

impl Drop for DetachedRequestLeaseEnrollment {
    fn drop(&mut self) {
        if self.armed {
            self.manager.enqueue_completion(&self.record);
        }
    }
}

fn start_reaper(
    manager: Weak<RequestLeaseManagerInner>,
    scan_interval: Duration,
    cancellation: CancellationToken,
) {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(scan_interval);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                _ = cancellation.cancelled() => break,
                _ = interval.tick() => {
                    let Some(manager) = manager.upgrade() else {
                        break;
                    };
                    // NOTE: This is deliberately a two-scan, second-chance (2S)
                    // approximation. A touched lease becomes quiet on one scan and
                    // is eligible for cleanup on the next. Cache-retention TTL is
                    // a separate policy and never enters this manager.
                    manager.reap();
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn demand_releases_on_claim_even_while_lease_owner_is_alive() {
        use crate::lora_demand::LoraDemand;
        use dynamo_lora::LoadEstimator;
        use dynamo_router_protocol::{attempt::AttemptIdMinter, worker::WorkerWithDpRank};

        let demand = LoraDemand::new(Arc::new(LoadEstimator::new()));
        let manager = RequestLeaseManager::new(CancellationToken::new());
        let ids = AttemptIdMinter::new();
        let booking = |attempt_id| SchedulerBookingDescriptor {
            request_id: "same-request".into(),
            worker: WorkerWithDpRank::new(0, 0),
            attempt_id,
        };
        let first = manager.register_local_with_demand(
            booking(ids.mint()),
            None,
            Some(demand.begin("adapter".into())),
        );
        assert!(!first.record.clock.reap());
        manager.inner.reap();
        assert!(demand.estimator.get_inflight_counts().is_empty());
        let retry = manager.register_local_with_demand(
            booking(ids.mint()),
            None,
            Some(demand.begin("adapter".into())),
        );
        drop(first);
        assert_eq!(demand.estimator.get_inflight_counts()["adapter"], 1);
        assert_eq!(demand.estimator.get_raw_arrival_counts()["adapter"], 2);
        manager.enqueue_completion(&retry.record);
        assert!(demand.estimator.get_inflight_counts().is_empty());
        drop(retry);
        assert!(demand.estimator.get_inflight_counts().is_empty());
    }

    #[tokio::test]
    async fn replica_observer_forwards_live_callbacks_without_retaining_manager() {
        use dynamo_router_protocol::worker::WorkerWithDpRank;

        use crate::tests::tracked_router;
        use dynamo_state_sync::sequence::SequenceRequest;

        let router = tracked_router("replica-lease-observer").await;
        let request_id = "replica-lease-callbacks".to_string();
        let worker = WorkerWithDpRank::new(0, 0);
        let attempt_id = router
            .selection
            .scheduler()
            .add_request_admitted(SequenceRequest {
                request_id: request_id.clone(),
                token_sequence: None,
                track_prefill_tokens: false,
                expected_output_tokens: None,
                prefill_load_hint: None,
                worker,
            })
            .await
            .unwrap();
        let booking = SchedulerBookingDescriptor {
            request_id: request_id.clone(),
            worker,
            attempt_id,
        };
        let manager = Arc::downgrade(&router.request_leases.inner);
        let observer = router.request_leases.replica_observer();
        assert!(
            router
                .request_leases
                .inner
                .matching_record(&booking)
                .is_none()
        );
        observer.admitted(booking.clone());
        let record = router
            .request_leases
            .inner
            .matching_record(&booking)
            .unwrap();
        assert!(!record.clock.reap());
        observer.progressed(&booking);
        assert!(!record.clock.reap());
        assert!(record.clock.is_active());
        observer.completed(&booking);
        assert!(!record.clock.is_active());
        assert!(
            router
                .request_leases
                .inner
                .matching_record(&booking)
                .is_none()
        );
        router
            .selection
            .scheduler()
            .free(&request_id)
            .await
            .unwrap();
        router.cancellation_token.cancel();
        drop(router);
        assert!(manager.upgrade().is_none());
        observer.admitted(booking.clone());
        observer.progressed(&booking);
        observer.completed(&booking);
        assert!(manager.upgrade().is_none());
    }

    #[tokio::test]
    async fn attempt_release_frees_booking_when_another_path_owns_cleanup() {
        use dynamo_router_protocol::worker::WorkerWithDpRank;

        use crate::tests::tracked_router;
        use dynamo_state_sync::sequence::SequenceRequest;

        let router = tracked_router("attempt-release-lost-claim").await;
        let request_id = "attempt-release-lost-claim".to_string();
        let worker = WorkerWithDpRank::new(0, 0);
        let sequence_request = || SequenceRequest {
            request_id: request_id.clone(),
            token_sequence: None,
            track_prefill_tokens: false,
            expected_output_tokens: None,
            prefill_load_hint: None,
            worker,
        };
        let scheduler = router.selection.scheduler();
        let attempt_id = scheduler
            .add_request_admitted(sequence_request())
            .await
            .unwrap();
        let booking = SchedulerBookingDescriptor {
            request_id: request_id.clone(),
            worker,
            attempt_id,
        };
        let lease = router.request_leases.register_local(booking.clone(), None);
        let release = lease.release_handle();

        // Another lifecycle path has claimed the attempt but not yet released it.
        assert!(lease.record.clock.claim_now());
        assert!(scheduler.has_booking(&booking));

        release.release().await;
        assert!(!scheduler.has_booking(&booking));

        let retry_attempt_id = scheduler
            .add_request_admitted(sequence_request())
            .await
            .unwrap();
        let retry_booking = SchedulerBookingDescriptor {
            request_id: request_id.clone(),
            worker,
            attempt_id: retry_attempt_id,
        };
        release.release().await;
        drop(lease);
        assert!(scheduler.has_booking(&retry_booking));

        scheduler.free(&request_id).await.unwrap();
        router.cancellation_token.cancel();
    }

    /// The owner's keepalive timer holds a peer's mirrored lease past two scan
    /// periods; once the owner's lease is gone, the peer's reaper reclaims it.
    #[tokio::test(start_paused = true)]
    async fn keepalives_hold_a_peer_lease_until_the_owner_stops() {
        use dynamo_router_protocol::{attempt::AttemptIdMinter, worker::WorkerWithDpRank};

        let period = active_request_expiry_duration();
        let cancel = CancellationToken::new();
        let manager = || RequestLeaseManager {
            inner: Arc::new(RequestLeaseManagerInner {
                active: Mutex::new(ActiveRequestLeases::default()),
                scheduler: OnceLock::new(),
            }),
        };
        let (owner, peer) = (manager(), manager());
        // A replicated keepalive reaches the peer's lease as `progressed`, which
        // is `touch_booking`.
        let touch_peer = {
            let peer = peer.clone();
            move |booking: &SchedulerBookingDescriptor| peer.touch_booking(booking)
        };
        owner.start_keepalives(touch_peer, cancel.clone());
        start_reaper(Arc::downgrade(&peer.inner), period, cancel.clone());
        // Both timers tick once immediately; register after that.
        tokio::task::yield_now().await;
        let booking = SchedulerBookingDescriptor {
            request_id: "streaming".to_string(),
            worker: WorkerWithDpRank::new(0, 0),
            attempt_id: AttemptIdMinter::new().mint(),
        };
        let lease = owner.register_local(booking.clone(), None);
        peer.register_remote(booking.clone());

        // Without keepalives the peer reclaims the lease at its second scan.
        tokio::time::sleep(period * 11 / 4).await;
        assert!(peer.inner.matching_record(&booking).is_some());

        drop(lease);
        tokio::time::sleep(period * 2).await;
        assert!(peer.inner.matching_record(&booking).is_none());
        cancel.cancel();
    }

    #[test]
    fn clock_coalesces_progress_and_cannot_resurrect_a_claimed_lease() {
        let clock = LeaseClock::new();

        assert!(!clock.reap());
        clock.touch();
        clock.touch();
        assert!(!clock.reap());
        assert!(clock.reap());
        assert!(!clock.is_active());

        clock.touch();
        assert!(!clock.is_active());
        assert!(!clock.reap());
    }
}
