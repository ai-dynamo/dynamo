// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Releasing bookings: the handles and leases callers hold, the cleanup queue a dropped lease
//! feeds, and the actor's drain of it.

use super::*;

#[derive(Debug)]
pub(super) enum AdmissionLifecycleState {
    Unarmed { request_id: String },
    Pending { request_id: String },
    Booking(SchedulerBookingDescriptor),
    Disarmed,
}

#[derive(Debug)]
pub(super) struct AdmissionLifecycleTransfer {
    state: Mutex<AdmissionLifecycleState>,
}

impl AdmissionLifecycleTransfer {
    pub(super) fn new(request_id: String) -> Self {
        Self {
            state: Mutex::new(AdmissionLifecycleState::Unarmed { request_id }),
        }
    }

    pub(super) fn arm_pending(&self) {
        let mut state = self.state.lock();
        let AdmissionLifecycleState::Unarmed { request_id } = &*state else {
            return;
        };
        *state = AdmissionLifecycleState::Pending {
            request_id: request_id.clone(),
        };
    }

    pub(super) fn arm_booking(&self, booking: SchedulerBookingDescriptor) {
        let mut state = self.state.lock();
        if matches!(
            *state,
            AdmissionLifecycleState::Unarmed { .. } | AdmissionLifecycleState::Pending { .. }
        ) {
            *state = AdmissionLifecycleState::Booking(booking);
        }
    }

    fn disarm(&self) {
        *self.state.lock() = AdmissionLifecycleState::Disarmed;
    }

    /// Disarms the transfer and returns the state it held, which names what cleanup releases.
    pub(super) fn take_state(&self) -> AdmissionLifecycleState {
        std::mem::replace(&mut *self.state.lock(), AdmissionLifecycleState::Disarmed)
    }

    pub(super) fn is_armed(&self) -> bool {
        matches!(
            *self.state.lock(),
            AdmissionLifecycleState::Pending { .. } | AdmissionLifecycleState::Booking(_)
        )
    }
}

/// The leases dropped while the actor may still be admitting their requests.
#[derive(Default)]
pub(super) struct AdmissionCleanup {
    dirty: SegQueue<Arc<AdmissionLifecycleTransfer>>,
    pending: AtomicBool,
}

impl AdmissionCleanup {
    pub(super) fn enqueue(&self, transfer: Arc<AdmissionLifecycleTransfer>) -> bool {
        self.dirty.push(transfer);
        !self.pending.swap(true, AtomicOrdering::AcqRel)
    }

    fn drain(&self) -> Vec<Arc<AdmissionLifecycleTransfer>> {
        if !self.pending.load(AtomicOrdering::Acquire) {
            return Vec::new();
        }

        // Drain to a quiescent point to preserve the coalesced-wake handoff. A large burst of
        // active lease drops can delay actor commands; any bounded or interleaved drain
        // must preserve wake correctness and be benchmarked.
        let mut dirty = Vec::new();
        loop {
            while let Some(transfer) = self.dirty.pop() {
                dirty.push(transfer);
            }
            self.pending.store(false, AtomicOrdering::Release);
            if self.dirty.is_empty() {
                return dirty;
            }
            self.pending.store(true, AtomicOrdering::Release);
        }
    }
}

/// Releases attempt-scoped scheduler bookings. Every method applies the release on the
/// caller's task before it returns, so never call one while holding a slot tracker lock or
/// inside a `SequencePublisher` callback. A release that changed capacity wakes the actor
/// when a class queues on capacity or a dispatch gate is installed.
// TODO(1.10): nothing here is queued or awaited. When the pre-split import paths in
// `dynamo_kv_router::compat` are removed, replace the four `enqueue*` methods with `release`
// and `expire` that borrow the descriptor, delete `SchedulerCleanupAck`, and make
// `BookingHandle::release` a plain `fn`.
#[derive(Clone)]
pub struct SchedulerBookingCleanup {
    direct_release: DirectBookingRelease,
}

/// How a booking is released.
#[derive(Debug, Clone, Copy)]
pub(super) enum Release {
    Free,
    /// On this router only: no replica `Free` is published.
    Expire,
}

/// Releases a booking on the calling task. A release that changed capacity is recorded for
/// the actor when a class queues on capacity or a dispatch gate is installed.
pub(super) type DirectBookingRelease =
    Arc<dyn Fn(&SchedulerBookingDescriptor, Release) -> Result<(), SequenceError> + Send + Sync>;

/// Result wrapper for a booking release already applied on the caller's task; `wait`
/// resolves immediately with the release outcome.
pub struct SchedulerCleanupAck {
    response: Result<(), SequenceError>,
}

#[cfg(any(test, feature = "testing"))]
impl SchedulerCleanupAck {
    /// The cleanup outcome, for tests that assert on acknowledgement.
    pub fn response(&self) -> &Result<(), SequenceError> {
        &self.response
    }
}

impl SchedulerCleanupAck {
    pub async fn wait(self) -> Result<(), SequenceError> {
        self.response
    }
}

impl SchedulerBookingCleanup {
    fn release_or_log(&self, booking: &SchedulerBookingDescriptor, release: Release) {
        if let Err(error) = (self.direct_release)(booking, release) {
            tracing::error!(
                request_id = %booking.request_id,
                worker = ?booking.worker,
                attempt_id = %booking.attempt_id,
                ?release,
                %error,
                "Failed to release scheduler booking without an acknowledgement"
            );
        }
    }

    pub fn enqueue(&self, booking: SchedulerBookingDescriptor) {
        self.release_or_log(&booking, Release::Free);
    }

    /// Expires the booking on this router only: no replica `Free` is published.
    pub fn enqueue_expired(&self, booking: SchedulerBookingDescriptor) {
        self.release_or_log(&booking, Release::Expire);
    }

    /// Apply explicit release now. The acknowledgement covers the mutation and
    /// capacity notification; pending admission runs asynchronously.
    pub fn enqueue_acknowledged(&self, booking: SchedulerBookingDescriptor) -> SchedulerCleanupAck {
        SchedulerCleanupAck {
            response: (self.direct_release)(&booking, Release::Free),
        }
    }

    pub async fn enqueue_and_wait(
        &self,
        booking: SchedulerBookingDescriptor,
    ) -> Result<(), SequenceError> {
        self.enqueue_acknowledged(booking).wait().await
    }
}

/// A booking whose release this handle owns until `commit` hands it over.
/// Dropping an armed handle frees the booking on the dropping task, so never drop one while
/// holding a slot tracker lock or inside a `SequencePublisher` callback.
#[must_use]
pub struct BookingHandle {
    pub(super) booking: SchedulerBookingDescriptor,
    cleanup: SchedulerBookingCleanup,
    armed: bool,
}

impl std::fmt::Debug for BookingHandle {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("BookingHandle")
            .field("booking", &self.booking)
            .field("armed", &self.armed)
            .finish()
    }
}

impl BookingHandle {
    /// The attempt this handle guards.
    pub fn attempt_id(&self) -> AttemptId {
        self.booking.attempt_id
    }

    /// Hand the booking to a longer-lived owner; the handle stops guarding it.
    #[must_use]
    pub fn commit(mut self) -> SchedulerBookingDescriptor {
        self.armed = false;
        SchedulerBookingDescriptor {
            request_id: std::mem::take(&mut self.booking.request_id),
            worker: self.booking.worker,
            attempt_id: self.booking.attempt_id,
        }
    }

    /// Free the booking directly and record a capacity notification.
    /// This does not wait for the actor to recheck pending admissions.
    pub async fn release(mut self) -> Result<(), SequenceError> {
        self.armed = false;
        (self.cleanup.direct_release)(&self.booking, Release::Free)
    }
}

impl Drop for BookingHandle {
    fn drop(&mut self) {
        if self.armed {
            self.cleanup.release_or_log(&self.booking, Release::Free);
        }
    }
}

/// Single-owner cleanup lease for one scheduler-tracked request.
pub struct RequestLifecycleLease {
    cleanup: Arc<AdmissionCleanup>,
    actor_tx: mpsc::Sender<AdmissionCommand>,
    pub(super) transfer: Option<Arc<AdmissionLifecycleTransfer>>,
}

impl std::fmt::Debug for RequestLifecycleLease {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RequestLifecycleLease")
            .field("transfer", &self.transfer)
            .finish_non_exhaustive()
    }
}

impl RequestLifecycleLease {
    pub(crate) fn disarm(&mut self) {
        if let Some(transfer) = self.transfer.take() {
            transfer.disarm();
        }
    }

    /// Hand the booking to its long-term owner: the lease stops guarding it.
    #[must_use]
    pub fn commit(mut self) -> Option<SchedulerBookingDescriptor> {
        let booking = match self.transfer.as_ref().map(|transfer| transfer.state.lock()) {
            Some(state) => match &*state {
                AdmissionLifecycleState::Booking(booking) => Some(booking.clone()),
                _ => None,
            },
            None => None,
        };
        self.disarm();
        booking
    }
}

impl Drop for RequestLifecycleLease {
    fn drop(&mut self) {
        let Some(transfer) = self.transfer.take() else {
            return;
        };
        // The actor may still be admitting the request, so the release is the actor's: it
        // removes the queued entry, or frees the booking it made meanwhile.
        if !transfer.is_armed() || !self.cleanup.enqueue(transfer) {
            return;
        }
        match self.actor_tx.try_send(AdmissionCommand::Cleanup) {
            Ok(()) | Err(mpsc::error::TrySendError::Full(_)) => {}
            Err(mpsc::error::TrySendError::Closed(_)) => {
                // No actor remains to consume destructor-only cleanup.
                self.cleanup.drain();
            }
        }
    }
}

impl<
    P: SequencePublisher + 'static,
    C: WorkerConfigLike + Send + Sync + 'static,
    Sel: WorkerSelector<C> + Send + 'static,
    RF: OverlapScoresRefresh + Send + Sync + 'static,
> SchedulerQueue<P, C, Sel, RF>
{
    pub(crate) fn new_request_lifecycle_lease(
        &self,
        request_id: Option<&str>,
    ) -> Option<Box<RequestLifecycleLease>> {
        let request_id = request_id?;
        Some(Box::new(RequestLifecycleLease {
            cleanup: Arc::clone(&self.cleanup),
            actor_tx: self.admission_tx.clone(),
            transfer: Some(Arc::new(AdmissionLifecycleTransfer::new(
                request_id.to_string(),
            ))),
        }))
    }

    pub fn booking_cleanup(&self) -> SchedulerBookingCleanup {
        SchedulerBookingCleanup {
            direct_release: Arc::clone(&self.direct_release),
        }
    }

    /// An armed handle for an existing booking.
    pub(crate) fn booking_handle(&self, booking: SchedulerBookingDescriptor) -> BookingHandle {
        BookingHandle {
            booking,
            cleanup: self.booking_cleanup(),
            armed: true,
        }
    }
}

impl<
    P: SequencePublisher + 'static,
    C: WorkerConfigLike + Send + Sync + 'static,
    Sel: WorkerSelector<C> + Send + 'static,
> SchedulerQueueActor<P, C, Sel>
{
    pub(super) fn drain_cleanup(&mut self) -> bool {
        let dirty = self.cleanup.drain();
        if dirty.is_empty() {
            return false;
        }

        let mut made_ready = false;
        let mut removed_ready_head = false;
        let mut unmanaged_request_ids = HashSet::new();
        for transfer in dirty {
            // A lease dropped while its request waits names the queued entry to remove; one
            // dropped after the actor booked the request names the booking to release.
            let booking = match transfer.take_state() {
                AdmissionLifecycleState::Pending { request_id } => {
                    unmanaged_request_ids.insert(request_id);
                    continue;
                }
                AdmissionLifecycleState::Booking(booking) => booking,
                AdmissionLifecycleState::Unarmed { .. } | AdmissionLifecycleState::Disarmed => {
                    continue;
                }
            };
            let SchedulerBookingDescriptor {
                request_id,
                worker,
                attempt_id,
            } = &booking;
            match self
                .slots
                .free_if_booking(request_id, *worker, *attempt_id, Instant::now())
            {
                Ok(outcome) => made_ready |= outcome.is_applied(),
                Err(error) => tracing::error!(
                    %request_id,
                    ?worker,
                    %attempt_id,
                    %error,
                    "Failed to release scheduler booking from the cleanup queue"
                ),
            }
        }
        if !unmanaged_request_ids.is_empty() {
            for class_index in 0..self.profile.classes().len() {
                let (_, class_head_removed) =
                    self.pending.take_if_in_class(class_index, |queued| {
                        queued
                            .request
                            .mode
                            .tracked_request_id()
                            .is_some_and(|request_id| unmanaged_request_ids.contains(request_id))
                    });
                removed_ready_head |= class_head_removed;
            }
        }
        made_ready || (removed_ready_head && self.has_dispatchable_ready_head())
    }
}
