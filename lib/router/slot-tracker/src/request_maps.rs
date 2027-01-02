// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dashmap::{DashMap, mapref::entry::Entry};

use super::single::RequestId;
use crate::wire::DispatchAttempt;
use dynamo_router_protocol::attempt::{AttemptId, AttemptIdMinter};
use dynamo_router_protocol::worker::WorkerWithDpRank;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RequestBooking {
    pub(super) worker: WorkerWithDpRank,
    pub(super) attempt_id: AttemptId,
}

#[derive(Debug, Clone, Copy)]
struct BookingEntry {
    booking: RequestBooking,
    /// The peer router this booking mirrors; `None` for a local booking.
    replica_router_id: Option<u64>,
    /// The owner's attempt id for a mirror, from its Add; `None` for a local booking or
    /// an Add from an older router.
    owner_attempt_id: Option<u64>,
}

#[derive(Debug, Default)]
pub(super) struct RequestIndex {
    request_to_booking: DashMap<RequestId, BookingEntry>,
    attempt_ids: AttemptIdMinter,
}

impl RequestIndex {
    pub(super) fn try_insert_request(
        &self,
        request_id: RequestId,
        worker: WorkerWithDpRank,
        replica_router_id: Option<u64>,
        owner_attempt_id: Option<u64>,
    ) -> Result<AttemptId, WorkerWithDpRank> {
        match self.request_to_booking.entry(request_id) {
            Entry::Occupied(entry) => Err(entry.get().booking.worker),
            Entry::Vacant(entry) => {
                let attempt_id = self.attempt_ids.mint();
                entry.insert(BookingEntry {
                    booking: RequestBooking { worker, attempt_id },
                    replica_router_id,
                    owner_attempt_id,
                });
                Ok(attempt_id)
            }
        }
    }

    #[cfg(test)]
    pub(super) fn set_request(&self, request_id: RequestId, worker: WorkerWithDpRank) {
        let attempt_id = self.attempt_ids.mint();
        self.request_to_booking.insert(
            request_id,
            BookingEntry {
                booking: RequestBooking { worker, attempt_id },
                replica_router_id: None,
                owner_attempt_id: None,
            },
        );
    }

    pub(super) fn worker_for(&self, request_id: &str) -> Option<WorkerWithDpRank> {
        self.booking_for(request_id).map(|booking| booking.worker)
    }

    pub(super) fn booking_for(&self, request_id: &str) -> Option<RequestBooking> {
        self.request_to_booking
            .get(request_id)
            .map(|entry| entry.booking)
    }

    /// The booking for `request_id` and the peer router it mirrors; the router is
    /// `None` for a booking this router made.
    pub(super) fn booking_and_replica_router(
        &self,
        request_id: &str,
    ) -> Option<(RequestBooking, Option<u64>)> {
        self.request_to_booking
            .get(request_id)
            .map(|entry| (entry.booking, entry.replica_router_id))
    }

    /// [`Self::booking_and_replica_router`] plus the booking's dispatch attempt: this
    /// router's own for a local booking, the owner's for a mirror whose Add carried one.
    pub(super) fn booking_with_dispatch_attempt(
        &self,
        request_id: &str,
        local_router_id: u64,
    ) -> Option<(RequestBooking, Option<u64>, Option<DispatchAttempt>)> {
        self.request_to_booking.get(request_id).map(|entry| {
            let dispatch_attempt = match entry.replica_router_id {
                None => Some(DispatchAttempt {
                    router_id: local_router_id,
                    attempt_id: entry.booking.attempt_id.get(),
                }),
                Some(router_id) => entry.owner_attempt_id.map(|attempt_id| DispatchAttempt {
                    router_id,
                    attempt_id,
                }),
            };
            (entry.booking, entry.replica_router_id, dispatch_attempt)
        })
    }

    pub(super) fn remove_request(&self, request_id: &RequestId) -> Option<WorkerWithDpRank> {
        let (_, entry) = self.request_to_booking.remove(request_id)?;
        Some(entry.booking.worker)
    }

    /// Drop the mapping for `request_id` only if it still points at `worker`.
    pub(super) fn remove_request_if_worker(
        &self,
        request_id: &RequestId,
        worker: WorkerWithDpRank,
    ) -> Option<()> {
        self.request_to_booking
            .remove_if(request_id, |_, entry| entry.booking.worker == worker)?;
        Some(())
    }

    /// Drop the mapping only when it still belongs to the captured attempt.
    pub(super) fn remove_request_if_booking(
        &self,
        request_id: &RequestId,
        worker: WorkerWithDpRank,
        attempt_id: AttemptId,
    ) -> Option<()> {
        let expected = RequestBooking { worker, attempt_id };
        self.request_to_booking
            .remove_if(request_id, |_, entry| entry.booking == expected)?;
        Some(())
    }

    pub(super) fn remove_requests<'a>(&self, request_ids: impl IntoIterator<Item = &'a RequestId>) {
        for request_id in request_ids {
            self.remove_request(request_id);
        }
    }

    pub(super) fn remove_worker_requests(&self, worker: WorkerWithDpRank) -> Vec<RequestId> {
        let request_ids: Vec<_> = self
            .request_to_booking
            .iter()
            .filter(|entry| entry.value().booking.worker == worker)
            .map(|entry| entry.key().clone())
            .collect();
        self.remove_requests(request_ids.iter());
        request_ids
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn is_empty(&self) -> bool {
        self.request_to_booking.is_empty()
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn worker_len(&self) -> usize {
        self.request_to_booking.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_insert_returns_existing_worker() {
        let index = RequestIndex::default();
        let worker = WorkerWithDpRank::new(1, 0);

        index
            .try_insert_request("req-1".to_string(), worker, None, None)
            .unwrap();
        assert_eq!(
            index.try_insert_request("req-1".to_string(), WorkerWithDpRank::new(2, 0), None, None),
            Err(worker)
        );
        assert_eq!(index.worker_for("req-1"), Some(worker));
    }

    #[test]
    fn remove_request_is_idempotent() {
        let index = RequestIndex::default();
        let worker = WorkerWithDpRank::new(1, 0);
        let request_id = "req-1".to_string();

        index.set_request(request_id.clone(), worker);
        assert_eq!(index.remove_request(&request_id), Some(worker));
        assert_eq!(index.remove_request(&request_id), None);
        assert!(index.is_empty());
    }

    #[test]
    fn remove_worker_requests_keeps_other_workers() {
        let index = RequestIndex::default();
        let worker_a = WorkerWithDpRank::new(1, 0);
        let worker_b = WorkerWithDpRank::new(2, 0);
        index.set_request("req-a".to_string(), worker_a);
        index.set_request("req-b".to_string(), worker_b);
        index.set_request("req-c".to_string(), worker_a);

        let mut removed = index.remove_worker_requests(worker_a);
        removed.sort();
        assert_eq!(removed, vec!["req-a".to_string(), "req-c".to_string()]);
        assert_eq!(index.worker_for("req-b"), Some(worker_b));
    }
}
