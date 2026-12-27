// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dashmap::{DashMap, mapref::entry::Entry};

use super::single::RequestId;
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
    ) -> Result<AttemptId, WorkerWithDpRank> {
        match self.request_to_booking.entry(request_id) {
            Entry::Occupied(entry) => Err(entry.get().booking.worker),
            Entry::Vacant(entry) => {
                let attempt_id = self.attempt_ids.mint();
                entry.insert(BookingEntry {
                    booking: RequestBooking { worker, attempt_id },
                    replica_router_id,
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

    pub(super) fn remove_requests_if_worker<'a>(
        &self,
        worker: WorkerWithDpRank,
        request_ids: impl IntoIterator<Item = &'a RequestId>,
    ) {
        for request_id in request_ids {
            self.remove_request_if_worker(request_id, worker);
        }
    }

    pub(super) fn remove_worker_requests(&self, worker: WorkerWithDpRank) {
        let request_ids: Vec<_> = self
            .request_to_booking
            .iter()
            .filter(|entry| entry.value().booking.worker == worker)
            .map(|entry| entry.key().clone())
            .collect();
        self.remove_requests_if_worker(worker, &request_ids);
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
            .try_insert_request("req-1".to_string(), worker, None)
            .unwrap();
        assert_eq!(
            index.try_insert_request("req-1".to_string(), WorkerWithDpRank::new(2, 0), None),
            Err(worker)
        );
        assert_eq!(index.worker_for("req-1"), Some(worker));
    }

    #[test]
    fn remove_request_if_worker_is_idempotent_and_fenced() {
        let index = RequestIndex::default();
        let worker_a = WorkerWithDpRank::new(1, 0);
        let worker_b = WorkerWithDpRank::new(2, 0);
        let request_id = "req-1".to_string();

        index.set_request(request_id.clone(), worker_a);
        assert_eq!(index.remove_request_if_worker(&request_id, worker_b), None);
        assert_eq!(index.worker_for(&request_id), Some(worker_a));
        assert_eq!(
            index.remove_request_if_worker(&request_id, worker_a),
            Some(())
        );
        assert_eq!(index.remove_request_if_worker(&request_id, worker_a), None);
        assert!(index.is_empty());
    }

    #[test]
    fn remove_requests_if_worker_keeps_other_workers() {
        let index = RequestIndex::default();
        let worker_a = WorkerWithDpRank::new(1, 0);
        let worker_b = WorkerWithDpRank::new(2, 0);
        let req_a = "req-a".to_string();
        let req_b = "req-b".to_string();
        index.set_request(req_a.clone(), worker_a);
        index.set_request(req_b.clone(), worker_b);

        index.remove_requests_if_worker(worker_a, [&req_a, &req_b]);

        assert_eq!(index.worker_for(&req_a), None);
        assert_eq!(index.worker_for(&req_b), Some(worker_b));
    }

    #[test]
    fn remove_worker_requests_keeps_other_workers() {
        let index = RequestIndex::default();
        let worker_a = WorkerWithDpRank::new(1, 0);
        let worker_b = WorkerWithDpRank::new(2, 0);
        index.set_request("req-a".to_string(), worker_a);
        index.set_request("req-b".to_string(), worker_b);
        index.set_request("req-c".to_string(), worker_a);

        index.remove_worker_requests(worker_a);
        assert_eq!(index.worker_for("req-a"), None);
        assert_eq!(index.worker_for("req-c"), None);
        assert_eq!(index.worker_for("req-b"), Some(worker_b));
    }
}
