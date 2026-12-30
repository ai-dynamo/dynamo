// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use dynamo_admission::LaneKey;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use crossbeam_queue::ArrayQueue;
use rustc_hash::FxHashSet;
use tokio::sync::Notify;

use dynamo_router_protocol::worker::WorkerWithDpRank;

const CAPACITY_UPDATE_LIMIT: usize = 256;

/// Capacity changes are hints to re-read state, not lifecycle mutations. A full
/// buffer can therefore collapse into a full recheck without losing progress.
/// The dispatch gate's wake and the end of an overlap refresh ride the same channel under
/// their own flags, so the actor can tell them from a freed worker.
pub(super) struct CapacityUpdates {
    workers: ArrayQueue<WorkerWithDpRank>,
    full_recheck: AtomicBool,
    gate_recheck: AtomicBool,
    gate_lanes: OnceLock<ArrayQueue<Box<[LaneKey]>>>,
    refresh_ended: AtomicBool,
    notify: Notify,
}

/// What one drain of the channel found.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Drained {
    /// Capacity changed on more workers than the buffer holds, or on an unnamed one.
    pub(super) full_recheck: bool,
    /// The dispatch gate asked for its held heads to be re-asked.
    pub(super) gate_recheck: bool,
    /// The running overlap refresh ended.
    pub(super) refresh_ended: bool,
}

impl CapacityUpdates {
    pub(super) fn new() -> Self {
        Self {
            workers: ArrayQueue::new(CAPACITY_UPDATE_LIMIT),
            full_recheck: AtomicBool::new(false),
            gate_recheck: AtomicBool::new(false),
            gate_lanes: OnceLock::new(),
            refresh_ended: AtomicBool::new(false),
            notify: Notify::new(),
        }
    }

    /// Record the hint before signalling, without an await or a pending-count
    /// check. notify_one retains a permit when the actor is not yet waiting.
    pub(super) fn record(&self, worker: Option<WorkerWithDpRank>) {
        if worker.is_none_or(|worker| self.workers.push(worker).is_err()) {
            self.full_recheck.store(true, Ordering::Release);
        }
        self.notify.notify_one();
    }

    /// Record that the dispatch gate may now let a held head go.
    pub(super) fn record_gate(&self, lanes: Option<&[LaneKey]>) {
        // Publish the group atomically. A partial abort wake could let an arbitrary
        // sibling claim the primer before the policy sees a higher-priority sibling.
        if lanes.is_none_or(|keys| {
            keys.len() > CAPACITY_UPDATE_LIMIT
                || self
                    .gate_lanes
                    .get_or_init(|| ArrayQueue::new(CAPACITY_UPDATE_LIMIT))
                    .push(keys.into())
                    .is_err()
        }) {
            self.gate_recheck.store(true, Ordering::Release);
        }
        self.notify.notify_one();
    }

    pub(super) fn drain_gate_lanes(&self, mut wake: impl FnMut(LaneKey)) {
        let Some(queue) = self.gate_lanes.get() else {
            return;
        };
        let mut remaining = CAPACITY_UPDATE_LIMIT;
        while remaining > 0 {
            let Some(batch) = queue.pop() else { break };
            remaining = remaining.saturating_sub(batch.len());
            for &key in &batch {
                wake(key);
            }
        }
        if !queue.is_empty() {
            self.notify.notify_one();
        }
    }

    /// Record that the running overlap refresh ended. It is no capacity change, so no lane
    /// is asked again for it.
    pub(super) fn record_refresh_end(&self) {
        self.refresh_ended.store(true, Ordering::Release);
        self.notify.notify_one();
    }

    pub(super) async fn notified(&self) {
        self.notify.notified().await;
    }

    /// Take one bounded batch into actor-owned scratch storage. Clear the flags
    /// before draining: overflow during this drain belongs to the next wake and
    /// must not be cleared after its producer has signalled.
    pub(super) fn drain_into(&self, workers: &mut FxHashSet<WorkerWithDpRank>) -> Drained {
        let drained = Drained {
            full_recheck: self.full_recheck.swap(false, Ordering::AcqRel),
            gate_recheck: self.gate_recheck.swap(false, Ordering::AcqRel),
            // Set once per refresh, so nearly every drain finds it clear: read before writing.
            refresh_ended: self.refresh_ended.load(Ordering::Acquire)
                && self.refresh_ended.swap(false, Ordering::AcqRel),
        };
        workers.clear();
        for _ in 0..CAPACITY_UPDATE_LIMIT {
            let Some(worker) = self.workers.pop() else {
                break;
            };
            workers.insert(worker);
        }
        if !self.workers.is_empty()
            || self.full_recheck.load(Ordering::Acquire)
            || self.gate_recheck.load(Ordering::Acquire)
            || self.refresh_ended.load(Ordering::Acquire)
        {
            self.notify.notify_one();
        }
        drained
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;

    use super::*;

    #[tokio::test]
    async fn notifications_survive_idle_overflow_and_consumer_handoff() {
        let updates = CapacityUpdates::new();
        let first = WorkerWithDpRank::new(1, 0);
        let second = WorkerWithDpRank::new(2, 0);
        let mut workers = FxHashSet::default();

        // A burst before the actor waits consumes bounded storage and retains
        // a wakeup. Overflow requests a full recheck, not a dropped worker.
        for _ in 0..=CAPACITY_UPDATE_LIMIT {
            updates.record(Some(first));
        }
        updates.record(Some(second));
        updates.notified().await;
        assert!(updates.drain_into(&mut workers).full_recheck);
        assert_eq!(workers, FxHashSet::from_iter([first]));

        // A signalled wait can lose the actor's select race to an admission
        // command. Dropping that wait must leave a permit for the next turn.
        let mut waiting = Box::pin(updates.notified());
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(waiting.as_mut().poll(&mut context).is_pending());
        updates.record(Some(second));
        drop(waiting);
        updates.notified().await;
        assert_eq!(updates.drain_into(&mut workers), Drained::default());
        assert_eq!(workers, FxHashSet::from_iter([second]));

        updates.record(None);
        updates.notified().await;
        assert!(updates.drain_into(&mut workers).full_recheck);
        assert!(workers.is_empty());
        assert_eq!(updates.drain_into(&mut workers), Drained::default());

        // The gate's wake is told apart from a capacity change.
        let lane = LaneKey::new("held");
        updates.record_gate(Some(&[lane]));
        updates.notified().await;
        assert_eq!(updates.drain_into(&mut workers), Drained::default());
        let mut seen = Vec::new();
        updates.drain_gate_lanes(|key| seen.push(key));
        assert_eq!(seen, [lane]);

        updates.record_gate(Some(&[lane; CAPACITY_UPDATE_LIMIT + 1]));
        updates.notified().await;
        assert!(updates.drain_into(&mut workers).gate_recheck);
        updates.drain_gate_lanes(|_| {});

        updates.record_gate(None);
        updates.notified().await;
        assert_eq!(
            updates.drain_into(&mut workers),
            Drained {
                gate_recheck: true,
                ..Drained::default()
            }
        );
        assert!(workers.is_empty());

        // So is the end of an overlap refresh.
        updates.record_refresh_end();
        updates.notified().await;
        assert_eq!(
            updates.drain_into(&mut workers),
            Drained {
                refresh_ended: true,
                ..Drained::default()
            }
        );
    }
}
