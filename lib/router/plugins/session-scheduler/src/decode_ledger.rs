// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Which decode worker each turn is on, and its tier and class.
//!
//! The scheduler counts this itself from what the router tells it. A turn enters when the router
//! sends it ([`DecodeLedger::admit`]), is placed when the decode picker picks its worker
//! ([`DecodeLedger::pick`]) and leaves at its end. The pick counts at once: events arrive a little
//! later, and two picks in a row must not both see the same free slot. `DecodeSent` confirms the
//! pick, or corrects it when the router sent the turn to another worker.

use std::collections::{BTreeMap, HashMap};

use dynamo_kv_router::plugins::request_classifier::WorkerWithDpRank;
use parking_lot::Mutex;
use tokio::time::Instant;

use crate::IdMap;

/// A turn's tier and class.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Tags {
    pub tier: String,
    pub class: String,
}

struct Turn {
    tags: Tags,
    /// Its decode worker, and when it was placed there, on the router's clock.
    placed: Option<(WorkerWithDpRank, Instant)>,
}

#[derive(Default)]
struct Ledger {
    turns: IdMap<String, Turn>,
    /// The placed turns, counted. A worker or tags without turns have no entry.
    on: HashMap<WorkerWithDpRank, BTreeMap<Tags, u64>>,
}

impl Ledger {
    /// Move a turn to `worker`, or off every worker.
    fn place(&mut self, request_id: &str, to: Option<(WorkerWithDpRank, Instant)>) {
        let Some(turn) = self.turns.get_mut(request_id) else {
            return;
        };
        let from = std::mem::replace(&mut turn.placed, to);
        let tags = turn.tags.clone();
        self.uncount(from, &tags);
        if let Some((worker, _)) = to {
            *self.on.entry(worker).or_default().entry(tags).or_insert(0) += 1;
        }
    }

    fn uncount(&mut self, placed: Option<(WorkerWithDpRank, Instant)>, tags: &Tags) {
        let Some((worker, _)) = placed else {
            return;
        };
        if let Some(on) = self.on.get_mut(&worker) {
            if let Some(n) = on.get_mut(tags) {
                *n -= 1;
                if *n == 0 {
                    on.remove(tags);
                }
            }
            if on.is_empty() {
                self.on.remove(&worker);
            }
        }
    }
}

/// See the module docs.
#[derive(Default)]
pub struct DecodeLedger(Mutex<Ledger>);

impl DecodeLedger {
    /// The router sent the turn. A turn sent again keeps its entry.
    pub fn admit(&self, request_id: &str, tier: &str, class: &str) {
        let mut ledger = self.0.lock();
        if ledger.turns.contains_key(request_id) {
            return;
        }
        let tags = Tags {
            tier: tier.to_owned(),
            class: class.to_owned(),
        };
        let turn = Turn { tags, placed: None };
        ledger.turns.insert(request_id.to_owned(), turn);
    }

    /// The decode picker picked `worker` at `at`. A request the ledger does not hold is not
    /// counted: nothing would take it off again.
    pub fn pick(&self, request_id: &str, worker: WorkerWithDpRank, at: Instant) {
        self.0.lock().place(request_id, Some((worker, at)));
    }

    /// The turn decodes on `worker_id` (`DecodeSent`, or `Sent` when one worker runs all of it).
    /// `dp_rank` is `None` when the engine picks the rank: the pick stays if it named this worker,
    /// else the turn is on no known rank. An event older than the last pick is of an attempt that
    /// failed, and changes nothing.
    pub fn sent(&self, request_id: &str, worker_id: u64, dp_rank: Option<u32>, at: Instant) {
        let mut ledger = self.0.lock();
        let placed = ledger.turns.get(request_id).and_then(|turn| turn.placed);
        if placed.is_some_and(|(_, picked_at)| at < picked_at) {
            return;
        }
        let rank = dp_rank.or_else(|| {
            placed
                .filter(|(worker, _)| worker.worker_id == worker_id)
                .map(|(worker, _)| worker.dp_rank)
        });
        let to = rank.map(|rank| (WorkerWithDpRank::new(worker_id, rank), at));
        ledger.place(request_id, to);
    }

    /// The turn went to a prefill worker at `at`: a decode worker it had before that was the one
    /// of a failed attempt.
    pub fn prefill_sent(&self, request_id: &str, at: Instant) {
        let mut ledger = self.0.lock();
        let placed = ledger.turns.get(request_id).and_then(|turn| turn.placed);
        if placed.is_some_and(|(_, picked_at)| picked_at < at) {
            ledger.place(request_id, None);
        }
    }

    /// The turn ended. Returns whether it was in the ledger.
    pub fn end(&self, request_id: &str) -> bool {
        let mut ledger = self.0.lock();
        let Some(turn) = ledger.turns.remove(request_id) else {
            return false;
        };
        ledger.uncount(turn.placed, &turn.tags);
        true
    }

    /// The class of a turn the router sent.
    pub fn class_of(&self, request_id: &str) -> Option<String> {
        let ledger = self.0.lock();
        ledger.turns.get(request_id).map(|t| t.tags.class.clone())
    }

    /// The turns placed on `worker`.
    pub fn count_on(&self, worker: WorkerWithDpRank) -> u64 {
        let ledger = self.0.lock();
        ledger.on.get(&worker).map_or(0, |on| on.values().sum())
    }

    /// The turns placed on `worker`, by tier and class.
    pub fn turns_on(&self, worker: WorkerWithDpRank) -> Vec<(Tags, u64)> {
        let ledger = self.0.lock();
        ledger.on.get(&worker).map_or_else(Vec::new, |on| {
            on.iter().map(|(tags, n)| (tags.clone(), *n)).collect()
        })
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    const A: WorkerWithDpRank = WorkerWithDpRank {
        worker_id: 1,
        dp_rank: 0,
    };
    const B: WorkerWithDpRank = WorkerWithDpRank {
        worker_id: 2,
        dp_rank: 3,
    };

    fn on(ledger: &DecodeLedger) -> [u64; 2] {
        [A, B].map(|worker| ledger.count_on(worker))
    }

    #[test]
    fn a_pick_counts_at_once_and_leaves_with_the_turn() {
        let (ledger, t0) = (DecodeLedger::default(), Instant::now());
        ledger.admit("r", "top", "standard");
        ledger.admit("s", "low", "standard");
        assert_eq!(
            on(&ledger),
            [0, 0],
            "sent to prefill, on no decode worker yet"
        );
        ledger.pick("r", A, t0);
        ledger.pick("s", A, t0);
        assert_eq!(on(&ledger), [2, 0]);
        let tags = |tier: &str| Tags {
            tier: tier.to_owned(),
            class: "standard".to_owned(),
        };
        assert_eq!(ledger.turns_on(A), [(tags("low"), 1), (tags("top"), 1)]);
        ledger.sent("r", 1, Some(0), t0);
        assert_eq!(on(&ledger), [2, 0], "the event counts nothing twice");
        assert!(ledger.end("r"));
        assert!(!ledger.end("r"));
        assert!(ledger.end("s"));
        assert_eq!(on(&ledger), [0, 0]);
        assert!(ledger.0.lock().on.is_empty());
        ledger.pick("unknown", A, t0);
        assert_eq!(on(&ledger), [0, 0]);
    }

    #[test]
    fn the_decode_event_corrects_the_pick() {
        let (ledger, t0) = (DecodeLedger::default(), Instant::now());
        ledger.admit("r", "top", "standard");
        ledger.pick("r", A, t0);
        ledger.sent("r", 2, Some(3), t0);
        assert_eq!(on(&ledger), [0, 1]);
        // The engine picks the rank: the same worker keeps the rank that was picked.
        ledger.sent("r", 2, None, t0);
        assert_eq!(on(&ledger), [0, 1]);
        ledger.sent("r", 1, None, t0);
        assert_eq!(
            on(&ledger),
            [0, 0],
            "another worker, on a rank nobody named"
        );
    }

    /// Events lag, so those of a failed attempt can arrive after the next attempt's pick.
    #[test]
    fn a_retry_moves_the_turn_whatever_order_its_events_arrive_in() {
        let (ledger, t0) = (DecodeLedger::default(), Instant::now());
        let at = |ms| t0 + Duration::from_millis(ms);
        ledger.admit("r", "top", "standard");
        ledger.pick("r", A, at(10));
        ledger.prefill_sent("r", at(5));
        assert_eq!(on(&ledger), [1, 0], "its own prefill, reported late");
        ledger.prefill_sent("r", at(50));
        assert_eq!(on(&ledger), [0, 0], "sent to prefill again");
        ledger.pick("r", B, at(60));
        ledger.sent("r", 1, Some(0), at(11));
        assert_eq!(on(&ledger), [0, 1], "the first attempt's event, late");
        ledger.sent("r", 2, Some(3), at(61));
        assert_eq!(on(&ledger), [0, 1]);
    }
}
