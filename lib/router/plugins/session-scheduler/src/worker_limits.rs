// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A predicted running-request limit per decode worker, from the
//! tightest ITL target among the turns on it.
//!
//! The filler class is the one with the loosest ITL target; every other
//! class is a target class. A worker's limit is the least of the largest batch whose forecast
//! step meets that target, the engine's `max_num_seqs`, and the batch its KV holds. The target
//! turns keep the fewest workers that hold them (the shared workers, first in worker order).
//! The others open to filler alone, only while the shared limits do not hold the filler that
//! runs or waits, and an open worker with a target turn still on it keeps the target's limit.
//!
//! Filler is limited at `decode_headroom` of the ITL target and of the KV; a target turn may
//! use the whole target. The gap keeps room on the shared workers for the target turns: with
//! one limit for both, filler fills it and each new target turn lands on the worker that
//! should open.
//!
//! The scheduler steps this at each sweep, admission reads it, and the decode picker reads the
//! copy published to it. A worker over its limit ([`WorkerLimits::is_over`]) only stops
//! receiving filler: its turns drain. A faster switch (migration) would act there.

use std::collections::BTreeMap;
use std::sync::Arc;

use dynamo_kv_router::plugins::request_classifier::WorkerWithDpRank;

use crate::inputs::DecodeRankLoad;

/// The limits as the scheduler publishes them to the decode picker.
pub type SharedLimits = Arc<parking_lot::RwLock<WorkerLimits>>;

/// The workers set aside for filler grow by one worker per this many seconds.
pub const GROW_DWELL_S: f64 = 120.0;

/// Largest batches the forecast allows on one worker, before its slots and KV.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Batches {
    /// Within the whole of the tightest target.
    pub target: u64,
    /// Within `decode_headroom` of the tightest target.
    pub shared: u64,
    /// Within `decode_headroom` of the filler class's own target.
    pub open: u64,
}

/// What one step reads besides the workers.
#[derive(Clone, Copy, Debug)]
pub struct Demand {
    pub batches: Batches,
    /// Mean context of the turns in flight, tokens: all of them, and the filler's.
    pub context: u64,
    pub filler_context: u64,
    /// The share of a worker's KV its turns may hold (`decode_headroom`).
    pub kv_share: f64,
    /// Target turns in flight, and target sessions held for want of a decode slot.
    pub target_wanted: u64,
    /// Filler turns in flight and waiting for the gate or a seat.
    pub filler_wanted: u64,
}

/// One decode worker's limits now, in turns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkerLimit {
    /// The most turns a target turn may bring it to.
    pub target: u64,
    /// The most turns a filler turn may bring it to.
    pub filler: u64,
    /// `filler` while the worker is shared.
    pub shared: u64,
    /// Set aside for filler.
    pub open: bool,
    /// Open with no target turn on it: `filler` is the filler class's own limit.
    pub alone: bool,
    /// Turns placed on it, as of the step.
    pub placed: u64,
    /// Of `placed`, filler turns.
    pub placed_filler: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorkerLimits {
    ranks: BTreeMap<WorkerWithDpRank, WorkerLimit>,
    filler_class: String,
    default_class: String,
    moved_at_s: Option<f64>,
    /// Workers the target turns need.
    target_workers: usize,
}

impl WorkerLimits {
    pub fn new(filler_class: String, default_class: String) -> Self {
        Self {
            filler_class,
            default_class,
            ..Self::default()
        }
    }

    pub fn is_filler(&self, class: &str) -> bool {
        class == self.filler_class
    }

    pub fn class_or_default<'a>(&'a self, class: Option<&'a str>) -> &'a str {
        class.unwrap_or(&self.default_class)
    }

    /// No decode worker known: nothing is limited here.
    pub fn is_empty(&self) -> bool {
        self.ranks.is_empty()
    }

    pub fn get(&self, worker: WorkerWithDpRank) -> Option<&WorkerLimit> {
        self.ranks.get(&worker)
    }

    pub fn iter(&self) -> impl Iterator<Item = (WorkerWithDpRank, &WorkerLimit)> {
        self.ranks.iter().map(|(w, l)| (*w, l))
    }

    pub fn is_over(&self, worker: WorkerWithDpRank) -> bool {
        self.get(worker).is_some_and(|l| l.placed > l.filler)
    }

    /// Workers set aside for filler.
    pub fn open(&self) -> usize {
        self.ranks.values().filter(|l| l.open).count()
    }

    pub fn target_workers(&self) -> usize {
        self.target_workers
    }

    /// Turns the target classes may have in flight: every worker at the shared limit, since
    /// filler gives way.
    pub fn target_total(&self) -> u64 {
        self.ranks.values().map(|l| l.shared).sum()
    }

    /// Target turns placed on the decode workers, as of the step.
    pub fn target_placed(&self) -> u64 {
        self.ranks
            .values()
            .map(|l| l.placed - l.placed_filler)
            .sum()
    }

    /// Of [`Self::filler_total`], the workers filler has alone, and what is placed on them.
    pub fn alone(&self) -> (u64, u64) {
        self.ranks
            .values()
            .filter(|l| l.alone)
            .fold((0, 0), |(cap, n), l| (cap + l.filler, n + l.placed))
    }

    /// Turns of every class in flight up to which filler may add one: the sum of the workers'
    /// limits.
    pub fn filler_total(&self) -> u64 {
        self.ranks.values().map(|l| l.filler).sum()
    }

    /// Size the shared workers and the open ones for `loads`, the decode workers now. The open
    /// set shrinks at once and grows by one worker per [`GROW_DWELL_S`]. Returns whether a limit
    /// changed.
    pub fn step(&mut self, now_s: f64, loads: &[DecodeRankLoad], d: Demand) -> bool {
        let was_open = self.open();
        let mut loads: Vec<&DecodeRankLoad> = loads.iter().collect();
        loads.sort_unstable_by_key(|l| l.worker);
        let bound = |l: &DecodeRankLoad, batch: u64, context: u64| {
            let kv = l.kv_tokens.map_or(u64::MAX, |kv| {
                (kv as f64 * d.kv_share / context.max(1) as f64) as u64
            });
            batch.min(l.slots.unwrap_or(u64::MAX)).min(kv).max(1)
        };
        let shared: Vec<u64> = loads
            .iter()
            .map(|l| bound(l, d.batches.shared, d.context))
            .collect();
        let mut held = 0;
        self.target_workers = shared
            .iter()
            .position(|cap| {
                held += cap;
                held >= d.target_wanted
            })
            .map_or(shared.len(), |at| at + 1);
        let room = shared.iter().sum::<u64>().saturating_sub(d.target_wanted);
        let want = if d.filler_wanted > room {
            shared.len() - self.target_workers
        } else {
            0
        };
        let dwelt = self.moved_at_s.is_none_or(|at| now_s - at >= GROW_DWELL_S);
        let open = if want > was_open && dwelt {
            was_open + 1
        } else {
            want.min(was_open)
        };
        if open != was_open {
            self.moved_at_s = Some(now_s);
        }
        let first_open = loads.len() - open;
        let ranks: BTreeMap<_, _> = loads
            .iter()
            .enumerate()
            .map(|(at, l)| {
                let open = at >= first_open;
                let placed: u64 = l.classes.iter().map(|(_, n)| n).sum();
                let filler_on = |(c, _): &&(Option<String>, u64)| {
                    self.is_filler(self.class_or_default(c.as_deref()))
                };
                let placed_filler: u64 = l.classes.iter().filter(filler_on).map(|(_, n)| n).sum();
                let alone = open && placed == placed_filler;
                let filler = if alone {
                    bound(l, d.batches.open, d.filler_context).max(shared[at])
                } else {
                    shared[at]
                };
                let limit = WorkerLimit {
                    target: bound(l, d.batches.target, d.context),
                    filler,
                    shared: shared[at],
                    open,
                    alone,
                    placed,
                    placed_filler,
                };
                (l.worker, limit)
            })
            .collect();
        let limits = |r: &BTreeMap<WorkerWithDpRank, WorkerLimit>| -> Vec<(u64, u64, bool)> {
            r.values().map(|l| (l.filler, l.shared, l.open)).collect()
        };
        let changed = limits(&ranks) != limits(&self.ranks);
        self.ranks = ranks;
        changed
    }

    /// The worker for a turn of `class` among `rows` (worker, turns on it now, whether a target
    /// turn is on it, load), and whether it stays within its limit. A target turn: the least
    /// loaded shared worker within the target, else the least loaded worker. A filler turn: the
    /// least loaded open worker, then the least loaded shared one, within their limits; else the
    /// one least over, as a share of its limit. `None`: a worker has no limit yet.
    pub fn pick(
        &self,
        class: &str,
        rows: &[(WorkerWithDpRank, u64, bool, f64)],
    ) -> Option<(usize, bool)> {
        let filler = self.is_filler(class);
        let mut best: Option<((u8, f64, WorkerWithDpRank), usize)> = None;
        for (row, &(worker, on, target_on, load)) in rows.iter().enumerate() {
            let l = self.get(worker)?;
            let limit = match (filler, target_on) {
                (false, _) => l.target,
                (true, true) => l.shared,
                (true, false) => l.filler,
            };
            // Target turns leave an open worker alone from the start, so it clears; filler has it
            // first once it has.
            let aside = l.open && !(filler && target_on);
            let key = match (on < limit, filler) {
                (true, _) if filler == aside => (0, load, worker),
                (true, true) => (1, load, worker),
                (_, false) => (2, load, worker),
                (false, true) => (2, on as f64 / limit as f64, worker),
            };
            let less = |b: &(u8, f64, WorkerWithDpRank)| {
                key.0
                    .cmp(&b.0)
                    .then(key.1.total_cmp(&b.1))
                    .then(key.2.cmp(&b.2))
                    .is_lt()
            };
            if best.as_ref().is_none_or(|(b, _)| less(b)) {
                best = Some((key, row));
            }
        }
        best.map(|(key, row)| (row, key.0 < 2))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(id: u64) -> WorkerWithDpRank {
        WorkerWithDpRank::new(id, 0)
    }

    /// Worker `id` with `target` and `filler` turns, 512 slots and no known KV.
    fn load(id: u64, target: u64, filler: u64) -> DecodeRankLoad {
        DecodeRankLoad {
            worker: w(id),
            kv_tokens: None,
            slots: Some(512),
            classes: vec![
                (Some("standard".to_owned()), target),
                (Some("be".to_owned()), filler),
            ],
        }
    }

    fn demand(target_wanted: u64, filler_wanted: u64) -> Demand {
        Demand {
            batches: Batches {
                target: 250,
                shared: 212,
                open: 4096,
            },
            context: 100,
            filler_context: 200,
            kv_share: 0.9,
            target_wanted,
            filler_wanted,
        }
    }

    fn limits() -> WorkerLimits {
        WorkerLimits::new("be".to_owned(), "standard".to_owned())
    }

    /// The target turns fit on one worker and filler waits, so one worker
    /// is shared at the target's limit and the other fills to its slots.
    #[test]
    fn one_worker_is_shared_and_the_other_fills() {
        let mut l = limits();
        // Reported out of order: the first worker by id is the shared one.
        assert!(l.step(0.0, &[load(2, 0, 90), load(1, 150, 60)], demand(150, 900)));
        assert_eq!((l.open(), l.target_workers()), (1, 1));
        let shared = l.get(w(1)).unwrap();
        assert_eq!(
            (shared.target, shared.filler, shared.placed),
            (250, 212, 210)
        );
        assert!(!shared.open && !shared.alone);
        let open = l.get(w(2)).unwrap();
        assert_eq!((open.target, open.filler, open.shared), (250, 512, 212));
        assert!(open.open && open.alone);
        assert_eq!(l.filler_total(), 212 + 512);
        assert_eq!(l.target_total(), 2 * 212);
        assert_eq!(l.alone(), (512, 90));
        // The same loads again move no limit.
        assert!(!l.step(1.0, &[load(1, 150, 60), load(2, 0, 90)], demand(150, 900)));
        // A target turn still on the open worker keeps the target's limit there.
        assert!(l.step(2.0, &[load(1, 149, 60), load(2, 1, 90)], demand(150, 900)));
        let stray = l.get(w(2)).unwrap();
        assert_eq!((stray.filler, stray.open, stray.alone), (212, true, false));
        assert_eq!(l.alone(), (0, 0));
        // An untagged turn is of the default class, here a target class.
        let mut untagged = load(2, 0, 90);
        untagged.classes.push((None, 1));
        l.step(3.0, &[load(1, 149, 60), untagged], demand(150, 900));
        assert!(!l.get(w(2)).unwrap().alone);
    }

    /// Each worker's own slots and KV bound it: a shared worker at the mean context, an open one
    /// at the filler's.
    #[test]
    fn slots_and_kv_bound_each_worker() {
        let mut l = limits();
        let kv = |id, tokens| DecodeRankLoad {
            kv_tokens: Some(tokens),
            ..load(id, 0, 0)
        };
        l.step(0.0, &[kv(1, 10_000), kv(2, 80_000)], demand(1, 900));
        // .9 x 10,000 / 100 and .9 x 80,000 / 200.
        assert_eq!(l.get(w(1)).unwrap().filler, 90);
        assert_eq!(l.get(w(1)).unwrap().target, 90);
        assert_eq!(l.get(w(2)).unwrap().filler, 360);
        let slots = |id, n| DecodeRankLoad {
            slots: Some(n),
            ..load(id, 0, 0)
        };
        l.step(1.0, &[slots(1, 128), slots(2, 384)], demand(1, 900));
        assert_eq!(l.get(w(1)).unwrap().target, 128);
        assert_eq!(l.get(w(2)).unwrap().filler, 384);
        // The engine's number stops mattering once it is over the prediction.
        l.step(2.0, &[slots(1, 224), slots(2, 224)], demand(300, 0));
        let at_224 = l.filler_total();
        l.step(3.0, &[slots(1, 512), slots(2, 512)], demand(300, 0));
        assert_eq!(l.filler_total(), at_224);
    }

    /// Workers open only while the shared limits do not hold the filler, one per dwell, and are
    /// taken back at once.
    #[test]
    fn open_workers_follow_the_filler_and_the_target_turns() {
        let mut l = limits();
        let pool = |n: u64| (1..=n).map(|id| load(id, 0, 0)).collect::<Vec<_>>();
        // 4 x 212 = 848 shared, 200 for the target turns: 648 filler fit without opening.
        l.step(0.0, &pool(4), demand(200, 648));
        assert_eq!((l.open(), l.target_workers()), (0, 1));
        l.step(1.0, &pool(4), demand(200, 649));
        assert_eq!(l.open(), 1);
        l.step(120.0, &pool(4), demand(200, 649));
        assert_eq!(l.open(), 1, "within the dwell");
        l.step(121.0, &pool(4), demand(200, 649));
        l.step(241.0, &pool(4), demand(200, 649));
        assert_eq!(l.open(), 3);
        l.step(400.0, &pool(4), demand(200, 649));
        assert_eq!(l.open(), 3, "one worker stays for the target turns");
        // 213 target turns need two workers, 425 three: taken back at once.
        l.step(401.0, &pool(4), demand(425, 900));
        assert_eq!((l.open(), l.target_workers()), (1, 3));
        l.step(402.0, &pool(4), demand(10_000, 900));
        assert_eq!((l.open(), l.target_workers()), (0, 4));
        // A worker taken back over its limit says so.
        l.step(403.0, &[load(1, 0, 213), load(2, 0, 212)], demand(300, 900));
        assert!(l.is_over(w(1)) && !l.is_over(w(2)));
        // No worker, no limit.
        l.step(404.0, &[], demand(0, 0));
        assert!(l.is_empty());
    }

    #[test]
    fn turns_are_placed_by_the_limits() {
        let mut l = limits();
        let loads = [load(1, 0, 0), load(2, 0, 0), load(3, 0, 0)];
        l.step(0.0, &loads, demand(300, 900));
        assert_eq!((l.open(), l.target_workers()), (1, 2));
        let pick = |class: &str, on: [(u64, bool); 3]| {
            let rows: Vec<_> = on
                .iter()
                .enumerate()
                .map(|(i, &(n, target_on))| (w(i as u64 + 1), n, target_on, n as f64))
                .collect();
            let (row, within) = l.pick(class, &rows).unwrap();
            (row + 1, within)
        };
        // A target turn: least loaded shared worker, never the idle open one, up to the whole
        // target (250); then the least loaded worker.
        assert_eq!(
            pick("standard", [(240, true), (230, true), (0, false)]),
            (2, true)
        );
        assert_eq!(
            pick("standard", [(249, true), (250, true), (0, false)]),
            (1, true)
        );
        assert_eq!(
            pick("standard", [(250, true), (250, true), (99, false)]),
            (3, false)
        );
        assert_eq!(
            pick("standard", [(250, true), (251, true), (400, false)]),
            (1, false)
        );
        // Filler: the open worker first, then a shared one up to the headroom (212), then the
        // one least over as a share of its limit.
        assert_eq!(
            pick("be", [(10, true), (5, false), (511, false)]),
            (3, true)
        );
        assert_eq!(
            pick("be", [(211, true), (212, true), (512, false)]),
            (1, true)
        );
        assert_eq!(
            pick("be", [(230, true), (240, true), (520, false)]),
            (3, false)
        );
        // The open worker with a target turn on it is as a shared one.
        assert_eq!(pick("be", [(10, true), (5, false), (50, true)]), (2, true));
        assert_eq!(
            pick("be", [(212, true), (212, true), (300, true)]),
            (1, false)
        );
        // While its target turns finish, no new one goes to it, however little it holds; only
        // one the shared workers have no room for spills there.
        assert_eq!(
            pick("standard", [(240, true), (230, true), (50, true)]),
            (2, true)
        );
        assert_eq!(
            pick("standard", [(250, true), (250, true), (50, true)]),
            (3, false)
        );
        // A worker the scheduler has not seen: no answer.
        assert_eq!(l.pick("be", &[(w(9), 0, false, 0.0)]), None);
    }
}
