// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The decode engines' running-request limit (`max_num_seqs`), known per decode rank
//! whether or not anything holds at it.
//!
//! A decode engine runs at most `max_num_seqs` requests per data-parallel rank; a request past
//! it waits in the engine's FCFS queue, holding the decode KV it pulled, whatever its tier.
//! The plugin always tracks each rank's turns in flight against the
//! limit, so it sees decode going over (a forecast error, a burst, long decodes at once):
//! each crossing is a `scheduler.decode.jsonl` line, a fire counter (`decode_over_limit`) and
//! the `decode_over_limit_total` counter. The decode cap and the worker limits
//! read the same limit.
//!
//! The limit of a rank is the engine's own (`PoolWorker::max_num_seqs`, from the worker's
//! runtime config; the replay reports the mocked engine's).

use std::collections::BTreeMap;

use dynamo_kv_router::plugins::request_classifier::WorkerWithDpRank;

use crate::decision_log::{DecisionLog, DecodeLimitLine};
use crate::inputs::DecodeRank;

/// One decode rank's limit and state, as of the latest step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RankLimit {
    /// The engine's `max_num_seqs`.
    pub limit: Option<u64>,
    /// Turns in flight on the rank ([`DecodeRank::in_flight`]).
    pub in_flight: u64,
    pub placed: u64,
    pub engine_active: Option<u32>,
    /// Since when (s) its turns in flight have been over the limit; `None` while within it.
    pub over_since_s: Option<f64>,
}

impl RankLimit {
    pub fn is_over(&self) -> bool {
        self.over_since_s.is_some()
    }

    /// Slots left under the limit (0 when at or over it); `None` without a limit.
    #[cfg(test)]
    pub fn free(&self) -> Option<u64> {
        self.limit.map(|limit| limit.saturating_sub(self.in_flight))
    }
}

/// Every decode rank's limit, refreshed at each sweep. Read it through
/// `Scheduler::decode_limits`.
#[derive(Clone, Debug, Default)]
pub struct DecodeLimits {
    ranks: BTreeMap<WorkerWithDpRank, RankLimit>,
}

/// What one step saw, for the caller's counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepOutcome {
    /// Ranks that went over their limit in this step.
    pub went_over: u64,
}

impl DecodeLimits {
    /// Read `ranks` (the decode pool now) at `now_s`: learn limits, follow each rank's turns
    /// in flight, and log each change. Ranks no longer in the pool are forgotten.
    pub fn step(&mut self, now_s: f64, ranks: &[DecodeRank], log: &DecisionLog) -> StepOutcome {
        let mut out = StepOutcome::default();
        let mut next = BTreeMap::new();
        for rank in ranks {
            let limit = rank.engine_limit;
            let in_flight = rank.in_flight();
            let prev = self.ranks.get(&rank.worker).copied();
            let line = |event, over_s| DecodeLimitLine {
                t: now_s,
                event,
                worker: rank.worker.worker_id,
                dp_rank: rank.worker.dp_rank,
                limit,
                in_flight,
                placed: rank.placed,
                engine_active: rank.engine_active,
                over_s,
            };
            if limit.is_some() && prev.is_none_or(|p| p.limit != limit) {
                tracing::info!(
                    target: "session_scheduler",
                    worker_id = rank.worker.worker_id,
                    dp_rank = rank.worker.dp_rank,
                    max_num_seqs = limit,
                    "decode rank running-request limit known"
                );
                log.decode_limit(line("limit", None));
            }
            let over = limit.is_some_and(|limit| in_flight > limit);
            let was_since = prev.and_then(|p| p.over_since_s);
            let over_since_s = match (over, was_since) {
                (true, Some(since)) => Some(since),
                (true, None) => {
                    out.went_over += 1;
                    tracing::debug!(
                        target: "session_scheduler",
                        worker_id = rank.worker.worker_id,
                        dp_rank = rank.worker.dp_rank,
                        in_flight,
                        max_num_seqs = limit,
                        "decode rank over its running-request limit"
                    );
                    log.decode_limit(line("over", None));
                    Some(now_s)
                }
                (false, Some(since)) => {
                    log.decode_limit(line("under", Some(now_s - since)));
                    None
                }
                (false, None) => None,
            };
            next.insert(
                rank.worker,
                RankLimit {
                    limit,
                    in_flight,
                    placed: rank.placed,
                    engine_active: rank.engine_active,
                    over_since_s,
                },
            );
        }
        self.ranks = next;
        out
    }

    /// One rank's limit and state, when the pool has it.
    pub fn rank(&self, worker: WorkerWithDpRank) -> Option<&RankLimit> {
        self.ranks.get(&worker)
    }

    /// The limit `worker` uses, when known.
    pub fn limit(&self, worker: WorkerWithDpRank) -> Option<u64> {
        self.ranks.get(&worker).and_then(|r| r.limit)
    }

    /// Every rank, in worker order.
    pub fn iter(&self) -> impl Iterator<Item = (WorkerWithDpRank, &RankLimit)> {
        self.ranks.iter().map(|(w, r)| (*w, r))
    }

    /// The decode pool's running slots: the sum of the ranks' limits, when every rank has one
    /// (and the pool has a rank).
    pub fn total_limit(&self) -> Option<u64> {
        if self.ranks.is_empty() {
            return None;
        }
        self.ranks
            .values()
            .try_fold(0u64, |sum, r| Some(sum.saturating_add(r.limit?)))
    }

    /// Ranks over their limit now.
    #[cfg(test)]
    pub fn over_ranks(&self) -> usize {
        self.ranks.values().filter(|r| r.is_over()).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rank(id: u64, engine: Option<u64>, active: Option<u32>, placed: u64) -> DecodeRank {
        DecodeRank {
            worker: WorkerWithDpRank::new(id, 0),
            engine_limit: engine,
            engine_active: active,
            placed,
        }
    }

    fn read(dir: &std::path::Path) -> Vec<serde_json::Value> {
        std::fs::read_to_string(dir.join("scheduler.decode.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    /// The pool's slots are known only when every rank reports a limit.
    #[test]
    fn the_total_needs_every_ranks_limit() {
        let log = DecisionLog::default();
        let mut limits = DecodeLimits::default();
        limits.step(
            1.0,
            &[rank(1, Some(96), None, 0), rank(2, None, None, 0)],
            &log,
        );
        assert_eq!(limits.limit(WorkerWithDpRank::new(1, 0)), Some(96));
        assert_eq!(limits.limit(WorkerWithDpRank::new(2, 0)), None);
        assert_eq!(limits.total_limit(), None);
        limits.step(
            2.0,
            &[rank(1, Some(96), None, 0), rank(2, Some(64), None, 0)],
            &log,
        );
        assert_eq!(limits.total_limit(), Some(160));
    }

    /// With no hold anywhere the plugin still follows each rank against its limit: an `over`
    /// line and a count when in flight passes it, an `under` line with the time over when it
    /// is back within it.
    #[test]
    fn tracks_over_and_under_without_any_hold() {
        let dir = std::env::temp_dir().join(format!("ss-decode-limit-{}", std::process::id()));
        let log = DecisionLog::in_dir(&dir);
        let mut limits = DecodeLimits::default();
        let w = WorkerWithDpRank::new(1, 0);
        assert_eq!(
            limits
                .step(0.0, &[rank(1, Some(4), Some(2), 3)], &log)
                .went_over,
            0
        );
        assert_eq!(limits.rank(w).unwrap().free(), Some(1));
        // The engine's count (scheduled + queued) passes the limit before the router's.
        assert_eq!(
            limits
                .step(1.0, &[rank(1, Some(4), Some(6), 4)], &log)
                .went_over,
            1
        );
        assert!(limits.rank(w).unwrap().is_over());
        assert_eq!(limits.over_ranks(), 1);
        assert_eq!(
            limits
                .step(2.0, &[rank(1, Some(4), Some(7), 5)], &log)
                .went_over,
            0
        );
        limits.step(3.5, &[rank(1, Some(4), Some(4), 4)], &log);
        assert!(!limits.rank(w).unwrap().is_over());
        log.flush_all();
        let lines = read(&dir);
        let events: Vec<&str> = lines.iter().map(|l| l["event"].as_str().unwrap()).collect();
        assert_eq!(events, ["limit", "over", "under"]);
        assert_eq!(lines[1]["in_flight"], 6);
        assert_eq!(lines[1]["limit"], 4);
        assert_eq!(lines[2]["over_s"], 2.5);
        // A rank that leaves the pool is forgotten.
        limits.step(4.0, &[], &log);
        assert!(limits.rank(w).is_none());
    }
}
