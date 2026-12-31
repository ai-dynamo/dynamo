// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A per-worker model of each prefill engine's vLLM queue, for the TTFT
//! forecast.
//!
//! The plugin keeps, per prefill worker, the requests it sent there and has not seen finish
//! prefill, and runs vLLM 0.34's scheduler over them (`Scheduler.schedule`: FCFS, a token
//! budget per pass, running requests first, the adaptive long-prefill cap
//! `max(threshold, budget // eligible)` when more than one request is eligible). Each simulated
//! pass is priced by a per-worker least-squares fit of measured passes (fixed cost below / at
//! 512 new tokens, requests, new tokens, attention), whose prior is the step table. Forward-pass
//! metrics keep it in step with the engine: with the per-request detail (optional FPM fields) each
//! request's computed tokens are set from the engine; without it each pass's tokens are spread
//! over the modelled requests in scheduler order.
//!
//! A turn's TTFT = the send lag (gate to router send) + its projected prefill end on the worker
//! where it ends first, from now, with the queue as it stands and no later arrivals + the
//! overhead after prefill (KV transfer and the decode worker's first step, learned from
//! `PrefillDone` to first token, linear in the prompt length). The queueing part of the projected
//! wait is scaled by what loaded turns waited.
//!
//! [`QueueModel::projection`] gives each worker's projected passes, when its
//! queue drains and its idle windows (gaps while requests wait on KV loads, and from the drain).

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};

use dynamo_kv_router::plugins::request_classifier::{RequestDetail, WorkerWithDpRank};

use crate::config::{QueueModelConfig, StepTable};
use crate::forecast::{Calibrator, FIT_MIN_SAMPLES, FIT_TAU_S, Lsq};
use crate::inputs::ForwardPass;

/// Pass features: fixed cost below 512 new tokens, fixed cost at 512 or more, requests, new
/// tokens / 1e3, attention new x (prefix + new / 2) / requests / 1e6 (totals over the pass).
pub fn pass_phi(requests: u64, new_tokens: u64, prefix_tokens: u64) -> [f64; 5] {
    let n = requests.max(1) as f64;
    let q = new_tokens as f64;
    let p = prefix_tokens as f64;
    let small = f64::from(u8::from(new_tokens < 512));
    [small, 1.0 - small, n, q / 1e3, q * (p + q / 2.0) / n / 1e6]
}

/// The overhead after prefill (KV transfer, the decode worker's first step) before any is
/// measured, s.
const OVERHEAD_PRIOR_S: f64 = 0.1;
/// The most passes one projection simulates; past it the rest of the queue is priced at the
/// last pass's seconds per token.
const MAX_PASSES: usize = 2_000;
/// The prior's weight, in passes.
const PRIOR_SAMPLES: f64 = 20.0;

/// One request in a worker's modelled queue.
#[derive(Clone, Debug)]
pub struct QueuedRequest {
    pub id: String,
    /// Prompt length.
    pub isl: u64,
    /// Tokens in KV: the cached prefix at send, then each computed chunk.
    pub computed: u64,
    /// When it reached the worker (plugin seconds).
    pub arrived_s: f64,
    /// Not before this (a KV load in flight), plugin seconds.
    pub ready_s: f64,
    /// Sent by the router (false: placed by the model at dispatch, before `Sent`).
    pub sent: bool,
}

impl QueuedRequest {
    fn left(&self) -> u64 {
        self.isl.saturating_sub(self.computed)
    }
}

/// One simulated pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimPass {
    pub start_s: f64,
    pub end_s: f64,
    pub requests: u64,
    pub new_tokens: u64,
}

/// One worker's projection with no later arrivals (plugin seconds).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Projection {
    /// The passes, in order (at most [`MAX_PASSES`]).
    pub passes: Vec<SimPass>,
    /// Each modelled request's projected prefill end, in queue order.
    pub finish: Vec<(String, f64)>,
    /// When the queue is drained; the worker is idle from then on. `now` for an empty queue.
    pub idle_from_s: f64,
    /// Gaps before the drain while every eligible request waits on a KV load: (from, to).
    pub idle_windows: Vec<(f64, f64)>,
    /// New tokens still to compute.
    pub queued_tokens: u64,
}

/// One worker's modelled queue and its pass-time fit.
#[derive(Clone, Debug)]
pub struct WorkerQueue {
    pub requests: Vec<QueuedRequest>,
    /// End of the last pass the engine reported (plugin seconds).
    pub anchor_s: f64,
    fit: Lsq<5>,
    /// The worker sends per-request detail: the pass totals no longer move the queue.
    detail: bool,
}

/// Per-turn times the overhead and send lag learn from.
#[derive(Clone, Copy, Debug)]
struct TurnTimes {
    isl: u64,
    dispatched_s: f64,
    sent_s: Option<f64>,
    prefill_done_s: Option<f64>,
    /// The projected prefill wait at dispatch (end less dispatch).
    projected_s: f64,
    /// Its own prefill alone on an idle worker at dispatch: the projection less this is the
    /// queueing part `wait_cal` scales.
    alone_s: f64,
    /// The worker it was modelled on had nothing else queued: its measured TTFT less the
    /// projection teaches the overhead when no `PrefillDone` comes (aggregated serving, replay).
    alone: bool,
}

/// The per-worker queue model.
#[derive(Debug)]
pub struct QueueModel {
    cfg: QueueModelConfig,
    prior: Lsq<5>,
    pub workers: BTreeMap<WorkerWithDpRank, WorkerQueue>,
    /// Request id to the worker it is modelled on.
    placed: HashMap<String, WorkerWithDpRank>,
    times: HashMap<String, TurnTimes>,
    /// Overhead after prefill on (1, prompt / 1e5).
    overhead: Lsq<2>,
    /// Gate to router send, decayed mean (sum, n, at).
    send_lag: (f64, f64, Option<f64>),
    /// KV load seconds per token, decayed mean (sum s, sum tokens, at).
    load_rate: (f64, f64, Option<f64>),
    /// Engine clock to plugin clock: the least delivery offset seen (plugin less engine end).
    clock_offset: Option<f64>,
    /// Projected against measured prefill wait.
    wait_cal: Calibrator,
    /// (worker, new, prefix) -> projected prefill end, plugin seconds; cleared on any change.
    memo: RefCell<HashMap<(WorkerWithDpRank, u64, u64), f64>>,
    /// The ends [`Self::ttft_behind_s`] projected, by (new, prefix); cleared with `memo`.
    behind: RefCell<HashMap<(u64, u64), f64>>,
}

impl Clone for QueueModel {
    fn clone(&self) -> Self {
        Self {
            cfg: self.cfg.clone(),
            prior: self.prior.clone(),
            workers: self.workers.clone(),
            placed: self.placed.clone(),
            times: self.times.clone(),
            overhead: self.overhead.clone(),
            send_lag: self.send_lag,
            load_rate: self.load_rate,
            clock_offset: self.clock_offset,
            wait_cal: self.wait_cal.clone(),
            memo: RefCell::new(HashMap::new()),
            behind: RefCell::new(HashMap::new()),
        }
    }
}

fn decayed(acc: (f64, f64, Option<f64>), now_s: f64, x: f64, w: f64) -> (f64, f64, Option<f64>) {
    let k = acc
        .2
        .map_or(1.0, |t| (-(now_s - t).max(0.0) / FIT_TAU_S).exp());
    (
        acc.0 * k + x,
        acc.1 * k + w,
        Some(acc.2.map_or(now_s, |t| t.max(now_s))),
    )
}

/// The vLLM 0.34 allocation of one pass: tokens per request (by index into `reqs`), for the
/// requests ready at `t`. `eligible` counts arrived requests with work left, ready or loading
/// (vLLM counts requests waiting on a KV load toward the cap).
fn allocate(cfg: &QueueModelConfig, reqs: &[(u64, f64, f64)], t: f64, budget: u64) -> Vec<u64> {
    let eligible = reqs
        .iter()
        .filter(|(left, arrived, _)| *left > 0 && *arrived <= t)
        .count() as u64;
    let threshold = cfg.long_prefill_tokens;
    let cap = if threshold > 0 && eligible > 1 {
        if cfg.adaptive {
            threshold.max(cfg.budget_tokens / eligible)
        } else {
            threshold
        }
    } else {
        0
    };
    let mut left_budget = budget;
    reqs.iter()
        .map(|(left, arrived, ready)| {
            if left_budget == 0 || *left == 0 || *arrived > t || *ready > t {
                return 0;
            }
            let chunk = if cap > 0 && *left > cap {
                left_budget.min(cap)
            } else {
                left_budget
            };
            let take = (*left).min(chunk);
            left_budget -= take;
            take
        })
        .collect()
}

impl QueueModel {
    pub fn new(cfg: QueueModelConfig, table: &StepTable) -> Self {
        let mut pts = Vec::new();
        for &n in &table.prefill_tokens {
            if n < 1.0 {
                continue;
            }
            for prefix in [0u64, 4096, 16384, 65536] {
                let y = table.prefill_s(n as u64, prefix);
                pts.push((pass_phi(1, n as u64, prefix), y));
            }
        }
        let o = OVERHEAD_PRIOR_S;
        Self {
            wait_cal: Calibrator::new(0.25, 4.0),
            cfg,
            prior: Lsq::from_prior(&pts, PRIOR_SAMPLES),
            workers: BTreeMap::new(),
            placed: HashMap::new(),
            times: HashMap::new(),
            overhead: Lsq::from_prior(&[([1.0, 0.0], o), ([1.0, 1.0], o)], 2.0),
            send_lag: (0.0, 0.0, None),
            load_rate: (0.0, 0.0, None),
            clock_offset: None,
            memo: RefCell::new(HashMap::new()),
            behind: RefCell::new(HashMap::new()),
        }
    }

    fn changed(&self) {
        self.memo.borrow_mut().clear();
        self.behind.borrow_mut().clear();
    }

    fn worker(&mut self, w: WorkerWithDpRank) -> &mut WorkerQueue {
        let prior = &self.prior;
        self.workers.entry(w).or_insert_with(|| WorkerQueue {
            requests: Vec::new(),
            anchor_s: 0.0,
            fit: prior.clone(),
            detail: false,
        })
    }

    /// The prefill workers the router lists: new ones get an empty queue; ones it dropped go,
    /// with their requests.
    pub fn set_workers(&mut self, live: &[WorkerWithDpRank]) {
        let before = self.workers.len();
        for w in live {
            self.worker(*w);
        }
        if self.workers.len() != live.len() {
            self.workers.retain(|w, _| live.contains(w));
            self.placed.retain(|_, w| live.contains(w));
        }
        if self.workers.len() != before {
            self.changed();
        }
    }

    fn ensure_worker(&mut self, w: WorkerWithDpRank) {
        if !self.workers.contains_key(&w) {
            self.worker(w);
            self.changed();
        }
    }

    /// KV load seconds per token learned from finished loads (0 before any).
    fn load_s_per_token(&self) -> f64 {
        let (s, n, _) = self.load_rate;
        if n > 0.0 { s / n } else { 0.0 }
    }

    fn send_lag_s(&self, now_s: f64) -> f64 {
        let (sum, n, at) = self.send_lag;
        let k = at.map_or(1.0, |t| (-(now_s - t).max(0.0) / FIT_TAU_S).exp());
        if n * k < FIT_MIN_SAMPLES || n <= 0.0 {
            return 0.0;
        }
        (sum / n).max(0.0)
    }

    /// The learned overhead after prefill for a prompt of `isl` tokens.
    pub fn overhead_s(&self, isl: u64) -> f64 {
        self.overhead.predict([1.0, isl as f64 / 1e5])
    }

    /// One worker's projection with `extra` requests, each `new` tokens over `prefix` arriving at
    /// a time, behind its queue in that order. Returns the projection and the last extra's prefill
    /// end.
    fn simulate(
        &self,
        q: &WorkerQueue,
        now_s: f64,
        extra: &[(u64, u64, f64)],
    ) -> (Projection, Option<f64>) {
        // (left, arrived, ready) and the prefix each request reads, in queue order.
        let mut reqs: Vec<(u64, f64, f64)> = Vec::with_capacity(q.requests.len() + extra.len());
        let mut prefix: Vec<u64> = Vec::with_capacity(q.requests.len() + extra.len());
        for r in &q.requests {
            reqs.push((r.left(), r.arrived_s, r.ready_s));
            prefix.push(r.computed);
        }
        for &(new, pre, at) in extra {
            reqs.push((new.max(1), at, at));
            prefix.push(pre);
        }
        let mut proj = Projection {
            queued_tokens: reqs.iter().map(|r| r.0).sum(),
            ..Projection::default()
        };
        let mut finish: Vec<Option<f64>> = vec![None; reqs.len()];
        // The worker runs from its last reported pass, or from the first arrival after it.
        let first = reqs
            .iter()
            .filter(|r| r.0 > 0)
            .map(|r| r.1)
            .fold(f64::INFINITY, f64::min);
        let mut t = if first.is_finite() {
            q.anchor_s.max(first)
        } else {
            now_s
        };
        let mut passes = 0usize;
        let mut last_rate = 0.0;
        loop {
            if reqs.iter().all(|r| r.0 == 0) {
                break;
            }
            if passes >= MAX_PASSES {
                // Price the rest at the last rate, in queue order.
                let mut tt = t;
                for (i, r) in reqs.iter().enumerate() {
                    if r.0 > 0 {
                        tt += r.0 as f64 * last_rate;
                        finish[i] = Some(tt);
                    }
                }
                t = tt;
                break;
            }
            let take = allocate(&self.cfg, &reqs, t, self.cfg.budget_tokens);
            let new: u64 = take.iter().sum();
            if new == 0 {
                // Nothing ready: idle until the next arrival or load.
                let next = reqs
                    .iter()
                    .filter(|r| r.0 > 0)
                    .map(|r| if r.1 > t { r.1 } else { r.2 })
                    .filter(|x| *x > t)
                    .fold(f64::INFINITY, f64::min);
                if !next.is_finite() {
                    break;
                }
                if reqs.iter().any(|r| r.0 > 0 && r.1 <= t) {
                    proj.idle_windows.push((t, next));
                }
                t = next;
                continue;
            }
            let n = take.iter().filter(|x| **x > 0).count() as u64;
            let pre: u64 = take
                .iter()
                .zip(&prefix)
                .filter(|(x, _)| **x > 0)
                .map(|(_, p)| *p)
                .sum();
            let step = q.fit.predict(pass_phi(n, new, pre)).max(1e-4);
            last_rate = step / new as f64;
            let end = t + step;
            proj.passes.push(SimPass {
                start_s: t,
                end_s: end,
                requests: n,
                new_tokens: new,
            });
            for (i, x) in take.iter().enumerate() {
                if *x > 0 {
                    reqs[i].0 -= x;
                    prefix[i] += x;
                    if reqs[i].0 == 0 {
                        finish[i] = Some(end);
                    }
                }
            }
            t = end;
            passes += 1;
        }
        proj.idle_from_s = t.max(now_s);
        let extra_end = (!extra.is_empty()).then(|| finish.last().copied().flatten().unwrap_or(t));
        proj.finish = q
            .requests
            .iter()
            .zip(&finish)
            .map(|(r, f)| (r.id.clone(), f.unwrap_or(t)))
            .collect();
        (proj, extra_end)
    }

    /// The projected prefill end on `w` of a request of `new` tokens over `prefix` arriving now.
    /// With `store` a fresh projection is kept in the memo; without it the memo is only read,
    /// so the call leaves every later projection as it was.
    fn end_on(
        &self,
        w: &WorkerWithDpRank,
        q: &WorkerQueue,
        now_s: f64,
        new: u64,
        prefix: u64,
        store: bool,
    ) -> f64 {
        let key = (*w, new, prefix);
        let hit = self.memo.borrow().get(&key).copied();
        if let Some(end) = hit {
            // Asked earlier with no change since: a later arrival ends no earlier, and no
            // earlier than its own prefill from now.
            return end.max(now_s + self.alone_prefill_s(new, prefix));
        }
        let (_, end) = self.simulate(q, now_s, &[(new, prefix, now_s)]);
        let end = end.unwrap_or(now_s).max(now_s);
        if store {
            self.memo.borrow_mut().insert(key, end);
        }
        end
    }

    /// The worker where a request of `new` over `prefix` arriving now would finish prefill
    /// first, and that end.
    pub fn best_worker(
        &self,
        now_s: f64,
        new: u64,
        prefix: u64,
    ) -> Option<(WorkerWithDpRank, f64)> {
        self.best_worker_with(now_s, new, prefix, true)
    }

    fn best_worker_with(
        &self,
        now_s: f64,
        new: u64,
        prefix: u64,
        store: bool,
    ) -> Option<(WorkerWithDpRank, f64)> {
        self.workers
            .iter()
            .map(|(w, q)| (*w, self.end_on(w, q, now_s, new, prefix, store)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// The prefill wait the model projects for a turn arriving now: its prefill end less now
    /// (its queueing part scaled by `wait_cal`), plus the send lag.
    pub fn wait_s(&self, now_s: f64, new: u64, prefix: u64) -> f64 {
        self.wait_s_with(now_s, new, prefix, true)
    }

    fn wait_s_with(&self, now_s: f64, new: u64, prefix: u64, store: bool) -> f64 {
        let Some((_, end)) = self.best_worker_with(now_s, new, prefix, store) else {
            return self.alone_prefill_s(new, prefix);
        };
        self.calibrated_wait_s(now_s, end, self.alone_prefill_s(new, prefix))
    }

    /// The wait from now to a projected prefill `end`, of which `alone_s` is the request's own
    /// prefill, plus the send lag.
    fn calibrated_wait_s(&self, now_s: f64, end: f64, alone_s: f64) -> f64 {
        let wait = (end - now_s).max(0.0);
        // Only the queueing part is scaled: later arrivals share the passes (the adaptive cap)
        // and the projection, which assumes none, is short by about that.
        let own = alone_s.min(wait);
        let wait = own + (wait - own) * self.wait_cal.ratio(now_s);
        self.send_lag_s(now_s) + wait
    }

    /// TTFT of the shortest turn that arrives right behind a request of `new` tokens over
    /// `prefix`, on the worker where that request would finish prefill first. A long prompt on a
    /// free worker costs it one shared pass; several of them fill the passes and it waits. As
    /// [`Self::peek_ttft_s`] it leaves every other projection as it was. Its own are kept until the
    /// queues change: a held turn is asked again on each notify.
    pub fn ttft_behind_s(&self, now_s: f64, new: u64, prefix: u64) -> f64 {
        let alone_s = self.alone_prefill_s(1, 0);
        let hit = self.behind.borrow().get(&(new, prefix)).copied();
        let end = match hit {
            Some(end) => end.max(now_s + alone_s),
            None => {
                let end = self
                    .best_worker_with(now_s, new, prefix, false)
                    .and_then(|(w, _)| {
                        let extra = [(new, prefix, now_s), (1, 0, now_s)];
                        self.simulate(self.workers.get(&w)?, now_s, &extra).1
                    })
                    .unwrap_or(now_s);
                self.behind.borrow_mut().insert((new, prefix), end);
                end
            }
        };
        self.calibrated_wait_s(now_s, end, alone_s) + self.overhead_s(1)
    }

    /// The prompts asked about with [`Self::ttft_behind_s`] since the queues last changed.
    #[cfg(test)]
    pub fn asked_behind(&self) -> usize {
        self.behind.borrow().len()
    }

    /// TTFT for a turn of `new` over `prefix` arriving now: the wait, then the overhead.
    pub fn ttft_s(&self, now_s: f64, new: u64, prefix: u64) -> f64 {
        self.wait_s(now_s, new, prefix) + self.overhead_s(new + prefix)
    }

    /// `ttft_s` as a pure read: the memo is read but not written, so a later projection is
    /// the same with or without this call (the metrics' gate TTFT).
    pub fn peek_ttft_s(&self, now_s: f64, new: u64, prefix: u64) -> f64 {
        self.wait_s_with(now_s, new, prefix, false) + self.overhead_s(new + prefix)
    }

    /// One request's prefill alone on an idle worker, chunked at the budget, on the pool prior
    /// refined by the first worker's fit.
    pub fn alone_prefill_s(&self, new: u64, prefix: u64) -> f64 {
        let fit = self.workers.values().next().map_or(&self.prior, |q| &q.fit);
        let mut left = new.max(1);
        let mut pre = prefix;
        let mut s = 0.0;
        while left > 0 {
            let take = left.min(self.cfg.budget_tokens);
            s += fit.predict(pass_phi(1, take, pre)).max(1e-4);
            left -= take;
            pre += take;
        }
        s
    }

    /// TTFT on an idle fleet (the certain-miss test): own prefill and the overhead.
    pub fn alone_ttft_s(&self, new: u64, prefix: u64) -> f64 {
        self.alone_prefill_s(new, prefix) + self.overhead_s(new + prefix)
    }

    /// The gate released a turn: model it on the worker where it would end prefill first, until
    /// `Sent` names the router's choice.
    pub fn dispatch(&mut self, id: &str, isl: u64, prefix: u64, now_s: f64) {
        let isl = isl.max(1);
        let prefix = prefix.min(isl - 1);
        let (projected, w) = match self.best_worker(now_s, isl - prefix, prefix) {
            Some((w, end)) => ((end - now_s).max(0.0), Some(w)),
            None => (0.0, None),
        };
        let alone = w.is_some_and(|w| {
            self.workers
                .get(&w)
                .is_none_or(|q| q.requests.iter().all(|r| r.left() == 0))
        });
        self.times.insert(
            id.to_owned(),
            TurnTimes {
                isl,
                dispatched_s: now_s,
                sent_s: None,
                prefill_done_s: None,
                projected_s: projected,
                alone_s: self.alone_prefill_s(isl - prefix, prefix),
                alone,
            },
        );
        if let Some(w) = w {
            self.place(id, w, isl, prefix, now_s, false, 0);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn place(
        &mut self,
        id: &str,
        w: WorkerWithDpRank,
        isl: u64,
        prefix: u64,
        now_s: f64,
        sent: bool,
        load_tokens: u64,
    ) {
        self.remove(id);
        let ready = now_s + load_tokens as f64 * self.load_s_per_token();
        self.ensure_worker(w);
        self.worker(w).requests.push(QueuedRequest {
            id: id.to_owned(),
            isl,
            computed: prefix,
            arrived_s: now_s,
            ready_s: ready,
            sent,
        });
        self.placed.insert(id.to_owned(), w);
        self.changed();
    }

    fn remove(&mut self, id: &str) -> Option<QueuedRequest> {
        let w = self.placed.remove(id)?;
        let q = self.workers.get_mut(&w)?;
        let i = q.requests.iter().position(|r| r.id == id)?;
        let r = q.requests.remove(i);
        self.changed();
        Some(r)
    }

    /// `Sent`: the router put the turn on `w`. `prefix` is the cached prefix the model counts
    /// (the best over workers: the KV pool lets a worker load what another computed);
    /// `load_tokens` the part of it in a lower tier on `w` (a KV load before it computes).
    pub fn sent(
        &mut self,
        id: &str,
        w: WorkerWithDpRank,
        isl: u64,
        prefix: u64,
        load_tokens: u64,
        now_s: f64,
    ) {
        let isl = isl.max(1);
        let prefix = prefix.min(isl - 1);
        if let Some(t) = self.times.get_mut(id) {
            t.sent_s = Some(now_s);
            let lag = now_s - t.dispatched_s;
            self.send_lag = decayed(self.send_lag, now_s, lag.max(0.0), 1.0);
        }
        self.place(id, w, isl, prefix, now_s, true, load_tokens);
    }

    /// `PrefillDone` at `now_s`: the prefill ended; the engine's cached prefix trues nothing up
    /// here (the request leaves the queue).
    pub fn prefill_done(&mut self, id: &str, now_s: f64) {
        self.remove(id);
        if let Some(t) = self.times.get_mut(id) {
            t.prefill_done_s = Some(now_s);
        }
    }

    /// First token: the overhead after prefill learns from it.
    pub fn responding(&mut self, id: &str, now_s: f64) {
        self.remove(id);
        let Some(t) = self.times.remove(id) else {
            return;
        };
        let start = t.sent_s.unwrap_or(t.dispatched_s);
        let phi = [1.0, t.isl as f64 / 1e5];
        // The overhead after prefill: first token less `PrefillDone`; without it, from turns
        // that were alone on their worker, the measured TTFT less the projection.
        // The residual of an alone turn also holds what the model cannot see (a decode worker
        // with no room, a KV load it did not know of): heavy-tailed, so each sample is capped at
        // twice the current overhead (plus 50 ms) and the mean follows the typical turn.
        let overhead = match t.prefill_done_s {
            Some(done) => Some(now_s - done),
            None => t.alone.then(|| {
                let cap = 2.0 * self.overhead.predict(phi) + 0.05;
                (now_s - start - t.projected_s).min(cap)
            }),
        };
        if let Some(y) = overhead {
            // Weighted as the prior's points (a relative weight on a 0.1 s prior would let it
            // outweigh every sample).
            self.overhead
                .observe(now_s, phi, y.max(1e-4), OVERHEAD_PRIOR_S);
            self.overhead.theta();
        }
        // The queueing part of the wait, projected against measured.
        let queued = t.projected_s - t.alone_s;
        if queued > 0.05 && !t.alone {
            let waited = match t.prefill_done_s {
                Some(done) => done - start,
                None => now_s - start - self.overhead.predict(phi),
            };
            self.wait_cal
                .observe(now_s, queued, (waited - t.alone_s).max(0.0));
        }
    }

    /// The turn ended or was dropped.
    pub fn forget(&mut self, id: &str) {
        self.remove(id);
        self.times.remove(id);
    }

    /// One forward pass: the worker's fit, and without per-request detail, its tokens spread
    /// over the queue in scheduler order.
    pub fn on_pass(&mut self, now_s: f64, pass: &ForwardPass) {
        if !(pass.prefill_tokens > 0 && pass.decode_batch == 0) {
            return;
        }
        if !self.workers.contains_key(&pass.worker) {
            // Only workers the turns are sent to are prefill workers here.
            return;
        }
        let cfg = self.cfg.clone();
        let q = self.worker(pass.worker);
        let reqs = u64::from(pass.prefill_requests.max(1));
        let phi = pass_phi(reqs, pass.prefill_tokens, pass.prefill_prefix_tokens);
        let scale = q.fit.predict(phi).max(1e-4);
        q.fit.observe(now_s, phi, pass.step_s, scale);
        q.fit.theta();
        if !q.detail {
            let rows: Vec<(u64, f64, f64)> = q
                .requests
                .iter()
                .map(|r| (r.left(), r.arrived_s, f64::NEG_INFINITY))
                .collect();
            let take = allocate(&cfg, &rows, now_s, pass.prefill_tokens);
            for (r, x) in q.requests.iter_mut().zip(take) {
                r.computed += x;
            }
            q.requests.retain(|r| r.left() > 0);
            q.anchor_s = q.anchor_s.max(now_s);
            let ids: Vec<String> = q.requests.iter().map(|r| r.id.clone()).collect();
            let w = pass.worker;
            self.placed.retain(|id, pw| *pw != w || ids.contains(id));
        }
        self.changed();
    }

    /// One pass's per-request detail, when `worker` sends it: each request's tokens from the
    /// engine, the pass end, and KV loads.
    pub fn on_detail(&mut self, now_s: f64, worker: WorkerWithDpRank, d: &RequestDetail) {
        let offset = now_s - d.end_time;
        let offset = self.clock_offset.map_or(offset, |o| o.min(offset));
        self.clock_offset = Some(offset);
        for l in &d.kv_loads {
            if let Some(f) = l.finish_time
                && l.tokens > 0
                && f >= l.start_time
            {
                self.load_rate = decayed(self.load_rate, now_s, f - l.start_time, l.tokens as f64);
            }
        }
        if d.prefills.is_empty() && d.kv_loads.is_empty() {
            return;
        }
        let rate = self.load_s_per_token();
        let mut moved = Vec::new();
        if !self.workers.contains_key(&worker) {
            return;
        }
        for r in &d.prefills {
            if self.placed.get(&r.request_id).is_some_and(|w| *w != worker) {
                moved.push(r.request_id.clone());
            }
        }
        for id in moved {
            if let Some(mut req) = self.remove(&id) {
                req.sent = true;
                self.worker(worker).requests.push(req);
                self.placed.insert(id, worker);
            }
        }
        let q = self.worker(worker);
        q.detail = true;
        q.anchor_s = q.anchor_s.max(d.end_time + offset);
        for r in &d.prefills {
            if let Some(m) = q.requests.iter_mut().find(|m| m.id == r.request_id) {
                m.computed = m.computed.max(r.computed_before + r.tokens);
                m.ready_s = f64::NEG_INFINITY;
            }
        }
        for l in &d.kv_loads {
            if let Some(m) = q.requests.iter_mut().find(|m| m.id == l.request_id) {
                m.ready_s = match l.finish_time {
                    Some(_) => f64::NEG_INFINITY,
                    None => l.start_time + offset + l.tokens as f64 * rate,
                };
            }
        }
        let done: Vec<String> = q
            .requests
            .iter()
            .filter(|r| r.left() == 0)
            .map(|r| r.id.clone())
            .collect();
        q.requests.retain(|r| r.left() > 0);
        for id in done {
            self.placed.remove(&id);
        }
        self.changed();
    }

    /// One worker's projection now, with no later arrivals (the P/D gate's view).
    pub fn projection(&self, w: &WorkerWithDpRank, now_s: f64) -> Option<Projection> {
        self.workers.get(w).map(|q| self.simulate(q, now_s, &[]).0)
    }

    /// Every worker's projection now.
    pub fn projections(&self, now_s: f64) -> Vec<(WorkerWithDpRank, Projection)> {
        self.workers
            .iter()
            .map(|(w, q)| (*w, self.simulate(q, now_s, &[]).0))
            .collect()
    }

    /// Requests modelled across workers.
    pub fn modelled(&self) -> usize {
        self.workers.values().map(|q| q.requests.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_kv_router::plugins::request_classifier::{KvLoad, PrefillProgress};

    fn w(i: u64) -> WorkerWithDpRank {
        WorkerWithDpRank::new(i, 0)
    }

    /// A table whose pass time is 0.1 s fixed plus 50 us per token (no prefix cost).
    fn table() -> StepTable {
        StepTable {
            prefill_tokens: vec![256.0, 1024.0, 4096.0, 8192.0, 32768.0],
            prefill_s: vec![0.1128, 0.1512, 0.3048, 0.5096, 1.7384],
            prefix_weight: 0.0,
            decode_batch: vec![1.0, 64.0],
            decode_context: vec![1024.0, 131072.0],
            decode_s: vec![0.01, 0.02, 0.03, 0.04],
        }
    }

    fn cfg() -> QueueModelConfig {
        crate::config::tests::QUEUE_MODEL
    }

    fn model() -> QueueModel {
        let mut m = QueueModel::new(cfg(), &table());
        m.set_workers(&[w(0), w(1)]);
        m
    }

    #[test]
    fn the_allocation_follows_vllm_budget_and_adaptive_cap() {
        let c = cfg();
        // One eligible request: no cap, the budget.
        assert_eq!(allocate(&c, &[(20_000, 0.0, 0.0)], 1.0, 8192), vec![8192]);
        // Two eligible: cap max(1024, 8192 / 2) = 4096 each.
        assert_eq!(
            allocate(&c, &[(20_000, 0.0, 0.0), (20_000, 0.0, 0.0)], 1.0, 8192),
            vec![4096, 4096]
        );
        // Ten eligible: cap max(1024, 819) = 1024; the budget runs out after eight.
        let ten = vec![(5_000, 0.0, 0.0); 10];
        let got = allocate(&c, &ten, 1.0, 8192);
        assert_eq!(got.iter().sum::<u64>(), 8192);
        assert_eq!(got[..8], [1024; 8]);
        assert_eq!(got[8..], [0, 0]);
        // A short request under the cap takes all it needs; the rest of the budget goes on.
        assert_eq!(
            allocate(&c, &[(300, 0.0, 0.0), (20_000, 0.0, 0.0)], 1.0, 8192),
            vec![300, 4096]
        );
        // Fixed cap (not adaptive): 1024 each with two eligible.
        let fixed = QueueModelConfig {
            adaptive: false,
            ..cfg()
        };
        assert_eq!(
            allocate(&fixed, &[(20_000, 0.0, 0.0), (20_000, 0.0, 0.0)], 1.0, 8192),
            vec![1024, 1024]
        );
        // A request loading KV counts toward the cap but gets nothing; one not yet arrived
        // does not count.
        assert_eq!(
            allocate(
                &c,
                &[(20_000, 0.0, 5.0), (20_000, 0.0, 0.0), (9_000, 3.0, 3.0)],
                1.0,
                8192
            ),
            vec![0, 4096, 0]
        );
    }

    #[test]
    fn a_turn_behind_a_queue_waits_for_it_and_picks_the_emptier_worker() {
        let mut m = model();
        let alone = m.ttft_s(10.0, 8192, 0);
        // 32k tokens queued on worker 0 from t = 10.
        m.sent("a", w(0), 32_768, 0, 0, 10.0);
        let end0 = m.end_on(&w(0), &m.workers[&w(0)], 10.0, 8192, 0, true);
        let end1 = m.end_on(&w(1), &m.workers[&w(1)], 10.0, 8192, 0, true);
        assert!(
            end0 > end1 + 0.5,
            "behind 32k on w0 {end0} vs idle w1 {end1}"
        );
        assert_eq!(m.best_worker(10.0, 8192, 0).unwrap().0, w(1));
        assert!((m.ttft_s(10.0, 8192, 0) - alone).abs() < 1e-9);
        // Both busy: the TTFT grows.
        m.sent("b", w(1), 32_768, 0, 0, 10.0);
        assert!(m.ttft_s(10.0, 8192, 0) > alone + 0.5);
        // The dispatch places provisionally on the better worker.
        m.dispatch("c", 4096, 0, 10.0);
        assert_eq!(m.modelled(), 3);
        m.sent("c", w(0), 4096, 0, 0, 10.1);
        assert_eq!(m.modelled(), 3, "sent moves, never duplicates");
        m.forget("c");
        assert_eq!(m.modelled(), 2);
    }

    /// One long prompt shares its passes with the turn behind it; many fill them.
    #[test]
    fn a_turn_behind_one_long_prompt_waits_a_pass_and_behind_many_a_queue() {
        let cfg = QueueModelConfig {
            budget_tokens: 65_536,
            long_prefill_tokens: 8192,
            adaptive: false,
        };
        let mut m = model();
        m.cfg = cfg;
        let (new, own) = (200_000, m.ttft_s(10.0, 200_000, 0));
        let first = m.ttft_behind_s(10.0, new, 0);
        assert!(first < own / 4.0, "{first} of {own}");
        for i in 0..16 {
            m.sent(&format!("q{i}"), w(i % 2), new, 0, 0, 10.0);
        }
        let queued = m.ttft_behind_s(10.0, new, 0);
        assert!(queued > own, "{queued} of {own}");
    }

    /// `peek_ttft_s` (the metrics' gate TTFT) is a pure read. A later projection is
    /// bit for bit the same with or without it, where a `ttft_s` call in its place (which
    /// stores the projection in the memo) does move it.
    #[test]
    fn a_peek_leaves_later_projections_as_they_were() {
        let busy = || {
            let mut m = model();
            m.sent("a", w(0), 32_768, 0, 0, 10.0);
            m.sent("b", w(1), 32_768, 0, 0, 10.0);
            m
        };
        let mut moved = false;
        for t in [10.0, 10.5, 11.0, 12.0] {
            let untouched = busy();
            let peeked = busy();
            let asked = busy();
            let peek = peeked.peek_ttft_s(10.0, 8192, 0);
            assert!(peeked.memo.borrow().is_empty(), "a peek writes no memo");
            assert_eq!(peek.to_bits(), asked.ttft_s(10.0, 8192, 0).to_bits());
            let want = untouched.ttft_s(t, 8192, 0);
            assert_eq!(peeked.ttft_s(t, 8192, 0).to_bits(), want.to_bits(), "t {t}");
            assert_eq!(
                peeked.best_worker(t, 8192, 0),
                untouched.best_worker(t, 8192, 0)
            );
            moved |= asked.ttft_s(t, 8192, 0).to_bits() != want.to_bits();
        }
        assert!(
            moved,
            "a storing call moves some later projection (the test has teeth)"
        );
    }

    #[test]
    fn engine_detail_sets_computed_tokens_and_ends_prefill() {
        let mut m = model();
        m.sent("a", w(0), 20_000, 0, 0, 0.0);
        let before = m.projection(&w(0), 0.0).unwrap().queued_tokens;
        assert_eq!(before, 20_000);
        let d = RequestDetail {
            kv_loads: vec![],
            prefills: vec![PrefillProgress {
                request_id: "a".into(),
                tokens: 8192,
                computed_before: 4000,
            }],
            end_time: 1.0,
        };
        m.on_detail(1.0, w(0), &d);
        // The engine had 4000 cached: 20000 - 12192 left.
        assert_eq!(m.projection(&w(0), 1.0).unwrap().queued_tokens, 7808);
        let d2 = RequestDetail {
            prefills: vec![PrefillProgress {
                request_id: "a".into(),
                tokens: 7808,
                computed_before: 12_192,
            }],
            end_time: 1.5,
            ..d
        };
        m.on_detail(1.5, w(0), &d2);
        assert_eq!(m.modelled(), 0);
        assert_eq!(m.projection(&w(0), 1.5).unwrap().idle_from_s, 1.5);
    }

    #[test]
    fn pass_totals_move_the_queue_without_detail_and_the_fit_learns() {
        let mut m = model();
        m.sent("a", w(0), 10_000, 0, 0, 0.0);
        m.sent("b", w(0), 10_000, 0, 0, 0.0);
        let pass = ForwardPass {
            worker: w(0),
            prefill_requests: 2,
            prefill_tokens: 8192,
            prefill_prefix_tokens: 0,
            decode_batch: 0,
            mean_context_tokens: 0,
            queued_prefill_tokens: 0,
            step_s: 1.0,
        };
        m.on_pass(1.0, &pass);
        // 4096 each by the cap.
        assert_eq!(
            m.projection(&w(0), 1.0).unwrap().queued_tokens,
            20_000 - 8192
        );
        let before = m.workers[&w(1)].fit.predict(pass_phi(2, 8192, 0));
        assert!(before < 0.7, "prior {before}");
        for i in 0..200 {
            m.on_pass(
                2.0 + f64::from(i),
                &ForwardPass {
                    worker: w(1),
                    ..pass
                },
            );
        }
        // Worker 1 has no queue entries but is a listed worker: its fit learns the slow passes.
        let after = m.workers[&w(1)].fit.predict(pass_phi(2, 8192, 0));
        assert!(after > 0.9, "fit {before} -> {after}");
    }

    #[test]
    fn the_overhead_and_send_lag_are_learned_from_events() {
        let mut m = model();
        let o0 = m.overhead_s(50_000);
        for i in 0..50 {
            let id = format!("r{i}");
            let t = f64::from(i) * 10.0;
            m.dispatch(&id, 50_000, 0, t);
            m.sent(&id, w(0), 50_000, 0, 0, t + 0.2);
            m.prefill_done(&id, t + 3.0);
            m.responding(&id, t + 3.5);
        }
        assert!(
            (m.overhead_s(50_000) - 0.5).abs() < 0.06,
            "{o0} -> {}",
            m.overhead_s(50_000)
        );
        assert!((m.send_lag_s(500.0) - 0.2).abs() < 0.01);
        assert_eq!(m.modelled(), 0);
    }

    /// No `PrefillDone` (aggregated serving, the replay): the overhead learns from turns alone
    /// on their worker, and the calibration scales the queueing part from loaded turns.
    #[test]
    fn without_prefill_done_alone_turns_teach_the_overhead_and_loaded_ones_the_calibration() {
        let mut m = model();
        for i in 0..40 {
            let id = format!("a{i}");
            let t = f64::from(i) * 10.0;
            m.dispatch(&id, 8192, 0, t);
            let projected = m.times[&id].projected_s;
            m.sent(&id, w(0), 8192, 0, 0, t);
            m.responding(&id, t + projected + 0.3);
        }
        assert!(
            (m.overhead_s(8192) - 0.3).abs() < 0.04,
            "{}",
            m.overhead_s(8192)
        );
        // Loaded turns wait twice the projected queueing.
        for i in 0..60 {
            let (id, x, y) = (format!("l{i}"), format!("x{i}"), format!("y{i}"));
            let t = 1000.0 + f64::from(i) * 20.0;
            m.sent(&x, w(0), 40_000, 0, 0, t);
            m.sent(&y, w(1), 40_000, 0, 0, t);
            m.dispatch(&id, 8192, 0, t);
            let tt = m.times[&id];
            assert!(!tt.alone);
            let waited = tt.alone_s + 2.0 * (tt.projected_s - tt.alone_s);
            m.responding(&id, t + waited + m.overhead_s(8192));
            m.forget(&x);
            m.forget(&y);
        }
        let r = m.wait_cal.ratio(2200.0);
        assert!((r - 2.0).abs() < 0.15, "calibration {r}");
        let own = m.alone_prefill_s(8192, 0);
        assert!(
            (m.wait_s(2200.0, 8192, 0) - own).abs() < 1e-9,
            "an idle fleet is not scaled"
        );
    }

    #[test]
    fn a_kv_load_leaves_an_idle_window_in_the_projection() {
        let mut m = model();
        m.sent("a", w(0), 10_000, 0, 0, 0.0);
        let d = RequestDetail {
            kv_loads: vec![KvLoad {
                request_id: "z".into(),
                tokens: 100_000,
                start_time: 0.0,
                finish_time: Some(1.0),
            }],
            prefills: vec![],
            end_time: 0.0,
        };
        m.on_detail(0.0, w(0), &d);
        // 10 us per token learned; "a" loads 100k tokens: ready at 1.0.
        let d2 = RequestDetail {
            kv_loads: vec![KvLoad {
                request_id: "a".into(),
                tokens: 100_000,
                start_time: 0.0,
                finish_time: None,
            }],
            ..d
        };
        m.on_detail(0.0, w(0), &d2);
        let p = m.projection(&w(0), 0.0).unwrap();
        assert_eq!(p.idle_windows.len(), 1);
        assert!((p.idle_windows[0].1 - 1.0).abs() < 1e-6, "{p:?}");
        assert!(p.passes[0].start_s >= 1.0);
    }
}
