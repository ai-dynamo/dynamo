// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The engines' forward passes: they feed the forecast and the queue model, and the forecast audit log.

use dynamo_kv_router::plugins::request_classifier::{RequestDetail, WorkerWithDpRank};
use tokio::time::Instant;

use super::{State, Turn, TurnAudit};
use crate::inputs::ForwardPass;

/// The forecast audit log keeps one decode-only pass in this many per worker.
const AUDIT_DECODE_EVERY: u64 = 16;

/// One finished turn in the forecast audit log.
#[derive(serde::Serialize)]
struct TurnAuditLine<'a> {
    kind: &'static str,
    t: f64,
    tier: &'a str,
    class: &'a str,
    isl: u64,
    osl: u64,
    worker: Option<u64>,
    placed_cached: Option<u64>,
    #[serde(flatten)]
    at: &'a TurnAudit,
    /// Dispatch to first token, s.
    ttft: Option<f64>,
    /// First offer to first token, s.
    ttft_offer: Option<f64>,
    /// Mean inter-token latency, s.
    itl: Option<f64>,
    /// The request id, once a worker has sent the optional FPM detail (so the
    /// replay can join the `kind: fpm` lines); absent otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    rid: Option<&'a str>,
    /// Dispatch to the router's send, and to the end of prefill (`PrefillDone`), s.
    #[serde(skip_serializing_if = "Option::is_none")]
    sent: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pdone: Option<f64>,
}

/// One pass's optional FPM detail in the forecast audit log (`kind: fpm`),
/// written only when a worker sends it, so a log without the fields is unchanged.
#[derive(serde::Serialize)]
struct FpmAuditLine<'a> {
    kind: &'static str,
    /// Router time, s, as the other lines.
    t: f64,
    w: u64,
    /// The engine's time at the end of the pass, s on its clock.
    end: f64,
    /// Loads that started or finished: `[request, tokens, start, finish]` (finish null while
    /// loading), engine clock.
    loads: Vec<(&'a str, u64, f64, Option<f64>)>,
    /// Requests with prompt tokens computed in the pass: `[request, tokens, computed before]`.
    req: Vec<(&'a str, u64, u64)>,
}

/// One forward pass in the forecast audit log.
#[derive(serde::Serialize)]
struct PassAuditLine {
    kind: &'static str,
    t: f64,
    w: u64,
    n: u32,
    nt: u64,
    pt: u64,
    b: u32,
    ctx: u64,
    step: f64,
    tab: f64,
    fit: f64,
}

impl State {
    /// Record the prefill backlog the classify rows show.
    pub fn note_backlog(&mut self, worker: WorkerWithDpRank, active_prefill_tokens: u64) {
        self.backlog.insert(worker, active_prefill_tokens);
    }

    /// Forget workers the router no longer lists.
    pub fn retain_backlog(&mut self, live: &[WorkerWithDpRank]) {
        if let Some(f) = self.forecast.as_mut() {
            f.queue.set_workers(live);
        }
        self.backlog.retain(|w, _| live.contains(w));
        if self.routed != live {
            self.routed = live.to_vec();
        }
    }

    pub(super) fn min_backlog(&self) -> u64 {
        self.backlog.values().copied().min().unwrap_or(0)
    }

    /// The least prefill backlog: what each engine last reported queued, or the router's count
    /// for a worker with no forward pass yet.
    pub(super) fn min_engine_backlog(&self) -> u64 {
        self.backlog
            .iter()
            .map(|(w, router)| *self.engine_backlog.get(w).unwrap_or(router))
            .min()
            .unwrap_or(0)
    }

    /// The per-worker queue model. `None` without a step table.
    pub fn queue_model(&self) -> Option<&crate::queue_model::QueueModel> {
        self.forecast.as_ref().map(|f| &f.queue)
    }

    /// One engine forward pass: feeds the forecast.
    pub fn on_forward_pass(&mut self, pass: &ForwardPass, now: Instant) {
        let now_s = self.secs(now);
        // On a decode worker (one the router does not offer turns to) a pass whose joining
        // requests each compute one token is a decode step: every reader below sees it so, and
        // the audit logs the pass as the engine reported it.
        let folded = (!self.routed.is_empty() && !self.routed.contains(&pass.worker))
            .then(|| pass.joins_as_decode())
            .flatten();
        let reported = pass;
        let pass = folded.as_ref().unwrap_or(pass);
        if self.log.wants_forecast_passes() {
            self.audit_pass(reported, pass, now_s);
        }
        self.engine_backlog
            .insert(pass.worker, pass.queued_prefill_tokens);
        if let Some(f) = self.forecast.as_mut() {
            f.on_forward_pass(now_s, pass);
        }
    }

    /// One pass's per-request detail: the queue model reads what each request has left, and the
    /// forecast audit log keeps it.
    pub fn on_pass_detail(
        &mut self,
        worker: WorkerWithDpRank,
        detail: &RequestDetail,
        now: Instant,
    ) {
        self.saw_pass_detail = true;
        let now_s = self.secs(now);
        if let Some(f) = self.forecast.as_mut() {
            f.queue.on_detail(now_s, worker, detail);
        }
        if !self.log.wants_forecast_passes() {
            return;
        }
        self.log.forecast(&FpmAuditLine {
            kind: "fpm",
            t: (self.secs(now) * 1e3).round() / 1e3,
            w: worker.worker_id,
            end: detail.end_time,
            loads: detail
                .kv_loads
                .iter()
                .map(|l| (l.request_id.as_str(), l.tokens, l.start_time, l.finish_time))
                .collect(),
            req: detail
                .prefills
                .iter()
                .map(|r| (r.request_id.as_str(), r.tokens, r.computed_before))
                .collect(),
        });
    }

    /// One forward pass against what the forecast said before it saw it. Every
    /// pass with prefill; one decode-only pass in [`AUDIT_DECODE_EVERY`] per worker.
    ///
    /// `reported` is the pass as the engine reported it (the line's n, nt, pt, b, ctx); `pass`
    /// is the pass as the forecast reads it (joins on a decode worker as decode rows),
    /// which the line prices.
    fn audit_pass(&mut self, reported: &ForwardPass, pass: &ForwardPass, now_s: f64) {
        let Some(f) = &self.forecast else {
            return;
        };
        // Sampled as reported: every pass with joins is logged, folded or not.
        if reported.prefill_tokens == 0 {
            if pass.decode_batch == 0 {
                return;
            }
            let n = self.audit_decode_seen.entry(pass.worker).or_default();
            *n += 1;
            if *n % AUDIT_DECODE_EVERY != 1 {
                return;
            }
        }
        let b = u64::from(pass.decode_batch);
        let (mut tab, mut fit) = (0.0, 0.0);
        // The pass as the fit sees it: its own requests, priced on its own worker's fit.
        let model = f.fitted.workers.get(&pass.worker).unwrap_or(&f.fitted.pool);
        if pass.prefill_tokens > 0 {
            tab += f
                .table
                .prefill_s(pass.prefill_tokens, pass.prefill_prefix_tokens);
            fit += model.prefill.predict(crate::forecast::prefill_phi(
                u64::from(pass.prefill_requests.max(1)),
                pass.prefill_tokens,
                pass.prefill_prefix_tokens,
            ));
        }
        if b > 0 {
            tab += f.table.decode_s(b, pass.mean_context_tokens);
            fit += model
                .decode
                .predict(crate::forecast::decode_phi(b, pass.mean_context_tokens));
        }
        let r6 = |x: f64| (x * 1e6).round() / 1e6;
        self.log.forecast(&PassAuditLine {
            kind: "pass",
            t: (now_s * 1e3).round() / 1e3,
            w: reported.worker.worker_id,
            n: reported.prefill_requests,
            nt: reported.prefill_tokens,
            pt: reported.prefill_prefix_tokens,
            b: reported.decode_batch,
            ctx: reported.mean_context_tokens,
            step: r6(reported.step_s),
            tab: r6(tab),
            fit: r6(fit),
        });
    }

    /// One finished turn, what the forecast said at dispatch against what it took.
    pub(super) fn audit_turn(
        &self,
        request_id: &str,
        t: &Turn,
        a: &TurnAudit,
        now: Instant,
        output_tokens: u64,
    ) {
        let secs = |from: Instant, to: Instant| to.saturating_duration_since(from).as_secs_f64();
        let placed_cached = t.worker.map(|w| {
            t.cached
                .iter()
                .find(|(x, _)| *x == w)
                .map_or(0, |(_, c)| *c)
                .min(t.isl.saturating_sub(1))
        });
        self.log.forecast(&TurnAuditLine {
            kind: "turn",
            t: (self.secs(now) * 1e3).round() / 1e3,
            tier: &t.tier,
            class: &t.class,
            isl: t.isl,
            osl: output_tokens,
            worker: t.worker.map(|w| w.worker_id),
            placed_cached,
            at: a,
            ttft: t
                .dispatched_at
                .zip(t.first_token_at)
                .map(|(d, f)| secs(d, f)),
            ttft_offer: t.first_token_at.map(|f| secs(t.first_offer, f)),
            itl: t
                .first_token_at
                .filter(|_| output_tokens > 1)
                .map(|f| secs(f, now) / (output_tokens - 1) as f64),
            rid: self.saw_pass_detail.then_some(request_id),
            sent: t.dispatched_at.zip(t.sent_at).map(|(d, x)| secs(d, x)),
            pdone: t
                .dispatched_at
                .zip(t.prefill_done_at)
                .map(|(d, x)| secs(d, x)),
        });
    }
}
