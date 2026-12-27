// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! In-process Duru `LiveU` fairness accounting and candidate priority ordering.

use super::history::IDLE_SESSION_TTL;
use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};
use std::time::Duration;

use tokio::time::Instant;

use super::calibration::CostModel;

pub(super) const MIN_RECHECK_DELAY: Duration = Duration::from_millis(1);

#[derive(Debug, Default)]
struct Entitlement {
    seconds: f64,
    share_at_start: Option<f64>,
}

impl Entitlement {
    fn total(&self, shared_seconds: f64) -> f64 {
        self.seconds
            + self
                .share_at_start
                .map_or(0.0, |start| shared_seconds - start)
    }
}

/// Tracks per-root accumulated fair-share entitlement `E` and standalone work `W`,
/// producing normalized slowdown `U = E / W` (higher means more underserved).
#[derive(Debug)]
pub struct LiveU {
    capacity: f64,
    idle_since: HashMap<String, Instant>,
    idle: BTreeSet<(Instant, String)>,
    last: Option<Instant>,
    // root -> session -> number of queued or running inference requests
    root_active: HashMap<String, HashMap<String, usize>>,
    shared_seconds: f64,
    rounding_error: f64,
    entitlement: HashMap<String, Entitlement>,
    work: HashMap<String, f64>,
}

impl LiveU {
    pub fn new(capacity: f64) -> Self {
        Self {
            capacity,
            idle_since: HashMap::new(),
            idle: BTreeSet::new(),
            last: None,
            root_active: HashMap::new(),
            shared_seconds: 0.0,
            rounding_error: 0.0,
            entitlement: HashMap::new(),
            work: HashMap::new(),
        }
    }

    /// Advance entitlement accumulation to `now` (monotonic clamp).
    pub fn advance(&mut self, now: Instant) {
        while self
            .idle
            .first()
            .is_some_and(|(end, _)| now.saturating_duration_since(*end) >= IDLE_SESSION_TTL)
        {
            let (_, root) = self.idle.pop_first().expect("checked first");
            self.idle_since.remove(&root);
            self.entitlement.remove(&root);
            self.work.remove(&root);
        }
        if let Some(last) = self.last {
            let dt = now.saturating_duration_since(last).as_secs_f64();
            if dt > 0.0 {
                let active_roots = self.root_active.len();
                if active_roots > 0 {
                    let share = self.capacity / active_roots as f64;
                    if share <= 1.0 {
                        // Every active root has at least one agent, so all earn the same share.
                        // Compensated summation preserves small increments after long uptimes.
                        let delta = dt * share - self.rounding_error;
                        let next = self.shared_seconds + delta;
                        self.rounding_error = (next - self.shared_seconds) - delta;
                        self.shared_seconds = next;
                    } else {
                        for (root, agents) in &self.root_active {
                            let delta = dt * (agents.len() as f64).min(share);
                            self.entitlement
                                .get_mut(root)
                                .expect("active root has entitlement")
                                .seconds += delta;
                        }
                    }
                }
            }
        }
        self.last = Some(self.last.map_or(now, |last| last.max(now)));
    }

    pub fn set_capacity(&mut self, capacity: f64, now: Instant) {
        self.advance(now);
        if capacity.is_finite() && capacity > 0.0 {
            self.capacity = capacity;
        }
    }

    /// Settle the elapsed interval only if the rate changes. A drain can reuse
    /// its ranking across dispatches without walking every active root again.
    pub fn update_capacity(&mut self, capacity: f64, now: Instant) -> bool {
        if self.capacity == capacity {
            return false;
        }
        self.set_capacity(capacity, now);
        true
    }

    pub fn start_request(&mut self, root: &str, agent: &str, now: Instant) {
        self.advance(now);
        if let Some(ended) = self.idle_since.remove(root) {
            self.idle.remove(&(ended, root.to_owned()));
        }
        let agents = self.root_active.entry(root.to_owned()).or_default();
        *agents.entry(agent.to_owned()).or_default() += 1;
        self.entitlement
            .entry(root.to_owned())
            .or_default()
            .share_at_start
            .get_or_insert(self.shared_seconds);
        self.work.entry(root.to_owned()).or_insert(0.0);
    }

    pub fn finish_request(&mut self, root: &str, agent: &str, now: Instant) {
        self.advance(now);
        let Some(agents) = self.root_active.get_mut(root) else {
            return;
        };
        if let Some(count) = agents.get_mut(agent) {
            *count -= 1;
            if *count == 0 {
                agents.remove(agent);
            }
        }
        if agents.is_empty() {
            self.root_active.remove(root);
            let e = self
                .entitlement
                .get_mut(root)
                .expect("active root has entitlement");
            e.seconds = e.total(self.shared_seconds);
            e.share_at_start = None;
            self.idle_since.insert(root.to_owned(), now);
            self.idle.insert((now, root.to_owned()));
        }
    }

    pub fn active_sessions(&self, root: &str) -> impl Iterator<Item = &str> {
        self.root_active
            .get(root)
            .into_iter()
            .flat_map(|agents| agents.keys().map(String::as_str))
    }

    pub fn record_work(&mut self, root: &str, work_secs: f64, now: Instant) {
        self.advance(now);
        if work_secs.is_finite() && work_secs != 0.0 {
            // A corrected prompt length or discarded retry output can reduce the estimate.
            let work = self.work.entry(root.to_owned()).or_insert(0.0);
            *work = (*work + work_secs).max(0.0);
        }
    }

    fn entitlement_secs(&self, root: &str) -> Option<f64> {
        Some(self.entitlement.get(root)?.total(self.shared_seconds))
    }

    #[cfg(test)]
    pub fn measured(&self, root: &str) -> Option<f64> {
        let w = self.work.get(root).copied().unwrap_or(0.0);
        if !w.is_finite() || w <= 0.0 {
            return None;
        }
        let e = self.entitlement_secs(root).unwrap_or(0.0);
        let u = e / w;
        u.is_finite().then_some(u)
    }

    /// Effective score for ranking: measured `E / W` when `W > 0`, else five-step lookahead
    /// `E / next_five` for zero-work roots. Production code reads it with its alpha wake
    /// through [`Self::score_and_alpha_wake`].
    #[cfg(test)]
    pub fn effective_score(
        &self,
        root: &str,
        prompt_tokens: usize,
        known_cached_tokens: usize,
        model: &CostModel,
        prefill_budget: usize,
    ) -> Option<f64> {
        let denom = self.score_denominator(
            root,
            prompt_tokens,
            known_cached_tokens,
            model,
            prefill_budget,
        )?;
        self.score_over(root, denom)
    }

    /// A waiting request's effective score and, while it is below `alpha`, the instant it
    /// will reach `alpha` if active counts and capacity stay unchanged. Both use the same
    /// denominator, so a change in the root's work moves them together: when a retry removes
    /// all measured work, the score and its wake both fall back to the request's lookahead.
    #[allow(clippy::too_many_arguments)]
    pub fn score_and_alpha_wake(
        &self,
        root: &str,
        prompt_tokens: usize,
        known_cached_tokens: usize,
        model: &CostModel,
        prefill_budget: usize,
        alpha: Option<f64>,
        now: Instant,
    ) -> (Option<f64>, Option<Instant>) {
        let Some(denom) = self.score_denominator(
            root,
            prompt_tokens,
            known_cached_tokens,
            model,
            prefill_budget,
        ) else {
            return (None, None);
        };
        let score = self.score_over(root, denom);
        let wake = alpha
            .filter(|alpha| !DuruPolicy::may_force_admit(Some(*alpha), score))
            .and_then(|alpha| self.alpha_crossing(root, denom, alpha, now));
        (score, wake)
    }

    /// The root's measured work, or this request's next-five-step lookahead while the root
    /// has none.
    fn score_denominator(
        &self,
        root: &str,
        prompt_tokens: usize,
        known_cached_tokens: usize,
        model: &CostModel,
        prefill_budget: usize,
    ) -> Option<f64> {
        self.work
            .get(root)
            .copied()
            .filter(|w| w.is_finite() && *w > 0.0)
            .or_else(|| model.next_five_secs(prompt_tokens, known_cached_tokens, prefill_budget))
    }

    fn score_over(&self, root: &str, denom: f64) -> Option<f64> {
        // A root with measured work scores from zero entitlement; a lookahead needs a root
        // that has started accruing.
        let has_work = self
            .work
            .get(root)
            .is_some_and(|w| w.is_finite() && *w > 0.0);
        let e = if has_work {
            self.entitlement_secs(root).unwrap_or(0.0)
        } else {
            self.entitlement_secs(root)?
        };
        let u = e / denom;
        u.is_finite().then_some(u)
    }

    /// Earliest instant at which `root`'s score over `denom` will reach `alpha` if active
    /// counts and capacity stay unchanged, or `None` if `root` is not accruing entitlement or
    /// already meets `alpha`.
    fn alpha_crossing(&self, root: &str, denom: f64, alpha: f64, now: Instant) -> Option<Instant> {
        if !alpha.is_finite() || alpha <= 0.0 || !denom.is_finite() || denom <= 0.0 {
            return None;
        }
        let count = self.root_active.get(root)?.len();
        let rate = (count as f64).min(self.capacity / self.root_active.len() as f64);
        if !rate.is_finite() || rate <= 0.0 {
            return None;
        }
        let e = self.entitlement_secs(root).unwrap_or(0.0);
        let needed_e = alpha * denom;
        if e >= needed_e {
            return None;
        }
        let dt_secs = (needed_e - e) / rate;
        if !dt_secs.is_finite() || dt_secs <= 0.0 {
            return None;
        }
        let nanos = (dt_secs.min(86_400.0) * 1e9).ceil() as u64;
        now.checked_add(Duration::from_nanos(nanos).max(MIN_RECHECK_DELAY))
    }
}

/// Pure Duru ordering and alpha-exception helpers.
pub struct DuruPolicy;

impl DuruPolicy {
    /// Higher finite effective `U` sorts first; unscored (`None`) candidates sort after scored
    /// ones; ties break by earliest arrival, then request id.
    pub fn cmp_candidates(
        a_score: Option<f64>,
        a_arrival: Instant,
        a_id: &str,
        b_score: Option<f64>,
        b_arrival: Instant,
        b_id: &str,
    ) -> Ordering {
        let a_valid = a_score.filter(|v| v.is_finite());
        let b_valid = b_score.filter(|v| v.is_finite());
        match (a_valid, b_valid) {
            (Some(sa), Some(sb)) => sb
                .total_cmp(&sa)
                .then_with(|| a_arrival.cmp(&b_arrival))
                .then_with(|| a_id.cmp(b_id)),
            (Some(_), None) => Ordering::Less,
            (None, Some(_)) => Ordering::Greater,
            (None, None) => a_arrival.cmp(&b_arrival).then_with(|| a_id.cmp(b_id)),
        }
    }

    /// True when `alpha` is configured and the candidate's score meets or exceeds `alpha`.
    pub fn may_force_admit(alpha: Option<f64>, score: Option<f64>) -> bool {
        alpha.is_some_and(|threshold| score.is_some_and(|u| u.is_finite() && u >= threshold))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fractional_entitlement_and_idle_expiry() {
        let t = Instant::now();
        let mut live = LiveU::new(0.5);
        live.start_request("a", "a", t);
        let end = t + Duration::from_secs(2);
        live.record_work("a", 1.0, end);
        live.finish_request("a", "a", end);
        assert_eq!(live.measured("a"), Some(1.0));
        live.start_request("b", "b", end);
        live.advance(end + IDLE_SESSION_TTL);
        assert!(!live.work.contains_key("a"));
        assert!(!live.entitlement.contains_key("a"));
        assert!(live.work.contains_key("b"));
    }

    #[test]
    fn entitlement_tracks_active_intervals_across_capacity_changes() {
        let start = Instant::now();
        let at = |s| start + Duration::from_secs(s);
        let mut live = LiveU::new(1.0);
        live.start_request("a", "parent", at(0));
        live.record_work("a", 1.0, at(0));
        live.start_request("a", "child", at(1));
        live.start_request("b", "b", at(2));
        live.start_request("b", "b", at(3));
        live.set_capacity(4.0, at(4));
        assert_eq!(live.measured("a"), Some(3.0));
        assert_eq!(live.entitlement_secs("b"), Some(1.0));

        // A has two agents, B has two requests from a single agent.
        live.finish_request("a", "parent", at(5));
        live.finish_request("b", "b", at(5));
        live.set_capacity(1.0, at(6));
        assert_eq!(live.measured("a"), Some(6.0));
        assert_eq!(live.entitlement_secs("b"), Some(3.0));
        live.finish_request("a", "child", at(8));
        live.start_request("a", "parent", at(10));
        live.advance(at(12));
        assert_eq!(live.measured("a"), Some(8.0));
        assert_eq!(live.entitlement_secs("b"), Some(7.0));
        assert_eq!(live.alpha_crossing("a", 1.0, 9.0, at(12)), Some(at(14)));
    }

    #[test]
    fn small_shares_still_accumulate_after_long_uptime() {
        let mut live = LiveU::new(1.0);
        let start = Instant::now();
        live.start_request("a", "a", start);
        let now = start + Duration::from_secs(10_000_000);
        live.set_capacity(0.001, now);
        live.start_request("b", "b", now);
        for i in 1..=10_000 {
            live.advance(now + Duration::from_micros(i));
        }
        assert!((live.entitlement_secs("b").unwrap() - 5e-6).abs() < 1e-9);
    }

    #[test]
    fn underserved_root_gets_higher_u_and_ranks_first() {
        let t0 = Instant::now();
        let mut live = LiveU::new(1.0);
        live.start_request("heavy", "s-heavy", t0);
        live.start_request("light", "s-light", t0);

        let t1 = t0 + Duration::from_secs(10);
        live.record_work("heavy", 8.0, t1);
        live.record_work("light", 1.0, t1);

        let u_heavy = live.measured("heavy").unwrap();
        let u_light = live.measured("light").unwrap();
        assert!((u_heavy - 5.0 / 8.0).abs() < 1e-6);
        assert!((u_light - 5.0).abs() < 1e-6);
        assert_eq!(
            DuruPolicy::cmp_candidates(Some(u_light), t1, "r2", Some(u_heavy), t0, "r1"),
            Ordering::Less
        );
        assert!(DuruPolicy::may_force_admit(Some(2.0), Some(u_light)));
        assert!(!DuruPolicy::may_force_admit(Some(2.0), Some(u_heavy)));
    }

    #[test]
    fn zero_work_root_uses_next_five_lookahead() {
        let t0 = Instant::now();
        let mut live = LiveU::new(1.0);
        live.start_request("fresh", "s-fresh", t0);
        live.advance(t0 + Duration::from_secs(2));

        let model = CostModel::LinearFallback {
            prefill_ms_per_token: 0.1,
            decode_ms_per_step: 10.0,
        };
        assert!(live.measured("fresh").is_none());
        let score = live.effective_score("fresh", 512, 0, &model, 512).unwrap();
        assert!(score > 0.0);
    }

    #[test]
    fn fractional_entitlement_rearms_after_a_rounded_crossing() {
        let mut live = LiveU::new(1.0);
        let start = Instant::now();
        for root in ["a", "b", "waiter"] {
            live.start_request(root, root, start);
        }
        let now = start + Duration::from_millis(255);
        live.advance(now);
        let next = live.alpha_crossing("waiter", 0.085, 1.0, now).unwrap();
        assert_eq!(next - now, MIN_RECHECK_DELAY);
    }

    #[test]
    fn score_and_wake_fall_back_to_the_lookahead_together() {
        let model = CostModel::LinearFallback {
            prefill_ms_per_token: 0.05,
            decode_ms_per_step: 15.0,
        };
        let lookahead = model.next_five_secs(64, 0, 512).unwrap();
        let start = Instant::now();
        let mut live = LiveU::new(1.0);
        live.start_request("r", "running", start);
        live.start_request("r", "waiting", start);
        let now = start + Duration::from_millis(10);
        live.advance(now);
        let wake_after = |live: &LiveU, now| {
            let (score, wake) = live.score_and_alpha_wake("r", 64, 0, &model, 512, Some(1.0), now);
            (score.unwrap(), wake.map(|at| at - now))
        };

        // Output from the running request gives the root measured work.
        live.record_work("r", 0.0032, now);
        let (score, wake) = wake_after(&live, now);
        assert!((score - 0.010 / 0.0032).abs() < 1e-9);
        assert_eq!(wake, None, "the score already meets alpha");

        // A retry discards that output. The score and its wake both use the lookahead again.
        live.record_work("r", -0.0032, now);
        let (score, wake) = wake_after(&live, now);
        assert!((score - 0.010 / lookahead).abs() < 1e-9);
        let wake = wake.expect("a waiting request below alpha needs a wake");
        let at = now + wake;
        live.advance(at);
        let (score, _) = wake_after(&live, at);
        assert!(
            (score - 1.0).abs() < 1e-6,
            "the wake is when the score reaches alpha"
        );
    }
}
